import jax
import jax.numpy as jnp
import numpy as np

from .data import Batches
from .session import train


def decoder_functions(model):
    dtype = jnp.bfloat16
    h, f, d = model.width, model.intermediate, model.width // model.heads
    angles = jnp.arange(model.length)[:, None] / 10000 ** (jnp.arange(0, d, 2) / d)
    sin, cos = jnp.sin(angles).astype(dtype), jnp.cos(angles).astype(dtype)

    def rotary(x):
        a, b = jnp.split(x, 2, axis=-1)
        return jnp.concatenate((a * cos[:, None] - b * sin[:, None],
                                b * cos[:, None] + a * sin[:, None]), axis=-1)

    def norm(x, weight):
        x = x.astype(jnp.float32)
        return (x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-5)
                * weight).astype(dtype)

    def loss_fn(params, data):
        emb, blocks, final_norm = params
        x = emb[data[:, :-1]].astype(dtype)
        for qkv, out, gate_up, down, attn_norm, ffn_norm in blocks:
            q, k, v = jnp.split(norm(x, attn_norm) @ qkv.astype(dtype), 3, axis=-1)
            heads = (data.shape[0], model.length, model.heads, d)
            a = jax.nn.dot_product_attention(rotary(q.reshape(heads)), rotary(k.reshape(heads)),
                                            v.reshape(heads), is_causal=True)
            x = x + a.reshape(x.shape) @ out.astype(dtype)
            gate, up = jnp.split(norm(x, ffn_norm) @ gate_up.astype(dtype), 2, axis=-1)
            x = x + (jax.nn.silu(gate) * up) @ down.astype(dtype)
        logits = (norm(x, final_norm) @ emb.astype(dtype).T).astype(jnp.float32)
        target = jnp.take_along_axis(logits, data[:, 1:, None], axis=-1)[..., 0]
        return jnp.mean(jax.nn.logsumexp(logits, axis=-1) - target)

    def init(key):
        keys = iter(jax.random.split(key, 1 + model.layers * 4))

        def weight(shape):
            return jax.random.normal(next(keys), shape, dtype=jnp.float32) * 0.02

        params = (weight((model.vocab, h)), tuple(
            (weight((h, 3 * h)), weight((h, h)), weight((h, 2 * f)), weight((f, h)),
             jnp.ones(h, jnp.float32), jnp.ones(h, jnp.float32)) for _ in range(model.layers)
        ), jnp.ones(h, jnp.float32))
        zeros = jax.tree.map(jnp.zeros_like, params)
        return params, zeros, zeros, jnp.int32(0)

    def update(state, data, lr):
        params, first, second, count = state
        count += 1
        loss, grad = jax.value_and_grad(loss_fn)(params, data)
        grad = jax.lax.pmean(grad, "replica")
        clip = jnp.maximum(1.0, jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree.leaves(grad))))
        grad = jax.tree.map(lambda g: g / clip, grad)
        first = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, first, grad)
        second = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, second, grad)
        params = jax.tree.map(
            lambda p, m, v: p - lr * (m / (1 - 0.9 ** count) /
                                      (jnp.sqrt(v / (1 - 0.999 ** count)) + 1e-8) + 0.01 * p),
            params, first, second,
        )
        return (params, first, second, count), jax.lax.pmean(loss, "replica")

    return init, update


class TpuDriver:
    def __init__(self, args, session, devices):
        self.devices = len(devices)
        self.batch = args.batch_per_device
        init, update = decoder_functions(session.model)
        replica = {"axis_name": "replica", "devices": devices}
        key = jax.random.key(args.seed)
        if session.state is None:
            self.state = jax.pmap(init, **replica)(jnp.broadcast_to(key, (self.devices,)))
        else:
            leaves, tree = jax.tree.flatten(jax.eval_shape(init, key))
            with np.load(session.state, allow_pickle=False) as archive:
                arrays = [archive[f"arr_{i}"] for i in range(len(leaves))]
            if any(a.shape != leaf.shape or a.dtype != leaf.dtype for a, leaf in zip(arrays, leaves)):
                raise ValueError("TPU checkpoint does not match the optimizer tree")
            if arrays[-1].item() != session.initial["step"]:
                raise ValueError("TPU optimizer step does not match checkpoint metadata")
            replicated = tree.unflatten([np.broadcast_to(a, (self.devices, *a.shape)) for a in arrays])
            self.state = jax.pmap(lambda state: state, **replica)(replicated)
        self.update = jax.pmap(update, in_axes=(0, 0, None), donate_argnums=(0,), **replica)
        jax.block_until_ready(self.state)

    @staticmethod
    def sync_flags(stop, save):
        return stop, save

    def save(self, path):
        np.savez(path, *(np.asarray(x.addressable_shards[0].data[0]) for x in jax.tree.leaves(self.state)))

    def step(self, batch, lr):
        self.state, loss = self.update(self.state, batch.reshape(self.devices, self.batch, -1), np.float32(lr))
        return float(loss[0])


def run_tpu(args, session, runs, checkpoints):
    devices = jax.local_devices()
    print(f"JAX {jax.__version__}; jax.devices()={jax.devices()}", flush=True)
    if len(devices) != args.devices or any(device.platform != "tpu" for device in devices):
        raise RuntimeError(f"expected {args.devices} local TPU devices, found {devices}")
    train(args, session, Batches(runs, args.scratch), checkpoints, TpuDriver(args, session, devices))
