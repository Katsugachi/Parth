import jax
import jax.numpy as jnp
import numpy as np

from .chat import SFT, TARGET
from .data import Batches
from .session import train


def decoder_functions(model, sft=False):
    dtype = jnp.bfloat16
    h, f, d = model.width, model.intermediate, model.width // model.heads
    qkv_widths = model.qkv_widths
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

    def forward(params, ids, position=None):
        emb, blocks, final_norm = params
        x = emb[ids].astype(dtype)
        for qkv, out, gate_up, down, attn_norm, ffn_norm in blocks:
            q, k, v = jnp.split(norm(x, attn_norm) @ qkv.astype(dtype), (h, h + qkv_widths[1]), axis=-1)
            q = q.reshape(*ids.shape, model.heads, d)
            kv_shape = (*ids.shape, model.key_value_heads, d)
            a = jax.nn.dot_product_attention(rotary(q), rotary(k.reshape(kv_shape)),
                                            v.reshape(kv_shape), is_causal=True)
            x = x + a.reshape(x.shape) @ out.astype(dtype)
            gate, up = jnp.split(norm(x, ffn_norm) @ gate_up.astype(dtype), 2, axis=-1)
            x = x + (jax.nn.silu(gate) * up) @ down.astype(dtype)
        if position is not None:
            x = x[:, position]
        return (norm(x, final_norm) @ emb.astype(dtype).T).astype(jnp.float32)

    def loss_fn(params, data):
        targets = data[:, 1:]
        ids = data & (TARGET - 1) if sft else data
        logits = forward(params, ids[:, :-1])
        target = jnp.take_along_axis(logits, ids[:, 1:, None], axis=-1)[..., 0]
        losses = jax.nn.logsumexp(logits, axis=-1) - target
        if not sft:
            return jnp.mean(losses)
        mask = targets >= TARGET
        return jnp.sum(jnp.where(mask, losses, 0)) / jax.lax.pmean(jnp.sum(mask), "replica")

    def init(key):
        keys = iter(jax.random.split(key, 1 + model.layers * 4))

        def weight(shape):
            return jax.random.normal(next(keys), shape, dtype=jnp.float32) * 0.02

        params = (weight((model.vocab, h)), tuple(
            (weight((h, sum(qkv_widths))), weight((h, h)), weight((h, 2 * f)), weight((f, h)),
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

    return init, update, forward


def read_state(path, init, key):
    leaves, tree = jax.tree.flatten(jax.eval_shape(init, key))
    with np.load(path, allow_pickle=False) as archive:
        arrays = [archive[f"arr_{i}"] for i in range(len(leaves))]
    if any(a.shape != leaf.shape or a.dtype != leaf.dtype for a, leaf in zip(arrays, leaves)):
        raise ValueError("TPU checkpoint does not match the optimizer tree")
    return tree.unflatten(arrays)


class TpuDriver:
    def __init__(self, args, session, devices):
        self.devices = len(devices)
        self.batch = args.batch_per_device
        init, update, _ = decoder_functions(session.model, session.identity.get("objective") == SFT)
        replica = {"axis_name": "replica", "devices": devices}
        key = jax.random.key(args.seed)
        if session.state is None and session.base is None:
            self.state = jax.pmap(init, **replica)(jnp.broadcast_to(key, (self.devices,)))
        else:
            state = read_state(session.state or session.base, init, key)
            if (session.state is not None
                    and state[-1].item() != session.initial["step"] + session.initial.get("optimizer_step_offset", 0)):
                raise ValueError("TPU optimizer step does not match checkpoint metadata")
            if session.base is not None:
                params = state[0]
                zeros = jax.tree.map(np.zeros_like, params)
                state = params, zeros, zeros, np.int32(0)
            replicated = jax.tree.map(lambda a: np.broadcast_to(a, (self.devices, *a.shape)), state)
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
    platform = "cpu" if args.cpu_smoke else "tpu"
    if len(devices) != args.devices or any(device.platform != platform for device in devices):
        raise RuntimeError(f"expected {args.devices} local {platform} devices, found {devices}")
    train(args, session, Batches(runs, args.scratch), checkpoints, TpuDriver(args, session, devices))
