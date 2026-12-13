"""One pass of masked OpenThink SFT using Parth's JAX decoder and optimizer."""

import json
import math
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from safetensors.numpy import load_file, save_file

from parth.data.shards import sha256_file
from parth.train.chat import TARGET
from parth.train.throughput import Decoder
from parth.train.tpu import decoder_functions


def names(i):
    prefix = f"model.layers.{i}."
    return tuple(
        tuple(prefix + key + ".weight" for key in group)
        for group in (
            ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
            ("self_attn.o_proj",),
            ("mlp.gate_proj", "mlp.up_proj"),
            ("mlp.down_proj",),
            ("input_layernorm",),
            ("post_attention_layernorm",),
        )
    )


def load_weights(path, model):
    tensors = load_file(path)
    blocks = []
    for i in range(model.layers):
        blocks.append(
            tuple(np.concatenate([tensors.pop(k) for k in group], axis=0).T.copy() for group in names(i))
        )
    params = tensors.pop("model.embed_tokens.weight"), tuple(blocks), tensors.pop("model.norm.weight")
    if tensors or sum(p.size for p in jax.tree.leaves(params)) != model.parameters:
        raise ValueError("Expected a tied Parth export")
    return params


def save_weights(path, params, model):
    emb, blocks, norm = params
    weights = {"model.embed_tokens.weight": emb, "model.norm.weight": norm}
    for i, block in enumerate(blocks):
        for group, weight in zip(names(i), block, strict=True):
            cuts = np.cumsum(model.qkv_widths)[:-1] if len(group) == 3 else len(group)
            for key, value in zip(group, np.split(weight.T, cuts, axis=0), strict=True):
                weights[key] = np.ascontiguousarray(value)
    save_file(weights, path, metadata={"format": "pt"})


def train(params, model, data, batch, dev_rows, peak):
    devices = jax.local_device_count()
    _, update, forward = decoder_functions(model, sft=True)
    step = jax.pmap(update, axis_name="replica", in_axes=(0, 0, None), donate_argnums=(0,))

    def evaluate(params, rows):
        ids = rows & (TARGET - 1)
        logits = forward(params, ids[:, :-1])
        nll = (
            jax.nn.logsumexp(logits, axis=-1) - jnp.take_along_axis(logits, ids[:, 1:, None], axis=-1)[..., 0]
        )
        mask = rows[:, 1:] >= TARGET
        return jnp.where(mask, nll, 0).sum(), mask.sum()

    test = jax.pmap(evaluate)

    def validation_loss(weights):
        values = [test(weights, block) for block in dev]
        loss, count = np.array(jax.device_get(values)).sum(axis=(0, 2))
        return float(loss / count)

    if batch % devices or dev_rows % batch or len(data) < dev_rows + batch:
        raise ValueError("Expected complete batches for all replicas")
    blocks = data[: len(data) // batch * batch].reshape(-1, devices, batch // devices, model.length + 1)
    dev, training = blocks[: dev_rows // batch], blocks[dev_rows // batch :]
    zeros = jax.tree.map(np.zeros_like, params)
    state = jax.tree.map(
        lambda a: np.broadcast_to(a, (devices, *a.shape)), (params, zeros, zeros, np.int32(0))
    )
    state = jax.pmap(lambda s: s)(state)
    report = {
        "steps": len(training),
        "batch": batch,
        "dev_rows": dev_rows,
        "peak": peak,
        "initial": validation_loss(state[0]),
    }
    print(report, flush=True)
    for i, block in enumerate(training):
        progress = i / len(training)
        lr = (
            peak
            * min(1, (i + 1) / max(1, len(training) * 0.05))
            * (0.55 + 0.45 * math.cos(math.pi * progress))
        )
        state, loss = step(state, block, np.float32(lr))
        value = float(loss[0])
        if not math.isfinite(value):
            raise ArithmeticError(f"Nonfinite loss at step {i}")
        if i % 50 == 0:
            print(i, value, flush=True)
    report["final"] = validation_loss(state[0])
    print(report, flush=True)
    return jax.tree.map(lambda x: np.asarray(x.addressable_shards[0].data[0]), state[0]), report


def main():
    if len(jax.local_devices()) != 8 or jax.default_backend() != "tpu":
        raise RuntimeError(f"Expected 8 local TPU devices, found {jax.devices()}")
    root = Path("/kaggle/input")
    (info,) = root.rglob("reasoning.json")
    (source,) = root.rglob("model.safetensors")
    metadata = json.loads(info.read_text())
    if (
        sha256_file(source) != metadata["base_sha256"]
        or sha256_file(source.parent / "tokenizer.json") != metadata["tokenizer_sha256"]
    ):
        raise ValueError("Mounted base differs from preparation")
    data = np.load(info.parent / "reasoning.npy", allow_pickle=False)
    model = Decoder(length=256)
    params, report = train(load_weights(source, model), model, data, 32, 512, 1e-5)
    output = Path("/kaggle/working/reasoning")
    output.mkdir()
    save_weights(output / "model.safetensors", params, model)
    for name in (
        "config.json",
        "generation_config.json",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "tokenizer.json",
    ):
        shutil.copyfile(source.parent / name, output / name)
    (output / "training.json").write_text(json.dumps(dict(metadata, training=report), indent=2))


if __name__ == "__main__":
    main()
