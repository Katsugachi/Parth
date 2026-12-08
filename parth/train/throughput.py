"""Measure full-parameter training on synthetic, device-generated tokens."""

import argparse
import json
import math
import os
import socket
import time
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Decoder:
    vocab: int = 32768
    width: int = 768
    layers: int = 16
    heads: int = 12
    intermediate: int = 2048
    length: int = 2048
    kv_heads: int | None = None

    def __post_init__(self):
        if (min(self.heads, self.key_value_heads, self.width) <= 0
                or self.width % (2 * self.heads) or self.heads % self.key_value_heads):
            raise ValueError("invalid query heads, KV heads or head dimension")

    @property
    def key_value_heads(self):
        return self.heads if self.kv_heads is None else self.kv_heads

    @property
    def qkv_widths(self):
        kv = self.width // self.heads * self.key_value_heads
        return self.width, kv, kv

    def configuration(self):
        return {key: value for key, value in asdict(self).items() if value is not None}

    @property
    def parameters(self):
        h, f = self.width, self.intermediate
        return self.vocab * h + self.layers * (h * (sum(self.qkv_widths) + h) + 3 * h * f + 2 * h) + h

    @property
    def flops_per_token(self):
        return 6 * self.parameters + 6 * self.layers * self.width * self.length


MATCHED_MODELS = {"a": Decoder(), "b": Decoder(width=512, layers=32, heads=8, kv_heads=4)}


def peak_per_device(name):
    name = name.lower()
    if "v5e" in name or "v5 lite" in name:
        return 197
    if name in ("tesla t4", "nvidia t4"):
        return 65
    return None


def report(args, model, devices, dtype, elapsed, steps, loss):
    if not math.isfinite(loss):
        raise RuntimeError(f"non-finite loss: {loss}")
    tokens_per_step = len(devices) * args.batch_per_device * model.length
    rate = tokens_per_step * steps / elapsed
    peaks = [peak_per_device(device) for device in devices]
    peak = sum(peaks) if all(peaks) else None
    result = {
        "backend": args.backend, "devices": devices, "dtype": dtype,
        "model": model.configuration(), "parameters": model.parameters,
        "steps": steps, "warmup_steps": args.warmup, "seconds": elapsed,
        "batch_per_device": args.batch_per_device, "tokens_per_step": tokens_per_step,
        "tokens_per_second": rate, "tokens_per_20h": rate * 72000, "final_loss": loss,
        "estimated_flops_per_token": model.flops_per_token, "peak_tflops": peak,
        "mfu": rate * model.flops_per_token / (peak * 1e12) if peak else None,
    }
    output = json.dumps(result, indent=2)
    print(output, flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")


def timed_steps(args, step, keep_going=lambda active: active):
    for _ in range(args.warmup):
        step()
    start = time.perf_counter()
    steps = 0
    while True:
        for _ in range(4):
            loss = step()
            steps += 1
        elapsed = time.perf_counter() - start
        if not keep_going(elapsed < args.seconds):
            return elapsed, steps, loss


def run_tpu(args, model):
    import jax
    import jax.numpy as jnp

    print(f"JAX {jax.__version__}; jax.devices()={jax.devices()}", flush=True)
    devices = jax.local_devices()
    if len(devices) != args.devices or any(d.platform != "tpu" for d in devices):
        raise RuntimeError(f"expected {args.devices} local TPU devices, found {devices}")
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
            a = jax.nn.dot_product_attention(
                rotary(q.reshape(heads)), rotary(k.reshape(heads)), v.reshape(heads),
                is_causal=True,
            )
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
             jnp.ones(h, jnp.float32), jnp.ones(h, jnp.float32))
            for _ in range(model.layers)
        ), jnp.ones(h, jnp.float32))
        zero = jax.tree.map(jnp.zeros_like, params)
        return params, zero, zero, jnp.int32(0)

    def train_step(state):
        params, first, second, count = state
        count += 1
        key = jax.random.fold_in(jax.random.key(count), jax.lax.axis_index("replica"))
        tokens = jax.random.randint(key, (args.batch_per_device, model.length + 1), 0, model.vocab)
        loss, grad = jax.value_and_grad(loss_fn)(params, tokens)
        grad = jax.lax.pmean(grad, "replica")
        first = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, first, grad)
        second = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, second, grad)
        params = jax.tree.map(
            lambda p, m, v: p - 3e-4 * (m / (1 - 0.9 ** count) /
                                       (jnp.sqrt(v / (1 - 0.999 ** count)) + 1e-8) + 0.01 * p),
            params, first, second,
        )
        return (params, first, second, count), jax.lax.pmean(loss, "replica")

    replica = {"axis_name": "replica", "devices": devices}
    state = jax.pmap(init, **replica)(jnp.broadcast_to(jax.random.key(0), (len(devices),)))
    jax.block_until_ready(state)
    train_step = jax.pmap(train_step, donate_argnums=(0,), **replica)
    print("Compiling and warming up TPU training step", flush=True)

    def step():
        nonlocal state
        state, loss = train_step(state)
        jax.block_until_ready((state, loss))
        return loss

    elapsed, steps, loss = timed_steps(args, step)
    report(args, model, [d.device_kind for d in devices], "bfloat16", elapsed, steps, float(loss[0]))


def cuda_worker(rank, args, model, port):
    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.nn import functional as F

    class CausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            h, f = model.width, model.intermediate
            self.embed = nn.Embedding(model.vocab, h)
            self.blocks = nn.ModuleList(nn.ModuleDict({
                "attn_norm": nn.RMSNorm(h, eps=1e-5),
                "ffn_norm": nn.RMSNorm(h, eps=1e-5),
                "qkv": nn.Linear(h, 3 * h, bias=False),
                "out": nn.Linear(h, h, bias=False),
                "gate_up": nn.Linear(h, 2 * f, bias=False),
                "down": nn.Linear(f, h, bias=False),
            }) for _ in range(model.layers))
            self.final_norm = nn.RMSNorm(h, eps=1e-5)
            for module in self.modules():
                if isinstance(module, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(module.weight, std=0.02)
            d = h // model.heads
            angles = torch.arange(model.length)[:, None] / 10000 ** (torch.arange(0, d, 2) / d)
            self.register_buffer("sin", angles.sin().half())
            self.register_buffer("cos", angles.cos().half())

        def rotary(self, x):
            a, b = x.chunk(2, dim=-1)
            return torch.cat((a * self.cos - b * self.sin, b * self.cos + a * self.sin), dim=-1)

        def forward(self, data):
            def norm(layer, x):
                return layer(x.float()).half()

            x = self.embed(data[:, :-1]).half()
            for block in self.blocks:
                heads = (data.shape[0], model.length, model.heads, model.width // model.heads)
                q, k, v = (t.reshape(heads).transpose(1, 2)
                           for t in block["qkv"](norm(block["attn_norm"], x)).chunk(3, dim=-1))
                a = F.scaled_dot_product_attention(self.rotary(q), self.rotary(k), v, is_causal=True)
                x = x + block["out"](a.transpose(1, 2).reshape(x.shape))
                gate, up = block["gate_up"](norm(block["ffn_norm"], x)).chunk(2, dim=-1)
                x = x + block["down"](F.silu(gate) * up)
            return F.linear(norm(self.final_norm, x), self.embed.weight)

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}",
                            world_size=args.devices, rank=rank, device_id=device)
    try:
        torch.manual_seed(rank)
        network = CausalLM().to(device)
        assert sum(p.numel() for p in network.parameters()) == model.parameters
        network = nn.parallel.DistributedDataParallel(network, device_ids=[rank], broadcast_buffers=False,
                                                       gradient_as_bucket_view=True)
        optimizer = torch.optim.AdamW(network.parameters(), lr=3e-4, fused=True)
        scale = 128.0
        scaler = torch.amp.GradScaler("cuda", init_scale=scale, growth_interval=1_000_000)
        active = torch.empty((), device=device, dtype=torch.int32)

        def step():
            data = torch.randint(model.vocab, (args.batch_per_device, model.length + 1), device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = network(data)
            loss = F.cross_entropy(logits.float().flatten(0, 1), data[:, 1:].reshape(-1))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            if scaler.get_scale() != scale:
                raise RuntimeError("FP16 overflow skipped a training step")
            return loss.detach()

        def keep_going(more):
            if rank == 0:
                active.fill_(int(more))
            dist.broadcast(active, src=0)
            return bool(active.item())

        dist.barrier()
        elapsed, steps, loss = timed_steps(args, step, keep_going)
        dist.all_reduce(loss, op=dist.ReduceOp.AVG)
        if rank == 0:
            devices = [torch.cuda.get_device_name(i) for i in range(args.devices)]
            report(args, model, devices, "float16", elapsed, steps, loss.item())
    finally:
        dist.destroy_process_group()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("tpu", "cuda"))
    parser.add_argument("--devices", type=int, help="Required local device count (TPU: 8, CUDA: 2)")
    parser.add_argument("--batch-per-device", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=180, help="Minimum measured time after warmup")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.devices is None:
        args.devices = 8 if args.backend == "tpu" else 2
    if min(args.devices, args.batch_per_device, args.warmup) < 1 or not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("devices, batch, warmup and seconds must be positive")
    model = Decoder()
    if args.backend == "tpu":
        run_tpu(args, model)
    else:
        import torch

        devices = torch.cuda.device_count()
        print(f"PyTorch {torch.__version__}; CUDA devices: {[torch.cuda.get_device_name(i) for i in range(devices)]}",
              flush=True)
        if devices != args.devices:
            raise RuntimeError(f"expected {args.devices} CUDA devices, found {devices}")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        torch.multiprocessing.spawn(cuda_worker, args=(args, model, port), nprocs=devices)


if __name__ == "__main__":
    main()
