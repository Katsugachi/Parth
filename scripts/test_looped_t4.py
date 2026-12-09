"""A/B test a looped (shared-weight, depth-recurrent) Parth against the plain decoder on one T4.

Both arms start from the same checkpoint and see the same matched-corpus rows; the looped arm reruns
blocks [start, end) `passes` times, so it keeps the parameter count and spends more compute per token.
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from parth.data.matched import LENGTH, TOKENIZER_SHA
from parth.data.manifest import parse_manifest
from parth.data.shards import read_shard, sha256_file
from parth.train.local_checkpoint import LocalCheckpoints
from parth.train.looped import Loop, LoopedCausalLM, unrolled_state
from parth.train.schedule import WSD
from parth.train.throughput import Decoder
from scripts.export_hf import export_checkpoint


def load_rows(data, shard, rows):
    manifest = parse_manifest(data / "manifest.json")
    entry = manifest["shards"][shard]
    tokens = read_shard(data / entry["file"], entry, LENGTH, manifest["tokenizer"]["vocab_size"])
    if len(tokens) < rows:
        raise ValueError(f"shard {shard} holds {len(tokens)} rows; {rows} requested")
    return np.ascontiguousarray(tokens[:rows].astype("int64"))


def loss_of(network, ids):
    with torch.autocast("cuda", dtype=torch.float16):
        logits = network(ids[:, :-1])
        return F.cross_entropy(logits.float().flatten(0, 1), ids[:, 1:].reshape(-1))


@torch.no_grad()
def validate(network, rows, batch):
    network.eval()
    total = sum(loss_of(network, torch.from_numpy(rows[i:i + batch]).cuda()).item() * len(rows[i:i + batch])
                for i in range(0, len(rows), batch))
    network.train()
    return total / len(rows)


def run(args):
    model = Decoder(**json.loads(args.base_meta.read_text())["model"])
    loop = Loop(args.loop_start, args.loop_end, args.passes)
    network = LoopedCausalLM(model, loop).cuda()
    network.load_state_dict(torch.load(args.base, map_location="cpu", weights_only=True)["model"])
    effective = len(network.order)
    optimizer = torch.optim.AdamW(network.parameters(), betas=(0.9, 0.999), weight_decay=0.01, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    decay = max(1, math.ceil(0.2 * args.steps))
    schedule = WSD(peak=args.lr, warmup=args.warmup, decay_shape="linear").begin_decay(args.steps - decay, decay)
    train = load_rows(args.data, 0, args.steps * args.batch)
    val = load_rows(args.data, 1, args.val_rows)
    accumulate = args.batch // args.micro
    history = [{"step": 0, "tokens": 0, "val_loss": validate(network, val, args.micro)}]
    print(json.dumps(history[-1]), flush=True)
    torch.manual_seed(args.seed)
    start, losses = perf_counter(), []
    for step in range(args.steps):
        optimizer.param_groups[0]["lr"] = schedule.lr(step)
        batch = torch.from_numpy(train[step * args.batch:(step + 1) * args.batch]).cuda()
        for _ in range(8):
            optimizer.zero_grad(set_to_none=True)
            scale, total = scaler.get_scale(), 0.0
            for micro in batch.split(args.micro):
                loss = loss_of(network, micro) / accumulate
                scaler.scale(loss).backward()
                total += loss.item()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                break
        else:
            raise RuntimeError("FP16 repeatedly overflowed on the same batch")
        losses.append(total)
        done = step + 1
        if done % args.eval_every == 0 or done == args.steps:
            elapsed = perf_counter() - start
            history.append({"step": done, "tokens": done * args.batch * LENGTH, "train_loss": float(np.mean(losses[-50:])),
                            "val_loss": validate(network, val, args.micro), "seconds": elapsed,
                            "tokens_per_second": done * args.batch * LENGTH / elapsed})
            print(json.dumps(history[-1]), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    result = {"loop": vars(loop), "effective_layers": effective, "unique_parameters": model.parameters,
              "tokens": args.steps * args.batch * LENGTH, "peak_lr": args.lr,
              "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30, "history": history}
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.leaderboard:
        leaderboard(args, network, model, effective)


def leaderboard(args, network, model, effective):
    unrolled = Decoder(**dict(Decoder().configuration(), layers=effective))
    directory = args.output / "parth-checkpoint"
    with TemporaryDirectory(dir=args.output) as staging:
        state = Path(staging) / "current.pt"
        torch.save({"model": unrolled_state(network.state_dict(), network.order)}, state)
        LocalCheckpoints(directory).save("parth-looped-test", {
            "backend": "cuda", "model": unrolled.configuration(), "step": args.steps, "row": args.steps * args.batch,
            "batch_rows": args.batch, "loss": 0.0, "data": {"tokenizer": TOKENIZER_SHA},
            "loop": network.order}, state)
    if sha256_file(args.tokenizer) != TOKENIZER_SHA:
        raise ValueError("wrong tokenizer for the matched corpus")
    export = args.output / "hf"
    shutil.rmtree(export, ignore_errors=True)
    export_checkpoint(directory, args.tokenizer, export)
    del network
    torch.cuda.empty_cache()
    subprocess.run([sys.executable, "-u", "-m", "scripts.run_leaderboard_eval", str(export), "--device", "cuda",
                    "--dtype", "float16", "--batch-size", "24", "--output-dir", str(args.output / "eval")], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="CUDA .pt checkpoint to start from")
    parser.add_argument("--base-meta", type=Path, required=True, help="its latest.json")
    parser.add_argument("--data", type=Path, required=True, help="matched-part directory with manifest and shards")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--loop-start", type=int, default=0)
    parser.add_argument("--loop-end", type=int, default=16)
    parser.add_argument("--passes", type=int, default=1, help="1 is the plain decoder")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--micro", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--val-rows", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--leaderboard", action="store_true", help="export unrolled weights and run the pinned eval")
    args = parser.parse_args()
    if args.batch % args.micro:
        parser.error("--batch must be a multiple of --micro")
    run(args)


if __name__ == "__main__":
    main()
