import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from parth.data.shards import read_shard
from parth.train.kd import ALPHA, loss_for, proxy
from scripts.cache_kd_teacher import CONTEXT, REVISION, TEACHER, VOCAB, cache_identity, open_teacher_shard

SEED = 17


def order(manifest):
    entries = manifest["shards"]
    for index in np.random.default_rng(SEED).permutation(len(entries)):
        entry = entries[index]
        yield entry, np.random.default_rng(SEED + int(index) + 1).permutation(entry["sequences"])


def rate(step, total):
    warmup = max(1, min(200, total // 20))
    if step < warmup:
        return 3e-4 * (step + 1) / warmup
    return 3e-4 * (0.1 + 0.45 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup - 1))))


def save_state(path, identity, model, optimizer, scaler, step):
    staging = path.with_suffix(".partial")
    torch.save({"identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(), "step": step}, staging)
    staging.replace(path)


def run(workspace, arm, batch_size, checkpoint_seconds, max_shards=None):
    corpus = workspace / "corpus"
    manifest = json.loads((corpus / "manifest.json").read_text())
    cache_config = cache_identity(corpus)
    identity = dict(cache_config, arm=arm, batch_size=batch_size, seed=SEED,
                    max_shards=max_shards, alpha=ALPHA, schedule="cosine-3e-4-v1")
    teacher = workspace / "teacher"
    if arm != "a" and cache_config != json.loads((teacher / "identity.json").read_text()):
        raise ValueError("teacher cache does not belong to corpus")
    out = workspace / arm
    out.mkdir(exist_ok=True)
    journal = out / "state.pt"
    export = out / "model"
    plan = list(order(manifest))[:max_shards]
    total = sum(math.ceil(len(rows) / batch_size) for _, rows in plan)
    torch.manual_seed(SEED)
    model = proxy(arm).cuda()
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.999), fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    resume = 0
    if journal.exists():
        state = torch.load(journal, map_location="cpu", weights_only=True)
        if state["identity"] != identity or not 0 <= state["step"] <= total:
            raise ValueError("saved training state does not match the pilot arm")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        resume = state["step"]
        del state
    if export.exists() and resume == total:
        return
    print(f"Arm {arm}: {parameters:,} parameters, step {resume:,}/{total:,}", flush=True)
    step = 0
    saved = time.monotonic()
    for entry, rows in plan:
        batches = math.ceil(len(rows) / batch_size)
        if step + batches <= resume:
            step += batches
            continue
        data = read_shard(corpus / entry["file"], entry, CONTEXT, VOCAB)
        cache = open_teacher_shard(teacher / Path(entry["file"]).with_suffix(".npy"), entry) if arm != "a" else None
        for start in range(0, len(rows), batch_size):
            if step < resume:
                step += 1
                continue
            indices = rows[start:start + batch_size]
            tokens = torch.as_tensor(data[indices].astype(np.int64), device="cuda")
            ids = logp = None
            if cache is not None:
                batch = cache[indices]
                ids = torch.as_tensor(batch["ids"].astype(np.int64), device="cuda")
                logp = torch.as_tensor(np.ascontiguousarray(batch["logp"]), device="cuda")
            optimizer.param_groups[0]["lr"] = rate(step, total)
            for _ in range(8):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(tokens[:, :-1], use_cache=False).logits
                loss = loss_for(logits, tokens[:, 1:], ids, logp)
                scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale:
                    break
            else:
                raise FloatingPointError(f"arm {arm} could not complete step {step}")
            step += 1
            if step == 1 or step % 500 == 0 or step == total:
                print(f"Arm {arm}: {step:,}/{total:,}, loss={loss.item():.5f}", flush=True)
            if time.monotonic() - saved >= checkpoint_seconds or step == total:
                save_state(journal, identity, model, optimizer, scaler, step)
                saved = time.monotonic()
                print(f"Checkpointed {arm} at step {step:,}", flush=True)
    staging = out / "model.partial"
    if staging.exists():
        shutil.rmtree(staging)
    model.save_pretrained(staging)
    AutoTokenizer.from_pretrained(TEACHER, revision=REVISION).save_pretrained(staging)
    staging.replace(export)


def main():
    parser = argparse.ArgumentParser(description="Train one resumable SmolLM2-tokenized KD proxy.")
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=("a", "b", "c"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--checkpoint-seconds", type=float, default=900)
    parser.add_argument("--max-shards", type=int)
    args = parser.parse_args()
    if min(args.batch_size, args.checkpoint_seconds) <= 0 or (args.max_shards is not None and args.max_shards < 1):
        parser.error("positive batch size, checkpoint interval and shard cap are required")
    run(args.workspace, args.arm, args.batch_size, args.checkpoint_seconds, args.max_shards)


if __name__ == "__main__":
    main()
