"""Continue a Parth export with joint masked SFT, ranking, and frozen-parent KL."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from parth.data.decontam import words
from parth.train.chat import TARGET
from scripts.manual_chat import load_hf_export, reply
from scripts.train_chat_transfer import SEED, SYSTEM, assistant_batch, sft_batches
from scripts.train_choice_pilot import score_batch


def probe_filter(probes):
    phrases = {tuple(words(prompt)) for _, prompt in probes}
    phrases.update(phrase[i:i + 13] for phrase in tuple(phrases) for i in range(len(phrase) - 12))
    by_size = {n: {phrase for phrase in phrases if len(phrase) == n} for n in {len(p) for p in phrases}}

    def overlaps(text):
        tokens = tuple(words(text))
        return any(tokens[i:i + n] in group for n, group in by_size.items()
                   for i in range(len(tokens) - n + 1))

    return overlaps


def keep_rows(rows, tokenizer, pad, overlaps):
    kept = []
    for start in range(0, len(rows), 256):
        batch = rows[start:start + 256]
        ids = (batch & (TARGET - 1)).tolist()
        texts = tokenizer.decode_batch([[token for token in row if token != pad] for row in ids],
                                       skip_special_tokens=False)
        kept.extend(not overlaps(text) for text in texts)
    return rows[np.asarray(kept, dtype=bool)]


def assistant_terms(model, parent, rows, pad):
    inputs, mask, labels = assistant_batch(rows, pad, model.device)
    with torch.no_grad():
        hidden = parent.model(inputs, use_cache=False).last_hidden_state
        target = parent.lm_head(hidden[mask]).float().softmax(-1)
    hidden = model.model(inputs, use_cache=False).last_hidden_state
    logits = model.lm_head(hidden[mask]).float()
    return F.cross_entropy(logits, labels), F.kl_div(logits.log_softmax(-1), target, reduction="batchmean")


def half_batches(rows, pad, seed):
    for batch in sft_batches(rows, pad, np.random.default_rng(seed)):
        for start in range(0, len(batch) - 3, 4):
            yield batch[start:start + 4]


def train(args):
    if not torch.cuda.is_available() or not (0 < args.lr <= 5e-6 and args.steps > 0 and args.seconds > 0):
        raise ValueError("expected CUDA, a positive budget, and a learning rate at most 5e-6")
    if args.output.exists():
        raise ValueError("checkpoint output already exists")
    tokens = Tokenizer.from_file(str(args.parent / "tokenizer.json"))
    pad = tokens.token_to_id("<|pad|>")
    probe_raw, replay_raw = args.probes.read_bytes(), args.replay.read_bytes()
    overlaps = probe_filter(json.loads(probe_raw))
    replay = json.loads(replay_raw)
    with np.load(args.data, allow_pickle=False) as data:
        rows, metadata = data["rows"], json.loads(data["metadata"].item())
    if replay["excluded"] != metadata["inventory"]:
        raise ValueError("SFT and replay used different overlap filters")
    split = metadata["chat_rows"]
    chat, math = keep_rows(rows[:split], tokens, pad, overlaps), keep_rows(rows[split:], tokens, pad, overlaps)
    items = [row for row in replay["train"] if len(row[0]) > 1]
    rank = [row for row in items if not any(overlaps(text)
                                           for text in tokens.decode_batch(row[0], skip_special_tokens=False))]
    excluded = dict(chat=split - len(chat), math=len(rows) - split - len(math), rank=len(items) - len(rank))
    print(json.dumps({"probe_overlap_excluded": excluded, "eligible": [len(chat), len(math), len(rank)]}), flush=True)
    if min(len(chat), len(math)) < 4 or len(rank) < 2:
        raise ValueError("insufficient probe-filtered training data")
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(args.parent, dtype=torch.float32, local_files_only=True).to("cuda")
    count = sum(p.numel() for p in model.parameters())
    if model.config.model_type != "llama" or count >= 150_000_000:
        raise ValueError("expected a Parth Llama export below 150M parameters")
    parent = AutoModelForCausalLM.from_pretrained(args.parent, dtype=torch.float32, local_files_only=True).to("cuda")
    parent.requires_grad_(False).eval()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    chat_batches, math_batches = half_batches(chat, pad, SEED), half_batches(math, pad, SEED + 1)
    start = perf_counter()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        terms = []
        for batches, weight in ((chat_batches, 0.65), (math_batches, 0.35)):
            with torch.autocast("cuda", dtype=torch.float16):
                ce, kl = assistant_terms(model, parent, next(batches), pad)
                loss = weight * (ce + kl)
            terms.extend((ce.detach(), kl.detach()))
            scaler.scale(loss).backward()
        with torch.autocast("cuda", dtype=torch.float16):
            scores, gold, ce = score_batch(model, rng.sample(rank, 2))
            loss = 0.35 * (F.cross_entropy(scores * 10, gold) + 0.2 * ce)
        scaler.scale(loss).backward()
        terms.append(loss.detach())
        if not torch.stack(terms).isfinite().all().item():
            raise ArithmeticError(f"nonfinite training loss at step {step}")
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % 128 == 0:
            print(f"{step=} seconds={perf_counter() - start:.1f} chat_ce,chat_kl,math_ce,math_kl,rank="
                  f"{torch.stack(terms).tolist()}", flush=True)
        if perf_counter() - start >= args.seconds:
            break
    torch.cuda.synchronize()
    report = dict(steps=step, seconds=perf_counter() - start, lr=args.lr, parameters=count,
                  samples_per_step=dict(chat=4, math=4, rank=2), probe_overlap_excluded=excluded,
                  probes_sha256=hashlib.sha256(probe_raw).hexdigest(),
                  replay_sha256=hashlib.sha256(replay_raw).hexdigest(),
                  sft_sha256=hashlib.file_digest(args.data.open("rb"), "sha256").hexdigest(),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved())
    args.output.mkdir()
    model.save_pretrained(args.output)
    AutoTokenizer.from_pretrained(args.parent, local_files_only=True).save_pretrained(args.output)
    (args.output / "pilot.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def probe(args):
    tokenizer, context, logits = load_hf_export(args.checkpoint)
    for key, prompt in json.loads(args.probes.read_text()):
        answer = reply(tokenizer, logits, [SYSTEM, ("user", prompt)], context, 96, 0, 40, None)
        print(json.dumps(dict(id=key, prompt=prompt, answer=answer), ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("train")
    run.add_argument("parent", type=Path)
    run.add_argument("output", type=Path)
    for name in ("data", "replay", "probes"):
        run.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--lr", type=float, default=3e-6)
    run.add_argument("--steps", type=int, default=4000)
    run.add_argument("--seconds", type=float, default=1020)
    check = commands.add_parser("probe")
    check.add_argument("checkpoint", type=Path)
    check.add_argument("--probes", type=Path, required=True)
    args = parser.parse_args()
    {"train": train, "probe": probe}[args.command](args)


if __name__ == "__main__":
    main()
