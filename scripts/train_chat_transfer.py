"""Continue a Parth HF export with assistant-masked SFT and occasional rank replay."""

import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from parth.data.decontam import load_matcher, words
from parth.train.chat import TARGET
from scripts.build_sft_data import ADDITIONAL_MATH, SOURCES, examples, training_row
from scripts.manual_chat import PROMPTS
from scripts.train_choice_pilot import score_batch

CHAT, MATH = SOURCES[0], ADDITIONAL_MATH[0]
CHAT_SUBSETS = {"everyday-conversations", "smol-magpie-ultra-short", "smol-contraints",
                "smollm-rewrite-30k", "explore-instruct-rewrite"}
SYSTEM = ("system", "You are Parth, a helpful chat assistant.")
LENGTH, BATCH, SEED, REPLAY_INTERVAL = 384, 8, 47, 8


def chat_examples(cache_dir):
    for filename in CHAT.files:
        try:
            file = hf_hub_download(CHAT.repo, filename, revision=CHAT.revision, repo_type="dataset",
                                   token=False, local_files_only=True)
        except LocalEntryNotFoundError:
            file = hf_hub_download(CHAT.repo, filename, revision=CHAT.revision, repo_type="dataset",
                                   token=False, cache_dir=cache_dir)
        for batch in pq.ParquetFile(file).iter_batches(columns=["source", "messages"]):
            for row in batch.to_pylist():
                if row["source"] in CHAT_SUBSETS:
                    yield row["source"], [(turn["role"], turn["content"]) for turn in row["messages"]]


def filter_rows(tokenizer, matcher, source, seen, counters, limit):
    kept = []
    for category, messages in source:
        users = {" ".join(words(text)) for role, text in messages if role == "user"}
        if not users or "" in users or users & seen:
            counters["duplicate_or_probe"] += 1
            continue
        if messages[0][0] != "system":
            messages = [SYSTEM, *messages]
        row, reason = training_row(tokenizer, messages, LENGTH, matcher)
        if row is None:
            counters[reason] += 1
            continue
        seen.update(users)
        counters[category] += 1
        kept.append(row)
        if len(kept) == limit:
            break
    return kept


def prepare(args):
    if args.output.suffix != ".npz":
        raise ValueError("SFT data output must have a .npz suffix")
    tokenizer = Tokenizer.from_file(str(args.parent / "tokenizer.json"))
    if tokenizer.get_vocab_size() > TARGET:
        raise ValueError("assistant target bit overlaps the vocabulary")
    matcher, inventory = load_matcher(include_short_contexts=True)
    seen = {" ".join(words(prompt)) for prompt in PROMPTS}
    chat_counts, math_counts = Counter(), Counter()
    chat = filter_rows(tokenizer, matcher, chat_examples(args.chat_cache), seen, chat_counts, 45000)
    math_examples = (("worked_math", messages) for messages in examples(MATH))
    math = filter_rows(tokenizer, matcher, math_examples, seen, math_counts, 18000)
    if len(chat) < 35000 or len(math) != 18000:
        raise ValueError(f"insufficient filtered training rows: chat={len(chat)} math={len(math)}")
    metadata = dict(chat=dict(asdict(CHAT), subsets=sorted(CHAT_SUBSETS)),
                    math=asdict(MATH), inventory=inventory, chat_counts=chat_counts, math_counts=math_counts,
                    chat_rows=len(chat), math_rows=len(math))
    np.savez_compressed(args.output, rows=np.stack(chat + math), metadata=json.dumps(metadata, sort_keys=True))
    print(json.dumps(metadata), flush=True)


def assistant_batch(rows, pad, device):
    width = np.count_nonzero(rows != pad, axis=1).max()
    packed = torch.as_tensor(rows[:, :width].astype(np.int64), device=device)
    ids = packed & (TARGET - 1)
    mask = (packed[:, 1:] & TARGET).bool()
    return ids[:, :-1], mask, ids[:, 1:][mask]


def assistant_loss(model, rows, pad):
    inputs, mask, labels = assistant_batch(rows, pad, model.device)
    hidden = model.model(inputs, use_cache=False).last_hidden_state
    return F.cross_entropy(model.lm_head(hidden[mask]).float(), labels)


def sft_batches(rows, pad, rng):
    lengths = np.count_nonzero(rows != pad, axis=1)
    while True:
        order = rng.permutation(len(rows))
        for start in range(0, len(order), 256):
            window = order[start:start + 256]
            window = window[np.argsort(lengths[window], kind="stable")]
            batches = [window[i:i + BATCH] for i in range(0, len(window), BATCH)]
            rng.shuffle(batches)
            for batch in batches:
                yield rows[batch]


def train(args):
    if not torch.cuda.is_available() or not 0 < args.mid_step < args.steps:
        raise ValueError("require CUDA and an interior midpoint")
    if any((args.output / name).exists() for name in ("mid", "final")):
        raise ValueError("checkpoint output already exists")
    data = np.load(args.data, allow_pickle=False)
    rows, metadata = data["rows"], json.loads(data["metadata"].item())
    raw = args.replay.read_bytes()
    replay = json.loads(raw)
    if replay["excluded"] != metadata["inventory"]:
        raise ValueError("SFT and replay used different overlap filters")
    items = [item for item in replay["train"] if len(item[0]) > 1]
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(args.parent, local_files_only=True)
    pad = Tokenizer.from_file(str(args.parent / "tokenizer.json")).token_to_id("<|pad|>")
    model = AutoModelForCausalLM.from_pretrained(args.parent, dtype=torch.float32, local_files_only=True).to("cuda")
    count = sum(p.numel() for p in model.parameters())
    if model.config.model_type != "llama" or count >= 150_000_000:
        raise ValueError("expected a Parth Llama export below 150M parameters")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    batches = sft_batches(rows, pad, np.random.default_rng(SEED))
    args.output.mkdir(exist_ok=True)
    start = perf_counter()
    chat_seen = replay_seen = 0
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            if step % REPLAY_INTERVAL == 0:
                scores, gold, ce = score_batch(model, rng.sample(items, BATCH))
                loss = F.cross_entropy(scores * 10, gold) + 0.2 * ce
                replay_seen += BATCH
            else:
                batch = next(batches)
                loss = assistant_loss(model, batch, pad)
                chat_seen += len(batch)
        if not torch.isfinite(loss):
            raise ArithmeticError(f"nonfinite training loss at step {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if step % 256 == 0:
            print(f"step={step}/{args.steps} loss={loss.item():.4f} seconds={perf_counter()-start:.1f}", flush=True)
        if step in (args.mid_step, args.steps):
            torch.cuda.synchronize()
            output = args.output / ("mid" if step == args.mid_step else "final")
            model.save_pretrained(output)
            tokenizer.save_pretrained(output)
            report = dict(parent=str(args.parent), step=step, lr=args.lr, batch_size=BATCH, seed=SEED,
                          seconds=perf_counter() - start, parameters=count, assistant_examples=chat_seen,
                          replay_examples=replay_seen, replay_sha256=hashlib.sha256(raw).hexdigest(),
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(), data=metadata)
            (output / "pilot.json").write_text(json.dumps(report, indent=2) + "\n")
            print(f"saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("--chat-cache", type=Path)
    run = commands.add_parser("train")
    for command in (build, run):
        command.add_argument("parent", type=Path)
        command.add_argument("output", type=Path)
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--replay", type=Path, required=True)
    run.add_argument("--mid-step", type=int, required=True)
    run.add_argument("--steps", type=int, required=True)
    run.add_argument("--lr", type=float, default=1e-5)
    args = parser.parse_args()
    {"prepare": prepare, "train": train}[args.command](args)


if __name__ == "__main__":
    main()
