"""Compare answer-only LM training to listwise continuation ranking on an HF export.

Run with python -m scripts.train_choice_pilot BASE OUTPUT [--objective ce].
Use 21.08 for BASE to fetch the pinned private checkpoint, or supply an HF export directory.
This is supervised adaptation. Check leaderboard eligibility before submission.
"""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# Transfer only from independent training corpora. Preserve the zero-shot evaluation.
SOURCES = {
    "sciq": ("allenai/sciq", "2c94ad3e1aafab77146f384e23536f97a4849815", "data"),
    "openbookqa": ("allenai/openbookqa", "388097ea7776314e93a529163e0fea805b8a6454", "main"),
    "commonsense": ("tau/commonsense_qa", "94630fe30dad47192a8546eb75f094926d47e155", "data"),
    "swag": ("allenai/swag", "dc48148372b3853a9c7bae7bb06c161b46d8364a", "regular"),
}


def export_base(output):
    from parth.data.hub import RemoteRun
    from parth.data.matched import TOKENIZER_SHA
    from parth.train.checkpoint import Checkpoints
    from parth.train.throughput import Decoder
    from scripts.export_hf import export_checkpoint
    from scripts.train_t4_continue import BASE_REVISION, BASE_RUN, DATA_REPO, REPO

    source = Checkpoints(REPO, branch=BASE_REVISION)
    meta = source.latest(BASE_RUN)
    if (
        not meta
        or source.revision != BASE_REVISION
        or meta["step"] != 1500
        or meta["backend"] != "cuda"
        or Decoder(**meta["model"]) != Decoder()
        or meta["data"]["tokenizer"] != TOKENIZER_SHA
    ):
        raise ValueError("Unexpected Parth 21.08 checkpoint")
    tokenizer = RemoteRun(DATA_REPO, "pilot-1b").download("tokenizer.json")
    with TemporaryDirectory() as directory:
        state = source.download(meta, directory)
        pointer = dict(meta, state=state.name)
        (state.parent / "latest.json").write_text(json.dumps(pointer))
        export_checkpoint(state.parent, tokenizer, output)


def examples(task, seed):
    if task == "math":
        rng = random.Random(seed)
        for a in range(10, 100):
            for b in range(1, 50):
                for op, answer in [("+", a + b), ("-", a - b), ("*", a * b)]:
                    if answer < 1:
                        continue
                    # Plausible errors with varied offsets, including missed carries.
                    options = {answer}
                    while len(options) < 4:
                        offset = rng.choice([1, 2, 10, b, a]) * rng.choice([-1, 1])
                        if answer + offset >= 0:
                            options.add(answer + offset)
                    choices = sorted(options)
                    rng.shuffle(choices)
                    yield (
                        f"Question: What is {a} {op} {b}?\nAnswer:",
                        list(map(str, choices)),
                        choices.index(answer),
                    )
        return

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    repo, revision, folder = SOURCES[task]
    path = hf_hub_download(
        repo, f"{folder}/train-00000-of-00001.parquet", repo_type="dataset", revision=revision, token=False
    )
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            if task == "swag":
                yield row["startphrase"].strip(), [row[f"ending{i}"] for i in range(4)], int(row["label"])
                continue
            if task == "sciq":
                choices = [row["correct_answer"], *(row[f"distractor{i}"] for i in range(1, 4))]
                gold = 0
            else:
                choices = row["choices"]["text"]
                gold = row["choices"]["label"].index(row["answerKey"])
            question = row["question_stem"] if task == "openbookqa" else row["question"]
            yield f"Question: {question.strip()}\nAnswer:", choices, gold


def encode(tokenizer, prompt, choices, gold, max_length):
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    rows = tokenizer([prompt + " " + choice for choice in choices], add_special_tokens=False).input_ids
    if not prefix or any(
        len(row) > max_length or len(row) <= len(prefix) or row[: len(prefix)] != prefix for row in rows
    ):
        return None
    if len(set(map(tuple, rows))) != len(rows):
        return None
    return rows, len(prefix), list(map(len, choices)), gold


def prepare(tokenizer, count, seed):
    from parth.data.decontam import contains_overlap, load_matcher, words

    matcher, inventory = load_matcher(include_short_contexts=True)
    train, dev, seen = [], defaultdict(list), set()
    for task in (*SOURCES, "math"):
        pool = list(examples(task, seed))
        random.Random(seed).shuffle(pool)
        accepted = 0
        for prompt, choices, gold in pool:
            key = " ".join(words(prompt)) if task != "math" else prompt
            if key in seen or not all(c.strip() for c in choices) or not 0 <= gold < len(choices):
                continue
            texts = [prompt, *choices, *(prompt + " " + c for c in choices)]
            if any(contains_overlap(matcher, text) for text in texts):
                continue
            item = encode(tokenizer, prompt, choices, gold, 256)
            if item is None:
                continue
            if task == "math":
                rows, start, _, label = item
                item = rows, start, [len(row) - start for row in rows], label
            seen.add(key)
            if int(hashlib.sha256(key.encode()).hexdigest(), 16) % 5 == 0:
                if len(dev[task]) < 128:
                    dev[task].append(item)
            elif accepted < count:
                train.append(item)
                accepted += 1
            if accepted == count and len(dev[task]) == 128:
                break
        if len(dev[task]) < 64 or accepted < 100:
            raise ValueError(f"Insufficient filtered data for {task}: {accepted} train, {len(dev[task])} dev")
        print(task, accepted, "train", len(dev[task]), "dev", flush=True)
    random.Random(seed).shuffle(train)
    return train, dev, inventory


def score_batch(model, batch):
    # Only project answer positions to the full vocabulary. Parth exports use Llama.
    device = model.device
    rows, starts, lengths, sizes, labels = [], [], [], [], []
    for options, start, chars, gold in batch:
        rows.extend(torch.tensor(row) for row in options)
        starts.extend([start] * len(options))
        lengths.extend(chars)
        sizes.append(len(options))
        labels.append(gold)
    ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=-100).to(device)
    positions = torch.arange(1, ids.shape[1], device=device)
    mask = (positions >= torch.tensor(starts, device=device)[:, None]) & (ids[:, 1:] != -100)
    hidden = model.model(ids[:, :-1].clamp_min(0), use_cache=False).last_hidden_state
    logits = model.lm_head(hidden[mask]).float()
    nll = F.cross_entropy(logits, ids[:, 1:][mask], reduction="none")
    totals = logits.new_zeros(mask.shape).masked_scatter(mask, nll).sum(1)
    if not torch.isfinite(totals).all():
        raise ArithmeticError("Nonfinite answer loss")
    scores = -totals / torch.tensor(lengths, device=device)
    scores = torch.nn.utils.rnn.pad_sequence(scores.split(sizes), batch_first=True, padding_value=-torch.inf)
    target = torch.tensor(labels, device=device)
    counts = torch.tensor(sizes, device=device)
    offsets = counts.cumsum(0) - counts
    ce = (totals / mask.sum(1))[offsets + target].mean()
    return scores, target, ce


@torch.no_grad()
def validate(model, dev, batch_size):
    model.eval()
    results = {}
    for task, items in dev.items():
        # Reduce padding but keep original item order for paired comparisons.
        order = sorted(range(len(items)), key=lambda i: max(map(len, items[i][0])))
        hits = [False] * len(items)
        for i in range(0, len(items), batch_size):
            indices = order[i : i + batch_size]
            scores, target, _ = score_batch(model, [items[j] for j in indices])
            for index, hit in zip(indices, (scores.argmax(1) == target).tolist(), strict=True):
                hits[index] = hit
        results[task] = hits
    print({task: round(100 * sum(hits) / len(hits), 2) for task, hits in results.items()}, flush=True)
    return results


def fit(model, items, objective, lr, batch_size):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    cuda = model.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda, init_scale=1024)
    for i in range(0, len(items), batch_size):
        batch = items[i : i + batch_size]
        if objective == "ce":
            batch = [([rows[g]], start, [chars[g]], 0) for rows, start, chars, g in batch]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=cuda, dtype=torch.float16):
            scores, gold, ce = score_batch(model, batch)
            loss = ce if objective == "ce" else F.cross_entropy(scores * 10, gold) + 0.2 * ce
        if not torch.isfinite(loss):
            raise ArithmeticError(f"Nonfinite loss at example {i}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if (i // batch_size + 1) % 16 == 0:
            print(
                f"{objective} {min(i + batch_size, len(items))}/{len(items)} loss={loss.item():.4f}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--objective", choices=["rank", "ce"], default="rank")
    parser.add_argument("--per-task", type=int, default=768)
    parser.add_argument("--max-examples", type=int, help="Cap the shuffled training set for a CPU pilot")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-6)
    args = parser.parse_args()
    if args.max_examples is not None and args.max_examples < 1:
        parser.error("--max-examples must be positive")
    if args.output.exists() or args.batch_size < 1 or args.per_task < 100 or args.lr <= 0:
        parser.error(
            "Use a fresh output directory, positive batch size and LR, and at least 100 examples per task"
        )
    torch.manual_seed(17)
    with TemporaryDirectory() as directory:
        base = args.base
        if str(base) == "21.08":
            base = Path(directory) / "export"
            export_base(base)
        tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32, local_files_only=True)
    train, dev, inventory = prepare(tokenizer, args.per_task, 17)
    train = train[: args.max_examples]
    if model.config.model_type != "llama":
        parser.error("Expected a Parth Llama export")
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    before = validate(model, dev, args.batch_size)
    fit(model, train, args.objective, args.lr, args.batch_size)
    after = validate(model, dev, args.batch_size)
    args.output.mkdir(parents=True)
    report = {
        "config": vars(args),
        "train_count": len(train),
        "excluded": inventory,
        "before": before,
        "after": after,
    }
    (args.output / "pilot.json").write_text(json.dumps(report, default=str, indent=2))
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
