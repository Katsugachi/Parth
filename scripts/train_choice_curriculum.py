"""Build two fresh choice-ranking curricula and train one local T4 pass at a time."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from parth.data.decontam import contains_overlap, load_matcher, words
from scripts.train_choice_pilot import encode, examples, fit, validate
from scripts.train_numerical_transfer import BATCH_SIZE, LR, batch_tokens, compare

SOURCES = {
    "social_i_qa": ("537a2ec8ec565adc0b70b70752893e59e024df26", 7000),
    "cosmos_qa": ("ed50fe83db62b355759053b1cd5eef344ee371e0", 7000),
    "quartz": ("b041d210150e802ed192b3b84037c3a9c4542fc9", 750),
}
REPLAY = 4000
DEV = 128
SEED = 43


def fresh_examples(name, revision):
    path = hf_hub_download(f"allenai/{name}", "default/train/0000.parquet", revision=revision,
                           repo_type="dataset", token=False)
    for batch in pq.ParquetFile(path).iter_batches():
        for row in batch.to_pylist():
            if name == "social_i_qa":
                context, options, label = row["context"], [row["answer" + k] for k in "ABC"], int(row["label"]) - 1
            elif name == "cosmos_qa":
                context, options, label = row["context"], [row[f"answer{i}"] for i in range(4)], row["label"]
            else:
                context, options = row["para"], row["choices"]["text"]
                label = row["choices"]["label"].index(row["answerKey"])
            prompt = f"{context.strip()}\nQuestion: {row['question'].strip()}\nAnswer:"
            yield context, prompt, options, label


def group_key(text):
    return " ".join(words(text))


def holdout(text):
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % 5 == 0


def accepted(tokenizer, matcher, candidates, seen):
    for context, prompt, choices, gold in candidates:
        key = group_key(prompt)
        if not key or key in seen or not 0 <= gold < len(choices) or not all(c.strip() for c in choices):
            continue
        if any(contains_overlap(matcher, text) for text in (prompt, *choices, *(f"{prompt} {c}" for c in choices))):
            continue
        item = encode(tokenizer, prompt, choices, gold, 256)
        if item is not None:
            seen.add(key)
            yield holdout(group_key(context)), item


def split_fresh(rows, count):
    train, dev = [], []
    for held_out, item in rows:
        target, cap = (dev, DEV) if held_out else (train, 2 * count)
        if len(target) < cap:
            target.append(item)
        if len(train) == 2 * count and len(dev) == DEV:
            return train[:count], train[count:], dev
    raise ValueError(f"insufficient filtered fresh data: {len(train)} train and {len(dev)} dev")


def prepare(args):
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    matcher, inventory = load_matcher(include_short_contexts=True)
    rng = random.Random(SEED)
    first, second, dev, seen = [], [], {}, set()
    for name, (revision, count) in SOURCES.items():
        candidates = list(fresh_examples(name, revision))
        rng.shuffle(candidates)
        a, b, dev[name] = split_fresh(accepted(tokenizer, matcher, candidates, seen), count)
        first.extend(a)
        second.extend(b)

    replay = list(examples("sciq", 17))
    random.Random(17).shuffle(replay)
    replay_rows = ((p, p, opts, gold) for p, opts, gold in replay)
    science_dev, science = [], []
    for held_out, item in accepted(tokenizer, matcher, replay_rows, seen):
        target, cap = (science_dev, DEV) if held_out else (science, REPLAY)
        if len(target) < cap:
            target.append(item)
        if len(science) == REPLAY and len(science_dev) == DEV:
            break
    if len(science) != REPLAY or len(science_dev) != DEV:
        raise ValueError("insufficient filtered SciQ replay")
    dev["sciq"] = science_dev
    math_data = json.loads(args.math_choices.read_text())
    if math_data["excluded"] != inventory:
        raise ValueError("numerical replay used a different overlap filter")
    dev.update(math_data["dev"])
    for rows in (first, second):
        rows.extend(science)
        rows.extend(math_data["train"])
        rng.shuffle(rows)
    args.output.mkdir()
    for name, rows in (("first", first), ("second", second)):
        path = args.output / f"{name}.json"
        path.write_text(json.dumps(dict(train=rows, dev=dev, excluded=inventory, sources=SOURCES),
                                   separators=(",", ":")))
        print(f"{path}: {len(rows)} examples sha256={hashlib.sha256(path.read_bytes()).hexdigest()}", flush=True)


def train(args):
    if args.output.exists() or not torch.cuda.is_available():
        raise ValueError("requires a fresh output directory and a CUDA GPU")
    raw = args.choices.read_bytes()
    data = json.loads(raw)
    torch.manual_seed(17)
    tokenizer = AutoTokenizer.from_pretrained(args.parent, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.parent, dtype=torch.float32, local_files_only=True)
    parameters = sum(param.numel() for param in model.parameters())
    if model.config.model_type != "llama" or parameters >= 150_000_000:
        raise ValueError("expected a Parth Llama export below 150M parameters")
    model.to("cuda")
    before = validate(model, data["dev"], BATCH_SIZE)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    fit(model, data["train"], "rank", LR, BATCH_SIZE)
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    peak_allocated, peak_reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    after = validate(model, data["dev"], BATCH_SIZE)
    count = len(data["train"])
    real, padded = batch_tokens(data["train"])
    report = dict(parent=str(args.parent), choices_sha256=hashlib.sha256(raw).hexdigest(),
                  training_examples=count, steps=(count + BATCH_SIZE - 1) // BATCH_SIZE,
                  seconds=seconds, examples_per_second=count / seconds,
                  option_tokens=real, padded_option_tokens=padded, option_tokens_per_second=real / seconds,
                  peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved,
                  parameters=parameters, transfer=compare(before, after))
    args.output.mkdir()
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    (args.output / "pilot.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    for name in ("tokenizer", "math_choices", "output"):
        build.add_argument(name, type=Path)
    run = commands.add_parser("train")
    for name in ("parent", "choices", "output"):
        run.add_argument(name, type=Path)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else train)(args)


if __name__ == "__main__":
    main()
