"""Continue Parth choice ranking on synthetic arithmetic with disjoint transfer probes."""

import argparse
import hashlib
import json
import operator
import random
from itertools import product
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from parth.data.decontam import contains_overlap, load_matcher
from scripts.train_choice_pilot import encode, fit, validate

OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul}
TEMPLATES = (
    "A calculator displays {a} {op} {b}. Enter the result.\nResult:",
    "Complete the missing value in the expression {a} {op} {b} = ?.\nValue:",
    "Give the integer that makes this equation true: ? = {a} {op} {b}.\nInteger:",
)
SEED, TRAIN_COUNT, PROBE_COUNT, BATCH_SIZE, LR = 31, 1024, 128, 8, 5e-6


def prepare(tokenizer, matcher):
    rng = random.Random(SEED)
    seen = set()
    familiar = (range(100, 500), ("+", "-"), (0, 1))
    specs = {
        "train": (*familiar, TRAIN_COUNT),
        "in_distribution": (*familiar, PROBE_COUNT),
        "heldout_operation": (range(100, 500), ("*",), (0, 1), PROBE_COUNT),
        "heldout_range": (range(600, 1000), ("+", "-"), (0, 1), PROBE_COUNT),
        "heldout_template": (range(100, 500), ("+", "-"), (2,), PROBE_COUNT),
    }
    splits = {}
    for name, (first, operators, templates, count) in specs.items():
        examples = []
        candidates = list(product(first, range(10, 90), operators))
        rng.shuffle(candidates)
        for a, b, op in candidates:
            key = (a, b, op)
            if key in seen:
                continue
            prompt = TEMPLATES[rng.choice(templates)].format(a=a, op=op, b=b)
            answer = OPS[op](a, b)
            offsets = rng.sample((-100, -10, -2, -1, 1, 2, 10, 100), 3)
            choices = [str(answer), *(str(answer + offset) for offset in offsets)]
            if any(contains_overlap(matcher, text) for text in
                   (prompt, *choices, *(prompt + " " + choice for choice in choices))):
                continue
            rng.shuffle(choices)
            item = encode(tokenizer, prompt, choices, choices.index(str(answer)), 256)
            if item is None:
                continue
            rows, start, _, label = item
            examples.append((rows, start, [len(row) - start for row in rows], label))
            seen.add(key)
            if len(examples) == count:
                break
        if len(examples) != count:
            raise ValueError(f"insufficient decontaminated examples for {name}: {len(examples)}")
        splits[name] = examples
    return splits


def compare(before, after):
    return {
        name: dict(count=len(original), before=sum(original), after=sum(updated),
                   gains=sum(b > a for a, b in zip(original, updated, strict=True)),
                   losses=sum(a > b for a, b in zip(original, updated, strict=True)))
        for name, original in before.items()
        for updated in (after[name],)
    }


def batch_tokens(items):
    real = padded = 0
    for start in range(0, len(items), BATCH_SIZE):
        lengths = [len(row) - 1 for rows, *_ in items[start:start + BATCH_SIZE] for row in rows]
        real += sum(lengths)
        padded += max(lengths) * len(lengths)
    return real, padded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or not torch.cuda.is_available():
        parser.error("requires a fresh output directory and a CUDA GPU")

    tokenizer = AutoTokenizer.from_pretrained(args.parent, local_files_only=True)
    matcher, inventory = load_matcher(include_short_contexts=True)
    splits = prepare(tokenizer, matcher)
    train = splits.pop("train")
    encoded = json.dumps(dict(train=train, dev=splits, excluded=inventory), separators=(",", ":")).encode()
    args.output.mkdir()
    (args.output / "choices.json").write_bytes(encoded)

    torch.manual_seed(17)
    model = AutoModelForCausalLM.from_pretrained(args.parent, dtype=torch.float32, local_files_only=True)
    parameters = sum(param.numel() for param in model.parameters())
    if model.config.model_type != "llama" or parameters >= 150_000_000:
        raise ValueError("expected a Parth Llama export below 150M parameters")
    model.to("cuda")
    before = validate(model, splits, BATCH_SIZE)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    fit(model, train, "rank", LR, BATCH_SIZE)
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    after = validate(model, splits, BATCH_SIZE)
    real, padded = batch_tokens(train)
    report = dict(
        parent=str(args.parent), parameters=parameters, gpu=torch.cuda.get_device_name(),
        seed=SEED, batch_size=BATCH_SIZE, lr=LR, training_examples=len(train), steps=len(train) // BATCH_SIZE,
        choices_sha256=hashlib.sha256(encoded).hexdigest(), training_seconds=seconds,
        examples_per_second=len(train) / seconds, option_tokens=real, padded_option_tokens=padded,
        option_tokens_per_second=real / seconds, padded_option_tokens_per_second=padded / seconds,
        peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved, transfer=compare(before, after),
    )
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    (args.output / "pilot.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
