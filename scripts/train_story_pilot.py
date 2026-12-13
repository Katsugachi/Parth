"""Test whether arithmetic in natural prose transfers better than bare equations."""

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from parth.data.decontam import contains_overlap, load_matcher
from scripts.train_choice_pilot import encode, fit

STORIES = (
    (
        "{name} had {a} {thing} and picked up {b} more. How many does {name} have now?",
        "{name} has {n} {thing} now.",
        1,
    ),
    (
        "There were {a} {thing} on a shelf. {name} took {b} away. How many are left?",
        "There are {n} {thing} left.",
        -1,
    ),
    (
        "A box contains {a} red {thing} and {b} blue ones. Count the contents.",
        "The box holds {n} {thing}.",
        1,
    ),
    (
        "{name} wants {a} {thing} but has only {b}. How many more are needed?",
        "{name} needs {n} more {thing}.",
        -1,
    ),
    (
        "In the morning {name} sold {a} {thing}. In the afternoon another {b} were sold.",
        "In total, {name} sold {n} {thing}.",
        1,
    ),
    (
        "The store received {a} {thing} and then sold {b} of them.",
        "The store still has {n} {thing}.",
        -1,
    ),
)


def stories(seed):
    rng = random.Random(seed)
    pairs = [(a, b) for a in range(5, 100) for b in range(2, min(a - 1, 50))]
    rng.shuffle(pairs)
    for i, (a, b) in enumerate(pairs):
        prompt, ending, sign = STORIES[i % len(STORIES)]
        values = {
            "a": a,
            "b": b,
            "n": a + sign * b,
            "name": rng.choice(["Rae", "Owen", "Eva", "Ravi", "Kim", "Erin", "Noah", "Amir", "Leo", "Jin"]),
            "thing": rng.choice(
                ["shells", "pencils", "tickets", "marbles", "books", "toys", "apples", "flowers", "cups"]
            ),
        }
        yield prompt.format(**values), ending.format(**values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output path")
    torch.manual_seed(17)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    matcher, inventory = load_matcher(include_short_contexts=True)
    train = []
    for prompt, ending in stories(17):
        if contains_overlap(matcher, prompt + " " + ending):
            continue
        item = encode(tokenizer, prompt, [ending], 0, 128)
        if item:
            train.append(item)
        if len(train) == 512:
            break
    if len(train) != 512:
        raise ValueError("Insufficient clean examples")
    del matcher
    model = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True, dtype=torch.float32)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    fit(model, train, "ce", 5e-6, 8)
    args.output.mkdir(parents=True)
    tokenizer.save_pretrained(args.output)
    model.save_pretrained(args.output)
    (args.output / "story.json").write_text(
        json.dumps({"seed": 17, "count": len(train), "excluded": inventory})
    )


if __name__ == "__main__":
    main()
