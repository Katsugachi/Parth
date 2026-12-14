"""Generate a local, randomized response sheet. Keep the key separate until review."""

import argparse
import json
import secrets
from pathlib import Path

from scripts.check_chat_quality import evaluate

FRESH = {
    "inventory": [
        (
            "user",
            "The left drawer holds a fork and a spoon. The right drawer holds keys. Which drawer should I open to get a spoon?",
        )
    ],
    "unknown": [
        (
            "user",
            "I put a postcard in a box yesterday. What city did the postcard come from?",
        )
    ],
    "revise": [
        (
            "user",
            "Please make this sentence shorter without changing the meaning: The reason the match was called off was that the field was flooded.",
        )
    ],
    "request": [
        (
            "user",
            "Write a short note to my neighbor asking to borrow a ladder on Saturday.",
        )
    ],
    "steps": [
        (
            "user",
            "I spilled tea on my desk. How should I dry the papers without tearing them?",
        )
    ],
    "science": [
        (
            "user",
            "Why does a metal spoon feel colder than a wooden spoon in the same room?",
        )
    ],
    "ordered": [
        ("user", "Reply with only these names in alphabetical order: Omar, Ada, Kim.")
    ],
    "followup": [
        ("user", "I picked the olive scarf over the orange one."),
        ("assistant", "What made you choose it?"),
        ("user", "It matches my coat. Which scarf did I choose?"),
    ],
    "change": [
        ("user", "Let's meet at the library on Monday."),
        ("assistant", "What time works for you?"),
        ("user", "Actually, Tuesday at ten. When and where are we meeting?"),
    ],
    "commonsense": [
        ("user", "Why might someone put a folded towel under a door on a cold night?")
    ],
    "story": [
        ("user", "In two sentences tell a funny story about a duck and a train.")
    ],
    "count": [
        (
            "user",
            "A box had eight mugs. I packed three and then unpacked one of those. How many mugs are still in the box?",
        )
    ],
}


def review(paths, folder):
    folder.mkdir()
    outputs = [evaluate(path, cases=FRESH, limit=320, preview=72) for path in paths]
    continuations = {}
    key = {}
    sheet = {}
    for name, turns in FRESH.items():
        ids = list(range(len(paths)))
        secrets.SystemRandom().shuffle(ids)
        key[name] = [str(paths[i]) for i in ids]
        answers = [outputs[i][name] for i in ids]
        previews = [a.pop("preview") for a in answers]
        sheet[name] = {"messages": turns, "answers": previews}
        if any(not p["stopped"] for p in previews):
            continuations[name] = [
                None if a["stopped"] else b
                for a, b in zip(previews, answers, strict=True)
            ]
    (folder / "extended.json").write_text(json.dumps(continuations, indent=2))
    for filename, data in [("key", key), ("review", sheet)]:
        (folder / (filename + ".json")).write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    review(args.checkpoints, args.output)
