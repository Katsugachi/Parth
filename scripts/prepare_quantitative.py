"""Controlled continuation with matched questions and two distractor policies."""

import json
import random
from pathlib import Path

from transformers import AutoTokenizer

from parth.data.decontam import contains_overlap, load_matcher, words
from scripts.push_choice_pilot import fingerprint
from scripts.train_choice_pilot import encode


# Each family varies one quantity. The shared answer bank is correct once per choice.
def problem(kind, name, obj, x, b, c):
    if kind == 0:
        return (
            f"{name} combines {x} loose {obj} with another {b}.",
            "Together there are {} " + obj + ".",
            x + b,
        )
    if kind == 1:
        return (
            f"Of the {x + b} {obj} in stock, {b} are shipped.",
            "The remaining stock is {} " + obj + ".",
            x,
        )
    if kind == 2:
        return (
            f"{name} fills {x} trays with {b} {obj} apiece.",
            "The trays contain {} " + obj + " altogether.",
            x * b,
        )
    if kind == 3:
        return (
            f"Split {x * b} {obj} equally among {b} clubs.",
            "Each club gets {} " + obj + ".",
            x,
        )
    if kind == 4:
        return (
            f"A roll is {x} meters long. A second roll is {b} meters longer.",
            "The second roll measures {} meters.",
            x + b,
        )
    if kind == 5:
        return (
            f"{name} has {x + b} {obj} and a friend has {b}.",
            "The difference is {} " + obj + ".",
            x,
        )
    if kind == 6:
        return (
            f"The dimensions of a floor are {x} m by {b} m. Calculate its area.",
            "It covers {} square meters.",
            x * b,
        )
    if kind == 7:
        return (
            f"A rectangular path is {x} m long and {b} m wide. Walk around it once.",
            "The distance is {} meters.",
            2 * (x + b),
        )
    if kind == 8:
        return (
            f"{name} buys {x} {obj} at {b} cents each.",
            "The purchase costs {} cents.",
            x * b,
        )
    if kind == 9:
        return (
            f"{name} spends {x} hours and {b} minutes practicing.",
            "In minutes the total is {}.",
            60 * x + b,
        )
    if kind == 10:
        return (
            f"{name} saves one part out of {b} equal parts of a set of {x * b} {obj}.",
            "The saved portion contains {} " + obj + ".",
            x,
        )
    if kind == 11:
        return (
            f"Continue by the same increment: {x}, {x + b}, {x + 2 * b}, {x + 3 * b}.",
            "The next value is {}.",
            x + 4 * b,
        )
    if kind == 12:
        return (
            f"{name} collects {x + c} {obj}, finds {b} more and donates {c}.",
            "That leaves {} " + obj + ".",
            x + b,
        )
    if kind == 13:
        return (
            f"A shop had {x + b + c} {obj}. It sold {b} before noon and {c} later.",
            "It has {} " + obj + " left.",
            x,
        )
    if kind == 14:
        return (
            f"Three teams gather {x}, {b} and {c} {obj} respectively.",
            "Their combined count is {}.",
            x + b + c,
        )
    if kind == 15:
        return (
            f"{name} pays with {x + b} cents for a snack costing {b} cents.",
            "The change is {} cents.",
            x,
        )
    raise ValueError(kind)


def groups(rng):
    while True:
        kind = rng.randrange(16)
        name = rng.choice(
            [
                "Ana",
                "Drew",
                "Lee",
                "Ari",
                "Sol",
                "Bea",
                "Nora",
                "Maya",
                "Ivy",
                "Kai",
                "Ezra",
                "Bo",
            ]
        )
        obj = rng.choice(
            [
                "cards",
                "coins",
                "pins",
                "beads",
                "clips",
                "stamps",
                "buttons",
                "tiles",
                "rings",
                "jars",
                "shells",
            ]
        )
        small = kind in (2, 3, 6, 7, 8, 9, 10)
        b = rng.randint(2, 12 if small else 50)
        c = rng.randint(1, 30)
        xs = rng.sample(range(2, 17 if small else 85), 4)
        yield [problem(kind, name, obj, x, b, c) for x in xs]


def curricula(tokenizer, matcher, count=20480):
    if count <= 0 or count % 4:
        raise ValueError("Expected complete four-question groups")
    rng = random.Random(43)
    noise = random.Random(44)
    seen = set()
    near, balanced = [], []
    for attempt, group in enumerate(groups(rng)):
        if attempt >= 10 * count:
            break
        keys = [" ".join(words(q)) for q, _, _ in group]
        if seen.intersection(keys) or len(set(keys)) != 4:
            continue
        bank = [n for _, _, n in group]
        block = []
        for prompt, fmt, n in group:
            wrong = noise.sample(
                sorted({n + d for d in [-10, -5, -2, -1, 1, 2, 5, 10] if n + d >= 0}), 3
            )
            local = [n, *wrong]
            noise.shuffle(local)
            pair = []
            for numbers in (local, bank):
                choices = [fmt.format(i) for i in numbers]
                if any(
                    contains_overlap(matcher, text)
                    for text in [prompt, *choices, *(prompt + " " + s for s in choices)]
                ):
                    break
                item = encode(tokenizer, prompt, choices, numbers.index(n), 128)
                if item is None:
                    break
                rows, start, _, gold = item
                pair.append((rows, start, [len(row) - start for row in rows], gold))
            if len(pair) != 2:
                break
            block.append(pair)
        if len(block) != 4:
            continue
        seen.update(keys)
        for left, right in block:
            near.append(left)
            balanced.append(right)
        if len(near) == count:
            return near, balanced
    raise RuntimeError("No more groups")


def prepare(matcher):
    tokenizer = AutoTokenizer.from_pretrained("runs/transfer-v1", local_files_only=True)
    old = json.loads(Path("runs/rank-v3/choices.json").read_text())
    near, balanced = curricula(tokenizer, matcher)
    replay = random.Random(45).sample(old["replay"], 8192)
    for arm in (near, balanced):
        arm.extend(replay)
        random.Random(46).shuffle(arm)
    held = {tuple(rows[0][:i]) for items in old["dev"].values() for rows, i, _, _ in items}
    prompts = set()
    for left, right in zip(near, balanced, strict=True):
        rows, start, _, gold = left
        other, boundary, _, label = right
        key = tuple(rows[0][:start])
        if key != tuple(other[0][:boundary]) or rows[gold] != other[label]:
            raise ValueError("The matched examples disagree")
        if key in prompts or key in held:
            raise ValueError("Duplicate or held-out prompt")
        prompts.add(key)
    parent = json.loads(Path("runs/parth-rank-v3/mixed-results.json").read_text())
    out = Path("runs/quant-v4")
    out.mkdir()
    file = out / "choices.json"
    file.write_text(
        json.dumps(
            {"near": near, "balanced": balanced, "dev": old["dev"], "parent": parent}
        )
    )
    (out / "checksums.json").write_text(json.dumps({file.name: fingerprint(file)}))
    print(len(near), len(balanced))


if __name__ == "__main__":
    prepare(load_matcher(include_short_contexts=True)[0])
