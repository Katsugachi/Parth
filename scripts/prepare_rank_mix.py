"""Build matched replay and mixed curricula from the v2 data and winning report."""

import json
import random
import re
from itertools import chain
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from parth.data.decontam import contains_overlap, load_matcher, words
from scripts.push_choice_pilot import fingerprint
from scripts.train_choice_pilot import encode, examples
from scripts.train_story_pilot import stories

WINO = "01e74176c63542e6b0bcb004dcdea22d94fb67b5"


def winogrande():
    path = hf_hub_download(
        "allenai/winogrande",
        "winogrande_xl/train-00000-of-00001.parquet",
        revision=WINO,
        repo_type="dataset",
        token=False,
    )
    for row in pq.read_table(path).to_pylist():
        prefix, _, suffix = row["sentence"].partition("_")
        if prefix.strip() and suffix and row["answer"] in ("1", "2"):
            yield (
                prefix.rstrip(),
                [row[k].strip() + suffix for k in ("option1", "option2")],
                int(row["answer"]) - 1,
            )


def arithmetic():
    for prompt, ending in stories(31):
        n = int(re.search(r"\d+", ending).group())
        yield prompt, [re.sub(r"\d+", str(n + d), ending) for d in (0, 1, -1, 10)], 0


def key(prompt):
    return " ".join(words(prompt))


def check_mix(data):
    def prompts(items):
        return {tuple(rows[0][:start]) for rows, start, _, _ in items}

    replay = prompts(data["replay"])
    mixed = prompts(data["mixed"])
    held_out = prompts(chain(*data["dev"].values()))
    if len(replay) != len(data["replay"]) or len(mixed) != len(data["mixed"]):
        raise ValueError("Duplicate training prompts")
    if len(replay) != len(mixed) or len(mixed - replay) != 20400:
        raise ValueError("Unexpected fresh prompt count")
    if (mixed | replay) & held_out:
        raise ValueError("Training and held-out prompts intersect")


def prepare():
    base = Path("runs/transfer-v1")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    previous = Path("runs/scale-v2/choices.json")
    old = json.loads(previous.read_text())
    if (
        fingerprint(previous)
        != json.loads(previous.with_name("checksums.json").read_text())[previous.name]
    ):
        raise ValueError("Changed v2 choices")
    matcher, inventory = load_matcher(include_short_contexts=True)
    if inventory != old["excluded"]:
        raise ValueError("Changed exclusion list")
    replay = old["train"]
    rng = random.Random(31)
    rng.shuffle(replay)
    seen = {
        key(tokenizer.decode(rows[0][:start]))
        for rows, start, _, _ in chain(replay, *old["dev"].values())
    }
    fresh = []
    for name, source, limit in (
        ("swag", examples("swag", 17), 12000),
        ("wino", winogrande(), 6000),
        ("stories", arithmetic(), 2400),
    ):
        pool = list(source)
        rng.shuffle(pool)
        count = 0
        for prompt, options, label in pool:
            k = key(prompt)
            if not k or k in seen or not all(x.strip() for x in options):
                continue
            if any(
                contains_overlap(matcher, x)
                for x in [prompt, *options, *(prompt + " " + x for x in options)]
            ):
                continue
            item = encode(tokenizer, prompt, options, label, 160)
            if item is None:
                continue
            fresh.append(item)
            seen.add(k)
            count += 1
            if count == limit:
                break
        print(name, count, flush=True)
        if count != limit:
            raise ValueError(name)
    mixed = fresh + replay[len(fresh) :]
    rng.shuffle(mixed)
    parent = json.loads(Path("docs/choice/scale-v2.json").read_text())["rank"]
    data = {"replay": replay, "mixed": mixed, "dev": old["dev"], "excluded": inventory, "parent": parent}
    check_mix(data)
    out = Path("runs/rank-v3")
    out.mkdir()
    file = out / "choices.json"
    file.write_text(json.dumps(data))
    (out / "checksums.json").write_text(json.dumps({file.name: fingerprint(file)}))


if __name__ == "__main__":
    prepare()
