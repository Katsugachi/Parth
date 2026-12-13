"""Build private, overlap-filtered Parth SFT rows from Apache-2.0 OpenThink hybrid."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from parth.data.decontam import contains_overlap, load_matcher, words
from parth.data.matched import TOKENIZER_SHA
from parth.data.shards import sha256_file
from parth.train.chat import TARGET, chat_tokens, special_ids

DATASET = "slmconsortium/OpenThink"
REVISION = "6044a123d8cde6a0f484595bfdbc17c4e666c792"
SOURCE = "data/openthink_hybrid.jsonl"


def prepare(base, output):
    if sha256_file(base / "tokenizer.json") != TOKENIZER_SHA:
        raise ValueError("Expected the pinned Parth tokenizer")
    path = Path(hf_hub_download(DATASET, SOURCE, repo_type="dataset", revision=REVISION, token=False))
    tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
    special = special_ids(tokenizer)
    matcher, inventory = load_matcher(include_short_contexts=True)
    records = list(map(json.loads, path.read_text().splitlines()))
    random.Random(17).shuffle(records)
    seen, rows = set(), []
    counts = Counter()
    for example in records:
        prompt = example["question"].strip()
        answer = example["trace"].strip()
        key = " ".join(words(prompt))
        if not example["agree"] or not prompt or not answer or key in seen:
            continue
        if any(contains_overlap(matcher, text) for text in (prompt, answer, prompt + " " + answer)):
            continue
        seen.add(key)
        ids, mask = chat_tokens(tokenizer, [("user", prompt), ("assistant", answer)])
        if len(ids) > 257:
            continue
        row = np.full(257, special["<|pad|>"], dtype=np.uint16)
        row[: len(ids)] = np.asarray(ids, dtype=np.uint16) | (np.array(mask, dtype=np.uint16) * TARGET)
        rows.append(row)
        counts[example["category"]] += 1
    if len(rows) < 2048:
        raise RuntimeError("Insufficient filtered data")
    data = np.stack(rows)
    output.mkdir(parents=True)
    np.save(output / "reasoning.npy", data)
    report = {
        "dataset": DATASET,
        "revision": REVISION,
        "file": SOURCE,
        "license": "Apache-2.0",
        "sha256": sha256_file(path),
        "base_sha256": sha256_file(base / "model.safetensors"),
        "tokenizer_sha256": sha256_file(base / "tokenizer.json"),
        "rows": len(rows),
        "seed": 17,
        "counts": counts,
        "excluded": inventory,
    }
    (output / "reasoning.json").write_text(json.dumps(report, indent=2))
    (output / "checksums.json").write_text(
        json.dumps({p.name: sha256_file(p) for p in output.iterdir()}, sort_keys=True)
    )
    print(len(rows), counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.base, args.output)
