"""Build or replay a screened list of public conversation indices for one T4."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from parth.data.decontam import contains_overlap, words
from parth.data.shards import sha256_file
from parth.train.chat import TARGET, chat_tokens, special_ids
from scripts.check_chat_quality import SYSTEM

INDEX = Path(__file__).with_name("lightning_rows.json")
REPO = "HuggingFaceTB/smol-smoltalk"
REV = "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc"
SHA = "498cd4580014f42c40cfde066573564ed28e3e1548a5566715b615f5ea932856"
MAGPIE = "smol-magpie-ultra-short"
REWRITE = "smollm-rewrite-30k"
BLOCK = re.compile(
    r"(?im)https?://|\S+@\S+|\b(?:multiple.choice|hellaswag|piqa|arithmark|openassistant|chatgpt|as an ai|choose the correct|select the best|options:|quiz|exam|answer key|which of the following)\b|(?:^|\s)\(?[ABCD]\s*[.)]\s+.*?\s+\(?[BCD]\s*[.)]\s+|(?:^|\n)\s*\(?[ABCD][.)]\s+"
)


def source():
    file = Path(
        hf_hub_download(
            REPO,
            "data/train-00000-of-00004.parquet",
            revision=REV,
            repo_type="dataset",
            token=False,
        )
    )
    if sha256_file(file) != SHA:
        raise ValueError("Unexpected chat shard")
    for batch in pq.ParquetFile(file).iter_batches(
        batch_size=512, columns=["source", "messages"]
    ):
        yield from batch.to_pylist()


def pack(tok, turns):
    ids, mask = chat_tokens(tok, turns)
    if len(ids) > 513 or not any(mask):
        raise ValueError("Invalid dialogue length")
    row = np.full(513, tok.token_to_id("<|pad|>"), dtype="<u2")
    row[: len(ids)] = np.asarray(ids, dtype="<u2") | (
        np.asarray(mask, dtype="<u2") * TARGET
    )
    return row


def messages(item, end):
    turns = [(m["role"], m["content"].strip()) for m in item["messages"][:end]]
    if item["source"] == REWRITE:
        if len(turns) != 3 or turns[0][0] != "system":
            raise ValueError("Unexpected rewrite")
        turns = [("user", turns[0][1] + "\n\n" + turns[1][1]), turns[2]]
    return [SYSTEM, *turns]


def digest(rows):
    return hashlib.sha256(np.stack(rows).astype("<u2").tobytes()).hexdigest()


def replay(tok):
    meta = json.loads(INDEX.read_text())
    selected = dict(meta["rows"])
    rows = []
    for i, item in enumerate(source()):
        if i in selected:
            rows.append(pack(tok, messages(item, selected[i])))
            if len(rows) == len(selected):
                break
    if digest(rows) != meta["sha256"]:
        raise ValueError("Screened dialogue digest mismatch")
    return np.stack(rows)


def build(parent, matcher):
    from scripts.blind_chat import FRESH
    from scripts.check_chat_quality import CASES
    from scripts.manual_chat import PROMPTS

    tok = Tokenizer.from_file(str(parent / "tokenizer.json"))
    special = special_ids(tok)
    seen = {tuple(words(p)) for p in PROMPTS}
    seen.update(
        tuple(words(t))
        for suite in (CASES, FRESH)
        for turns in suite.values()
        for _, t in turns
    )
    with np.load(parent / "chat.npz") as data:
        for row in np.concatenate([data["dev"], data["train"]]):
            ids = (row & (TARGET - 1)).tolist()
            for i, v in enumerate(ids):
                if v in (special["<|user|>"], special["<|assistant|>"]):
                    end = ids.index(special["<|eos|>"], i + 1)
                    seen.add(tuple(words(tok.decode(ids[i + 1 : end]))))
    caps = {"short": 4700, "multi": 1800, "rewrite": 1500}
    counts = Counter()
    rows = []
    index = []
    for i, item in enumerate(source()):
        src = item["source"]
        if src not in (MAGPIE, REWRITE):
            continue
        kinds = (
            [("rewrite", 3)]
            if src == REWRITE
            else [("multi", 6), ("multi", 4), ("short", 2)]
        )
        for kind, end in kinds:
            if counts[kind] >= caps[kind] or len(item["messages"]) < end:
                continue
            try:
                turns = messages(item, end)
                content = [t for _, t in turns[1:]]
                if sum(map(len, content)) > 1750 or (
                    kind == "short" and len(content[1]) > 760
                ):
                    continue
                if any(len(t) > 1500 or BLOCK.search(t) for t in content):
                    continue
                keys = [tuple(words(t)) for t in content]
                if any(len(k) < 3 or k in seen for k in keys) or len(set(keys)) != len(
                    keys
                ):
                    continue
                if any(
                    contains_overlap(matcher, t) for t in [*content, " ".join(content)]
                ):
                    continue
                row = pack(tok, turns)
            except ValueError:
                continue
            if kind == "short" and (row & TARGET).astype(bool).sum() > 192:
                continue
            rows.append(row)
            index.append([i, end])
            counts[kind] += 1
            seen.update(keys)
            break
        if i % 10000 == 0:
            print(i, counts, flush=True)
        if counts == caps:
            break
    print(counts, digest(rows), flush=True)
    if counts != caps:
        raise ValueError("Insufficient screened dialogues")
    INDEX.write_text(
        json.dumps(
            {"counts": counts, "sha256": digest(rows), "rows": index},
            separators=(",", ":"),
        )
        + "\n"
    )


if __name__ == "__main__":
    from parth.data.decontam import load_matcher

    build(Path("runs/human-v1"), load_matcher(include_short_contexts=True)[0])
