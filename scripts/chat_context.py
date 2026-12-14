"""Compare reference reply likelihood under real and length-matched swapped prompts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from parth.train.chat import TARGET, special_ids


def pairs(rows, special, limit=32):
    """Pair adjacent prompt lengths within system-template groups, single turns only."""
    groups = {False: [], True: []}
    for row in rows:
        mask = (row & TARGET) != 0
        idx = np.flatnonzero(mask)
        if not len(idx) or idx[-1] - idx[0] + 1 != len(idx):
            continue
        prefix = row[: idx[0]]
        reply = row[idx[:limit]] & (TARGET - 1)
        groups[special["<|system|>"] in prefix].append((prefix, reply))
    for group in groups.values():
        group.sort(key=lambda item: len(item[0]))
        for i in range(0, len(group) - 1, 2):
            yield group[i], group[i + 1]


@torch.inference_mode()
def losses(model, examples):
    width = max(len(p) + len(r) for p, r in examples)
    ids = torch.full((len(examples), width), model.config.pad_token_id)
    labels = torch.full_like(ids, -100)
    for i, (prefix, reply) in enumerate(examples):
        start = len(prefix)
        end = start + len(reply)
        ids[i, :end] = torch.tensor(np.concatenate((prefix, reply)).astype(np.int64))
        labels[i, start:end] = ids[i, start:end]
    logits = model(ids[:, :-1], use_cache=False).logits
    ce = F.cross_entropy(logits.transpose(1, 2), labels[:, 1:], reduction="none")
    return (ce.sum(1) / labels.ne(-100).sum(1)).numpy()


def compare(folder, rows):
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    model = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, dtype=torch.float32
    ).eval()
    examples = []
    for (p, r), (q, s) in pairs(rows, special_ids(tok)):
        examples.extend([(p, r), (q, r), (q, s), (p, s)])
    if not examples:
        raise ValueError("No single-turn pairs")
    values = np.concatenate(
        [losses(model, examples[i : i + 8]) for i in range(0, len(examples), 8)]
    )
    real, swapped = values.reshape(-1, 2).T
    delta = swapped - real
    return {
        "checkpoint": str(folder),
        "replies": len(real),
        "real": float(real.mean()),
        "swapped": float(swapped.mean()),
        "gap": float(delta.mean()),
        "preferred": int((delta > 0).sum()),
        "pairs_preferred": int((delta.reshape(-1, 2).mean(1) > 0).sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    rows = np.load(args.data, allow_pickle=False)["dev"]
    for folder in args.checkpoints:
        print(json.dumps(compare(folder, rows)), flush=True)
