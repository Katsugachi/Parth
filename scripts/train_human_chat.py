"""Compare token and dialogue averaging from the same pre-chat weights."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from parth.train.chat import TARGET


def reduce_loss(losses, mask, mode):
    if mode == "token":
        return losses.mean()
    if mode != "dialogue":
        raise ValueError(mode)
    counts = mask.sum(1)
    weights = counts.float().reciprocal()
    return (losses * weights[:, None].expand_as(mask)[mask]).sum() / len(counts)


def compute(model, rows, mode):
    pad = model.config.pad_token_id
    width = np.count_nonzero(rows != pad, axis=1).max()
    packed = torch.as_tensor(rows[:, :width].astype(np.int64), device=model.device)
    ids = packed & (TARGET - 1)
    mask = (packed[:, 1:] & TARGET).bool()
    hidden = model.model(ids[:, :-1], use_cache=False).last_hidden_state
    losses = F.cross_entropy(
        model.lm_head(hidden[mask]).float(), ids[:, 1:][mask], reduction="none"
    )
    return reduce_loss(losses, mask, mode), losses.numel()


@torch.inference_mode()
def validation(model, dev):
    model.eval()
    total = 0
    tokens = 0
    for start in range(0, len(dev), 8):
        value, n = compute(model, dev[start : start + 8], "token")
        total += value.item() * n
        tokens += n
    model.train()
    return total / tokens


def train(folder, output, mode, device="cuda", epochs=2):
    torch.manual_seed(83)
    rng = np.random.default_rng(83)
    model = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, dtype=torch.float32
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    if model.num_parameters() >= 150_000_000 or len(tokenizer) > TARGET:
        raise ValueError("Unexpected model size")
    with np.load(folder / "chat.npz", allow_pickle=False) as data:
        rows, dev = data["train"], data["dev"]
    if any(not np.all((part[:, 1:] & TARGET).any(1)) for part in (rows, dev)):
        raise ValueError("Missing assistant targets")
    output.mkdir()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=512)
    report = {
        "arm": mode,
        "train": len(rows),
        "dev": len(dev),
        "initial": validation(model, dev),
        "epochs": [],
    }
    print(report, flush=True)
    steps = epochs * math.ceil(len(rows) / 8)
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(len(rows))
        for start in range(0, len(rows), 8):
            lr = (
                2e-5
                * min(1, (step + 1) / max(1, steps * 0.05))
                * (0.6 + 0.4 * math.cos(math.pi * step / steps))
            )
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss, _ = compute(model, rows[order[start : start + 8]], mode)
            if not torch.isfinite(loss):
                raise ArithmeticError(step)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
        val = validation(model, dev)
        if not math.isfinite(val):
            raise ArithmeticError("Nonfinite validation")
        if epoch == 0 or val < min(report["epochs"]):
            model.save_pretrained(output)
            tokenizer.save_pretrained(output)
            report["selected_epoch"] = epoch + 1
        report["epochs"].append(val)
        report["steps"] = step
        print("PARTH_RESULT " + json.dumps({"checkpoint": mode, **report}), flush=True)
        (output / "validation.json").write_text(json.dumps(report, indent=2))
        if val > report["initial"] or val > min(report["epochs"]) + 0.03:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=["token", "dialogue"])
    args = parser.parse_args()
    train(args.folder, args.output, args.mode)
