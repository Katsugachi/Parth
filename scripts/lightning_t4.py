"""One private, single-GPU dialogue experiment. No uploads or accelerator provisioning."""

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from parth.data.shards import sha256_file
from parth.train.chat import TARGET
from scripts.lightning_data import INDEX, digest, replay
from scripts.push_choice_pilot import verify
from scripts.train_human_chat import compute, validation

ROOT = Path("runs/lightning")
BASE = ROOT / "parent"
REFERENCE = ROOT / "reference"
BASE_SHA = "1b2105b9c8726c07be410356eee58ec794ddcb4494ed5768cdf88775df70858d"
REF_SHA = "f87262c7f0b858428e4a19a9a5f67aff3e7d4c21518111888380c1328b5e44f9"
SEED = 83


def combine(extra, human):
    if extra.shape[1] < human.shape[1]:
        raise ValueError("Unexpected row width")
    return np.concatenate(
        [extra, np.pad(human, ((0, 0), (0, extra.shape[1] - human.shape[1])))]
    )


def prepare():
    verify(BASE, BASE_SHA)
    verify(REFERENCE, REF_SHA)
    extra = replay(Tokenizer.from_file(str(BASE / "tokenizer.json")))
    with np.load(BASE / "chat.npz", allow_pickle=False) as data:
        train = combine(extra, data["train"])
    if not ((train & TARGET) > 0).any(axis=1).all():
        raise ValueError("Empty training target")
    np.save(ROOT / "extra.npy", extra, allow_pickle=False)
    print(
        "Training conversations",
        len(train),
        "assistant tokens",
        np.count_nonzero(train & TARGET),
        flush=True,
    )


def fit(model, rows, dev, output, validation_interval=289):
    output.mkdir()
    amp = model.device.type == "cuda"
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(rows))
    steps = math.ceil(len(rows) / 8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=512)
    start = time.monotonic()
    best = validation(model, dev)
    if not math.isfinite(best):
        raise ArithmeticError("Nonfinite starting loss")
    report = {
        "seed": SEED,
        "initial": best,
        "validation": [],
        "skipped": 0,
        "training_rows": len(rows),
    }
    print(json.dumps(report), flush=True)
    for step in range(1, steps + 1):
        lr = (
            2e-5
            * min(1, step / (0.05 * steps))
            * (0.6 + 0.4 * math.cos(math.pi * (step - 1) / steps))
        )
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss, _ = compute(model, rows[order[(step - 1) * 8 : step * 8]], "dialogue")
        if not torch.isfinite(loss):
            raise ArithmeticError(step)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < scale:
            report["skipped"] += 1
            if report["skipped"] > 10:
                raise ArithmeticError("Too many overflow steps")
        if step % 50 == 0:
            print(
                step,
                round(loss.item(), 4),
                round(time.monotonic() - start),
                "seconds",
                flush=True,
            )
        if step % validation_interval and step != steps:
            continue
        val = validation(model, dev)
        if not math.isfinite(val):
            raise ArithmeticError(step)
        report["validation"].append({"step": step, "loss": val})
        if val < best:
            best = val
            model.save_pretrained(output / "best", safe_serialization=True)
            for name in (
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
            ):
                shutil.copyfile(BASE / name, output / "best" / name)
            report["selected_step"] = step
            report["model_sha256"] = sha256_file(output / "best/model.safetensors")
        print(json.dumps(report), flush=True)
        (output / "report.json").write_text(json.dumps(report, indent=2))
        if val > best + 0.03:
            break
    if "selected_step" not in report:
        raise RuntimeError("No improvement over pre-chat parent")
    return report


def train():
    if not torch.cuda.is_available():
        raise RuntimeError("Select a single T4 before training")
    verify(BASE, BASE_SHA)
    extra = np.load(ROOT / "extra.npy", allow_pickle=False)
    if digest(extra) != json.loads(INDEX.read_text())["sha256"]:
        raise ValueError("Re-run prepare")
    with np.load(BASE / "chat.npz", allow_pickle=False) as data:
        rows = combine(extra, data["train"])
        dev = data["dev"]
    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, local_files_only=True, dtype=torch.float32
    ).cuda()
    if model.num_parameters() != 138437376:
        raise ValueError("Unexpected model")
    print(torch.cuda.get_device_name(), model.num_parameters(), flush=True)
    fit(model, rows, dev, ROOT / "trial")


def evaluate():
    from scripts.blind_chat import review
    from scripts.chat_context import compare

    verify(BASE, BASE_SHA)
    verify(REFERENCE, REF_SHA)
    trial = ROOT / "trial"
    best = trial / "best"
    report = json.loads((trial / "report.json").read_text())
    if sha256_file(best / "model.safetensors") != report["model_sha256"]:
        raise ValueError("Invalid selected model")
    paths = [REFERENCE, best]
    with np.load(BASE / "chat.npz", allow_pickle=False) as data:
        scores = [compare(p, data["dev"]) for p in paths]
    (trial / "context.json").write_text(json.dumps(scores, indent=2))
    review(paths, trial / "blind")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "train", "evaluate"])
    action = parser.parse_args().action
    {"prepare": prepare, "train": train, "evaluate": evaluate}[action]()
