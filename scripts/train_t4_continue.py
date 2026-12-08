"""Continue the 21.08 Parth checkpoint on the matched corpus on one CUDA GPU."""

import argparse
import json
import math
import re
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

import torch
import torch.distributed as dist

from parth.data.matched import LENGTH, RUN, TOKENIZER_SHA, verify_manifests
from parth.data.shards import read_shard, sha256_file
from parth.train.checkpoint import Checkpoints
from parth.train.cuda import CudaDriver
from parth.train.data import Batches
from parth.train.local_checkpoint import LocalCheckpoints, valid_cursor
from parth.train.schedule import WSD
from parth.train.session import Session, train
from parth.train.throughput import Decoder
from scripts.export_hf import export_checkpoint
from scripts.push_kaggle_matched_data import BUILD_KERNELS

REPO = "Katsugachi/parth-ckpt"
DATA_REPO = "Katsugachi/parth-pretrain-tokens"
BASE_RUN = "parth-l3-3b-sft"
BASE_REVISION = "7a4e752d183f8763a6d4c7f8e6f23928d713188f"
BUILD = "665718bf94d40bc25d03d9f72ded0cfa01fd1330"
CHECKPOINT_RUN = "parth-t4-continue"
TARGET = 5_000_000_000
MILESTONE = 1_000_000_000
STOP_AT = "2026-12-12T00:00:00+00:00"
BATCH = 4
SEED = 17


class KagglePart:
    def __init__(self, ref, path, manifest):
        self.ref, self.path, self.manifest = ref, path, manifest

    def load_shard(self, index, directory):
        entry = self.manifest["shards"][index]
        local = directory / self.path.parent.name / entry["file"]
        if local.is_file():
            data = read_shard(local, entry, LENGTH, Decoder().vocab)
            local.unlink()
            return data
        with TemporaryDirectory(dir=directory) as staging:
            name = f"{self.path.parent.name}/{entry['file']}"
            pattern = f"^{re.escape(name)}$"
            subprocess.run(["kaggle", "kernels", "output", self.ref, "-p", staging,
                            "--file-pattern", pattern, "--page-size", "200", "-q"], check=True)
            return read_shard(Path(staging) / name, entry, LENGTH, Decoder().vocab)


def input_parts(work, refs):
    manifests = [work / "manifests" / f"{i:02d}" / f"matched-part-{i:02d}" / "manifest.json"
                 for i in range(len(refs))]
    ordered, revision = verify_manifests(manifests, allow_prefix=True)
    for i, ((path, manifest), ref) in enumerate(zip(ordered, refs, strict=True)):
        owner, name, version = ref.split("/")
        if f"{owner}/{name}" != BUILD_KERNELS[i] or not version.isdecimal() or int(version) < 1:
            raise ValueError(f"invalid versioned reference for matched part {i}: {ref}")
        if manifest["matched_part"]["build"] != BUILD:
            raise ValueError(f"unexpected pinned matched corpus build: {path}")
    runs = [KagglePart(ref, path, manifest) for (path, manifest), ref in zip(ordered, refs, strict=True)]
    pins = [{"ref": part.ref, "sha256": sha256_file(part.path)} for part in runs]
    return runs, pins, revision


def validate_resume(meta, identity, schedule):
    pins = meta["matched_parts"]
    fields = ("backend", "seed", "model", "batch_rows", "base")
    data = dict(meta["data"], revision=identity["data"]["revision"])
    if (any(meta[key] != identity[key] for key in fields)
            or not pins or identity["matched_parts"][:len(pins)] != pins
            or data != identity["data"] or meta.get("objective") is not None
            or (len(pins) == len(identity["matched_parts"]) and meta["data"] != identity["data"])
            or WSD(**meta["schedule"]) != schedule or not valid_cursor(meta)):
        raise ValueError("checkpoint is incompatible with the continuation or its pinned corpus prefix")


def schedule_for(target):
    steps = target // (BATCH * LENGTH)
    decay = max(1, math.ceil(0.15 * steps))
    return WSD(peak=2e-5, warmup=200, decay_shape="linear").begin_decay(steps - decay, decay)


def archive(directory):
    local = LocalCheckpoints(directory)
    meta = local.latest(CHECKPOINT_RUN)
    store = Checkpoints(REPO, branch=CHECKPOINT_RUN)
    previous = store.latest(CHECKPOINT_RUN)
    if previous is not None and previous["step"] >= meta["step"]:
        if previous["step"] == meta["step"] and previous["sha256"] != meta["sha256"]:
            raise ValueError("different checkpoint already archived at this step")
        print(f"Archive already at step {previous['step']}, revision {store.revision}", flush=True)
    else:
        store.save(CHECKPOINT_RUN, meta, local.download(meta, None))


def evaluate(work, directory, tokenizer, step):
    out = work / "evaluations" / f"step-{step:09d}"
    if (out / "items.json").exists():
        return
    with TemporaryDirectory(dir=work) as staging:
        model = Path(staging) / "model"
        export_checkpoint(directory, tokenizer, model)
        subprocess.run([sys.executable, "-u", "-m", "scripts.run_leaderboard_eval", str(model),
                        "--device", "cuda", "--dtype", "float16", "--batch-size", "24", "--output-dir",
                        str(out), "--item-results", str(out / "items.json")], check=True)


def train_segment(model, schedule, identity, meta, state, base_file, work, batches, checkpoints, limit, deadline):
    torch.set_num_threads(1)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1,
                            device_id=torch.device("cuda", 0))
    try:
        with TemporaryDirectory(dir=work) as staging:
            args = SimpleNamespace(devices=1, batch_per_device=BATCH, backend="cuda", resume_from=None,
                                   checkpoint_seconds=840, scratch=Path(staging), max_steps=limit,
                                   checkpoint_run=CHECKPOINT_RUN, deadline=deadline, log_every=100, save_rng=True)
            torch.manual_seed(SEED)
            session = Session(model, schedule, identity, meta, state, base_file if meta is None else None)
            driver = CudaDriver(0, args, session)
            train(args, session, batches, checkpoints, driver)
    finally:
        dist.destroy_process_group()


def run(args):
    work = args.workspace
    stream = work / "stream"
    stream.mkdir(parents=True, exist_ok=True)
    model = Decoder()
    runs, pins, revision = input_parts(work, args.ref)
    if sha256_file(args.tokenizer) != TOKENIZER_SHA:
        raise ValueError("wrong tokenizer for the matched corpus")
    base = Checkpoints(REPO, branch=BASE_REVISION)
    base_meta = base.latest(BASE_RUN)
    if (base.revision != BASE_REVISION or base_meta["backend"] != "cuda" or base_meta["step"] != 1500
            or Decoder(**base_meta["model"]) != model or base_meta["data"]["tokenizer"] != TOKENIZER_SHA):
        raise ValueError("unexpected metadata on the pinned 21.08 checkpoint")
    directory = work / "parth-checkpoint"
    checkpoints = LocalCheckpoints(directory)
    identity = {
        "backend": "cuda", "seed": SEED, "model": model.configuration(), "batch_rows": BATCH,
        "base": {"run": BASE_RUN, "step": base_meta["step"], "sha256": base_meta["sha256"]},
        "data": {"repo": DATA_REPO, "runs": [RUN], "revision": {RUN: revision}, "tokenizer": TOKENIZER_SHA},
        "matched_parts": pins,
    }
    schedule = schedule_for(TARGET)
    batches = Batches(runs, stream)
    deadline = monotonic() + (datetime.fromisoformat(args.stop_at) - datetime.now(timezone.utc)).total_seconds()
    meta = checkpoints.latest(CHECKPOINT_RUN)
    if meta is None and sha256_file(args.base_file) != base_meta["sha256"]:
        raise ValueError("local initialization weights differ from the pinned Hub checkpoint")
    base.api.create_branch(REPO, branch=CHECKPOINT_RUN, revision=BASE_REVISION, exist_ok=True)
    milestones = [tokens // (BATCH * LENGTH) for tokens in range(MILESTONE, TARGET + 1, MILESTONE)]
    print(f"BASE {REPO}@{BASE_REVISION}; corpus prefix={len(runs)} parts, {batches.rows * LENGTH:,} tokens; "
          f"target={milestones[-1] * BATCH * LENGTH:,} tokens", flush=True)
    while True:
        meta = checkpoints.latest(CHECKPOINT_RUN)
        if meta is not None:
            validate_resume(meta, identity, schedule)
        step = meta["step"] if meta else 0
        if step in milestones:
            archive(directory)
            evaluate(work, directory, args.tokenizer, step)
        if step >= milestones[-1]:
            return
        if monotonic() >= deadline:
            if step:
                archive(directory)
            print("T4 deadline reached; latest durable checkpoint is exportable for TPU migration", flush=True)
            return
        limit = min(next(mark for mark in milestones if mark > step), (batches.rows - 1) // BATCH)
        if limit <= step:
            print("Waiting for the next matched part; append verified manifests and resume with the same prefix",
                  flush=True)
            return
        state = checkpoints.download(meta, None) if meta else None
        train_segment(model, schedule, identity, meta, state, args.base_file, work, batches, checkpoints, limit,
                      deadline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--base-file", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--stop-at", default=STOP_AT, help="Absolute timezone-aware cutoff, ISO 8601")
    parser.add_argument("ref", nargs="+", help="Versioned matched CPU outputs in part order")
    args = parser.parse_args()
    if datetime.fromisoformat(args.stop_at).tzinfo is None:
        parser.error("--stop-at must include a timezone")
    run(args)


if __name__ == "__main__":
    main()
