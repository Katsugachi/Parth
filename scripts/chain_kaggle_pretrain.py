#!/usr/bin/env python3
import argparse
import json
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.push_kaggle_pretrain import KERNELS, push

from parth.data.shards import sha256_file
from parth.train.checkpoint import Checkpoints
from parth.train.local_checkpoint import POINTER, read_checkpoint
from parth.train.throughput import Decoder


def await_session(ref, logfile):
    while True:
        status = subprocess.check_output(["kaggle", "kernels", "status", ref], text=True).strip()
        print(status, flush=True)
        if "KernelWorkerStatus.COMPLETE" in status:
            break
        if not any(f"KernelWorkerStatus.{state}" in status for state in ("QUEUED", "RUNNING")):
            break
        time.sleep(60)
    with logfile.open("w") as stream:
        subprocess.run(["kaggle", "kernels", "logs", ref], stdout=stream, stderr=subprocess.STDOUT)
    if "KernelWorkerStatus.COMPLETE" not in status:
        raise RuntimeError(f"{status}; see {logfile}")


def archive(ref, args, previous, limit):
    with TemporaryDirectory(dir=args.workspace) as directory:
        path = Path(directory)
        subprocess.run(["kaggle", "kernels", "output", ref, "-p", directory,
                        "--file-pattern", r"(^|/)parth-checkpoint/(latest\.json|step-\d+\.(pt|npz))$"], check=True)
        matches = list(path.rglob(POINTER))
        if len(matches) != 1:
            raise ValueError(f"expected one output checkpoint for {ref}, found {len(matches)}")
        meta, state = read_checkpoint(matches[0].parent)
        if (meta["backend"] != args.backend or meta["checkpoint_run"] != args.checkpoint_run
                or not previous < meta["step"] <= limit or meta["row"] != meta["step"] * meta["batch_rows"]
                or sha256_file(state) != meta["sha256"]):
            raise ValueError(f"invalid or non-advancing checkpoint from {ref}")
        store = Checkpoints(args.checkpoint_repo)
        saved = store.latest(args.checkpoint_run)
        if saved is None or saved["step"] < meta["step"]:
            store.save(args.checkpoint_run, meta, state)
        elif saved["step"] != meta["step"] or saved["sha256"] != meta["sha256"]:
            raise ValueError("durable checkpoint conflicts with kernel output")
        print(f"Archived {ref}: step={meta['step']} row={meta['row']} loss={meta['loss']:.6f}", flush=True)
        return meta["step"]


def run(args):
    args.workspace.mkdir(parents=True, exist_ok=True)
    journal = args.workspace / "chain.json"
    kernel = KERNELS[args.backend]
    step_tokens = Decoder().length * args.batch_per_device * (2 if args.backend == "cuda" else 8)
    limit = args.tokens // step_tokens
    if limit < 1:
        raise ValueError("token budget must fit at least one global batch")
    configuration = {key: value for key, value in vars(args).items() if key != "workspace"}
    progress = {"configuration": configuration, "completed_step": 0, "pending_version": None}
    if journal.exists():
        progress = json.loads(journal.read_text())
        if progress["configuration"] != configuration:
            raise ValueError("driver arguments do not match saved chain")

    def persist():
        temporary = journal.with_suffix(".tmp")
        temporary.write_text(json.dumps(progress, indent=2, sort_keys=True))
        temporary.replace(journal)

    while progress["completed_step"] < limit:
        previous = progress["completed_step"]
        if progress["pending_version"] is None:
            arguments = ["--checkpoint-run", args.checkpoint_run, "--max-steps", str(limit),
                         "--max-seconds", str(args.session_seconds), "--checkpoint-seconds",
                         str(args.checkpoint_seconds), "--batch-per-device", str(args.batch_per_device),
                         "--log-every", str(args.log_every), "--warmup-steps", str(args.warmup_steps)]
            for name in args.run:
                arguments += ["--run", name]
            progress["pending_version"] = push(args.backend, args.dataset_source, arguments,
                                               args.timeout, previous or None)
            persist()
        version = progress["pending_version"]
        ref = f"{kernel}/{version}"
        await_session(ref, args.workspace / f"version-{version}.log")
        progress["completed_step"] = archive(ref, args, previous, limit)
        progress["pending_version"] = None
        persist()
    print(f"Token budget reached: {progress['completed_step'] * step_tokens:,} tokens", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Chain fixed-slug Kaggle training sessions on this VM.")
    parser.add_argument("backend", choices=KERNELS)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--dataset-source", action="append", required=True)
    parser.add_argument("--checkpoint-run", required=True)
    parser.add_argument("--checkpoint-repo", default="Katsugachi/parth-ckpt")
    parser.add_argument("--session-seconds", type=int, default=31_200)
    parser.add_argument("--checkpoint-seconds", type=int, default=1800)
    parser.add_argument("--timeout", type=int, default=32_400)
    parser.add_argument("--batch-per-device", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--warmup-steps", type=int, default=100)
    args = parser.parse_args()
    if (not 0 < args.session_seconds < args.timeout <= 32_400
            or min(args.checkpoint_seconds, args.batch_per_device, args.log_every) < 1
            or args.warmup_steps < 0):
        parser.error("invalid session limits, batch size or warmup")
    run(args)


if __name__ == "__main__":
    main()
