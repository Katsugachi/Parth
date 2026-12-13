"""Train Parth from pinned token shards and resume from a private Hub checkpoint."""

import argparse
import math
import os
import socket
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from .chat import SFT
from parth.data.matched import PARTS, RUN

from .data import resolve_matched_kernels, resolve_mounted, resolve_runs
from .local_checkpoint import valid_cursor
from .schedule import WSD
from .session import Session
from .throughput import Decoder, MATCHED_MODELS


def appended_mounted_data(previous, current):
    names = previous["runs"]
    return (len(names) < len(current["runs"]) and current["runs"][:len(names)] == names
            and previous["repo"] == current["repo"] and previous["tokenizer"] == current["tokenizer"]
            and isinstance(previous["revision"], dict)
            and all(name in previous["revision"] and previous["revision"][name] == current["revision"][name]
                    for name in names))


def prepare(args, checkpoints):
    arm = getattr(args, "matched_arm", None)
    model = (Decoder(width=32, layers=1, heads=4, intermediate=64, length=256) if args.cpu_smoke
             else MATCHED_MODELS[arm] if arm else Decoder())
    meta = checkpoints.latest(args.checkpoint_run)
    if meta is not None:
        args.resume_from = None
    elif args.resume_from:
        meta = checkpoints.latest(args.resume_from)
        if meta is None:
            raise ValueError(f"no checkpoint in {args.resume_from}")
    if meta and args.data_revision and args.data_revision != meta["data"]["revision"]:
        raise ValueError("data revision does not match checkpoint")
    if meta and meta.get("objective") != (SFT if args.sft else None):
        raise ValueError("training objective differs from the saved run")
    revision = meta["data"]["revision"] if meta else args.data_revision
    matched = getattr(args, "matched_kernel_parts", False)
    matched_resume = matched and args.backend == "tpu" and bool(meta and meta.get("matched_parts"))
    if args.mounted_data:
        if matched:
            if not (arm or matched_resume):
                raise ValueError("mounted matched TPU continuation requires a converted matched checkpoint")
            runs, revision, (length, tokenizer, vocab) = resolve_matched_kernels(
                args.mounted_data, allow_prefix=matched_resume)
        else:
            runs, revision, (length, tokenizer, vocab) = resolve_mounted(args.mounted_data, args.run)
        expected_revision = getattr(args, "kaggle_data_revision", None)
        if expected_revision is not None and revision != {args.run[0]: expected_revision}:
            raise ValueError("mounted corpus revision does not match --kaggle-data-revision")
    else:
        runs, revision, (length, tokenizer, vocab) = resolve_runs(args.dataset, args.run, revision)
    if runs[0].manifest.get("objective") != (SFT if args.sft else None):
        raise ValueError("SFT training requires SFT shards; pretraining requires pretraining shards")
    if (length, vocab) != (model.length + args.sft, model.vocab):
        raise ValueError("token shards do not match model length and vocabulary")
    args.seed = args.seed if args.seed is not None else (meta["seed"] if meta else 17)
    identity = {
        "backend": args.backend, "seed": args.seed, "model": model.configuration(),
        "batch_rows": args.devices * args.batch_per_device,
        "data": {"repo": args.dataset, "runs": args.run, "revision": revision, "tokenizer": tokenizer},
    }
    base = None
    base_run = getattr(args, "base_run", None)
    base_sha256 = getattr(args, "base_sha256", None)
    if args.sft or base_run or (meta and "base" in meta):
        if meta:
            base_identity = meta["base"]
            if base_run and (base_identity["run"], base_identity["step"]) != (base_run, args.base_step):
                raise ValueError("base checkpoint differs from the saved training run")
            if base_sha256 and base_identity["sha256"] != base_sha256:
                raise ValueError("base checkpoint checksum differs from the saved training run")
        else:
            from .local_checkpoint import LocalCheckpoints

            if args.mounted_data:
                store = LocalCheckpoints(args.local_checkpoints, args.mounted_data, args.base_step)
                parent = store.latest_mounted(base_run)
            else:
                store = checkpoints
                parent = store.latest(base_run)
            if (not parent or parent["step"] != args.base_step or parent["backend"] != args.backend
                    or Decoder(**parent["model"]) != model or parent["data"]["tokenizer"] != tokenizer
                    or (base_sha256 and parent["sha256"] != base_sha256)
                    or parent.get("objective") is not None):
                raise ValueError("expected the pinned base checkpoint with matching model, backend and tokenizer")
            base = store.download(parent, args.scratch)
            base_identity = {"run": args.base_run, "step": args.base_step, "sha256": parent["sha256"]}
        identity["base"] = base_identity
    if args.sft:
        identity["objective"] = SFT
    if meta:
        comparison = dict(meta, model=Decoder(**meta["model"]).configuration())
        if matched_resume:
            saved_revision = meta["data"]["revision"][RUN]
            prefix_rows = runs[0].prefix_rows.get(saved_revision)
            if prefix_rows is None or meta["row"] >= prefix_rows:
                raise ValueError("checkpoint data or cursor differs from the pinned matched prefix")
            comparison["data"] = dict(meta["data"], revision=revision)
            identity["matched_parts"] = meta["matched_parts"]
        if (getattr(args, "append_mounted_runs", False) and args.mounted_data and not args.sft
                and appended_mounted_data(meta["data"], identity["data"])):
            comparison["data"] = identity["data"]
        if any(comparison[key] != value for key, value in identity.items()):
            raise ValueError("backend, model, batch size, seed or data differs from the saved run")
        if not valid_cursor(meta):
            raise ValueError("invalid checkpoint data cursor")
        identity.update((key, meta[key]) for key in ("row_offset", "optimizer_step_offset") if key in meta)
        schedule = WSD(**meta["schedule"])
        batch_rows = identity["batch_rows"]
        if matched_resume and runs[0].part_count < PARTS:
            last_step = (runs[0].prefix_rows[revision[RUN]] - 1 - meta.get("row_offset", 0)) // batch_rows
            args.max_steps = min(args.max_steps, last_step) if args.max_steps is not None else last_step
        if ((args.peak_lr is not None and args.peak_lr != schedule.peak)
                or (args.warmup_steps is not None
                    and args.warmup_steps * batch_rows != schedule.warmup * (schedule.unit_rows or batch_rows))):
            raise ValueError("cannot change peak LR or warmup when resuming")
    else:
        schedule = WSD(peak=args.peak_lr if args.peak_lr is not None else (2e-5 if base else 3e-4),
                       warmup=args.warmup_steps if args.warmup_steps is not None else 100)
    if args.decay_steps is not None:
        if schedule.decay_start is None:
            schedule = schedule.begin_decay(meta["row"] if meta else 0, args.decay_steps, identity["batch_rows"])
        elif (schedule.decay_steps * (schedule.unit_rows or identity["batch_rows"])
              != args.decay_steps * identity["batch_rows"]):
            raise ValueError("cannot change the length of an active decay")
    print(f"DATA revision={revision} runs={','.join(args.run)}", flush=True)
    state = checkpoints.download(meta, args.scratch) if meta else None
    return Session(model, schedule, identity, meta, state, base), runs


def run_cuda(args, session, runs, checkpoints):
    import torch

    from .cuda import worker

    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print(f"PyTorch {torch.__version__}; CUDA devices: {names}", flush=True)
    if len(names) != args.devices:
        raise RuntimeError(f"expected {args.devices} CUDA devices, found {names}")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.multiprocessing.spawn(worker, args=(args, session, runs, checkpoints, port), nprocs=args.devices)


def main(argv=None):
    start = monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("tpu", "cuda"))
    parser.add_argument("--dataset", default="Katsugachi/parth-pretrain-tokens")
    parser.add_argument("--run", required=True, action="append", help="Data run; repeat in stream order")
    parser.add_argument("--data-revision", help="Dataset commit; auto-pinned on the first session")
    parser.add_argument("--checkpoint-repo", default="Katsugachi/parth-ckpt")
    parser.add_argument("--checkpoint-run", required=True)
    parser.add_argument("--mounted-data", type=Path, help="Read private data mounts instead of the Hub")
    parser.add_argument("--append-mounted-runs", action="store_true",
                        help="Allow appending pinned Kaggle runs after the saved pretraining data")
    parser.add_argument("--local-checkpoints", type=Path, help="Write checkpoints to this local directory")
    parser.add_argument("--kaggle-resume-step", type=int, help="Require this checkpoint step in the Kaggle inputs")
    parser.add_argument("--kaggle-checkpoint-input", default="parth-checkpoint",
                        help="Directory name of the mounted checkpoint")
    parser.add_argument("--kaggle-data-revision", help="Required revision of a single mounted Kaggle data run")
    parser.add_argument("--resume-from", help="Initialize a new checkpoint run from another run's latest step")
    parser.add_argument("--sft", action="store_true", help="Train only on assistant targets")
    parser.add_argument("--base-run", help="Initialize weights from a pretraining run with a fresh optimizer and data cursor")
    parser.add_argument("--base-step", type=int, help="Required step of the base checkpoint")
    parser.add_argument("--base-sha256", help="Required SHA-256 of the base checkpoint")
    parser.add_argument("--cpu-smoke", action="store_true", help="Use the tiny JAX CPU validation model only")
    parser.add_argument("--matched-arm", choices=MATCHED_MODELS, help="Select a matched-token architecture")
    parser.add_argument("--matched-kernel-parts", action="store_true", help="Read the pinned matched CPU build outputs")
    parser.add_argument("--devices", type=int, help="Required local device count (TPU: 8, CUDA: 2)")
    parser.add_argument("--batch-per-device", type=int, default=1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--checkpoint-seconds", type=float, default=1800)
    parser.add_argument("--max-seconds", type=float, default=31_200)
    parser.add_argument("--max-steps", type=int, help="Absolute step limit across sessions")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--peak-lr", type=float)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--decay-steps", type=int, help="Start WSD decay now, or resume the recorded decay")
    parser.add_argument("--scratch", type=Path, help="Parent directory for disposable shards and checkpoint files")
    args = parser.parse_args(argv)
    if args.devices is None:
        args.devices = 1 if args.cpu_smoke else (8 if args.backend == "tpu" else 2)
    if (min(args.devices, args.batch_per_device, args.log_every) < 1
            or any(not math.isfinite(x) or x <= 0 for x in (args.checkpoint_seconds, args.max_seconds))
            or any(x is not None and x < 1 for x in (args.max_steps, args.decay_steps))):
        parser.error("device count, batch, durations and step limits must be positive")
    if len(set(args.run)) != len(args.run):
        parser.error("--run accepts each data run only once")
    if bool(args.mounted_data) != bool(args.local_checkpoints):
        parser.error("--mounted-data and --local-checkpoints must be used together")
    if args.kaggle_resume_step is not None and (args.kaggle_resume_step < 0 or not args.mounted_data):
        parser.error("--kaggle-resume-step must be nonnegative and requires Kaggle inputs")
    if args.kaggle_checkpoint_input != "parth-checkpoint":
        from parth.data.manifest import run_prefix

        try:
            run_prefix(args.kaggle_checkpoint_input)
        except ValueError as error:
            parser.error(str(error))
        if args.kaggle_resume_step is None:
            parser.error("--kaggle-checkpoint-input requires --kaggle-resume-step")
    if args.kaggle_data_revision is not None and (not args.mounted_data or len(args.run) != 1):
        parser.error("--kaggle-data-revision requires a single mounted data run")
    if args.append_mounted_runs and (args.kaggle_resume_step is None or args.sft):
        parser.error("--append-mounted-runs requires a mounted pretraining resume")
    if args.mounted_data and (args.resume_from or args.data_revision):
        parser.error("Kaggle mounts pin their own data and checkpoint revisions")
    if (args.sft or args.base_run or args.base_step is not None) and (
            not args.base_run or not args.base_step or args.base_step < 1
            or args.resume_from or args.base_run == args.checkpoint_run):
        parser.error("base initialization requires a distinct --base-run with a positive --base-step")
    if args.base_sha256 and not args.base_run:
        parser.error("--base-sha256 requires --base-run")
    if args.cpu_smoke and (args.backend != "tpu" or not args.mounted_data):
        parser.error("--cpu-smoke requires JAX and local mounted test data")
    if args.matched_arm and args.cpu_smoke:
        parser.error("--matched-arm cannot be used with --cpu-smoke")
    if args.matched_kernel_parts and (not args.kaggle_data_revision or args.run != [RUN] or
                                      not (args.matched_arm or
                                           (args.backend == "tpu" and args.kaggle_resume_step is not None))):
        parser.error("--matched-kernel-parts requires a pinned matched corpus and a matched arm or TPU resume")
    args.deadline = start + args.max_seconds
    with TemporaryDirectory(prefix="parth-train-", dir=args.scratch) as scratch:
        args.scratch = Path(scratch)
        if args.local_checkpoints:
            from .local_checkpoint import LocalCheckpoints

            checkpoints = LocalCheckpoints(args.local_checkpoints,
                                           args.mounted_data if args.kaggle_resume_step is not None else None,
                                           args.kaggle_resume_step, args.kaggle_checkpoint_input)
        else:
            from .checkpoint import Checkpoints

            checkpoints = Checkpoints(args.checkpoint_repo)
        session, runs = prepare(args, checkpoints)
        if args.backend == "tpu":
            from .tpu import run_tpu

            run_tpu(args, session, runs, checkpoints)
        else:
            run_cuda(args, session, runs, checkpoints)


if __name__ == "__main__":
    main()
