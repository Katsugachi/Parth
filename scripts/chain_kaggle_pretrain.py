#!/usr/bin/env python3
import argparse
import json
import re
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from scripts.push_kaggle_matched_data import BUILD_KERNELS
from scripts.push_kaggle_pretrain import (
    DISTILL_KERNELS, KERNELS, MATCHED_CONTINUATION, MATCHED_KERNELS, SFT_KERNELS, SUBMISSION_PREFIX, push,
)

from parth.data.manifest import parse_manifest
from parth.data.matched import OBJECTIVE, PARTS, RUN, verify_manifests
from parth.data.shards import sha256_file
from parth.train.checkpoint import Checkpoints
from parth.train.local_checkpoint import POINTER, read_checkpoint, valid_cursor
from parth.train.throughput import Decoder, MATCHED_MODELS


def latest_kernel(kernel):
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    from requests.exceptions import HTTPError

    api = KaggleApi()
    api.authenticate()
    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = kernel.split("/")
    with api.build_kaggle_client() as client:
        try:
            result = client.kernels.kernels_api_client.get_kernel(request)
        except HTTPError as error:
            if error.response.status_code == 404:
                return 0, None, None
            if (error.response.status_code == 403
                    and kernel in (*SFT_KERNELS.values(), *DISTILL_KERNELS.values(), *MATCHED_KERNELS.values(),
                                   MATCHED_CONTINUATION)):
                existing = subprocess.check_output(
                    ["kaggle", "kernels", "list", "--mine", "--search", request.kernel_slug, "--format", "json"],
                    text=True,
                ).strip()
                if existing == "Not found" or (
                    existing and not any(row["ref"] == kernel for row in json.loads(existing))
                ):
                    return 0, None, None
            raise
    version = result.metadata.current_version_number
    status = api.kernels_status(f"{kernel}/{version}").status.name
    first_line = result.blob.source.partition("\n")[0]
    marker = first_line.removeprefix(SUBMISSION_PREFIX) if first_line.startswith(SUBMISSION_PREFIX) else None
    return version, status, marker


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


def checkpoint_store(args):
    return Checkpoints(args.checkpoint_repo, branch=getattr(args, "checkpoint_branch", None))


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
                or not previous < meta["step"] <= limit or not valid_cursor(meta)
                or sha256_file(state) != meta["sha256"]):
            raise ValueError(f"invalid or non-advancing checkpoint from {ref}")
        store = checkpoint_store(args)
        saved = store.latest(args.checkpoint_run)
        saved_step = saved["step"] if saved is not None else 0
        if saved_step == previous:
            store.save(args.checkpoint_run, meta, state)
        elif saved is None or (saved["step"], saved["sha256"]) != (meta["step"], meta["sha256"]):
            raise ValueError("durable checkpoint conflicts with kernel output")
        print(f"Archived {ref}: step={meta['step']} row={meta['row']} loss={meta['loss']:.6f}", flush=True)
        return meta["step"]


def can_extend(progress, configuration):
    previous = progress["configuration"]
    if (not configuration.get("append_mounted_runs") or configuration.get("base_run")
            or not progress.get("completed_version") or progress["pending_version"] is not None
            or progress.get("pending_submission") or configuration["tokens"] <= previous["tokens"]):
        return False
    for key in ("run", "dataset_source"):
        if configuration[key][:len(previous[key])] != previous[key]:
            return False
    return configuration == dict(previous, append_mounted_runs=True, tokens=configuration["tokens"],
                                 run=configuration["run"], dataset_source=configuration["dataset_source"])


def completed_session_count(progress):
    if "completed_sessions" in progress:
        return progress["completed_sessions"]
    if progress.get("completed_version") is not None:
        return None
    if progress["configuration"].get("resume_dataset") or progress["completed_step"] == 0:
        return 0
    return None


def distillation_budget(args, progress, length):
    matched_arm = getattr(args, "matched_arm", None)
    objective = OBJECTIVE if matched_arm else "sequence-level-next-token"
    if parts_dir := getattr(args, "part_manifests", None):
        paths = list(parts_dir.rglob("manifest.json"))
        parts, revision = verify_manifests(paths, allow_prefix=not matched_arm)
        if len(parts) != len(args.data_kernel):
            raise ValueError("matched manifests must cover the selected CPU kernels")
        available = sum(manifest["total_tokens"] for _, manifest in parts)
        if len(parts) < PARTS:
            available -= length  # Reserve the TPU trainer's next-token lookahead row.
        return min(args.tokens, available), revision
    manifest_path = getattr(args, "data_manifest", None)
    if manifest_path is None:
        if progress is not None:
            config = progress["configuration"]
            saved = config["tokens"]
            if args.tokens not in (saved, progress.get("requested_tokens", saved)):
                raise ValueError("driver arguments do not match saved chain")
            return saved, config.get("mounted_data_revision")
        raise ValueError("a new corpus-pinned chain requires --data-manifest for the mirrored corpus")
    manifest = parse_manifest(manifest_path)
    mirror = manifest.get("kaggle_mirror", {})
    if (manifest.get("distillation") != objective
            or manifest.get("objective") is not None
            or manifest["sequence_length"] != length
            or args.run != [mirror.get("run")] or not mirror.get("revision")):
        raise ValueError("--data-manifest must pin the distillation run and match the model sequence length")
    return min(args.tokens, manifest["total_tokens"]), mirror["revision"]


def run(args):
    distill = getattr(args, "distill", False)
    matched_arm = getattr(args, "matched_arm", None)
    continuation = bool(getattr(args, "data_kernel", None) and not matched_arm)
    from_base = bool(getattr(args, "base_run", None))
    if from_base and not getattr(args, "base_kernel", None):
        stage = "distillation" if distill else "SFT"
        raise ValueError(f"--base-kernel is required for the first {stage} session")
    args.workspace.mkdir(parents=True, exist_ok=True)
    journal = args.workspace / "chain.json"
    progress = json.loads(journal.read_text()) if journal.exists() else None
    kernel = (MATCHED_CONTINUATION if continuation else MATCHED_KERNELS[matched_arm] if matched_arm else
              (DISTILL_KERNELS if distill else SFT_KERNELS if from_base else KERNELS)[args.backend])
    batch_rows = args.batch_per_device * (2 if args.backend == "cuda" else 8)
    length = (MATCHED_MODELS[matched_arm] if matched_arm else Decoder()).length
    tokens, data_revision = (distillation_budget(args, progress, length)
                             if distill or matched_arm or continuation else (args.tokens, None))
    resume_dataset = getattr(args, "resume_dataset", None)
    controls = {"workspace", "stop_after_version", "max_sessions", "submit_only", "data_manifest", "part_manifests"}
    optional = {"base_run", "base_step", "base_kernel", "base_sha256", "peak_lr", "resume_dataset",
                "checkpoint_branch", "matched_arm", "data_kernel"}
    configuration = {key: value for key, value in vars(args).items()
                     if key not in controls and not (key in optional and value is None)
                     and not (key in ("append_mounted_runs", "distill") and not value)}
    configuration["tokens"] = tokens
    if data_revision is not None:
        configuration["mounted_data_revision"] = data_revision
    if progress is not None:
        if progress["configuration"] != configuration and not can_extend(progress, configuration):
            raise ValueError("driver arguments do not match saved chain")
    else:
        progress = {"configuration": configuration, "completed_step": 0, "pending_version": None,
                    "completed_sessions": 0}
        if tokens != args.tokens:
            progress["requested_tokens"] = args.tokens
        if resume_dataset:
            seed = checkpoint_store(args).latest(args.checkpoint_run)
            if (seed is None or seed["backend"] != args.backend or seed["batch_rows"] != batch_rows
                    or seed["data"]["runs"] != args.run or not valid_cursor(seed)
                    or (continuation and not seed.get("matched_parts"))):
                raise ValueError("resume dataset requires a matching durable checkpoint")
            progress.update(completed_step=seed["step"], row_offset=seed.get("row_offset", 0))
    row_offset = progress.get("row_offset", 0)
    limit = (tokens // length - row_offset) // batch_rows
    if limit < 1:
        raise ValueError("token budget must fit at least one global batch")

    def persist():
        temporary = journal.with_suffix(".tmp")
        temporary.write_text(json.dumps(progress, indent=2, sort_keys=True))
        temporary.replace(journal)

    completed_sessions = completed_session_count(progress)

    def should_pause():
        stop_version = getattr(args, "stop_after_version", None)
        sessions = getattr(args, "max_sessions", None)
        version = progress.get("completed_version", 0)
        if stop_version is not None and version >= stop_version:
            print(f"Chain paused after archiving {kernel}/{version}", flush=True)
            return True
        if sessions is not None:
            if completed_sessions is None:
                raise ValueError("legacy chain has no completed-session count; verify its history "
                                 "and record completed_sessions before using --max-sessions")
            if completed_sessions >= sessions:
                print(f"Chain paused after archiving {kernel}/{version}", flush=True)
                return True
        return False

    while progress["completed_step"] < limit:
        previous = progress["completed_step"]
        if progress["pending_version"] is None:
            intent = progress.get("pending_submission")
            if intent is None and should_pause():
                return
            if previous == 0 and intent is None and not resume_dataset:
                saved = checkpoint_store(args).latest(args.checkpoint_run)
                if saved is not None:
                    raise ValueError("existing checkpoint run: reuse its workspace or choose a new --checkpoint-run")
            version, status, marker = latest_kernel(kernel)
            if intent and marker == intent["id"] and version > intent["previous_version"]:
                print(f"Recovered accepted Kaggle submission: {kernel}/{version} ({status})", flush=True)
                progress["pending_version"] = version
            else:
                if intent and version != intent["previous_version"]:
                    raise RuntimeError(f"{kernel}/{version} does not match the journaled submission")
                if intent and should_pause():
                    return
                last_completed = progress.get("completed_version")
                if last_completed is not None and version != last_completed:
                    raise RuntimeError(f"{kernel}/{version} is not the last archived kernel version")
                if status in ("QUEUED", "RUNNING"):
                    raise RuntimeError(f"{kernel}/{version} is already {status}; refusing to replace it")
                if intent is None:
                    intent = {"id": uuid4().hex, "previous_version": version}
                    progress["configuration"] = configuration
                    progress["pending_submission"] = intent
                    persist()
                initial_dataset = resume_dataset if last_completed is None else None
                progress["pending_version"] = push_next(
                    args, limit, previous, intent["id"], initial_dataset, data_revision=data_revision)
            progress.pop("pending_submission", None)
            persist()
        version = progress["pending_version"]
        ref = f"{kernel}/{version}"
        if getattr(args, "submit_only", False):
            status = subprocess.check_output(["kaggle", "kernels", "status", ref], text=True).strip()
            print(status, flush=True)
            if not any(f"KernelWorkerStatus.{state}" in status for state in ("QUEUED", "RUNNING")):
                raise RuntimeError(f"submission was not confirmed queued or running: {status}")
            return
        await_session(ref, args.workspace / f"version-{version}.log")
        progress["completed_step"] = archive(ref, args, previous, limit)
        progress["completed_version"] = version
        if completed_sessions is not None:
            completed_sessions += 1
            progress["completed_sessions"] = completed_sessions
        progress["pending_version"] = None
        persist()
    print(f"Token budget reached: {(progress['completed_step'] * batch_rows + row_offset) * length:,} tokens",
          flush=True)


def push_next(args, limit, previous, submission_id, resume_dataset=None, *, data_revision=None):
    arguments = ["--checkpoint-run", args.checkpoint_run, "--max-steps", str(limit),
                 "--max-seconds", str(args.session_seconds), "--checkpoint-seconds",
                 str(args.checkpoint_seconds), "--batch-per-device", str(args.batch_per_device),
                 "--log-every", str(args.log_every)]
    if not getattr(args, "resume_dataset", None):
        arguments += ["--warmup-steps", str(args.warmup_steps)]
    if getattr(args, "append_mounted_runs", False):
        arguments += ["--append-mounted-runs"]
    for name in args.run:
        arguments += ["--run", name]
    if data_revision is not None:
        arguments += ["--kaggle-data-revision", data_revision]
    options = {"submission_id": submission_id}
    if matched_arm := getattr(args, "matched_arm", None):
        arguments += ["--matched-arm", matched_arm, "--seed", "17"]
        options["matched_arm"] = matched_arm
    if data_kernels := getattr(args, "data_kernel", None):
        arguments += ["--matched-kernel-parts"]
        options["data_kernels"] = data_kernels
    if resume_dataset:
        options["resume_dataset"] = resume_dataset
    if getattr(args, "base_run", None):
        if getattr(args, "distill", False):
            options["distill"] = True
            arguments += ["--base-sha256", args.base_sha256]
        else:
            arguments += ["--sft"]
        arguments += ["--base-run", args.base_run, "--base-step", str(args.base_step)]
        if args.base_kernel and (not previous or not getattr(args, "distill", False)):
            options["base_kernel"] = args.base_kernel
    if getattr(args, "peak_lr", None) is not None:
        arguments += ["--peak-lr", str(args.peak_lr)]
    step = previous if previous or resume_dataset else None
    return push(args.backend, args.dataset_source, arguments, args.timeout, step, **options)


def main():
    parser = argparse.ArgumentParser(description="Chain fixed-slug Kaggle training sessions on this VM.")
    parser.add_argument("backend", choices=KERNELS)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--data-manifest", type=Path, help="Local manifest of the pinned mirrored corpus")
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--dataset-source", action="append")
    parser.add_argument("--data-kernel", action="append", help="Versioned matched CPU kernel output")
    parser.add_argument("--part-manifests", type=Path, help="Directory holding the verified matched part manifests")
    parser.add_argument("--checkpoint-run", required=True)
    parser.add_argument("--checkpoint-repo", default="Katsugachi/parth-ckpt")
    parser.add_argument("--checkpoint-branch", help="Existing HF branch for durable checkpoints")
    parser.add_argument("--session-seconds", type=int, default=31_200)
    parser.add_argument("--checkpoint-seconds", type=int, default=1800)
    parser.add_argument("--timeout", type=int, default=32_400)
    parser.add_argument("--batch-per-device", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--base-run", help="Start a separate weight-initialized chain from this checkpoint run")
    parser.add_argument("--base-step", type=int)
    parser.add_argument("--base-kernel", help="Completed kernel that provides the initial base checkpoint")
    parser.add_argument("--base-sha256", help="Required SHA-256 of the distillation base checkpoint")
    parser.add_argument("--distill", action="store_true", help="Continue next-token training instead of SFT")
    parser.add_argument("--matched-arm", choices=MATCHED_MODELS, help="Run a from-scratch matched architecture")
    parser.add_argument("--submit-only", action="store_true", help="Confirm a pending version once, then exit")
    parser.add_argument("--peak-lr", type=float)
    parser.add_argument("--resume-dataset", help="Private parth-checkpoint dataset for the first resumed session")
    parser.add_argument("--stop-after-version", type=int, help="Pause after archiving this Kaggle kernel version")
    parser.add_argument("--max-sessions", type=int, help="Pause after this many completed sessions in the workspace")
    parser.add_argument("--append-mounted-runs", action="store_true",
                        help="Allow appending pinned runs to an existing pretraining dataset")
    args = parser.parse_args()
    if (not 0 < args.session_seconds < args.timeout <= 32_400
            or min(args.checkpoint_seconds, args.batch_per_device, args.log_every) < 1
            or args.warmup_steps < 0):
        parser.error("invalid session limits, batch size or warmup")
    if bool(args.base_run) != (args.base_step is not None) or (args.base_step is not None and args.base_step < 1):
        parser.error("weight initialization needs both --base-run and positive --base-step")
    if args.distill and (args.backend not in DISTILL_KERNELS or not args.base_run or not args.base_sha256):
        parser.error("--distill requires TPU and --base-run, --base-step and --base-sha256")
    if args.matched_arm and (args.backend != "tpu" or args.base_run or args.resume_dataset
                             or args.append_mounted_runs or args.distill
                             or args.checkpoint_branch != MATCHED_KERNELS[args.matched_arm].split("/")[1]
                             or args.checkpoint_run != args.checkpoint_branch):
        parser.error("matched arms require scratch TPU training and their own arm-named HF branch and run")
    if bool(args.dataset_source) == bool(args.data_kernel):
        parser.error("use either dataset sources or matched CPU kernel outputs")
    if args.data_kernel:
        if (args.run != [RUN] or args.data_manifest or len(args.data_kernel) > len(BUILD_KERNELS)
                or (args.matched_arm and len(args.data_kernel) != len(BUILD_KERNELS))
                or not all(re.fullmatch(kernel + r"/[1-9][0-9]*", ref)
                           for kernel, ref in zip(BUILD_KERNELS, args.data_kernel))):
            parser.error("specify versioned matched CPU kernels in part order (all seven for scratch arms)")
        if not args.matched_arm and (args.backend != "tpu" or not args.resume_dataset or args.base_run
                                     or args.distill or args.append_mounted_runs
                                     or args.checkpoint_branch != MATCHED_CONTINUATION.split("/")[1]
                                     or args.checkpoint_run != args.checkpoint_branch):
            parser.error("matched continuation requires a TPU resume dataset and its dedicated checkpoint branch/run")
        args.dataset_source = []
    if args.part_manifests and not args.data_kernel:
        parser.error("--part-manifests requires --data-kernel")
    if args.data_manifest and not (args.distill or args.matched_arm):
        parser.error("--data-manifest requires --distill or --matched-arm")
    if ((args.distill or args.matched_arm or args.data_kernel) and not (args.data_manifest or args.part_manifests)
            and not (args.workspace / "chain.json").is_file()):
        parser.error("a new corpus-pinned chain requires --data-manifest for the mirrored corpus")
    if args.base_sha256 and not args.distill:
        parser.error("--base-sha256 requires --distill")
    if args.base_kernel and not args.base_run:
        parser.error("--base-kernel requires --base-run")
    if args.resume_dataset and (args.base_run or (not args.data_kernel
                                                 and args.resume_dataset.split("/")[-1] != "parth-checkpoint")):
        parser.error("--resume-dataset requires pretraining and a private dataset named parth-checkpoint "
                     "unless using matched continuation")
    if args.append_mounted_runs and (args.base_run or not (args.workspace / "chain.json").is_file()):
        parser.error("--append-mounted-runs requires an existing pretraining chain journal")
    if any(value is not None and value < 1 for value in (args.stop_after_version, args.max_sessions)):
        parser.error("chain pause limits must be positive")
    run(args)


if __name__ == "__main__":
    main()
