#!/usr/bin/env python3
import argparse
import base64
import io
import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

KERNELS = {"cuda": "katsugachi/parth-t4-pretrain-pilot", "tpu": "katsugachi/parth-pretrain-tpu"}
SFT_KERNELS = {"cuda": "katsugachi/parth-sft-t4", "tpu": "katsugachi/parth-sft-tpu"}
DISTILL_KERNELS = {"tpu": "katsugachi/parth-distill-tpu"}
MATCHED_KERNELS = {"a": "katsugachi/parth-matched-10b-a", "b": "katsugachi/parth-matched-10b-b"}
MATCHED_CONTINUATION = "katsugachi/parth-tpu-continue"
SUBMISSION_PREFIX = "# parth-submission: "


def push(backend, datasets, trainer_args, timeout=32400, previous_step=None, *, submission_id=None,
         base_kernel=None, resume_dataset=None, distill=False, matched_arm=None, data_kernels=()):
    sft = "--sft" in trainer_args
    if (sft or distill) and previous_step is None and not base_kernel:
        stage = "distillation" if distill else "SFT"
        raise ValueError(f"--base-kernel is required for the first {stage} session")
    if resume_dataset and (sft or distill or previous_step is None or base_kernel):
        raise ValueError("a resume dataset requires a pretraining resume step and no base kernel")
    if matched_arm and (backend != "tpu" or sft or distill or base_kernel or resume_dataset):
        raise ValueError("matched arms require scratch TPU chains")
    continuation = bool(data_kernels and not matched_arm)
    if continuation and (backend != "tpu" or sft or distill or base_kernel or previous_step is None):
        raise ValueError("a matched continuation requires a TPU pretraining checkpoint")
    if data_kernels and datasets:
        raise ValueError("matched data kernel outputs replace dataset sources")
    kernel = (MATCHED_CONTINUATION if continuation else MATCHED_KERNELS[matched_arm] if matched_arm else
              (DISTILL_KERNELS if distill else SFT_KERNELS if sft else KERNELS)[backend])
    root = Path(__file__).resolve().parents[1]
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for directory in ("parth/train", "parth/data"):
            for path in sorted((root / directory).glob("*.py")):
                archive.write(path, path.relative_to(root))
    payload = base64.b64encode(bundle.getvalue()).decode("ascii")
    arguments = [backend, *trainer_args,
                 "--mounted-data", "/kaggle/input",
                 "--local-checkpoints", "/kaggle/working/parth-checkpoint"]
    if previous_step is not None:
        arguments += ["--kaggle-resume-step", str(previous_step)]
    if continuation and resume_dataset:
        arguments += ["--kaggle-checkpoint-input", resume_dataset.split("/")[-1]]
    code = f"""import base64
import io
import subprocess
import sys
import tempfile
import zipfile

with tempfile.TemporaryDirectory(prefix='parth-code-') as root:
    with zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as archive:
        archive.extractall(root)
    subprocess.run([sys.executable, '-u', '-m', 'parth.train.pretrain', *{arguments!r}], cwd=root, check=True)
"""
    if submission_id is not None:
        code = f"{SUBMISSION_PREFIX}{submission_id}\n{code}"
    checkpoint_kernels = ([kernel] if previous_step is not None and not resume_dataset else
                          [base_kernel] if base_kernel else [])
    metadata = {
        "id": kernel, "title": kernel.split("/")[1].replace("-", " ").title(),
        "code_file": "train_kernel.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": backend == "cuda", "enable_tpu": backend == "tpu",
        "enable_internet": False, "dataset_sources": [*datasets, resume_dataset] if resume_dataset else datasets,
        "competition_sources": [],
        "kernel_sources": [*data_kernels, *checkpoint_kernels],
    }
    accelerator = "TpuV5E8" if backend == "tpu" else "NvidiaTeslaT4"
    with tempfile.TemporaryDirectory(prefix="parth-kaggle-train-") as path:
        directory = Path(path)
        (directory / "train_kernel.py").write_text(code, encoding="utf-8")
        (directory / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        output = subprocess.check_output(["kaggle", "kernels", "push", "--path", path, "--accelerator",
                                          accelerator, "--timeout", str(timeout)], text=True)
        print(output, end="", flush=True)
        match = re.search(r"Kernel version (\d+) successfully pushed", output)
        if not match or "could not be added" in output:
            raise RuntimeError("Kaggle did not accept the kernel and all of its inputs")
        return int(match[1])


def main():
    parser = argparse.ArgumentParser(description="Submit a secret-free Parth training kernel.")
    parser.add_argument("--dataset-source", action="append", required=True)
    parser.add_argument("--previous-step", type=int)
    parser.add_argument("--base-kernel", help="Mount this completed kernel for the first SFT session")
    parser.add_argument("--timeout", type=int, default=32400)
    parser.add_argument("backend", choices=KERNELS)
    parser.add_argument("trainer_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not 1 <= args.timeout <= 32400 or (args.previous_step is not None and args.previous_step < 1):
        parser.error("invalid timeout or previous step")
    if args.base_kernel and ("--sft" not in args.trainer_args or args.previous_step is not None):
        parser.error("--base-kernel is only for the initial SFT session")
    try:
        push(args.backend, args.dataset_source, args.trainer_args, args.timeout, args.previous_step,
             base_kernel=args.base_kernel)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
