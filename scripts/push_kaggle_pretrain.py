#!/usr/bin/env python3
import argparse
import base64
import io
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Submit the Parth trainer to a private Kaggle kernel.")
    parser.add_argument("--timeout", type=int, default=32400)
    parser.add_argument("--interrupt-after-checkpoint", action="store_true")
    parser.add_argument("kernel")
    parser.add_argument("backend", choices=("tpu", "cuda"))
    parser.add_argument("trainer_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.kernel.count("/") != 1 or not all(args.kernel.split("/")):
        parser.error("kernel must be owner/kernel-slug")
    if not 1 <= args.timeout <= 32400:
        parser.error("timeout must be between 1 and 32400 seconds")

    root = Path(__file__).resolve().parents[1]
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        paths = [root / "requirements-train.txt"]
        for directory in ("parth/train", "parth/data"):
            paths.extend(sorted((root / directory).glob("*.py")))
        for path in paths:
            archive.write(path, path.relative_to(root))
    payload = base64.b64encode(bundle.getvalue()).decode("ascii")
    trainer_args = [args.backend, *args.trainer_args]
    code = f"""import base64
import io
import os
import signal
import subprocess
import sys
import zipfile
from pathlib import Path

if not os.environ.get('HF_TOKEN'):
    from kaggle_secrets import UserSecretsClient

    try:
        os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        raise SystemExit('Attach the Kaggle HF_TOKEN secret (HF data read and checkpoint write access) to this kernel.')

root = Path('/kaggle/working/parth-trainer')
with zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as archive:
    archive.extractall(root)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', str(root / 'requirements-train.txt')], check=True)
with subprocess.Popen(
    [sys.executable, '-u', '-m', 'parth.train.pretrain', *{trainer_args!r}],
    cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
) as trainer:
    for line in trainer.stdout:
        print(line, end='', flush=True)
        if {args.interrupt_after_checkpoint!r} and line.startswith('CHECKPOINT '):
            os.killpg(trainer.pid, signal.SIGKILL)
            trainer.wait()
            print('INTERRUPTED after verified remote commit', flush=True)
            raise SystemExit(137)
    raise SystemExit(trainer.wait())
"""
    metadata = {
        "id": args.kernel, "title": args.kernel.split("/")[1].replace("-", " ").title(),
        "code_file": "train_kernel.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": args.backend == "cuda", "enable_tpu": args.backend == "tpu",
        "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
    }
    accelerator = "TpuV5E8" if args.backend == "tpu" else "NvidiaTeslaT4"
    with tempfile.TemporaryDirectory(prefix="parth-kaggle-train-") as path:
        directory = Path(path)
        (directory / "train_kernel.py").write_text(code, encoding="utf-8")
        (directory / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        result = subprocess.run(["kaggle", "kernels", "push", "--path", path, "--accelerator", accelerator,
                                 "--timeout", str(args.timeout)], check=True, capture_output=True, text=True)
        print(result.stdout, end="")
        if "successfully pushed." not in result.stdout:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
