#!/usr/bin/env python3
import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Queue a private Kaggle training throughput benchmark.")
    parser.add_argument("kernel", help="Kaggle owner/kernel-slug")
    parser.add_argument("backend", choices=("tpu", "cuda"))
    parser.add_argument("--batch-per-device", type=int, default=1)
    parser.add_argument("--seconds", type=int, help="Measurement time after initialization and warmup")
    args = parser.parse_args()
    if args.kernel.count("/") != 1 or not all(args.kernel.split("/")):
        parser.error("kernel must be owner/kernel-slug")
    if args.seconds is None:
        args.seconds = 90 if args.backend == "tpu" else 210
    timeout = 540 if args.backend == "tpu" else 300
    if args.batch_per_device < 1 or not 0 < args.seconds <= timeout - 60:
        parser.error(f"batch size must be positive and measurement time must be between 1 and {timeout - 60}")

    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="parth-throughput-") as path:
        directory = Path(path)
        source = (root / "parth/train/throughput.py").read_text(encoding="utf-8")
        entry = 'if __name__ == "__main__":\n    main()'
        kernel_args = [args.backend, "--seconds", str(args.seconds),
                       "--batch-per-device", str(args.batch_per_device),
                       "--output", "/kaggle/working/throughput.json"]
        source = source.replace(entry, f'{entry.splitlines()[0]}\n    main({kernel_args!r})')
        (directory / "throughput.py").write_text(source, encoding="utf-8")
        accelerator = "TpuV5E8" if args.backend == "tpu" else "NvidiaTeslaT4"
        metadata = {
            "id": args.kernel, "title": args.kernel.split("/")[1].replace("-", " ").title(),
            "code_file": "throughput.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": args.backend == "cuda", "enable_tpu": args.backend == "tpu",
            "enable_internet": False,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
        }
        (directory / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        result = subprocess.run(["kaggle", "kernels", "push", "--path", path, "--accelerator", accelerator,
                                 "--timeout", str(timeout)], check=True, stdout=subprocess.PIPE, text=True)
        print(result.stdout, end="")
        if "successfully pushed." not in result.stdout:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
