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
    parser = argparse.ArgumentParser(description="Push an Open SLM eval as a private Kaggle T4 kernel.")
    parser.add_argument("kernel", help="Kaggle owner/kernel-slug")
    parser.add_argument("checkpoint", help="Public Hugging Face checkpoint ID")
    parser.add_argument("--checkpoint-dataset", action="store_true",
                        help="Mount CHECKPOINT (owner/dataset) as a private HF-format Kaggle dataset")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if args.kernel.count("/") != 1 or not all(args.kernel.split("/")):
        parser.error("kernel must be owner/kernel-slug")
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch size and limit must be positive")

    root = Path(__file__).resolve().parents[1]
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        paths = [root / "requirements-eval.txt", root / "scripts/run_leaderboard_eval.py"]
        paths += sorted((root / "parth/eval").glob("*.py"))
        for path in paths:
            archive.write(path, path.relative_to(root))
    payload = base64.b64encode(bundle.getvalue()).decode("ascii")
    eval_args = [args.checkpoint, "--device", "cuda", "--batch-size", str(args.batch_size),
                 "--output-dir", "/kaggle/working/eval-results"]
    if args.limit is not None:
        eval_args += ["--limit", str(args.limit)]
    if args.trust_remote_code:
        eval_args.append("--trust-remote-code")

    code = f"""import base64
import io
import subprocess
import sys
import zipfile
from pathlib import Path

root = Path('/tmp/parth-eval')
with zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as archive:
    archive.extractall(root)
subprocess.run(['nvidia-smi'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', str(root / 'requirements-eval.txt')], check=True)
eval_args = {eval_args!r}
if {args.checkpoint_dataset!r}:
    slug = eval_args[0].rsplit('/', 1)[-1]
    matches = [p.parent for p in Path('/kaggle/input').rglob('config.json')
               if p.parent.name == slug and (p.parent / 'model.safetensors').is_file()]
    if len(matches) != 1:
        raise RuntimeError(f'Expected one mounted HF checkpoint for {{slug}}, found {{len(matches)}}')
    eval_args[0] = str(matches[0])
subprocess.run([sys.executable, '-u', str(root / 'scripts/run_leaderboard_eval.py'), *eval_args], check=True)
"""
    metadata = {
        "id": args.kernel, "title": args.kernel.split("/")[1].replace("-", " ").title(),
        "code_file": "eval_kernel.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [args.checkpoint] if args.checkpoint_dataset else [],
        "competition_sources": [], "kernel_sources": [],
    }
    with tempfile.TemporaryDirectory(prefix="parth-kaggle-eval-") as path:
        directory = Path(path)
        (directory / "eval_kernel.py").write_text(code, encoding="utf-8")
        (directory / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        subprocess.run(["kaggle", "kernels", "push", "--path", path, "--accelerator", "NvidiaTeslaT4"], check=True)


if __name__ == "__main__":
    main()
