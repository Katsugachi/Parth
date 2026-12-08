import argparse
import base64
import io
import json
import re
import subprocess
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from parth.data.matched import PARTS, RUN, TOKENIZER_SHA

TOKENIZER_DATASET = "katsugachi/parth-l3-distill-3b-00"
BUILD_KERNELS = tuple(f"katsugachi/parth-matched-build-{index:02d}" for index in range(PARTS))


def push(part, build_sha):
    root = Path(__file__).resolve().parents[1]
    kernel = BUILD_KERNELS[part]
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        paths = [root / "scripts/build_distillation_data.py"]
        for directory in ("parth/train", "parth/data"):
            paths.extend(sorted((root / directory).glob("*.py")))
        for path in paths:
            archive.write(path, path.relative_to(root))
    payload = base64.b64encode(bundle.getvalue()).decode("ascii")
    code = f"""import base64
import hashlib
import io
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

tokenizers = sorted(Path('/kaggle/input').rglob('tokenizer.json'))
if len(tokenizers) != 1 or hashlib.sha256(tokenizers[0].read_bytes()).hexdigest() != {TOKENIZER_SHA!r}:
    raise RuntimeError('Expected the pinned Parth tokenizer in the private input')
subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', 'pyahocorasick==2.3.1',
                'huggingface-hub==0.36.0', 'tokenizers==0.22.2'], check=True)
with tempfile.TemporaryDirectory(prefix='parth-build-') as root:
    with zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as archive:
        archive.extractall(root)
    env = dict(os.environ, TOKENIZERS_PARALLELISM='true', RAYON_NUM_THREADS='4',
               OMP_NUM_THREADS='1', HF_XET_CHUNK_CACHE_SIZE_BYTES='0')
    subprocess.run([sys.executable, '-u', '-m', 'scripts.build_distillation_data', '--matched',
                    '--run', {RUN!r}, '--tokens', '10000000000', '--part', {str(part)!r},
                    '--build-sha', {build_sha!r}, '--tokenizer', str(tokenizers[0]),
                    '--output', '/kaggle/working/matched-part-{part:02d}'], cwd=root, env=env, check=True)
"""
    metadata = {
        "id": kernel, "title": f"Parth Matched Build {part:02d}", "code_file": "build_kernel.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
        "enable_tpu": False, "enable_internet": True, "dataset_sources": [TOKENIZER_DATASET],
        "competition_sources": [], "kernel_sources": [],
    }
    with TemporaryDirectory(prefix="parth-kaggle-build-") as directory:
        path = Path(directory)
        (path / "build_kernel.py").write_text(code)
        (path / "kernel-metadata.json").write_text(json.dumps(metadata))
        result = subprocess.check_output(
            ["kaggle", "kernels", "push", "--path", directory, "--timeout", "43200"], text=True)
    print(result, end="", flush=True)
    version = re.search(r"Kernel version (\d+) successfully pushed", result)
    if version is None or "could not be added" in result:
        raise RuntimeError(f"Kaggle did not accept all inputs for {kernel}")
    ref = f"{kernel}/{version[1]}"
    status = subprocess.check_output(["kaggle", "kernels", "status", ref], text=True).strip()
    print(status, flush=True)
    if not re.search(r"KernelWorkerStatus\.(QUEUED|RUNNING)\b", status):
        raise RuntimeError(f"{ref} was not confirmed queued or running")
    return ref


def main():
    parser = argparse.ArgumentParser(description="Submit private CPU matched-data build kernels.")
    parser.add_argument("--part", type=int, choices=range(PARTS), action="append")
    args = parser.parse_args()
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        parser.error("commit all code before submitting")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    refs = [push(part, revision) for part in (args.part or range(PARTS))]
    print("Confirmed:", " ".join(refs), flush=True)


if __name__ == "__main__":
    main()
