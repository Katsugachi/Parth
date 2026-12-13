"""Launch one private Kaggle v5e-8 reasoning pass on prefiltered inputs."""

import argparse
import base64
import io
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path

from scripts.push_choice_pilot import fingerprint, verify


def worker(directory):
    digest = fingerprint(directory / "checksums.json")
    verify(directory, digest)
    root = Path(__file__).resolve().parents[1]
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for folder in ("parth/train", "parth/data"):
            for path in sorted((root / folder).glob("*.py")):
                archive.write(path, path.relative_to(root))
        archive.write(root / "scripts/train_reasoning_tpu.py", "scripts/train_reasoning_tpu.py")
    payload = base64.b64encode(bundle.getvalue()).decode("ascii")
    return f"""import base64, hashlib, io, json, subprocess, sys, tempfile, zipfile
from pathlib import Path

metadata, = Path('/kaggle/input').rglob('reasoning.json')
folder = metadata.parent
checks = (folder / 'checksums.json').read_bytes()
if hashlib.sha256(checks).hexdigest() != {digest!r}:
    raise ValueError('Unexpected data manifest')
for name, digest in json.loads(checks).items():
    if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
        raise ValueError(name)
with tempfile.TemporaryDirectory() as code:
    with zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as archive:
        archive.extractall(code)
    subprocess.run([sys.executable,'-u','-m','scripts.train_reasoning_tpu'],cwd=code,check=True)
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel")
    parser.add_argument("base_dataset")
    parser.add_argument("reasoning_dataset")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    code = worker(args.directory)
    compile(code, "reasoning.py", "exec")
    meta = {
        "id": args.kernel,
        "title": args.kernel.split("/")[1].replace("-", " ").title(),
        "code_file": "reasoning.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": True,
        "enable_internet": False,
        "dataset_sources": [args.base_dataset, args.reasoning_dataset],
        "competition_sources": [],
        "kernel_sources": [],
    }
    with tempfile.TemporaryDirectory() as temp:
        (Path(temp) / "reasoning.py").write_text(code)
        (Path(temp) / "kernel-metadata.json").write_text(json.dumps(meta))
        subprocess.run(
            ["kaggle", "kernels", "push", "-p", temp, "--accelerator", "TpuV5E8", "--timeout", "1800"],
            check=True,
        )
