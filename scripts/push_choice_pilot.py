"""Prepare private, filtered inputs on CPU, then compare two pilot arms in one Kaggle session.

python -m scripts.push_choice_pilot prepare runs/choice-base
python -m scripts.push_choice_pilot upload runs/choice-base --dataset OWNER/NEW-SLUG
python -m scripts.push_choice_pilot launch runs/choice-base --dataset OWNER/NEW-SLUG --kernel OWNER/NEW-KERNEL
"""

import argparse
import hashlib
import inspect
import json
import subprocess
import tempfile
from pathlib import Path


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_inputs(directory, count, reuse_base=None):
    from transformers import AutoTokenizer

    from scripts.train_choice_pilot import export_base, prepare

    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
        stage = Path(temp) / "base"
        if reuse_base:
            verify(reuse_base, fingerprint(reuse_base / "checksums.json"))
            stage.mkdir()
        else:
            export_base(stage)
        tokenizer = AutoTokenizer.from_pretrained(reuse_base or stage, local_files_only=True)
        train, dev, inventory = prepare(tokenizer, count, 17)
        if reuse_base:
            previous = json.loads((reuse_base / "choices.json").read_text())
            if json.loads(json.dumps(dev)) != previous["dev"]:
                raise ValueError("Expanded data changed the held-out examples")
        (stage / "choices.json").write_text(json.dumps({"train": train, "dev": dev, "excluded": inventory}))
        checksums = {path.name: fingerprint(path) for path in stage.iterdir()}
        (stage / "checksums.json").write_text(json.dumps(checksums, sort_keys=True))
        stage.rename(directory)


def run_pair(base, output, device="cuda"):
    from concurrent.futures import ThreadPoolExecutor

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from scripts.train_choice_pilot import fit, validate

    data = json.loads((base / "choices.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    report = {
        "inputs": fingerprint(base / "checksums.json"),
        "train_count": len(data["train"]),
        "lr": 5e-6,
        "batch_size": 8,
        "seed": 17,
    }
    torch.manual_seed(report["seed"])
    devices = ["cuda:0", "cuda:1"] if device == "cuda" and torch.cuda.device_count() >= 2 else [device]

    def train_arm(objective, target, model):
        if target.startswith("cuda"):
            torch.cuda.set_device(torch.device(target) if ":" in target else 0)
        model.to(target)
        if objective == "ce":
            print("base", flush=True)
            report["base"] = validate(model, data["dev"], report["batch_size"])
        print(objective, target, flush=True)
        fit(model, data["train"], objective, report["lr"], report["batch_size"])
        report[objective] = validate(model, data["dev"], report["batch_size"])
        model.save_pretrained(output / objective)
        tokenizer.save_pretrained(output / objective)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        jobs = []
        for arm, target in (("ce", devices[0]), ("rank", devices[-1])):
            model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, dtype=torch.float32)
            jobs.append(pool.submit(train_arm, arm, target, model))
        for job in jobs:
            job.result()
    (output / "paired.json").write_text(json.dumps(report))


def verify(directory, expected):
    pointer = directory / "checksums.json"
    if fingerprint(pointer) != expected:
        raise ValueError("Unexpected input manifest")
    files = json.loads(pointer.read_text())
    for name, digest in files.items():
        if Path(name).name != name or fingerprint(directory / name) != digest:
            raise ValueError(f"Invalid pilot input {name}")
    return files


def launch(directory, dataset, kernel):
    digest = fingerprint(directory / "checksums.json")
    verify(directory, digest)
    worker = "import hashlib, json, subprocess\nfrom pathlib import Path\n"
    worker += "\n".join(inspect.getsource(fn) for fn in (fingerprint, verify, run_pair))
    trainer = Path(__file__).with_name("train_choice_pilot.py").read_text()
    worker += f"""
import sys
root = Path('/tmp/choice-pilot')
(root / 'scripts').mkdir(parents=True, exist_ok=True)
(root / 'scripts/__init__.py').touch()
(root / 'scripts/train_choice_pilot.py').write_text({trainer!r})
sys.path.insert(0, str(root))
pointer, = Path('/kaggle/input').rglob('checksums.json')
verify(pointer.parent, {digest!r})
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.57.6',
                'tokenizers==0.22.2', 'huggingface-hub==0.36.0'], check=True)
run_pair(pointer.parent, Path('/kaggle/working'))
"""
    compile(worker, "pilot.py", "exec")
    meta = {
        "id": kernel,
        "title": kernel.split("/")[1].replace("-", " ").title(),
        "code_file": "pilot.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [dataset],
        "competition_sources": [],
        "kernel_sources": [],
    }
    with tempfile.TemporaryDirectory() as temp:
        (Path(temp) / "pilot.py").write_text(worker)
        (Path(temp) / "kernel-metadata.json").write_text(json.dumps(meta))
        subprocess.run(
            ["kaggle", "kernels", "push", "-p", temp, "--accelerator", "NvidiaTeslaT4"], check=True
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "upload", "launch"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dataset")
    parser.add_argument("--kernel")
    parser.add_argument("--per-task", type=int, default=768)
    parser.add_argument("--reuse-base", type=Path, help="Prepare only choices and check the original holdout")
    args = parser.parse_args()
    if args.action == "prepare":
        if args.directory.exists() or args.per_task < 100:
            parser.error("Supply a new directory and at least 100 examples per task")
        prepare_inputs(args.directory, args.per_task, args.reuse_base)
        return
    if not args.dataset or args.dataset.count("/") != 1:
        parser.error("Supply --dataset OWNER/SLUG")
    if args.action == "launch":
        if not args.kernel or args.kernel.count("/") != 1:
            parser.error("Supply --kernel OWNER/SLUG")
        launch(args.directory, args.dataset, args.kernel)
        return
    import os

    directory = args.directory
    files = verify(directory, fingerprint(directory / "checksums.json"))
    with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
        for name in [*files, "checksums.json"]:
            os.link(directory / name, Path(temp) / name)
        metadata = {
            "id": args.dataset,
            "title": args.dataset.split("/")[1].replace("-", " ").title(),
            "licenses": [{"name": "other"}],
        }
        (Path(temp) / "dataset-metadata.json").write_text(json.dumps(metadata))
        subprocess.run(["kaggle", "datasets", "create", "-p", temp, "--keep-tabular"], check=True)


if __name__ == "__main__":
    main()
