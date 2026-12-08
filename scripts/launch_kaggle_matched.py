import argparse
import re
import subprocess
import sys
from pathlib import Path

from parth.data.matched import RUN, verify_manifests
from scripts.push_kaggle_matched_data import BUILD_KERNELS


def main():
    parser = argparse.ArgumentParser(description="Pin completed CPU build outputs and launch matched TPU arms.")
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--arm", choices=("a", "b"), action="append")
    parser.add_argument("--continue-arm", action="store_true", help="Archive and resume one TPU arm to its budget")
    parser.add_argument("ref", nargs=len(BUILD_KERNELS), help="Versioned CPU kernel references in part order")
    args = parser.parse_args()
    if not all(re.fullmatch(kernel + r"/[1-9][0-9]*", ref)
               for kernel, ref in zip(BUILD_KERNELS, args.ref, strict=True)):
        parser.error("give the seven versioned CPU kernel references in part order")
    if args.continue_arm:
        if len(args.arm or []) != 1:
            parser.error("--continue-arm requires exactly one --arm")
        journal = args.workspace / args.arm[0] / "chain.json"
        if not journal.is_file():
            parser.error(f"--continue-arm requires the existing arm journal: {journal}")
    manifests = args.workspace / "parts"
    for index, ref in enumerate(args.ref):
        directory = manifests / f"{index:02d}-v{ref.rsplit('/', 1)[1]}"
        directory.mkdir(parents=True, exist_ok=True)
        subprocess.run(["kaggle", "kernels", "output", ref, "-p", str(directory),
                        "--file-pattern", rf"(^|/)matched-part-{index:02d}/manifest\.json$", "--page-size", "200"],
                       check=True)
    paths = [path for index, ref in enumerate(args.ref)
             for path in (manifests / f"{index:02d}-v{ref.rsplit('/', 1)[1]}").rglob("manifest.json")]
    parts, revision = verify_manifests(paths)
    print(f"Verified {len(parts)} parts; mounted corpus revision {revision}", flush=True)
    pin = args.workspace / f"pin-{revision}"
    pin.mkdir(exist_ok=True)
    for index, (path, _) in enumerate(parts):
        destination = pin / f"{index:02d}"
        destination.mkdir(exist_ok=True)
        (destination / "manifest.json").write_bytes(path.read_bytes())
    for arm in args.arm or ("a", "b"):
        branch = f"parth-matched-10b-{arm}"
        command = [sys.executable, "-u", "-m", "scripts.chain_kaggle_pretrain", "tpu",
                   "--workspace", str(args.workspace / arm), "--matched-arm", arm, "--run", RUN,
                   "--tokens", "10000000000", "--checkpoint-run", branch, "--checkpoint-branch", branch,
                   "--peak-lr", "3e-4", "--warmup-steps", "100", "--log-every", "5000",
                   "--part-manifests", str(pin)]
        for ref in args.ref:
            command.extend(("--data-kernel", ref))
        if not args.continue_arm:
            command.append("--submit-only")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
