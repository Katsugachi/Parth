#!/usr/bin/env python3
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Build and publish token runs one part at a time.")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--repo", default="Katsugachi/parth-pretrain-tokens")
    parser.add_argument("--run", default="main-30b")
    parser.add_argument("--tokens", type=int, default=30_000_000_000)
    parser.add_argument("--parts", type=int, default=6)
    parser.add_argument("--seed", type=int, default=83)
    args = parser.parse_args()
    sequences, remainder = divmod(args.tokens // 2048, args.parts) if args.parts > 0 else (0, 0)
    if sequences < 1:
        parser.error("each part needs at least one 2,048-token sequence")
    pilot = json.loads((args.pilot / "manifest.json").read_text())
    if args.seed == pilot["seed"]:
        parser.error("use a different seed from the reserved pilot")
    args.workspace.mkdir(parents=True, exist_ok=True)
    pipeline = [sys.executable, "-u", "-m", "parth.data.pipeline"]
    for part in range(args.parts):
        name = f"{args.run}-part-{part:02d}"
        output = args.workspace / name
        receipt = args.workspace / f"{name}.json"
        if receipt.exists():
            continue
        tokens = (sequences + (part < remainder)) * 2048
        if not (output / "manifest.json").exists():
            subprocess.run([*pipeline, "build", "--output", str(output), "--tokens", str(tokens),
                            "--seed", str(args.seed), "--parts", str(args.parts), "--part", str(part),
                            "--tokenizer", str(args.pilot / "tokenizer.json"),
                            "--exclude-packed-run", str(args.pilot)], check=True)
        manifest = json.loads((output / "manifest.json").read_text())
        if (manifest["total_tokens"], manifest["seed"], manifest["parts"], manifest["part"]) != (
            tokens, args.seed, args.parts, part
        ):
            raise ValueError(f"{output} does not match the part plan")
        reserved = {source["name"]: set(source["files_opened"]) for source in pilot["sources"]}
        if any(reserved.get(source["name"], set()).intersection(source["files_opened"])
               for source in manifest["sources"]):
            raise ValueError(f"{output} overlaps the pilot source files")
        result = subprocess.run([*pipeline, "publish", "--output", str(output), "--repo", args.repo,
                                 "--run", name], check=True, stdout=subprocess.PIPE, text=True)
        print(result.stdout, end="", flush=True)
        manifest["published_revision"] = result.stdout.split()[-1]
        temporary = receipt.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.replace(receipt)
        shutil.rmtree(output)


if __name__ == "__main__":
    main()
