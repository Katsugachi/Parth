#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from parth.data.hub import RemoteRun, parse_manifest
from parth.data.shards import read_shard

REPO = "Katsugachi/parth-pretrain-tokens"
PILOT_REVISION = "28b760ea9eeeaa651becc56679b5ca8df45713ae"
SHARDS_PER_DATASET = 48


def mirror(run, revision, root, owner, source=None):
    manifest = parse_manifest(source / "manifest.json") if source else None
    remote = None if source else RemoteRun(REPO, run, revision)
    if remote:
        manifest = remote.manifest
    ids = []
    for group, offset in enumerate(range(0, len(manifest["shards"]), SHARDS_PER_DATASET)):
        end = min(offset + SHARDS_PER_DATASET, len(manifest["shards"]))
        slug = f"{owner}/parth-{run}-{group:02d}"
        ids.append(slug)
        receipt = root / (slug.split("/")[1] + ".done")
        if receipt.exists():
            if receipt.read_text().strip() != revision:
                raise ValueError(f"refusing to replace the pinned Kaggle mirror {slug}")
            continue
        with TemporaryDirectory(dir=root) as directory:
            stage = Path(directory)
            meta = dict(manifest, kaggle_mirror={"run": run, "revision": revision, "start": offset, "end": end})
            (stage / "manifest.json").write_text(json.dumps(meta))
            for name in ["tokenizer.json", *(x["file"] for x in manifest["shards"][offset:end])]:
                file = source / name if source else remote.download(name, directory=stage)
                if file.parent != stage:
                    os.link(file, stage / name)
                    if not source:
                        file.unlink()
            if remote:
                remote.load_tokenizer()
            for entry in manifest["shards"][offset:end]:
                read_shard(stage / entry["file"], entry, manifest["sequence_length"],
                           manifest["tokenizer"]["vocab_size"], manifest.get("objective"))
            (stage / "dataset-metadata.json").write_text(json.dumps({
                "id": slug, "title": "Parth " + slug.split("/")[1][6:].replace("-", " ").title(),
                "licenses": [{"name": "other"}],
            }))
            subprocess.run(["kaggle", "datasets", "create", "-p", directory, "--keep-tabular", "--quiet"], check=True)
        for _ in range(20):
            result = subprocess.run(["kaggle", "datasets", "status", slug], capture_output=True, text=True)
            status = (result.stdout + result.stderr).strip()
            if "ready" in status.lower():
                break
            if not any(word in status.lower() for word in ("pending", "processing", "creating", "403 client error")):
                raise RuntimeError(f"{slug}: {status}")
            time.sleep(30)
        else:
            raise RuntimeError(f"{slug} did not become ready: {status}")
        receipt.write_text(revision + "\n")
        print(f"Mirrored {slug}: shards {offset}..{end - 1}, source revision {revision}", flush=True)
    return ids


def main():
    parser = argparse.ArgumentParser(description="Mirror pinned Parth token runs as private Kaggle datasets.")
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--run")
    parser.add_argument("--revision")
    parser.add_argument("--source", type=Path, help="Local packed dataset to mirror with --run")
    parser.add_argument("--parts", type=Path)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--owner", default="katsugachi")
    args = parser.parse_args()
    args.workspace.mkdir(parents=True, exist_ok=True)
    if args.run:
        if not args.revision or args.pilot or args.parts:
            parser.error("--run needs a pinned --revision and cannot be combined with --pilot or --parts")
        if args.source:
            pinned = parse_manifest(args.source / "manifest.json").get("kaggle_mirror", {})
            if (pinned.get("run"), pinned.get("revision")) != (args.run, args.revision):
                parser.error("--source manifest must match the requested run and revision")
        mirror(args.run, args.revision, args.workspace, args.owner, args.source)
        return
    if not args.pilot or args.revision or args.source:
        parser.error("provide --pilot or --run with --revision")
    mirror("pilot-1b", PILOT_REVISION, args.workspace, args.owner, args.pilot)
    if args.parts:
        for part in range(6):
            run = f"main-30b-part-{part:02d}"
            receipt = args.parts / f"{run}.json"
            while not receipt.exists():
                time.sleep(60)
            mirror(run, json.loads(receipt.read_text())["published_revision"], args.workspace, args.owner)


if __name__ == "__main__":
    main()
