import json
from bisect import bisect_right
from itertools import accumulate

import numpy as np

from parth.data.manifest import parse_manifest
from parth.data.matched import RUN, manifest_revision, verify_manifests
from parth.data.shards import read_shard, sha256_file

from .chat import SFT


def resolve_runs(repo, names, revision):
    from parth.data.hub import RemoteRun

    runs = []
    for name in names:
        run = RemoteRun(repo, name, revision[name] if isinstance(revision, dict) else revision)
        if not isinstance(revision, dict):
            revision = run.revision
        runs.append(run)
    return runs, revision, run_signature(runs)


def run_signature(runs):
    first = runs[0].manifest
    signature = (first["sequence_length"], first["tokenizer"]["sha256"], first["tokenizer"]["vocab_size"])
    for run in runs:
        manifest = run.manifest
        if (manifest["sequence_length"], manifest["tokenizer"]["sha256"],
            manifest["tokenizer"]["vocab_size"]) != signature or manifest.get("objective") != first.get("objective"):
            raise ValueError("runs must use the same tokenizer, sequence length and objective")
    return signature


class MountedRun:
    def __init__(self, name, pieces):
        if not pieces:
            raise ValueError(f"no Kaggle dataset pieces mounted for {name}")
        self.paths = {}
        self.manifest = self.revision = None
        for path in pieces:
            manifest = parse_manifest(path)
            mirror = manifest.pop("kaggle_mirror")
            if self.manifest is None:
                self.manifest, self.revision = manifest, mirror["revision"]
            if manifest != self.manifest or mirror["revision"] != self.revision:
                raise ValueError(f"inconsistent mounted manifests for {name}")
            start, end = mirror["start"], mirror["end"]
            if not 0 <= start < end <= len(manifest["shards"]):
                raise ValueError(f"invalid Kaggle shard range for {name}")
            for index in range(start, end):
                if index in self.paths:
                    raise ValueError(f"duplicate mounted shard {index} for {name}")
                shard = path.parent / manifest["shards"][index]["file"]
                if not shard.is_file():
                    raise ValueError(f"missing mounted shard {shard}")
                self.paths[index] = shard
        if len(self.paths) != len(self.manifest["shards"]):
            raise ValueError(f"incomplete Kaggle dataset for {name}")

    def load_shard(self, index, directory):
        return read_shard(self.paths[index], self.manifest["shards"][index], self.manifest["sequence_length"],
                          self.manifest["tokenizer"]["vocab_size"], self.manifest.get("objective"))


def resolve_mounted(root, names):
    pieces = {name: [] for name in names}
    for path in root.rglob("manifest.json"):
        mirror = json.loads(path.read_text()).get("kaggle_mirror")
        if mirror and mirror["run"] in pieces:
            pieces[mirror["run"]].append(path)
    runs = [MountedRun(name, pieces[name]) for name in names]
    return runs, {name: run.revision for name, run in zip(names, runs)}, run_signature(runs)


class MatchedKernelRun(MountedRun):
    def __init__(self, root, *, allow_prefix=False):
        paths = [path for path in root.rglob("manifest.json") if path.parent.name.startswith("matched-part-")]
        parts, self.revision = verify_manifests(paths, allow_prefix=allow_prefix)
        self.part_count = len(parts)
        self.prefix_rows = {}
        if allow_prefix:
            rows = 0
            for i, (_, manifest) in enumerate(parts, 1):
                rows += manifest["total_tokens"] // manifest["sequence_length"]
                self.prefix_rows[manifest_revision(parts[:i])] = rows
        self.manifest = dict(parts[0][1], total_tokens=sum(m["total_tokens"] for _, m in parts), shards=[])
        self.paths = {}
        for path, manifest in parts:
            meta = manifest["tokenizer"]
            if sha256_file(path.parent / meta["file"]) != meta["sha256"]:
                raise ValueError(f"matched tokenizer checksum differs: {path}")
            for entry in manifest["shards"]:
                file = path.parent / entry["file"]
                if file.stat().st_size != entry["bytes"]:
                    raise ValueError(f"matched shard size differs: {file}")
                self.paths[len(self.paths)] = file
                self.manifest["shards"].append(entry)


def resolve_matched_kernels(root, *, allow_prefix=False):
    run = MatchedKernelRun(root, allow_prefix=allow_prefix)
    return [run], {RUN: run.revision}, run_signature([run])


class Batches:
    def __init__(self, runs, directory):
        self.directory = directory
        self.objective = runs[0].manifest.get("objective")
        self.table = [(run, index, entry["sequences"]) for run in runs
                      for index, entry in enumerate(run.manifest["shards"])]
        self.ends = list(accumulate(rows for _, _, rows in self.table))
        self.cached = (-1, None)

    @property
    def rows(self):
        return self.ends[-1]

    def batch(self, row, count):
        if row < 0 or count < 1 or row + count > self.rows:
            raise ValueError("batch is outside the data stream")
        pieces = []
        while count:
            index = bisect_right(self.ends, row)
            run, shard, _ = self.table[index]
            if self.cached[0] != index:
                self.cached = (index, run.load_shard(shard, self.directory))
            start = row - (self.ends[index - 1] if index else 0)
            take = min(count, self.ends[index] - row)
            pieces.append(self.cached[1][start:start + take])
            row += take
            count -= take
        return np.concatenate(pieces, axis=0) if len(pieces) > 1 else pieces[0]

    def training_batch(self, row, count):
        if self.objective == SFT:
            return self.batch(row, count)
        lookahead = row + count < self.rows
        data = self.batch(row, count + lookahead)
        next_tokens = data[1:, :1]
        if not lookahead:
            tokenizer = self.table[-1][0].manifest["tokenizer"]
            eos = tokenizer["special_tokens"]["<|eos|>"]
            next_tokens = np.concatenate((next_tokens, np.array([[eos]], dtype=data.dtype)), axis=0)
        return np.concatenate((data[:count], next_tokens), axis=1)
