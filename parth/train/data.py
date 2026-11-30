from bisect import bisect_right
from itertools import accumulate

import numpy as np

from parth.data.hub import RemoteRun


def resolve_runs(repo, names, revision):
    runs = []
    for name in names:
        run = RemoteRun(repo, name, revision)
        revision = run.revision
        runs.append(run)
    first = runs[0].manifest
    signature = (first["sequence_length"], first["tokenizer"]["sha256"], first["tokenizer"]["vocab_size"])
    for run in runs:
        manifest = run.manifest
        if (manifest["sequence_length"], manifest["tokenizer"]["sha256"],
            manifest["tokenizer"]["vocab_size"]) != signature:
            raise ValueError("runs must use the same tokenizer and sequence length")
    return runs, revision, signature


class Batches:
    def __init__(self, runs, directory):
        self.directory = directory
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
        data = self.batch(row, count + 1)
        return np.concatenate((data[:-1], data[1:, :1]), axis=1)
