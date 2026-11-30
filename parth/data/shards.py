import hashlib

import numpy as np

from parth.train.chat import SFT, TARGET

DTYPE = np.dtype("<u2")


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ShardWriter:
    def __init__(self, folder, sequence_length, shard_sequences):
        self.folder = folder
        self.length = sequence_length
        self.capacity = shard_sequences * sequence_length
        self.stream = None
        self.current = 0
        self.shards = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, trace):
        if exc_type is None:
            self.flush()
        if self.stream is not None:
            self.stream.close()

    def append(self, tokens):
        if tokens.ndim != 1 or tokens.dtype != DTYPE:
            raise ValueError("expected a flat little-endian uint16 array")
        while len(tokens):
            if self.stream is None:
                self.filename = f"shard-{len(self.shards):05d}.bin"
                self.stream = (self.folder / self.filename).open("xb")
                self.digest = hashlib.sha256()
            length = min(len(tokens), self.capacity - self.current)
            data = memoryview(tokens[:length]).cast("B")
            self.stream.write(data)
            self.digest.update(data)
            self.current += length
            tokens = tokens[length:]
            if self.current == self.capacity:
                self.flush()

    def flush(self):
        if self.stream is None:
            return
        if self.current % self.length:
            raise ValueError("partial sequence at end of shard")
        self.stream.close()
        self.shards.append({
            "file": self.filename, "tokens": self.current, "sequences": self.current // self.length,
            "bytes": self.current * DTYPE.itemsize, "sha256": self.digest.hexdigest(),
        })
        self.stream = None
        self.current = 0


def read_shard(path, entry, sequence_length, vocab_size, objective=None):
    if (entry["tokens"] != entry["sequences"] * sequence_length
            or entry["bytes"] != entry["tokens"] * DTYPE.itemsize
            or path.stat().st_size != entry["bytes"]
            or sha256_file(path) != entry["sha256"]):
        raise ValueError(f"invalid shard size, shape or checksum: {path.name}")
    ids = np.fromfile(path, dtype=DTYPE).reshape(-1, sequence_length)
    tokens = ids & (TARGET - 1) if objective == SFT else ids
    if not ids.size or tokens.max() >= vocab_size:
        raise ValueError(f"empty shard or token ID out of vocabulary: {path.name}")
    if objective == SFT and (vocab_size > TARGET or np.any(ids[:, 0] >= TARGET)
                             or not np.all(np.any(ids[:, 1:] >= TARGET, axis=1))):
        raise ValueError(f"invalid assistant target mask: {path.name}")
    return ids
