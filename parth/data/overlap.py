from hashlib import blake2b

import numpy as np

from .manifest import parse_manifest
from .shards import DTYPE, read_shard


def digest(ids):
    return blake2b(memoryview(ids).cast("B"), digest_size=16).digest()


class PackedOverlap:
    def __init__(self, directory, tokenizer_file_hash, eos):
        self.eos = eos
        self.documents = set()
        manifest = parse_manifest(directory / "manifest.json")
        if manifest["tokenizer"]["sha256"] != tokenizer_file_hash:
            raise ValueError("packed exclusion run must use the same tokenizer")
        carry = np.empty(0, dtype=DTYPE)
        for entry in manifest["shards"]:
            ids = read_shard(directory / entry["file"], entry, manifest["sequence_length"],
                             manifest["tokenizer"]["vocab_size"]).ravel()
            ends = np.flatnonzero(ids == eos)
            if len(ends) == 0:
                carry = np.concatenate((carry, ids))
                continue
            if len(carry) or ends[0]:
                self.documents.add(digest(np.concatenate((carry, ids[:ends[0]]))))
            for start, stop in zip(ends[:-1], ends[1:]):
                if stop > start + 1:
                    self.documents.add(digest(ids[start + 1:stop]))
            carry = ids[ends[-1] + 1:].copy()
        self.tail_length = len(carry)
        self.tail = digest(carry) if self.tail_length else None

    def contains(self, ids):
        start = 0
        for stop in (*np.flatnonzero(ids == self.eos), len(ids)):
            if stop > start:
                segment = ids[start:stop]
                if digest(segment) in self.documents:
                    return True
                if self.tail is not None and len(segment) >= self.tail_length:
                    if digest(segment[:self.tail_length]) == self.tail:
                        return True
            start = stop + 1
        return False
