import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from heapq import nsmallest
from itertools import islice
from pathlib import Path
from time import perf_counter
from zlib import crc32

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

from parth.data.decontam import NGRAM, contains_overlap, load_matcher, words
from parth.data.manifest import run_prefix
from parth.data.shards import DTYPE, ShardWriter, sha256_file
from parth.data.sources import EOS, MAX_DOCUMENT_CHARS, SPECIAL_TOKENS, SOURCES, Source
from parth.train.throughput import Decoder

TEACHERS = ("Qwen3-30B-A3B-Instruct-2507",)
PROSE = Source("nemotron-wiki-rewrite", "nvidia/Nemotron-Pretraining-Specialized-v1",
               "e66d69f57fdc95d4b50506e3968debb0e0cd74af", "Nemotron-Pretraining-Wiki-Rewrite",
               "text", 55, "cc-by-sa-4.0,gfdl-1.3")
PROSE_ATTRIBUTION = {
    "title": "Nemotron-Pretraining-Wiki-Rewrite",
    "creators": ["NVIDIA Corporation", "English Wikipedia contributors"],
    "source_url": f"https://huggingface.co/datasets/{PROSE.repo}/tree/{PROSE.revision}/{PROSE.directory}",
    "source_card": f"https://huggingface.co/datasets/{PROSE.repo}/blob/{PROSE.revision}/README.md",
    "upstream": "https://en.wikipedia.org/",
    "licenses": {
        "CC BY-SA 4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
        "GFDL 1.3": "https://www.gnu.org/licenses/fdl-1.3.html",
    },
    "changes": "NVIDIA rewrote the Wikipedia articles. Parth selected, filtered, tokenized and packed the result.",
}
WEB = Source(SOURCES[0].name, SOURCES[0].repo, SOURCES[0].revision, SOURCES[0].directory,
             SOURCES[0].column, 35, SOURCES[0].license)
MATH = Source("ultradata-math-web", SOURCES[2].repo, SOURCES[2].revision,
              "data/UltraData-Math-L1/CC-MAIN-2014-15", "content", 10, "apache-2.0")
QUIZ = re.compile(
    r"(?im)^\s*(?:\#{1,6}\s*|\*{0,2})"
    r"(?:(?:question|answer)\s*(?:\d+\s*)?[:.]|[A-D][.)]\s+|(?:practice\s+)?quiz\b)"
)


def source_plan():
    api = HfApi()
    plan = {}
    for source in (PROSE, WEB, MATH):
        files = sorted(entry.path for entry in api.list_repo_tree(
            source.repo, path_in_repo=source.directory, revision=source.revision, repo_type="dataset",
        ) if entry.path.endswith(".parquet"))
        if not files:
            raise ValueError(f"no pinned parquet files for {source.name}")
        plan[source] = files
    return plan


@lru_cache(maxsize=65_536)
def anchor(word):
    return crc32(word.encode()) & 15 == 0


class ReplayOverlap:
    def __init__(self):
        self.index = {PROSE: {}, WEB: {}}
        self.lengths = {PROSE: [], WEB: []}

    def duplicate(self, source, text):
        if source not in self.index:
            return False
        tokens = words(text)
        shingles = {
            hashlib.blake2b(" ".join(tokens[i:i + 7]).encode(), digest_size=8).digest()
            for i in range(len(tokens) - 6) if len(tokens) < 64 or anchor(tokens[i])
        }
        signature = nsmallest(16, shingles)
        other = WEB if source == PROSE else PROSE
        matches = Counter()
        for key in signature:
            docs = self.index[other].get(key)
            if docs is not None:
                matches.update(docs if isinstance(docs, list) else (docs,))
        if any(count >= 3 and 5 * count >= 3 * min(len(signature), self.lengths[other][doc])
               for doc, count in matches.items()):
            return True
        doc = len(self.lengths[source])
        self.lengths[source].append(len(signature))
        index = self.index[source]
        for key in signature:
            previous = index.get(key)
            if previous is None:
                index[key] = doc
            elif isinstance(previous, list):
                previous.append(doc)
            else:
                index[key] = [previous, doc]
        return False


def documents(source, files, matcher, counts, opened, seen, overlap):
    for file in files:
        path = hf_hub_download(source.repo, file, repo_type="dataset", revision=source.revision, token=False)
        opened.append(file)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=[source.column]):
            for text in batch.column(0).to_pylist():
                counts["seen"] += 1
                if (not text or len(text) > MAX_DOCUMENT_CHARS or not text.strip()
                        or any(token in text for token in SPECIAL_TOKENS)):
                    counts["invalid"] += 1
                elif QUIZ.search(text):
                    counts["quiz"] += 1
                elif contains_overlap(matcher, text):
                    counts["overlap"] += 1
                else:
                    digest = hashlib.sha256(" ".join(text.split()).encode()).digest()
                    if digest in seen:
                        counts["duplicates"] += 1
                        continue
                    if overlap.duplicate(source, text):
                        counts["replay_near_duplicates"] += 1
                        continue
                    seen.add(digest)
                    counts["kept"] += 1
                    yield text


def source_batches(tokenizer, stream, eos):
    while texts := list(islice(stream, 32)):
        encoded = tokenizer.encode_batch_fast(texts, add_special_tokens=False)
        yield np.asarray([token for item in encoded for token in (*item.ids, eos)], dtype=DTYPE)


def pack_mix(tokenizer, streams, writer, total, block):
    eos = tokenizer.token_to_id(EOS)
    batches = {source: source_batches(tokenizer, stream, eos) for source, stream in streams.items()}
    used = Counter()
    buffers = {}
    groups = (PROSE, WEB, MATH)
    start = perf_counter()
    emitted = 0
    while emitted < total:
        pieces = []
        delta = Counter()
        for source in groups:
            needed = block * source.weight // 100
            while needed:
                ids = buffers.get(source)
                if ids is None or not len(ids):
                    ids = next(batches[source], None)
                    if ids is None:
                        return used, emitted
                size = min(needed, len(ids))
                pieces.append(ids[:size])
                buffers[source] = ids[size:]
                delta[source] += size
                needed -= size
        writer.append(np.concatenate(pieces))
        used.update(delta)
        emitted += block
        if emitted % 20_480_000 == 0 or emitted == total:
            print(f"{emitted:,}/{total:,} tokens ({emitted / (perf_counter() - start):,.0f} tok/s)", flush=True)
    return used, emitted


def build(output, tokenizer_path, run, tokens, length=Decoder().length, *, scaled=False):
    run_prefix(run)
    block = 40 * length
    total = tokens // block * block
    if total < block:
        raise ValueError("token budget must fit at least one complete sequence")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    special = {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS}
    if tokenizer.get_vocab_size() != Decoder().vocab or None in special.values():
        raise ValueError("expected the Parth tokenizer")
    output.mkdir(parents=True)
    tokenizer_file = output / "tokenizer.json"
    tokenizer_file.write_bytes(tokenizer_path.read_bytes())
    print("Building benchmark overlap index", flush=True)
    matcher, inventory = load_matcher()
    plan = source_plan()
    counts = {source: Counter() for source in plan}
    opened = {source: [] for source in plan}
    seen = set()
    overlap = ReplayOverlap()
    streams = {source: documents(source, files, matcher, counts[source], opened[source], seen, overlap)
               for source, files in plan.items()}
    with ShardWriter(output, length, 16_384 if scaled else 1024) as writer:
        used, total = pack_mix(tokenizer, streams, writer, total, block)
    if not total:
        raise ValueError("token budget did not include all distillation sources")
    manifest = {
        "format": "parth-uint16-v1", "dtype": "<u2", "sequence_length": length, "requested_tokens": tokens,
        "total_tokens": total, "shards": writer.shards,
        "tokenizer": {"file": tokenizer_file.name, "sha256": sha256_file(tokenizer_file),
                      "vocab_size": Decoder().vocab, "special_tokens": special},
        "teachers": TEACHERS, "distillation": "sequence-level-next-token",
        "attribution": {PROSE.name: PROSE_ATTRIBUTION},
        "sources": [dict(asdict(source), tokens=used[source], files_opened=opened[source],
                         documents=dict(counts[source]), teachers=TEACHERS if source == PROSE else ())
                    for source in plan],
        "decontamination": {"words_per_ngram": NGRAM, "benchmarks": inventory, "quiz_markers_excluded": True,
                            "replay_near_duplicates": "sampled-7-word-shingles-60pct"},
    }
    revision = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    manifest["kaggle_mirror"] = {"run": run, "revision": revision, "start": 0, "end": len(writer.shards)}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {total:,} tokens: {[(source.name, count) for source, count in used.items()]}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Pack filtered teacher prose and web replay for Parth pretraining.")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--tokens", type=int, default=16_777_216)
    parser.add_argument("--scaled", action="store_true", help="Use larger shards for the Kaggle mirror")
    args = parser.parse_args()
    build(args.output, args.tokenizer, args.run, args.tokens, scaled=args.scaled)


if __name__ == "__main__":
    main()
