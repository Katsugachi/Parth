import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

from parth.data.build import pack
from parth.data.decontam import NGRAM, contains_overlap, load_matcher
from parth.data.manifest import run_prefix
from parth.data.shards import DTYPE, ShardWriter, sha256_file
from parth.data.sources import EOS, MAX_DOCUMENT_CHARS, SPECIAL_TOKENS, SOURCES, Source
from parth.train.throughput import Decoder

TEACHER = "mistralai/Mixtral-8x7B-Instruct-v0.1"
COSMOPEDIA = "0ae6ec63f91742bd2d1eaef4f02232c55d719385"
SYNTHETIC = tuple(Source(
    f"cosmopedia-{name}", "HuggingFaceTB/cosmopedia", COSMOPEDIA, f"data/{name}", "text", weight, "apache-2.0",
) for name, weight in (("openstax", 30), ("wikihow", 25)))
WEB = Source(SOURCES[0].name, SOURCES[0].repo, SOURCES[0].revision, SOURCES[0].directory,
             SOURCES[0].column, 35, SOURCES[0].license)
MATH = Source("ultradata-math-web", SOURCES[2].repo, SOURCES[2].revision,
              "data/UltraData-Math-L1/CC-MAIN-2014-15", "content", 10, "apache-2.0")
FILES = {
    **{source: tuple(f"{source.directory}/train-{i:05d}-of-00002.parquet" for i in range(2))
       for source in SYNTHETIC},
    WEB: tuple(f"{WEB.directory}/ultrafineweb-en-part-{i:04d}-of-2048.parquet" for i in range(1, 5)),
    MATH: tuple(f"{MATH.directory}/UltraData-Math-L1-CC-MAIN-2014-15-part-{i:04d}-of-15.parquet"
                for i in range(1, 5)),
}
QUIZ = re.compile(
    r"(?im)^\s*(?:\#{1,6}\s*|\*{0,2})"
    r"(?:(?:question|answer)\s*(?:\d+\s*)?[:.]|[A-D][.)]\s+|(?:practice\s+)?quiz\b)"
)


PROSE_SPLITS = ("openstax", "wikihow", "stanford", "stories", "khanacademy", "web_samples_v1", "web_samples_v2")


def scaled_plan():
    api = HfApi()
    teacher = tuple(Source(f"cosmopedia-{split}", SYNTHETIC[0].repo, COSMOPEDIA,
                           f"data/{split}", "text", 1, "apache-2.0") for split in PROSE_SPLITS)
    plan = {}
    for source in (*teacher, WEB, MATH):
        files = sorted(entry.path for entry in api.list_repo_tree(
            source.repo, path_in_repo=source.directory, revision=source.revision, repo_type="dataset",
        ) if entry.path.endswith(".parquet"))
        if not files:
            raise ValueError(f"no pinned parquet files for {source.name}")
        plan[source] = files
    return plan, teacher


def documents(source, files, matcher, counts, opened, seen=None):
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
                    if seen is not None:
                        digest = hashlib.sha256(" ".join(text.split()).encode()).digest()
                        if digest in seen:
                            counts["duplicates"] += 1
                            continue
                        seen.add(digest)
                    counts["kept"] += 1
                    yield text


def source_batches(tokenizer, stream, eos):
    while texts := list(islice(stream, 32)):
        encoded = tokenizer.encode_batch_fast(texts, add_special_tokens=False)
        yield np.asarray([token for item in encoded for token in (*item.ids, eos)], dtype=DTYPE)


def pack_scaled(tokenizer, streams, teacher, writer, total, block):
    eos = tokenizer.token_to_id(EOS)
    batches = {source: source_batches(tokenizer, stream, eos) for source, stream in streams.items()}
    used = Counter()
    buffers = {}
    groups = [(list(teacher), 55), ([WEB], 35), ([MATH], 10)]
    start = perf_counter()
    emitted = 0
    while emitted < total:
        pieces = []
        delta = Counter()
        for active, weight in groups:
            needed = block * weight // 100
            while needed:
                if not active:
                    return used, emitted
                source = min(active, key=lambda spec: used[spec] + delta[spec])
                ids = buffers.get(source)
                if ids is None or not len(ids):
                    ids = next(batches[source], None)
                    if ids is None:
                        active.remove(source)
                        continue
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
    block = 40 * length if scaled else length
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
    plan, teacher = scaled_plan() if scaled else (FILES, SYNTHETIC)
    counts = {source: Counter() for source in plan}
    opened = {source: [] for source in plan}
    seen = set() if scaled else None
    streams = {source: documents(source, files, matcher, counts[source], opened[source], seen)
               for source, files in plan.items()}
    with ShardWriter(output, length, 16_384 if scaled else 1024) as writer:
        if scaled:
            used, total = pack_scaled(tokenizer, streams, teacher, writer, total, block)
        else:
            used, _ = pack(tokenizer, streams, writer, total, 16, perf_counter(), [])
    if not total or (not scaled and any(used[source] == 0 for source in plan)):
        raise ValueError("token budget did not include all distillation sources")
    manifest = {
        "format": "parth-uint16-v1", "dtype": "<u2", "sequence_length": length, "requested_tokens": tokens,
        "total_tokens": total, "shards": writer.shards,
        "tokenizer": {"file": tokenizer_file.name, "sha256": sha256_file(tokenizer_file),
                      "vocab_size": Decoder().vocab, "special_tokens": special},
        "teacher": TEACHER, "distillation": "sequence-level-next-token",
        "sources": [dict(asdict(source), tokens=used[source], files_opened=opened[source],
                         documents=dict(counts[source]), teacher=TEACHER if source in teacher else None)
                    for source in plan],
        "decontamination": {"words_per_ngram": NGRAM, "benchmarks": inventory, "quiz_markers_excluded": True},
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
    parser.add_argument("--scaled", action="store_true", help="Use all approved prose splits and deduplicate documents")
    args = parser.parse_args()
    build(args.output, args.tokenizer, args.run, args.tokens, scaled=args.scaled)


if __name__ == "__main__":
    main()
