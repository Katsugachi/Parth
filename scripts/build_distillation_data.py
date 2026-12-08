import argparse
import hashlib
import json
import re
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, replace
from heapq import nsmallest
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download, try_to_load_from_cache
from tokenizers import Tokenizer

from parth.data.decontam import NGRAM, contains_overlap, load_matcher, words
from parth.data.manifest import run_prefix
from parth.data.matched import OBJECTIVE, RUN, TOKENIZER_SHA, WEIGHTS, piece, span
from parth.data.shards import DTYPE, ShardWriter, sha256_file
from parth.data.sources import EOS, MAX_DOCUMENT_CHARS, SPECIAL_TOKENS, SOURCES, Source
from parth.train.throughput import Decoder

TEACHERS = ("MiniCPM4", "Qwen3-30B-A3B")
PROSE = Source("ultrafineweb-l3-en-multi-style", "openbmb/Ultra-FineWeb-L3",
               "bc3b1ba986fcaef6871b9790a413b16267c2de0f", "data/ultrafineweb_en_l3/multi_style",
               "content", 55, "apache-2.0")
WEB = Source(SOURCES[0].name, SOURCES[0].repo, SOURCES[0].revision, SOURCES[0].directory,
             SOURCES[0].column, 35, SOURCES[0].license)
MATH = Source("ultradata-math-web", SOURCES[2].repo, SOURCES[2].revision,
              "data/UltraData-Math-L1/CC-MAIN-2014-15", "content", 10, "apache-2.0")
CODE = Source("github-code-clean", "codeparrot/github-code-clean",
              "c48d40f9e70f0196f8236901ee35807f7d6c44c0", "data", "code", 5, "apache-2.0")
CODE_LICENSES = ("apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "mit")
MATCHED_SOURCES = tuple(replace(source, weight=weight)
                        for source, weight in zip((PROSE, WEB, MATH, CODE), WEIGHTS, strict=True))
QUIZ = re.compile(
    r"(?im)^\s*(?:\#{1,6}\s*|\*{0,2})"
    r"(?:(?:question|answer)\s*(?:\d+\s*)?[:.]|[A-D][.)]\s+|(?:practice\s+)?quiz\b)"
)


def source_plan(sources=(PROSE, WEB, MATH)):
    api = HfApi()
    plan = {}
    for source in sources:
        files = sorted(entry.path for entry in api.list_repo_tree(
            source.repo, path_in_repo=source.directory, revision=source.revision, repo_type="dataset",
        ) if entry.path.endswith(".parquet"))
        if not files:
            raise ValueError(f"no pinned parquet files for {source.name}")
        plan[source] = files
    return plan


class ReplayOverlap:
    def __init__(self, prose=PROSE, web=WEB):
        self.index = {prose: {}, web: {}}
        self.lengths = {prose: bytearray(), web: bytearray()}
        self.other = {prose: web, web: prose}

    def duplicate(self, source, text):
        if source not in self.index:
            return False
        tokens = words(text)
        shingles = {
            hashlib.blake2b(" ".join(tokens[i:i + 7]).encode(), digest_size=8).digest()
            for i in range(len(tokens) - 6)
        }
        signature = nsmallest(16, shingles)
        other = self.other[source]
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


@contextmanager
def parquet_source(source, file, scratch):
    options = dict(repo_type="dataset", revision=source.revision)
    if scratch is None:
        yield pq.ParquetFile(hf_hub_download(source.repo, file, **options, token=False))
    else:
        cached = try_to_load_from_cache(source.repo, file, **options)
        if isinstance(cached, str):
            yield pq.ParquetFile(cached)
        else:
            with TemporaryDirectory(dir=scratch) as cache:
                yield pq.ParquetFile(hf_hub_download(source.repo, file, **options, cache_dir=cache, token=False))


def source_texts(source, files, opened, counts, scratch):
    for file in files:
        opened.append(file)
        with parquet_source(source, file, scratch) as reader:
            columns = [source.column, "license"] if source == CODE else [source.column]
            for batch in reader.iter_batches(batch_size=128, columns=columns):
                texts = batch.column(source.column).to_pylist()
                if source != CODE:
                    yield from texts
                else:
                    for text, license in zip(texts, batch.column("license").to_pylist(), strict=True):
                        if license not in CODE_LICENSES:
                            counts["license_excluded"] += 1
                        else:
                            yield text


def documents(source, files, matcher, counts, opened, seen, overlap, scratch=None, special_tokens=SPECIAL_TOKENS):
    for text in source_texts(source, files, opened, counts, scratch):
        counts["seen"] += 1
        if (not text or len(text) > MAX_DOCUMENT_CHARS or not text.strip()
                or any(token in text for token in special_tokens)):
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


def pack_mix(tokenizer, streams, writer, total, block, *, offset=0, eos_token=EOS):
    eos = tokenizer.token_to_id(eos_token)
    batches = {source: source_batches(tokenizer, stream, eos) for source, stream in streams.items()}
    used = Counter()
    buffers = {}
    if sum(source.weight for source in batches) != 100 or any(block * s.weight % 100 for s in batches):
        raise ValueError("source weights must partition a complete block")
    start = perf_counter()
    emitted = 0
    while emitted < total:
        pieces = []
        delta = Counter()
        for source in batches:
            needed = block * source.weight // 100
            while needed:
                ids = buffers.get(source)
                if ids is None or not len(ids):
                    ids = next(batches[source], None)
                    if ids is None:
                        return used, emitted
                size = min(needed, len(ids))
                piece = ids[:size]
                next_token = size
                if size == needed and piece[-1] != eos:
                    piece = piece.copy()
                    piece[-1] = eos
                    next_token += int(np.argmax(ids[size:] == eos)) + 1
                pieces.append(piece)
                buffers[source] = ids[next_token:]
                delta[source] += size
                needed -= size
        if emitted >= offset:
            writer.append(np.concatenate(pieces))
            used.update(delta)
        emitted += block
        if emitted % 20_480_000 == 0 or emitted == total:
            print(f"{emitted:,}/{total:,} tokens ({emitted / (perf_counter() - start):,.0f} tok/s)", flush=True)
    return used, emitted


def build(output, tokenizer_path, run, tokens, length=Decoder().length, *, scaled=False, matched=False,
          part=None, build_sha=None, eos_token=EOS, vocab_size=None, shard_sequences=None):
    run_prefix(run)
    if vocab_size is None:
        vocab_size = Decoder().vocab
    block = 40 * length
    total = tokens // block * block
    offset = 0
    part_info = None
    if part is not None:
        if (eos_token, vocab_size) != (EOS, Decoder().vocab):
            raise ValueError("matched CPU parts require the Parth tokenizer")
        if not matched or run != RUN or not re.fullmatch(r"[0-9a-f]{40}", build_sha or ""):
            raise ValueError("matched CPU parts require a pinned build and matched run")
        if sha256_file(tokenizer_path) != TOKENIZER_SHA:
            raise ValueError("matched CPU parts require the pinned Parth tokenizer")
        part_info = piece(part, build_sha, total, block)
        offset, total = span(part, total, block)
        print(f"Part {part:02d}: replaying {offset:,} tokens, then writing through {total:,}", flush=True)
    if total < block:
        raise ValueError("token budget must fit at least one complete sequence")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    special_names = (SPECIAL_TOKENS if eos_token == EOS else
                     tuple(sorted({eos_token, *(item.content for item in
                                  tokenizer.get_added_tokens_decoder().values() if item.special)})))
    special = {token: tokenizer.token_to_id(token) for token in special_names}
    if not 0 < vocab_size <= 65536 or tokenizer.get_vocab_size() != vocab_size or None in special.values():
        raise ValueError("tokenizer vocabulary or special tokens do not match")
    output.mkdir(parents=True)
    tokenizer_file = output / "tokenizer.json"
    tokenizer_file.write_bytes(tokenizer_path.read_bytes())
    print("Building benchmark overlap index", flush=True)
    matcher, inventory = load_matcher()
    sources = MATCHED_SOURCES if matched else (PROSE, WEB, MATH)
    plan = source_plan(sources)
    counts = {source: Counter() for source in plan}
    opened = {source: [] for source in plan}
    seen = set()
    overlap = ReplayOverlap(*sources[:2])
    scratch = output if matched else None
    excluded = tuple(dict.fromkeys((*SPECIAL_TOKENS, *special_names)))
    streams = {source: documents(source, files, matcher, counts[source], opened[source], seen, overlap, scratch,
                                 excluded)
               for source, files in plan.items()}
    try:
        with ShardWriter(output, length, shard_sequences or (16_384 if scaled or matched else 1024)) as writer:
            used, emitted = pack_mix(tokenizer, streams, writer, total, block, offset=offset, eos_token=eos_token)
    finally:
        for stream in streams.values():
            stream.close()
    if matched and emitted != total:
        raise ValueError(f"matched corpus ran out after {emitted:,} of {total:,} tokens")
    total = emitted - offset
    if not total:
        raise ValueError("token budget did not include all distillation sources")
    manifest = {
        "format": "parth-uint16-v1", "dtype": "<u2", "sequence_length": length, "requested_tokens": tokens,
        "total_tokens": total, "shards": writer.shards,
        "tokenizer": {"file": tokenizer_file.name, "sha256": sha256_file(tokenizer_file),
                      "vocab_size": vocab_size, "special_tokens": special},
        "teachers": TEACHERS, "distillation": OBJECTIVE if matched else "sequence-level-next-token",
        "sources": [dict(asdict(source), tokens=used[source], files_opened=opened[source],
                         documents=dict(counts[source]), teachers=TEACHERS if source == sources[0] else ())
                    for source in plan],
        "decontamination": {"words_per_ngram": NGRAM, "benchmarks": inventory, "quiz_markers_excluded": True,
                            "replay_near_duplicates": "sampled-7-word-shingles-60pct"},
    }
    if matched:
        manifest["sources"][-1]["file_licenses"] = CODE_LICENSES
    if part_info is not None:
        manifest["matched_part"] = part_info
    else:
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
    parser.add_argument("--matched", action="store_true", help="Pack the matched web, L3 prose, math and code mix")
    parser.add_argument("--part", type=int, help="Emit only this matched CPU part after replaying its prefix")
    parser.add_argument("--build-sha", help="Git revision for all matched CPU parts")
    args = parser.parse_args()
    build(args.output, args.tokenizer, args.run, args.tokens, scaled=args.scaled, matched=args.matched,
          part=args.part, build_sha=args.build_sha)


if __name__ == "__main__":
    main()
