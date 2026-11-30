import json
import time
from contextlib import ExitStack, closing
from dataclasses import asdict
from itertools import islice

import numpy as np
from tokenizers import Tokenizer

from .decontam import NGRAM, load_matcher
from .overlap import PackedOverlap
from .shards import DTYPE, ShardWriter, sha256_file
from .sources import EOS, SPECIAL_TOKENS, Documents, plan_files
from .tokenizer import VOCAB_SIZE, sample_mix, train_bpe


def pack(tokenizer, streams, writer, total, batch_size, start, excluded):
    used = dict.fromkeys(streams, 0)
    duplicates = dict.fromkeys(streams, 0)
    active = dict(streams)
    eos = tokenizer.token_to_id(EOS)
    emitted = 0
    next_report = 10_000_000
    while emitted < total and active:
        spec = min(active, key=lambda source: used[source] / source.weight)
        texts = list(islice(active[spec], batch_size))
        if not texts:
            del active[spec]
            continue
        encodings = tokenizer.encode_batch_fast(texts, add_special_tokens=False)
        documents = []
        for encoding in encodings:
            ids = np.asarray(encoding.ids + [eos], dtype=DTYPE)
            if any(prior.contains(ids) for prior in excluded):
                duplicates[spec] += 1
            else:
                documents.append(ids)
        if not documents:
            continue
        ids = np.concatenate(documents)
        ids = ids[:total - emitted]
        writer.append(ids)
        emitted += len(ids)
        used[spec] += len(ids)
        if emitted >= next_report:
            print(f"{emitted:,}/{total:,} tokens ({emitted / (time.perf_counter() - start):,.0f} tok/s)", flush=True)
            next_report = emitted + 10_000_000
    if emitted != total:
        raise ValueError(f"ran out of clean source text after {emitted:,} of {total:,} tokens")
    return used, duplicates


def build(args):
    start = time.perf_counter()
    total = args.tokens // args.sequence_length * args.sequence_length
    if total <= 0:
        raise ValueError("requested budget is shorter than one sequence")
    args.output.mkdir(parents=True, exist_ok=False)
    print("Building the benchmark overlap index", flush=True)
    matcher, benchmarks = load_matcher()
    print(f"Indexed {len(matcher):,} unique {NGRAM}-grams", flush=True)
    excluded = {}
    excluded_manifests = [*args.exclude_manifest, *(path / "manifest.json" for path in args.exclude_packed_run)]
    if excluded_manifests:
        for path in excluded_manifests:
            prior = json.loads(path.read_text(encoding="utf-8"))
            for source in prior["sources"]:
                excluded.setdefault(source["name"], set()).update(source["files_opened"])
    plan = plan_files(args.seed, args.parts, args.part, excluded)
    if not any(plan.values()):
        raise ValueError("no input files in this partition")

    tokenizer_start = time.perf_counter()
    if args.tokenizer:
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
    else:
        print("Training byte-level BPE on the filtered mix sample", flush=True)
        tokenizer = train_bpe(sample_mix(plan, matcher, args.sample_mib * 2**20))
    if tokenizer.get_vocab_size() != VOCAB_SIZE or any(tokenizer.token_to_id(t) is None for t in SPECIAL_TOKENS):
        raise ValueError("expected a 32,768-token vocabulary with Parth special tokens")
    tokenizer_file = args.output / "tokenizer.json"
    tokenizer.save(str(tokenizer_file))
    tokenizer_hash = sha256_file(tokenizer_file)
    tokenizer_seconds = time.perf_counter() - tokenizer_start
    excluded_content = [PackedOverlap(path, tokenizer_hash, tokenizer.token_to_id(EOS))
                        for path in args.exclude_packed_run]
    encode_start = time.perf_counter()
    documents = {spec: Documents(spec, paths, matcher) for spec, paths in plan.items() if paths}
    with ExitStack() as stack:
        writer = stack.enter_context(ShardWriter(args.output, args.sequence_length, args.shard_sequences))
        streams = {spec: stack.enter_context(closing(iter(docs))) for spec, docs in documents.items()}
        used, duplicates = pack(tokenizer, streams, writer, total, args.batch_size, encode_start, excluded_content)
    elapsed = time.perf_counter() - encode_start
    manifest = {
        "format": "parth-uint16-v1", "dtype": "<u2", "sequence_length": args.sequence_length,
        "requested_tokens": args.tokens, "total_tokens": total, "shards": writer.shards,
        "tokenizer": {"file": tokenizer_file.name, "sha256": tokenizer_hash,
                      "vocab_size": VOCAB_SIZE, "special_tokens": {t: tokenizer.token_to_id(t) for t in SPECIAL_TOKENS},
                      "trained_here": args.tokenizer is None, "sample_mib": args.sample_mib if not args.tokenizer else None},
        "seed": args.seed, "parts": args.parts, "part": args.part,
        "excluded_manifests": [sha256_file(path) for path in excluded_manifests],
        "excluded_packed_runs": [sha256_file(path / "manifest.json") for path in args.exclude_packed_run],
        "batch_size": args.batch_size, "shard_sequences": args.shard_sequences,
        "decontamination": {"words_per_ngram": NGRAM, "normalization": "NFKC, casefold, Unicode alphanumerics",
                            "unique_ngrams": len(matcher), "benchmarks": benchmarks},
        "sources": [dict(asdict(spec), tokens=used[spec], documents=dict(docs.counts, excluded_packed=duplicates[spec]),
                         files_opened=docs.opened)
                    for spec, docs in documents.items()],
        "timing": {"tokenizer_seconds": tokenizer_seconds, "pack_seconds": elapsed,
                   "tokens_per_second": total / elapsed, "build_seconds": time.perf_counter() - start},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {total:,} tokens in {len(writer.shards)} shards ({total / elapsed:,.0f} tok/s)", flush=True)
    return manifest
