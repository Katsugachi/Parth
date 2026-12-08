import hashlib
import json
import re

from .manifest import parse_manifest

RUN = "matched-10b"
OBJECTIVE = "matched-token-next-token"
PARTS = 7
LENGTH = 2048
BLOCK = 40 * LENGTH
TOKENS = 10_000_000_000 // BLOCK * BLOCK
TOKENIZER_SHA = "2dcf3a5fa372f75874b1cdf24d867e73c1c45ec338ab7a392665210ab5c880d6"
WEIGHTS = (35, 50, 10, 5)


def span(part, total=TOKENS, block=BLOCK):
    if not 0 <= part < PARTS or total % block or total < PARTS * block:
        raise ValueError("invalid matched part or token budget")
    blocks = total // block
    return tuple(blocks * i // PARTS * block for i in (part, part + 1))


def piece(part, build, total=TOKENS, block=BLOCK):
    start, end = span(part, total, block)
    return {"run": RUN, "index": part, "build": build, "start": start, "end": end,
            "source_offsets": [[start * weight // 100, end * weight // 100] for weight in WEIGHTS]}


def verify_manifests(paths, *, allow_prefix=False):
    if not (0 < len(paths) <= PARTS if allow_prefix else len(paths) == PARTS):
        raise ValueError(f"expected {PARTS} matched parts, found {len(paths)}")
    by_index = {}
    shared = None
    for path in paths:
        manifest = parse_manifest(path)
        part = manifest["matched_part"]
        index, build = part["index"], part["build"]
        if (index in by_index or not re.fullmatch(r"[0-9a-f]{40}", build)
                or part != piece(index, build)
                or manifest["total_tokens"] != part["end"] - part["start"]
                or manifest["sequence_length"] != LENGTH or manifest["distillation"] != OBJECTIVE
                or manifest.get("objective") is not None or manifest["tokenizer"]["sha256"] != TOKENIZER_SHA
                or any(entry["tokens"] != entry["sequences"] * LENGTH
                       or entry["bytes"] != 2 * entry["tokens"] or entry["sequences"] <= 0
                       or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) for entry in manifest["shards"])
                or [source["tokens"] for source in manifest["sources"]]
                != [end - start for start, end in part["source_offsets"]]):
            raise ValueError(f"invalid matched part manifest: {path}")
        sources = [{key: value for key, value in source.items()
                    if key not in ("tokens", "files_opened", "documents")} for source in manifest["sources"]]
        signature = (build, manifest["tokenizer"], manifest["decontamination"], sources)
        if shared is not None and signature != shared:
            raise ValueError("matched part manifests disagree on build, tokenizer, filters or sources")
        shared = signature
        by_index[index] = (path, manifest)
    if set(by_index) != set(range(len(paths))):
        raise ValueError("matched part manifests must form a contiguous prefix")
    parts = [by_index[index] for index in range(len(paths))]
    return parts, manifest_revision(parts)


def manifest_revision(parts):
    return hashlib.sha256(json.dumps([m for _, m in parts], sort_keys=True).encode()).hexdigest()
