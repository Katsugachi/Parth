import json
import re


def run_prefix(run):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", run):
        raise ValueError("run name must be 1–64 letters, digits, periods, hyphens or underscores")
    return f"runs/{run}"


def parse_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["format"] != "parth-uint16-v1" or manifest["dtype"] != "<u2":
        raise ValueError("not a Parth uint16 shard manifest")
    if manifest["sequence_length"] < 1 or not manifest["shards"]:
        raise ValueError("empty run or invalid sequence length")
    if sum(entry["tokens"] for entry in manifest["shards"]) != manifest["total_tokens"]:
        raise ValueError("manifest shard sizes do not add up to total")
    if manifest["tokenizer"]["file"] != "tokenizer.json" or any(
        entry["file"] != f"shard-{i:05d}.bin" for i, entry in enumerate(manifest["shards"])
    ):
        raise ValueError("invalid manifest filenames")
    return manifest
