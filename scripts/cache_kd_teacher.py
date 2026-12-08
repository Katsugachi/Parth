import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM

from parth.data.shards import read_shard, sha256_file
from scripts.build_distillation_data import build

TEACHER = "HuggingFaceTB/SmolLM2-1.7B"
REVISION = "effd688a12921b4cc83e3312b6feb579f70f9c71"
CONTEXT = 512
VOCAB = 49_152
K = 32
EOS = "<|endoftext|>"
SEED = 17
CACHE_DTYPE = np.dtype([("ids", "<u2", (K,)), ("logp", "<f2", (K,))])


def atomic_json(path, obj):
    staging = path.with_suffix(".partial")
    staging.write_text(json.dumps(obj, indent=2) + "\n")
    staging.replace(path)


def prepare(workspace, tokens):
    corpus = workspace / "corpus"
    if not corpus.exists():
        tokenizer = Path(hf_hub_download(TEACHER, "tokenizer.json", revision=REVISION))
        staging = workspace / "corpus.partial"
        if staging.exists():
            shutil.rmtree(staging)
        build(staging, tokenizer, "kd-proxy", tokens, CONTEXT, matched=True,
              eos_token=EOS, vocab_size=VOCAB, shard_sequences=1024)
        staging.replace(corpus)
    manifest = json.loads((corpus / "manifest.json").read_text())
    if (manifest["requested_tokens"] != tokens or manifest["sequence_length"] != CONTEXT
            or manifest["tokenizer"]["vocab_size"] != VOCAB
            or manifest["tokenizer"]["sha256"] != sha256_file(corpus / "tokenizer.json")):
        raise ValueError("existing corpus does not match the pilot")
    return corpus, manifest


def cache_identity(corpus):
    return {"corpus_sha256": sha256_file(corpus / "manifest.json"),
            "teacher": TEACHER, "revision": REVISION, "k": K, "temperature": 1.0}


def shard_order(manifest, max_shards=None):
    shards = manifest["shards"]
    return [(int(index), shards[index]) for index in
            np.random.default_rng(SEED).permutation(len(shards))[:max_shards]]


def open_teacher_shard(path, entry):
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.dtype != CACHE_DTYPE or data.shape != (entry["sequences"], CONTEXT - 1):
        raise ValueError(f"invalid teacher cache: {path}")
    return data


@torch.inference_mode()
def cache_shard(model, ids, output, batch_size, device):
    if output.exists():
        open_teacher_shard(output, {"sequences": len(ids)})
        return False
    staging = output.with_suffix(".partial")
    cache = np.lib.format.open_memmap(staging, mode="w+", dtype=CACHE_DTYPE,
                                     shape=(len(ids), CONTEXT - 1))
    for start in range(0, len(ids), batch_size):
        data = torch.as_tensor(ids[start:start + batch_size, :-1].astype(np.int64), device=device)
        logits = model(data, use_cache=False).logits
        values, indices = logits.topk(K, dim=-1, sorted=False)
        logp = values.float() - torch.logsumexp(logits.float(), dim=-1, keepdim=True)
        cache["ids"][start:start + len(data)] = indices.cpu().numpy()
        cache["logp"][start:start + len(data)] = logp.cpu().numpy()
    cache.flush()
    del cache
    with staging.open("rb") as stream:
        os.fsync(stream.fileno())
    staging.replace(output)
    return True


def run(workspace, tokens, batch_size, data_only, max_shards=None):
    workspace.mkdir(parents=True, exist_ok=True)
    corpus, manifest = prepare(workspace, tokens)
    if data_only:
        return
    cache_dir = workspace / "teacher"
    cache_dir.mkdir(exist_ok=True)
    identity_path = cache_dir / "identity.json"
    identity = cache_identity(corpus)
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError("teacher cache belongs to another corpus or teacher")
    else:
        atomic_json(identity_path, identity)
    device = "cuda"
    model = None
    plan = shard_order(manifest, max_shards)
    for index, (_, entry) in enumerate(plan, 1):
        output = cache_dir / Path(entry["file"]).with_suffix(".npy")
        if output.exists():
            open_teacher_shard(output, entry)
            continue
        if model is None:
            model = AutoModelForCausalLM.from_pretrained(
                TEACHER, revision=REVISION, dtype=torch.float16, attn_implementation="sdpa",
            ).to(device).eval()
            if model.config.vocab_size != VOCAB:
                raise ValueError("teacher vocabulary does not match corpus")
        ids = read_shard(corpus / entry["file"], entry, CONTEXT, VOCAB)
        cache_shard(model, ids, output, batch_size, device)
        print(f"Cached teacher shard {index}/{len(plan)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Build the KD corpus and cache fp16 teacher predictions.")
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--tokens", type=int, default=100_000_000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--max-shards", type=int)
    args = parser.parse_args()
    if args.tokens < 40 * CONTEXT or args.batch_size < 1 or (args.max_shards is not None and args.max_shards < 1):
        parser.error("positive batch size and enough tokens for at least one corpus block are required")
    run(args.workspace, args.tokens, args.batch_size, args.data_only, args.max_shards)


if __name__ == "__main__":
    main()
