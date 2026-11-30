import importlib.util
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

SOURCES = {
    "arithmark3": (
        "AxiomicLabs/ArithMark-3.0", "6f6e59dd9b7e2c63455f7af7f838f9ecc3d0a746",
        "bencharithmark-3.py", "arithmark-3.jsonl",
    ),
    "arithmark2": (
        "AxiomicLabs/ArithMark-2.0", "5bd986c7305dcccec88432d630aae1ac9280a71f",
        "benchmark_arithmark-2.0.py", "arithmark_2.0.jsonl",
    ),
}


def run_arithmark(task, checkpoint, device, limit, trust_remote_code):
    repo, revision, script, dataset = SOURCES[task]
    files = [
        hf_hub_download(repo, name, repo_type="dataset", revision=revision)
        for name in (script, dataset)
    ]
    spec = importlib.util.spec_from_file_location(task, files[0])
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    data_path = Path(files[1])

    if task == "arithmark3":
        torch.set_float32_matmul_precision("high")
        if device == "cuda":
            torch.backends.cudnn.allow_tf32 = True
        examples = upstream.load_arithmark_3(data_path)[:limit]
        model, tokenizer, dtype = upstream.load_hf_model(
            checkpoint, checkpoint, device, trust_remote_code, "auto", "float32"
        )
        return upstream.evaluate_arithmark_3(
            model, tokenizer, device, dtype, examples, upstream.BATCH_SIZE,
            upstream.MAX_CONTEXT, save_predictions=False,
        )

    # The upstream AM2 loader opts into remote model code unconditionally.
    # Mirror its loading options while honoring the caller's explicit opt-in.
    torch.backends.cuda.matmul.allow_tf32 = True
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        trust_remote_code=trust_remote_code,
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, trust_remote_code=trust_remote_code, use_fast=False
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    examples = upstream.load_arithmark_2(data_path)[:limit]
    return upstream.evaluate_arithmark_2(model, tokenizer, device, examples, upstream.BATCH_SIZE)
