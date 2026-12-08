#!/usr/bin/env python3
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def default_output_dir(checkpoint: str, limit: int | None, dtype: str = "float32") -> Path:
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "-", checkpoint).strip(".-")[:72] or "checkpoint"
    fingerprint = hashlib.sha256(checkpoint.encode()).hexdigest()[:12]
    scope = "full" if limit is None else f"limit-{limit}"
    if dtype != "float32":
        scope = f"{scope}-{dtype}"
    return Path("results/open-slm") / f"{slug}-{fingerprint}" / scope


def main():
    parser = argparse.ArgumentParser(description="Run the Open SLM benchmark suite on a Hugging Face checkpoint.")
    parser.add_argument("checkpoint", help="Hugging Face model ID or local checkpoint directory")
    parser.add_argument("--output-dir", type=Path, help="Override the default per-checkpoint and per-run directory")
    parser.add_argument("--limit", type=positive_int, help="Evaluate only the first N examples of each task")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=16, help="Batch size for lm-eval tasks")
    parser.add_argument("--trust-remote-code", action="store_true", help="Allow custom code from the checkpoint")
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--item-results", type=Path, help="Save ranked benchmark per-item hits for paired analysis")
    parser.add_argument("--kd-memory", action="store_true", help="Load the local KD pilot's n-gram memory model")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch

    from parth.eval.runner import evaluate, write_reports
    if args.kd_memory:
        from parth.train.kd import register_memory_model

        register_memory_model()

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested, but no CUDA GPU is visible")
    output_dir = (args.output_dir if args.output_dir is not None
                  else default_output_dir(args.checkpoint, args.limit, args.dtype))
    if device == "cpu" and args.dtype == "float16":
        parser.error("FP16 evaluation requires CUDA")
    items = {} if args.item_results else None
    result = evaluate(args.checkpoint, device, args.limit, args.batch_size, args.trust_remote_code,
                      dtype=args.dtype, items=items)
    print(write_reports(result, output_dir), end="")
    if items is not None:
        args.item_results.parent.mkdir(parents=True, exist_ok=True)
        staging = args.item_results.with_suffix(".partial")
        staging.write_text(json.dumps(items) + "\n")
        staging.replace(args.item_results)


if __name__ == "__main__":
    main()
