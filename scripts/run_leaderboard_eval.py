#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description="Run the Open SLM benchmark suite on a Hugging Face checkpoint.")
    parser.add_argument("checkpoint", help="Hugging Face model ID or local checkpoint directory")
    parser.add_argument("--output-dir", type=Path, default=Path("results/open-slm"))
    parser.add_argument("--limit", type=positive_int, help="Evaluate only the first N examples of each task")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=16, help="Batch size for lm-eval tasks")
    parser.add_argument("--trust-remote-code", action="store_true", help="Allow custom code from the checkpoint")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch

    from parth.eval.runner import evaluate, write_reports

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested, but no CUDA GPU is visible")
    result = evaluate(args.checkpoint, device, args.limit, args.batch_size, args.trust_remote_code)
    print(write_reports(result, args.output_dir), end="")


if __name__ == "__main__":
    main()
