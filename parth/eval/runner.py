import gc
import json
from importlib.metadata import version
from pathlib import Path

import torch
from lm_eval import simple_evaluate

from .arithmark import SOURCES, run_arithmark
from .scoring import leaderboard_scores

SPACE_REVISION = "d7472f72a219e9ce4e6eeeff14aa85e2740dc908"
LM_TASKS = ("arc_easy", "arc_challenge", "hellaswag", "piqa")
LABELS = {
    "arc_easy": "ARC-Easy",
    "arc_challenge": "ARC-Challenge",
    "hellaswag": "HellaSwag",
    "piqa": "PIQA",
    "arithmark3": "ArithMark-3",
    "arithmark2": "ArithMark-2 (unranked)",
}


def evaluate(checkpoint, device, limit, batch_size, trust_remote_code):
    results = simple_evaluate(
        model="hf",
        model_args={"pretrained": checkpoint, "dtype": "float32", "trust_remote_code": trust_remote_code},
        tasks=list(LM_TASKS), num_fewshot=0, device=device, batch_size=batch_size,
        limit=limit, log_samples=False,
    )
    metrics = {name: results["results"][name]["acc_norm,none"] * 100 for name in LM_TASKS}
    sample_counts = {name: results["n-samples"][name]["effective"] for name in LM_TASKS}
    del results
    gc.collect()
    for task, metric in (("arithmark3", "acc_norm"), ("arithmark2", "acc")):
        if device == "cuda":
            torch.cuda.empty_cache()
        result = run_arithmark(task, checkpoint, device, limit, trust_remote_code)
        metrics[task] = result[metric]
        sample_counts[task] = result["total"]

    return {
        "checkpoint": checkpoint, "device": device, "limit": limit, "batch_size": batch_size,
        "num_fewshot": 0, "lm_eval_version": version("lm_eval"),
        "space_revision": SPACE_REVISION,
        "arithmark_revisions": {task: info[1] for task, info in SOURCES.items()},
        "metrics": metrics, "samples": sample_counts, **leaderboard_scores(metrics),
    }


def write_reports(result, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    heading = f"# Open SLM evaluation: {result['checkpoint']}"
    scope = "Full zero-shot evaluation." if result["limit"] is None else (
        f"Limited smoke run ({result['limit']} examples per benchmark); not a leaderboard score."
    )
    lines = [heading, "", scope, "", "| Benchmark | Metric | Score | Examples |",
             "| --- | --- | ---: | ---: |"]
    for task, label in LABELS.items():
        metric = "acc" if task == "arithmark2" else "acc_norm"
        lines.append(f"| {label} | {metric} | {result['metrics'][task]:.2f}% | {result['samples'][task]} |")
    lines += ["", f"**Intelligence Index:** {result['intelligence_index']:.2f}", "",
              f"**Avg:** {result['avg']:.2f}%"]
    summary = "\n".join(lines) + "\n"
    (output_dir / "summary.md").write_text(summary, encoding="utf-8")
    return summary
