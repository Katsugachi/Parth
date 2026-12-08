import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from parth.eval.scoring import leaderboard_scores


def compare(results, replicates=100_000):
    tasks = sorted(results[0])
    if any(set(result) != set(tasks) for result in results):
        raise ValueError("bootstrap requires matching benchmark tasks")
    zero = dict.fromkeys(tasks, 0)
    intercept = leaderboard_scores(zero)["intelligence_index"]
    rng = np.random.default_rng(17)
    draws = np.full((replicates, len(results)), intercept)
    indices = np.full(len(results), intercept)
    for task in tasks:
        scores = [result[task] for result in results]
        keys = sorted(scores[0])
        if not keys or any(set(run) != set(keys) for run in scores):
            raise ValueError(f"paired samples do not match: {task}")
        hits = np.array([[run[key] for run in scores] for key in keys])
        if not np.isin(hits, (0, 1)).all():
            raise ValueError(f"non-binary hits: {task}")
        patterns, counts = np.unique(hits, axis=0, return_counts=True)
        weight = leaderboard_scores({**zero, task: 100})["intelligence_index"] - intercept
        draws += (rng.multinomial(len(keys), counts / len(keys), size=replicates) @ patterns
                  * weight / len(keys))
        indices += hits.mean(axis=0) * weight
    return indices, draws


def main():
    parser = argparse.ArgumentParser(description="Paired bootstrap across ranked Open SLM benchmark items.")
    parser.add_argument("workspace", type=Path)
    args = parser.parse_args()
    arms = ("a", "b", "c")
    evaluations = [args.workspace / arm / "eval" for arm in arms]
    results = [json.loads((folder / "items.json").read_text()) for folder in evaluations]
    indices, draws = compare(results)
    for i, arm in enumerate(arms):
        score = json.loads((evaluations[i] / "results.json").read_text())["intelligence_index"]
        if not np.isclose(indices[i], score):
            raise ValueError(f"reconstructed Index differs for {arm}")
        print(f"{arm}: Index={indices[i]:.8f}, bootstrap SE={draws[:, i].std(ddof=1):.6f}")
    for i, j in combinations(range(len(arms)), 2):
        delta = draws[:, j] - draws[:, i]
        lo, hi = np.quantile(delta, (0.025, 0.975))
        print(f"{arms[j]} - {arms[i]}: delta={indices[j]-indices[i]:+.6f}, "
              f"paired SE={delta.std(ddof=1):.6f}, 95% CI=[{lo:+.6f}, {hi:+.6f}]")


if __name__ == "__main__":
    main()
