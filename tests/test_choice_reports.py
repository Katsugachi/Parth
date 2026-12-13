import json
from pathlib import Path

import pytest

from parth.eval.scoring import leaderboard_scores
from scripts.score_open_slm import project
from scripts.watch_kaggle import extract

REPORT = Path(__file__).resolve().parents[1] / "docs" / "choice"


def test_full_choice_results():
    scores = json.loads((REPORT / "scores.json").read_text())
    baseline = scores["base"]
    for name, row in scores.items():
        metrics = row["metrics"]
        assert leaderboard_scores(metrics) == row["legacy"]
        assert project(metrics) == (row["current"] if name == "base" else row["projection"])
        if name == "base":
            continue
        assert row["samples"] == baseline["samples"]
        for task, counts in row["vs_base"].items():
            delta = metrics[task] - baseline["metrics"][task]
            assert delta == pytest.approx(100 * (counts["gains"] - counts["losses"]) / row["samples"][task])


def test_private_math_threshold():
    metrics = json.loads((REPORT / "scale-v2.json").read_text())["rank"]["metrics"]
    threshold = project(metrics)["arithmark4_must_exceed"]
    assert project(metrics, threshold)["intelligence_index"] == pytest.approx(40)
    assert "intelligence_index" not in project(metrics)
    with pytest.raises(ValueError):
        project(metrics, 101)


def test_parallel_log_merge():
    logs = [
        {"stream_name": "stdout", "data": "PARTH_DEV " + json.dumps({"inputs": ["same"], "hits": {arm: {}}})}
        for arm in ("mixed", "replay")
    ]
    assert set(extract(logs)["dev"]["hits"]) == {"mixed", "replay"}
    logs[1]["data"] = logs[1]["data"].replace("same", "other")
    with pytest.raises(ValueError):
        extract(logs)
