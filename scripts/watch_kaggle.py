"""Poll the private Parth runs every four hours. Never launch or retry compute."""

import argparse
import ast
import fcntl
import json
import os
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

RUNS = ("katsugachi/parth-choice-eval-v1/1", "katsugachi/parth-reasoning-tpu-v1/1")
DIRECTORY = Path(__file__).resolve().parents[1] / "runs/kaggle-watch"
INTERVAL = 4 * 3600


def kaggle(command, ref):
    # Never persist raw stderr, which may contain signed URLs.
    return subprocess.run(
        ["kaggle", "kernels", command, ref],
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    ).stdout


def extract(logs):
    reports = {}
    for entry in logs:
        if entry.get("stream_name") != "stdout":
            continue
        for line in entry["data"].splitlines():
            if line.startswith("PARTH_RESULT "):
                report = json.loads(line.split(" ", 1)[1])
                reports[report["checkpoint"]] = report
            elif line.startswith("PARTH_DEV "):
                dev = json.loads(line.split(" ", 1)[1])
                if "dev" in reports:
                    if reports["dev"]["inputs"] != dev["inputs"]:
                        raise ValueError("Mismatched training inputs")
                    reports["dev"]["hits"].update(dev["hits"])
                else:
                    reports["dev"] = dev
            elif line.startswith("{") and "'final'" in line and "'initial'" in line:
                reports["training"] = ast.literal_eval(line)
    return reports


def check(ref):
    output = kaggle("status", ref)
    status = re.search(r"KernelWorkerStatus\.(\w+)", output)
    if not status:
        raise ValueError("Unrecognized status")
    state = status.group(1)
    result = {
        "status": state,
        "done": state in {"ERROR", "FAILED", "CANCELLED", "CANCELED", "ABORTED"},
    }
    if state == "COMPLETE":
        reports = extract(json.loads(kaggle("logs", ref)))
        result["reports"] = reports
        expected = {"training"} if "reasoning" in ref else {"ce", "rank"}
        if "parth-rank-v3/" in ref:
            expected = {"mixed", "replay"}
        if "parth-quant-v4/" in ref:
            expected = {"near", "balanced"}
        result["done"] = expected.issubset(reports)
    return result


def stamp(timestamp):
    return datetime.fromtimestamp(timestamp, UTC).isoformat(timespec="seconds")


def monitor(once=False, runs=RUNS):
    results = {}
    while True:
        for ref in runs:
            if results.get(ref, {}).get("done"):
                continue
            try:
                results[ref] = check(ref)
            except (
                OSError,
                subprocess.SubprocessError,
                ValueError,
                KeyError,
                TypeError,
                SyntaxError,
            ) as exc:
                results[ref] = {"done": False, "error": type(exc).__name__}
        now = time.time()
        done = all(item["done"] for item in results.values())
        record = {
            "checked": stamp(now),
            "next_check": None if done or once else stamp(now + INTERVAL),
            "pid": os.getpid(),
            "jobs": results,
        }
        temp = DIRECTORY / "latest.tmp"
        temp.write_text(json.dumps(record, indent=2) + "\n")
        temp.replace(DIRECTORY / "latest.json")
        with (DIRECTORY / "history.jsonl").open("a") as log:
            print(json.dumps(record), file=log)
        if done or once:
            return
        time.sleep(INTERVAL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--add", action="append", default=[], help="Additional versioned choice run")
    args = parser.parse_args()
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    with (DIRECTORY / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monitor(args.once, (*RUNS, *args.add))
