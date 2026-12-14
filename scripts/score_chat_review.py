"""Reveal blind chat results only after every answer has been rated."""

import argparse
import json
from collections import Counter
from pathlib import Path


def score(folder):
    sheet = json.loads((folder / "review.json").read_text())
    marks = json.loads((folder / "judgments.json").read_text())
    if not sheet or marks.keys() != sheet.keys():
        raise ValueError("Rate every prompt")
    for prompt, row in sheet.items():
        grades = marks[prompt]
        if (
            not isinstance(grades, list)
            or len(grades) != len(row["answers"])
            or any(g not in ("fail", "fluent", "useful", "both") for g in grades)
        ):
            raise ValueError(f"Missing or invalid grades for {prompt}")

    key = json.loads((folder / "key.json").read_text())
    models = key[next(iter(sheet))]
    totals = {path: Counter() for path in models}
    if len(totals) != len(models) or key.keys() != sheet.keys():
        raise ValueError("Invalid review key")
    for prompt, row in sheet.items():
        if sorted(key[prompt]) != sorted(models):
            raise ValueError(f"Inconsistent key for {prompt}")
        for path, grade, reply in zip(
            key[prompt], marks[prompt], row["answers"], strict=True
        ):
            totals[path].update(
                prompts=1,
                fluent=int(grade in ("fluent", "both")),
                useful=int(grade in ("useful", "both")),
                both=int(grade == "both"),
                stopped=int(reply["stopped"]),
            )
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(score(parser.parse_args().folder), indent=2))
