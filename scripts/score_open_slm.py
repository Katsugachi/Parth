"""Score public tasks against Open SLM f948835c77db6de953b014ac0b0f1f071bedd451.

The organizers hold ArithMark-4 privately. With no verified value, report the
public contribution to the full index and the break-even accuracy for 40.
"""

import argparse
import json
from pathlib import Path


def project(metrics, arithmark4=None):
    easy, challenge, hella, piqa = (
        metrics[name] for name in ("arc_easy", "arc_challenge", "hellaswag", "piqa")
    )
    if not all(0 <= score <= 100 for score in (easy, challenge, hella, piqa)):
        raise ValueError("Expected percentages from 0 to 100")
    arc = (easy + challenge) / 2
    public_sum = (hella - 25 + arc - 25) * 100 / 75 + (piqa - 50) * 2
    result = {
        "public_contribution": public_sum / 3.75,
        "arithmark4_must_exceed": 40 * 3.75 - public_sum + 25,
        "ceiling_at_perfect_math": (public_sum + 75) / 3.75,
    }
    if arithmark4 is not None:
        if not 0 <= arithmark4 <= 100:
            raise ValueError("Expected an ArithMark-4 percentage")
        result["intelligence_index"] = (public_sum + arithmark4 - 25) / 3.75
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--arithmark4", type=float, help="Verified score for the same checkpoint")
    args = parser.parse_args()
    report = json.loads(args.results.read_text())
    if report["limit"] is not None or report["num_fewshot"] != 0:
        parser.error("Requires a full zero-shot run")
    print(json.dumps(project(report["metrics"], args.arithmark4), indent=2))
