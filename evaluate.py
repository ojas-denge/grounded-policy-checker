"""Run a small, explicit dev or held-out claim evaluation split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from grounded import GroundedChecker


ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("dev", "heldout"))
    args = parser.parse_args()
    cases = json.loads((ROOT / "eval" / f"{args.split}.json").read_text(encoding="utf-8"))
    checker = GroundedChecker()
    total = false_supported = gold_non_support = predicted_support = true_supported = 0
    decided = 0
    rows = []
    for case in cases:
        predicted = [r.verdict for r in checker.check(case["reference"], case["answer"])]
        expected = case["expected"]
        if len(predicted) != len(expected):
            raise SystemExit(f"{case['id']}: expected {len(expected)} claim(s), got {len(predicted)}")
        for gold, verdict in zip(expected, predicted):
            total += 1
            if verdict != "needs_review":
                decided += 1
            if verdict == "supported":
                predicted_support += 1
            if gold == "supported":
                if verdict == "supported":
                    true_supported += 1
            else:
                gold_non_support += 1
                if verdict == "supported":
                    false_supported += 1
        rows.append({"id": case["id"], "expected": expected, "predicted": predicted, "pass": expected == predicted})

    report = {
        "split": args.split,
        "cases": rows,
        "claims": total,
        "exact_case_match": sum(row["pass"] for row in rows),
        "false_supported_rate": false_supported / gold_non_support if gold_non_support else None,
        "support_precision": true_supported / predicted_support if predicted_support else None,
        "decisive_coverage": decided / total if total else None,
        "note": "Small authored fixtures are regression checks, not a general accuracy estimate.",
    }
    print(json.dumps(report, indent=2))
    return 0 if all(row["pass"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
