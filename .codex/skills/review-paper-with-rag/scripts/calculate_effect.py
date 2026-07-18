#!/usr/bin/env python3
"""Calculate an evidence-approved baseline-to-paper effect without guessing comparability."""

from __future__ import annotations

import argparse
import json
from typing import Any


def calculate(
    baseline: float,
    paper_value: float,
    *,
    direction: str,
    unit: str,
    comparable: bool,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "baseline": baseline,
        "paper_value": paper_value,
        "direction": direction,
        "unit": unit,
        "comparable": comparable,
        "absolute_delta": None,
        "improvement_delta": None,
        "improvement_unit": None,
        "relative_improvement_pct": None,
    }
    if not comparable:
        return result
    raw_delta = paper_value - baseline
    improvement = raw_delta if direction == "higher" else -raw_delta
    result["absolute_delta"] = round(raw_delta, 12)
    result["improvement_delta"] = round(improvement, 12)
    result["improvement_unit"] = "percentage_points" if unit == "percentage" else unit
    if baseline != 0:
        result["relative_improvement_pct"] = round(improvement / abs(baseline) * 100, 6)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=float, required=True)
    parser.add_argument("--paper-value", type=float, required=True)
    parser.add_argument("--direction", choices=("higher", "lower"), required=True)
    parser.add_argument(
        "--unit",
        required=True,
        help="Use 'percentage' for percentage-point metrics; otherwise pass the metric unit",
    )
    parser.add_argument(
        "--comparable",
        action="store_true",
        help="Confirm that task, split, metric, scale, and training setup are comparable",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            calculate(
                args.baseline,
                args.paper_value,
                direction=args.direction,
                unit=args.unit,
                comparable=args.comparable,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
