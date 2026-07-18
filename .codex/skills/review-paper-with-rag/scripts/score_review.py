#!/usr/bin/env python3
"""Aggregate evidence-based paper review dimensions and enforce rating caps."""

from __future__ import annotations

import argparse
import json
from typing import Any

WEIGHTS = {
    "novelty": 25,
    "empirical_effect": 25,
    "methodological_rigor": 20,
    "reproducibility": 15,
    "relevance_and_value": 15,
}


def star_for_score(score: float) -> int:
    if score >= 90:
        return 5
    if score >= 75:
        return 4
    if score >= 60:
        return 3
    if score >= 40:
        return 2
    return 1


def score_review(
    scores: dict[str, int],
    *,
    parse_status: str,
    innovation_evidence: bool,
    main_result_evidence: bool,
    key_baseline_evidence: bool,
    verified_numeric_results: bool,
) -> dict[str, Any]:
    invalid = {name: value for name, value in scores.items() if not 0 <= value <= 5}
    if invalid:
        raise ValueError(f"Scores must be integers from 0 to 5: {invalid}")

    applied_scores = dict(scores)
    reasons: list[str] = []
    if not verified_numeric_results and applied_scores["empirical_effect"] > 1:
        applied_scores["empirical_effect"] = 1
        reasons.append("No verified numeric result; empirical_effect was capped at 1/5.")

    raw_score = sum(applied_scores[name] / 5 * WEIGHTS[name] for name in WEIGHTS)
    raw_stars = star_for_score(raw_score)
    coverage = {
        "innovation": innovation_evidence,
        "main_result": main_result_evidence,
        "key_baseline": key_baseline_evidence,
    }

    if parse_status == "failed":
        reasons.append("Target paper parsing failed; rating withheld.")
        final_stars: int | None = None
        recommendation = "insufficient_evidence"
    else:
        star_cap = 5
        if not all(coverage.values()):
            star_cap = min(star_cap, 4)
            reasons.append("At least one core evidence category lacks grade-A evidence.")
        if not main_result_evidence or not verified_numeric_results:
            star_cap = min(star_cap, 3)
            reasons.append(
                "Main numeric result is not verified; final rating is capped at 3 stars."
            )
        final_stars = min(raw_stars, star_cap)
        if final_stars >= 4:
            recommendation = "recommend"
        elif final_stars == 3:
            recommendation = "conditional"
        else:
            recommendation = "not_recommend"

    return {
        "input_scores": scores,
        "applied_scores": applied_scores,
        "weights": WEIGHTS,
        "raw_score_0_100": round(raw_score, 1),
        "raw_stars": raw_stars,
        "evidence_coverage": coverage,
        "verified_numeric_results": verified_numeric_results,
        "cap_applied": bool(reasons),
        "cap_reason": " ".join(dict.fromkeys(reasons)) or None,
        "final_stars": final_stars,
        "recommendation": recommendation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--novelty", type=int, required=True)
    parser.add_argument("--empirical-effect", type=int, required=True)
    parser.add_argument("--methodological-rigor", type=int, required=True)
    parser.add_argument("--reproducibility", type=int, required=True)
    parser.add_argument("--relevance-and-value", type=int, required=True)
    parser.add_argument("--parse-status", choices=("complete", "partial", "failed"), required=True)
    parser.add_argument("--innovation-evidence", action="store_true")
    parser.add_argument("--main-result-evidence", action="store_true")
    parser.add_argument("--key-baseline-evidence", action="store_true")
    parser.add_argument("--verified-numeric-results", action="store_true")
    args = parser.parse_args()

    try:
        result = score_review(
            {
                "novelty": args.novelty,
                "empirical_effect": args.empirical_effect,
                "methodological_rigor": args.methodological_rigor,
                "reproducibility": args.reproducibility,
                "relevance_and_value": args.relevance_and_value,
            },
            parse_status=args.parse_status,
            innovation_evidence=args.innovation_evidence,
            main_result_evidence=args.main_result_evidence,
            key_baseline_evidence=args.key_baseline_evidence,
            verified_numeric_results=args.verified_numeric_results,
        )
    except ValueError as exc:
        parser.error(str(exc))
        return
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
