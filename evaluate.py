from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PaperLightRAG evidence retrieval")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--mode", default="mix", choices=["naive", "local", "global", "hybrid", "mix"]
    )
    args = parser.parse_args()

    cases = [
        json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line
    ]
    page_hits = 0
    modality_hits = 0
    latencies: list[float] = []
    with httpx.Client(base_url=args.api, timeout=180) as client:
        for case in cases:
            started = time.perf_counter()
            response = client.post(
                "/api/query",
                json={
                    "question": case["question"],
                    "document_ids": case.get("document_ids", []),
                    "mode": args.mode,
                    "history": [],
                },
            )
            response.raise_for_status()
            result = response.json()
            latencies.append(time.perf_counter() - started)
            pages = {item["page"] for item in result["citations"]}
            modalities = {item["modality"] for item in result["citations"]}
            page_hits += bool(pages & set(case.get("expected_pages", [])))
            modality_hits += bool(modalities & set(case.get("expected_modalities", [])))

    total = len(cases) or 1
    print(
        json.dumps(
            {
                "mode": args.mode,
                "cases": len(cases),
                "page_hit_rate": page_hits / total,
                "modality_hit_rate": modality_hits / total,
                "average_latency_seconds": sum(latencies) / total,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
