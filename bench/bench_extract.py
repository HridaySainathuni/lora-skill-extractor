"""Benchmark /extract latency for the offline keyword backend.

This measures the scaffold only: the keyword fallback, in-process through
the FastAPI test client. It says nothing about the fine-tuned model's
latency, which needs a GPU and vLLM (Milestone 4 benchmarks). Run from
the repo root:

    python bench/bench_extract.py --requests 200
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from fastapi.testclient import TestClient  # noqa: E402
from serve import KeywordExtractor, create_app  # noqa: E402

SAMPLE = {
    "text": (
        "We are looking for a backend engineer with Python, FastAPI, "
        "PostgreSQL, Docker, and Kubernetes experience. You will build "
        "REST API services on AWS and work with machine learning teams."
    ),
    "title": "Backend Engineer",
    "company": "Acme Corp",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=200)
    args = parser.parse_args()

    client = TestClient(create_app(KeywordExtractor()))
    latencies_ms = []
    for _ in range(args.requests):
        start = time.perf_counter()
        response = client.post("/extract", json=SAMPLE)
        latencies_ms.append((time.perf_counter() - start) * 1000)
        assert response.status_code == 200, response.text

    latencies_ms.sort()
    result = {
        "backend": "keyword",
        "requests": args.requests,
        "skills_found": response.json()["skills"],
        "mean_ms": round(statistics.mean(latencies_ms), 3),
        "p50_ms": round(latencies_ms[len(latencies_ms) // 2], 3),
        "p95_ms": round(latencies_ms[int(len(latencies_ms) * 0.95)], 3),
        "max_ms": round(latencies_ms[-1], 3),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
