"""Benchmark skill extraction on the test split: keyword fallback vs adapter.

Scores each backend on ``data/test.jsonl`` with exact-match precision,
recall, and F1, plus per-record latency, and writes the raw results as
JSON. Run from the repo root:

    python bench/benchmark.py
    python bench/benchmark.py --adapter-path outputs/lora-adapter --repeats 1

The keyword fallback always runs: it is the Milestone 1 heuristic labeler
and needs no GPU, model download, or network. The LoRA adapter runs only
when its weights are present locally (``--adapter-path`` or the
``LORA_ADAPTER_PATH`` environment variable, pointing at a directory that
holds ``adapter_config.json`` and an adapter weights file). The trained
weights live in Google Drive, not in this repo, so without a local copy
the run is labeled keyword-only in the output and no adapter numbers are
reported. When the adapter is present it is served through the same lazy
vLLM backend as ``scripts/serve.py``, which needs vLLM and a GPU.

Exact match means set comparison after light normalization (strip,
collapse inner whitespace, casefold, drop duplicates). There is no fuzzy
or semantic matching: "ML" does not match "machine learning". Note the
test labels were themselves produced by the keyword heuristic, so the
keyword backend scores a perfect F1 by construction. That number checks
the harness, not extraction quality. A meaningful comparison needs
hand-labeled test data and the adapter weights.
"""

import argparse
import json
import os
import statistics
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from label_postings import label_text, load_jsonl  # noqa: E402

DEFAULT_TEST_FILE = Path("data/test.jsonl")
KEYWORD_ONLY_OUTPUT = Path("results/benchmark_keyword_only.json")
WITH_ADAPTER_OUTPUT = Path("results/benchmark.json")
ADAPTER_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")

# An extractor takes (description, title, company) and returns skills.
Extractor = Callable[[str, str, str], list[str]]


def normalize_skill(skill: str) -> str:
    """Normalize one skill string for exact-match comparison."""
    return " ".join(skill.strip().casefold().split())


def normalize_skills(skills: Iterable[str]) -> set[str]:
    """Normalize a skill list into a set, dropping blanks and duplicates."""
    return {normalized for skill in skills if (normalized := normalize_skill(skill))}


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Precision, recall, and F1 from true/false positive/negative counts.

    A denominator of zero scores 1.0 only when there was nothing to get
    wrong on that side: no predictions and no gold labels is a perfect
    empty answer, while predicting nothing when gold labels exist gives
    recall 0.0 (and F1 0.0 through the fn count).
    """
    if tp + fp == 0:
        precision = 1.0 if fn == 0 else 0.0
    else:
        precision = tp / (tp + fp)
    if tp + fn == 0:
        recall = 1.0 if fp == 0 else 0.0
    else:
        recall = tp / (tp + fn)
    if precision + recall == 0:
        return precision, recall, 0.0
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def score_predictions(
    gold: list[list[str]], predicted: list[list[str]]
) -> dict:
    """Exact-match metrics for one backend over the whole test split.

    Reports micro precision/recall/F1 (counts pooled across records),
    macro F1 (mean of per-record F1), and the exact-match rate (share of
    records whose predicted set equals the gold set exactly).
    """
    if len(gold) != len(predicted):
        raise ValueError(
            f"gold has {len(gold)} records but predicted has {len(predicted)}"
        )
    if not gold:
        raise ValueError("cannot score an empty test split")

    total_tp = total_fp = total_fn = 0
    per_record_f1 = []
    exact_matches = 0
    for gold_skills, predicted_skills in zip(gold, predicted, strict=True):
        gold_set = normalize_skills(gold_skills)
        predicted_set = normalize_skills(predicted_skills)
        tp = len(gold_set & predicted_set)
        fp = len(predicted_set - gold_set)
        fn = len(gold_set - predicted_set)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        per_record_f1.append(precision_recall_f1(tp, fp, fn)[2])
        if gold_set == predicted_set:
            exact_matches += 1

    precision, recall, f1 = precision_recall_f1(total_tp, total_fp, total_fn)
    return {
        "records": len(gold),
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_f1": statistics.mean(per_record_f1),
        "exact_match_rate": exact_matches / len(gold),
        "exact_matches": exact_matches,
    }


def percentile(sorted_values: list[float], pct: float) -> float:
    """Nearest-rank percentile of an already-sorted, non-empty list."""
    if not sorted_values:
        raise ValueError("percentile of an empty list")
    rank = max(1, -(-len(sorted_values) * pct // 100))  # ceil(n * pct / 100)
    return sorted_values[min(rank, len(sorted_values)) - 1]


def latency_stats(latencies_ms: list[float]) -> dict:
    """Mean/p50/p95/max latency in milliseconds."""
    if not latencies_ms:
        raise ValueError("no latencies to summarize")
    ordered = sorted(latencies_ms)
    return {
        "calls": len(ordered),
        "mean_ms": statistics.mean(ordered),
        "p50_ms": percentile(ordered, 50),
        "p95_ms": percentile(ordered, 95),
        "max_ms": ordered[-1],
    }


def adapter_status(adapter_path: str | Path | None) -> dict:
    """Check whether LoRA adapter weights are present locally.

    Present means the directory exists and holds both
    ``adapter_config.json`` and a weights file. The config alone (which
    is all this repo carries, in ``results/``) is not runnable.
    """
    if not adapter_path:
        return {
            "present": False,
            "path": None,
            "reason": (
                "no adapter path given (--adapter-path or LORA_ADAPTER_PATH); "
                "the trained weights live in Google Drive, not in this repo"
            ),
        }
    path = Path(adapter_path)
    if not path.is_dir():
        return {
            "present": False,
            "path": str(path),
            "reason": f"adapter directory {path} does not exist locally",
        }
    missing = []
    if not (path / "adapter_config.json").is_file():
        missing.append("adapter_config.json")
    if not any((path / name).is_file() for name in ADAPTER_WEIGHT_FILES):
        missing.append(" or ".join(ADAPTER_WEIGHT_FILES))
    if missing:
        return {
            "present": False,
            "path": str(path),
            "reason": f"adapter directory {path} is missing {', '.join(missing)}",
        }
    return {"present": True, "path": str(path), "reason": None}


def keyword_extract(text: str, title: str = "", company: str = "") -> list[str]:
    """Keyword fallback backend: the Milestone 1 heuristic labeler."""
    return label_text(text)


def build_adapter_extractor(adapter_path: str, model_path: str | None) -> Extractor:
    """Wrap the lazy vLLM backend from serve.py as a benchmark extractor.

    Imported here, not at module top, so the keyword-only path needs
    neither FastAPI nor vLLM. The vLLM engine itself still loads lazily
    on the first extract call.
    """
    from serve import VllmExtractor
    from train import DEFAULT_MODEL

    backend = VllmExtractor(
        model_path=model_path or DEFAULT_MODEL,
        adapter_path=adapter_path,
    )
    return lambda text, title, company: backend.extract(
        text, title=title, company=company
    )


def run_backend(
    name: str, extract: Extractor, records: list[dict], repeats: int
) -> dict:
    """Score one backend on the test split and time it.

    Predictions come from the first pass. Latency covers every call
    across all repeats, so a cheap backend can be timed over more calls
    than the split has records; use ``--repeats 1`` for the adapter.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    predicted: list[list[str]] = []
    latencies_ms: list[float] = []
    for repeat in range(repeats):
        for record in records:
            start = time.perf_counter()
            skills = extract(
                record.get("description", ""),
                record.get("title", ""),
                record.get("company", ""),
            )
            latencies_ms.append((time.perf_counter() - start) * 1000)
            if repeat == 0:
                predicted.append(list(skills))

    gold = [record.get("labels", []) for record in records]
    return {
        "backend": name,
        "metrics": score_predictions(gold, predicted),
        "latency": latency_stats(latencies_ms),
        "repeats": repeats,
        "predictions": [
            {
                "posting_id": record.get("posting_id"),
                "gold": gold_skills,
                "predicted": predicted_skills,
            }
            for record, gold_skills, predicted_skills in zip(
                records, gold, predicted, strict=True
            )
        ],
    }


def run_benchmark(
    records: list[dict],
    adapter_path: str | Path | None = None,
    model_path: str | None = None,
    repeats: int = 10,
    adapter_extract: Extractor | None = None,
) -> dict:
    """Run the keyword backend, plus the adapter when its weights exist.

    ``adapter_extract`` lets tests inject a fake adapter backend; in real
    runs it is built from the vLLM serving backend when weights are
    present. Without local weights the result is labeled keyword-only
    and the adapter section records why it did not run.
    """
    status = adapter_status(adapter_path)
    backends = {"keyword": run_backend("keyword", keyword_extract, records, repeats)}

    if status["present"]:
        extract = adapter_extract or build_adapter_extractor(
            str(adapter_path), model_path
        )
        backends["adapter"] = run_backend("adapter", extract, records, repeats)
        mode = "keyword-vs-adapter"
        adapter_section = {**status, "status": "ran"}
    else:
        mode = "keyword-only"
        adapter_section = {**status, "status": "not_run"}

    return {
        "mode": mode,
        "test_records": len(records),
        "metric": (
            "exact-match set precision/recall/F1 after strip/casefold "
            "normalization; no fuzzy or semantic matching"
        ),
        "caveat": (
            "test labels were produced by the keyword heuristic itself, so "
            "the keyword backend scores F1 1.0 by construction; that checks "
            "the harness, not extraction quality. The adapter comparison "
            "needs the weights from Google Drive, a GPU with vLLM, and "
            "hand-labeled test data to mean anything."
        ),
        "adapter": adapter_section,
        "backends": backends,
    }


def default_output_path(adapter_present: bool) -> Path:
    """Keyword-only runs get a plainly named file, never a bare benchmark."""
    return WITH_ADAPTER_OUTPUT if adapter_present else KEYWORD_ONLY_OUTPUT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE)
    parser.add_argument(
        "--adapter-path",
        default=os.environ.get("LORA_ADAPTER_PATH") or None,
        help="Local LoRA adapter directory. Default: $LORA_ADAPTER_PATH. "
        "Without local weights the run is keyword-only.",
    )
    parser.add_argument(
        "--model-path",
        default=os.environ.get("MODEL_PATH") or None,
        help="Base model for the adapter backend. Default: $MODEL_PATH or "
        "the Milestone 2 training base.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=10,
        help="Passes over the test split for latency timing (default 10; "
        "use 1 when the adapter runs). Predictions come from pass one.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Raw JSON output path. Default: results/benchmark_keyword_only.json, "
        "or results/benchmark.json when the adapter ran.",
    )
    args = parser.parse_args()

    records = load_jsonl(args.test_file)
    result = run_benchmark(
        records,
        adapter_path=args.adapter_path,
        model_path=args.model_path,
        repeats=args.repeats,
    )
    result["test_file"] = str(args.test_file)

    output = args.output or default_output_path(result["adapter"]["present"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"mode: {result['mode']} ({result['test_records']} test records)")
    for name, backend in result["backends"].items():
        metrics = backend["metrics"]
        latency = backend["latency"]
        print(
            f"{name}: precision {metrics['precision']:.3f} "
            f"recall {metrics['recall']:.3f} F1 {metrics['f1']:.3f} "
            f"macro F1 {metrics['macro_f1']:.3f} "
            f"exact match {metrics['exact_match_rate']:.3f} "
            f"mean latency {latency['mean_ms']:.3f} ms "
            f"p95 {latency['p95_ms']:.3f} ms over {latency['calls']} calls"
        )
    if result["mode"] == "keyword-only":
        print(f"adapter not run: {result['adapter']['reason']}")
    print(f"raw results: {output}")


if __name__ == "__main__":
    main()
