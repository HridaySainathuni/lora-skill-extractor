"""Tests for the benchmark harness metric math and keyword-only labeling.

Offline only: a fake extractor stands in for the adapter, so these tests
need no GPU, no vLLM, and no adapter weights.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from benchmark import (  # noqa: E402
    KEYWORD_ONLY_OUTPUT,
    WITH_ADAPTER_OUTPUT,
    adapter_status,
    default_output_path,
    latency_stats,
    normalize_skills,
    percentile,
    precision_recall_f1,
    run_benchmark,
    score_predictions,
)
from label_postings import load_jsonl  # noqa: E402

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_perfect_predictions_score_one():
    metrics = score_predictions(
        [["Python", "SQL"], ["Docker"]],
        [["Python", "SQL"], ["Docker"]],
    )
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["exact_match_rate"] == 1.0
    assert metrics["true_positives"] == 3
    assert metrics["false_positives"] == 0
    assert metrics["false_negatives"] == 0


def test_partial_overlap_counts_tp_fp_fn():
    # Gold {Python, SQL, Docker}, predicted {Python, Rust}:
    # tp=1, fp=1, fn=2, precision 1/2, recall 1/3, F1 0.4.
    metrics = score_predictions(
        [["Python", "SQL", "Docker"]],
        [["Python", "Rust"]],
    )
    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 2
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(1 / 3)
    assert metrics["f1"] == pytest.approx(0.4)
    assert metrics["exact_match_rate"] == 0.0


def test_micro_and_macro_f1_can_differ():
    # Record 1 perfect (2 labels), record 2 all wrong (1 label).
    # Micro: tp=2, fp=1, fn=1 -> P=R=F1=2/3. Macro: (1 + 0) / 2 = 0.5.
    metrics = score_predictions(
        [["Python", "SQL"], ["Docker"]],
        [["Python", "SQL"], ["Rust"]],
    )
    assert metrics["f1"] == pytest.approx(2 / 3)
    assert metrics["macro_f1"] == pytest.approx(0.5)
    assert metrics["exact_match_rate"] == pytest.approx(0.5)
    assert metrics["exact_matches"] == 1


def test_empty_gold_and_empty_prediction_is_exact_match():
    metrics = score_predictions([[]], [[]])
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["exact_match_rate"] == 1.0


def test_empty_prediction_with_gold_scores_zero():
    metrics = score_predictions([["Python"]], [[]])
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0


def test_prediction_with_empty_gold_scores_zero():
    metrics = score_predictions([[]], [["Python"]])
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0


def test_normalization_ignores_case_whitespace_and_duplicates():
    assert normalize_skills([" Python ", "python", "machine  learning", ""]) == {
        "python",
        "machine learning",
    }
    metrics = score_predictions(
        [["Python", "machine learning"]],
        [["python", "Python", " Machine Learning "]],
    )
    assert metrics["f1"] == 1.0
    assert metrics["exact_match_rate"] == 1.0


def test_exact_match_has_no_fuzzy_matching():
    metrics = score_predictions([["machine learning"]], [["ML"]])
    assert metrics["f1"] == 0.0
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1


def test_score_predictions_rejects_mismatched_and_empty_inputs():
    with pytest.raises(ValueError):
        score_predictions([["Python"]], [])
    with pytest.raises(ValueError):
        score_predictions([], [])


def test_precision_recall_f1_zero_counts():
    assert precision_recall_f1(0, 0, 0) == (1.0, 1.0, 1.0)
    assert precision_recall_f1(0, 0, 3) == (0.0, 0.0, 0.0)
    assert precision_recall_f1(0, 2, 0) == (0.0, 0.0, 0.0)
    precision, recall, f1 = precision_recall_f1(3, 1, 1)
    assert precision == pytest.approx(0.75)
    assert recall == pytest.approx(0.75)
    assert f1 == pytest.approx(0.75)


def test_percentile_is_nearest_rank():
    values = [float(i) for i in range(1, 101)]  # 1..100, already sorted
    assert percentile(values, 50) == 50.0
    assert percentile(values, 95) == 95.0
    assert percentile(values, 100) == 100.0
    assert percentile([7.0], 95) == 7.0
    with pytest.raises(ValueError):
        percentile([], 50)


def test_latency_stats_summarizes_calls():
    stats = latency_stats([4.0, 1.0, 2.0, 3.0])
    assert stats["calls"] == 4
    assert stats["mean_ms"] == pytest.approx(2.5)
    assert stats["p50_ms"] == 2.0  # nearest-rank: ceil(4 * 0.5) = 2nd value
    assert stats["p95_ms"] == 4.0
    assert stats["max_ms"] == 4.0
    with pytest.raises(ValueError):
        latency_stats([])


def test_adapter_status_without_path_is_not_present():
    status = adapter_status(None)
    assert status["present"] is False
    assert "Google Drive" in status["reason"]


def test_adapter_status_missing_directory(tmp_path):
    status = adapter_status(tmp_path / "nope")
    assert status["present"] is False
    assert "does not exist" in status["reason"]


def test_adapter_status_config_alone_is_not_runnable(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    status = adapter_status(tmp_path)
    assert status["present"] is False
    assert "adapter_model.safetensors" in status["reason"]


def test_adapter_status_present_with_config_and_weights(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")
    status = adapter_status(tmp_path)
    assert status["present"] is True
    assert status["reason"] is None


def test_default_output_path_labels_keyword_only_runs():
    assert default_output_path(adapter_present=False) == KEYWORD_ONLY_OUTPUT
    assert "keyword_only" in KEYWORD_ONLY_OUTPUT.name
    assert default_output_path(adapter_present=True) == WITH_ADAPTER_OUTPUT


SAMPLE_RECORDS = [
    {
        "posting_id": "1",
        "title": "Backend Engineer",
        "company": "Acme Corp",
        "description": "Python and Docker experience required.",
        "labels": ["Python", "Docker"],
    },
    {
        "posting_id": "2",
        "title": "Writer",
        "company": "Example",
        "description": "Strong communication skills.",
        "labels": ["communication"],
    },
]


def test_run_benchmark_without_adapter_is_keyword_only():
    result = run_benchmark(SAMPLE_RECORDS, adapter_path=None, repeats=2)
    assert result["mode"] == "keyword-only"
    assert result["adapter"]["status"] == "not_run"
    assert result["adapter"]["present"] is False
    assert list(result["backends"]) == ["keyword"]
    keyword = result["backends"]["keyword"]
    assert keyword["metrics"]["f1"] == 1.0
    assert keyword["latency"]["calls"] == 2 * len(SAMPLE_RECORDS)
    assert keyword["predictions"][0]["predicted"] == ["Python", "Docker"]


def test_run_benchmark_with_fake_adapter_compares_both(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")

    def fake_adapter(text, title, company):
        # Finds Python only: record 1 misses Docker, record 2 is empty.
        return ["Python"] if "Python" in text else []

    result = run_benchmark(
        SAMPLE_RECORDS,
        adapter_path=tmp_path,
        repeats=1,
        adapter_extract=fake_adapter,
    )
    assert result["mode"] == "keyword-vs-adapter"
    assert result["adapter"]["status"] == "ran"
    adapter = result["backends"]["adapter"]
    # tp=1 (Python), fp=0, fn=2 (Docker, communication).
    assert adapter["metrics"]["precision"] == 1.0
    assert adapter["metrics"]["recall"] == pytest.approx(1 / 3)
    assert adapter["metrics"]["f1"] == pytest.approx(0.5)
    assert adapter["latency"]["calls"] == len(SAMPLE_RECORDS)


def test_keyword_backend_on_real_test_split_scores_one_by_construction():
    # The test labels came from the same keyword heuristic, so this only
    # proves the harness reads the split and scores it consistently.
    records = load_jsonl(DATA_DIR / "test.jsonl")
    result = run_benchmark(records, adapter_path=None, repeats=1)
    assert result["mode"] == "keyword-only"
    assert result["test_records"] == len(records) == 4
    metrics = result["backends"]["keyword"]["metrics"]
    assert metrics["f1"] == 1.0
    assert metrics["exact_match_rate"] == 1.0
    assert "by construction" in result["caveat"]
