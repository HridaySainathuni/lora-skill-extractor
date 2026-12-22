# Decisions

## 2026-11-24: Model size 1B-3B and dataset source

- **Model size:** fine-tune a small open model in the 1B-3B parameter range.
  A model this size fits on a single Colab GPU for LoRA training and serves
  cheaply with vLLM, while still being large enough to learn structured
  extraction from job posting text.
- **Dataset source:** public job postings fetched from the Remotive API
  (`https://remotive.com/api/remote-jobs`), which needs no key or login.
  The raw postings are stored as JSONL with `labels` left empty until the
  labeling step; a fixed-seed 80/20 split produces `data/train.jsonl` and
  `data/test.jsonl`. Note: the API returns the same latest 15 jobs
  regardless of the search or category parameter, so the first sample is
  15 postings. Later slices can grow the dataset from additional sources.

## 2026-11-25: Heuristic first-pass labels

- **Choice:** label each posting by matching a small curated keyword list
  (common technologies and skills such as Python, SQL, Docker, Kubernetes,
  and machine learning) case-insensitively against the description text,
  with word boundaries so short keywords do not match inside other words.
  The script is `scripts/label_postings.py`; it fills the `labels` field
  of each record in `data/raw.jsonl` before the split.
- **Alternatives considered:** hand-labeling each posting, and extracting
  labels with a language model. Hand-labeling 15-16 postings is doable but
  slow to repeat as the dataset grows; a model-based pass adds cost and
  nondeterminism for a first dataset version.
- **Why:** the heuristic gives a usable first pass for the training
  pipeline immediately, with a fixed label vocabulary that keeps the label
  set consistent. The labels are not ground truth: they only catch
  phrases on the list and can miss skills phrased differently or include
  a phrase mentioned in passing. They will be reviewed or replaced before
  training.

## 2026-12-15: Serving scaffold with keyword fallback and lazy vLLM

- **Choice:** build the Milestone 3 FastAPI scaffold (`scripts/serve.py`,
  `POST /extract`, `GET /health`) before the Milestone 2 training run
  finishes, behind one extractor interface with two backends: a keyword
  fallback that reuses the Milestone 1 heuristic labeler, and a vLLM
  backend that imports vLLM lazily on the first request and returns a
  clear 503 if vLLM is not installed. vLLM is not a declared dependency.
- **Alternatives considered:** waiting for the trained adapter before
  writing any serving code, and adding vLLM to the project dependencies.
- **Why:** the API shape, validation, and tests can be verified offline
  now, and the keyword fallback keeps the endpoint usable and honest
  about what it is. vLLM is GPU-only, so declaring it would break
  installs and tests on machines without a GPU. Milestone 3 is not done
  until a trained adapter is served through vLLM and verified.

## 2026-12-21: Benchmark harness, exact-match F1, keyword-only first run

- **Choice:** `bench/benchmark.py` scores the keyword fallback and, when
  local adapter weights are present, the LoRA adapter through the lazy
  vLLM backend, on `data/test.jsonl`. Metrics are exact-match set
  precision, recall, and F1 (micro pooled counts, macro per-record
  mean, exact-match rate) after strip, whitespace, and case
  normalization with duplicates dropped, plus per-record latency
  (mean, p50, p95, max; nearest-rank percentiles). Raw results are
  written as JSON, predictions included.
- **Alternatives considered:** fuzzy or semantic matching for near-miss
  skill names, and waiting for the adapter weights before building the
  harness. Fuzzy matching would hide exactly the output-format errors
  the fine-tune needs to be judged on, and the metric math is testable
  offline now.
- **Why keyword-only:** the adapter weights live in Google Drive, not
  in this repo, and this machine has no GPU or vLLM, so the recorded
  run (`results/benchmark_keyword_only.json`) covers the keyword
  backend only and is labeled that way in the file name, the JSON mode,
  and the README. The test labels came from the keyword heuristic
  itself, so keyword F1 1.0 holds by construction and says nothing
  about extraction quality or the adapter. The Benchmarks milestone is
  not done until the adapter runs against hand-labeled test data.
