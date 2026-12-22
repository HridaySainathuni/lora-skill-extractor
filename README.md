# lora-skill-extractor

LoRA fine-tune of a small open model (1B-3B parameters) to extract structured
skills and requirements from job postings. The fine-tuned model will be served
with vLLM behind a FastAPI endpoint and benchmarked against an API model on
accuracy, latency, and cost per 1,000 requests.

## Planned milestones

1. **Dataset build** (merged): collect public job postings, label
   them with heuristic skill tags, and split them into train and test sets.
2. **Training** (done): LoRA fine-tune of Qwen2.5-1.5B-Instruct on the
   labeled training set, run on a free Colab Tesla T4 on Dec 16, 2026.
   Final loss 0.7335 over 3 epochs, 9 training examples, effective batch 8,
   18.5M trainable parameters (1.18 percent). Raw log in
   `results/training_metrics.json`, adapter config in
   `results/adapter_config.json`. The adapter weights live in Google Drive
   at `MyDrive/lora-skill-extractor-adapter`, not in this repo. No eval
   metrics were produced; the dataset is 16 heuristic-labelled postings, so
   this proves the training pipeline, not extraction quality.
3. **Serving** (scaffold only, not done): FastAPI endpoint with a keyword
   fallback backend and a lazy vLLM backend. It is not done until a
   trained adapter is served through vLLM and verified end to end.
4. **Benchmarks** (harness only, not done): compare the fine-tuned model
   against an API model on accuracy, latency, and cost per 1,000
   requests. The harness in `bench/benchmark.py` scores the keyword
   fallback and, when its weights are present locally, the LoRA adapter
   on the test split. The only run recorded so far is keyword-only (see
   Benchmarks below), so no adapter or API-model comparison exists yet
   and this milestone is not done.

## Dataset

Source: public job postings from the Remotive API
(`https://remotive.com/api/remote-jobs`), which needs no key or login.
The current sample is 16 postings.

Fields, one JSON object per line in `data/raw.jsonl`:

```json
{
  "posting_id": "1234567",
  "title": "Software Engineer",
  "company": "Example Corp",
  "description": "We are looking for...",
  "labels": ["Python", "SQL"]
}
```

`labels` holds skill and requirement strings drawn from the curated
keyword list in `scripts/label_postings.py`. The labels are heuristic: a
label is added when its phrase appears in the description text, matched
case-insensitively. They are a first pass for the training pipeline, not
ground truth, and will be reviewed or replaced before training.

`data/train.jsonl` (12 records) and `data/test.jsonl` (4 records) are the
80/20 split of the raw postings, produced with a fixed seed so the split
is reproducible.

## Usage

Collect postings (public Remotive API, no key or login needed):

```bash
python scripts/collect_postings.py --limit 50 --output data/raw.jsonl
```

Label postings with heuristic skill tags:

```bash
python scripts/label_postings.py --input data/raw.jsonl --output data/raw.jsonl
```

Split into train and test sets:

```bash
python scripts/split_dataset.py --input data/raw.jsonl --seed 42
```

Run the tests:

```bash
pytest
ruff check .
```

## Serving (scaffold)

`scripts/serve.py` is a FastAPI app with `GET /health` and
`POST /extract`. The request body is `{"text": "...", "title": "...",
"company": "..."}` (title and company optional); the response is
`{"skills": [...], "backend": "..."}`. Empty text is rejected with 422.

Two backends sit behind one extractor interface, chosen with the
`EXTRACTOR_BACKEND` environment variable:

- `keyword` (default): the Milestone 1 heuristic labeler. Runs offline
  with no GPU, but only finds phrases from the curated keyword list.
- `vllm`: the fine-tuned model served with vLLM. vLLM is imported lazily
  on the first request, so the app starts without it; if it is not
  installed, `/extract` returns 503 with a clear error. Set `MODEL_PATH`
  for the base model and `LORA_ADAPTER_PATH` for the trained adapter.
  This path is untested until the Milestone 2 training run produces an
  adapter on a GPU machine.

```bash
pip install -e ".[serving]"
uvicorn serve:app --app-dir scripts --port 8000
curl localhost:8000/health
curl -X POST localhost:8000/extract \
  -H 'content-type: application/json' \
  -d '{"text": "Python and Docker experience required."}'
```

`bench/bench_extract.py` measures `/extract` latency for the keyword
backend in-process. It measures the scaffold only, not model latency.

## Benchmarks (keyword-only so far)

`bench/benchmark.py` scores backends on `data/test.jsonl` (4 records)
with exact-match set precision, recall, and F1 (micro and macro, plus
the exact-match rate), and per-record latency. Exact match allows only
strip, whitespace, and case normalization, with duplicates dropped.
There is no fuzzy or semantic matching, so "ML" does not match
"machine learning".

```bash
python bench/benchmark.py
python bench/benchmark.py --adapter-path outputs/lora-adapter --repeats 1
```

The keyword fallback always runs offline. The adapter runs only when
`--adapter-path` (or `LORA_ADAPTER_PATH`) points at a local directory
holding `adapter_config.json` and a weights file, served through the
lazy vLLM backend, which needs vLLM and a GPU. The trained weights live
in Google Drive at `MyDrive/lora-skill-extractor-adapter`, not in this
repo, so the recorded run is keyword-only:
`results/benchmark_keyword_only.json` (mode `keyword-only`, adapter
`not_run`). Keyword precision, recall, and F1 are all 1.0 with mean
latency about 2.3 ms per record over 40 calls, but the test labels were
produced by the same keyword heuristic, so that perfect score holds by
construction. It checks the harness, not extraction quality. A real
comparison needs the adapter weights downloaded, a GPU with vLLM, and
hand-labeled test data. No training or adapter quality claim follows
from the keyword-only run, and the Benchmarks milestone stays not done
until that comparison runs.
