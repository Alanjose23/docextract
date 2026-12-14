# docextract: three receipt-extraction pipelines, compared on accuracy, cost and speed

[Live demo: TODO] · [2-minute video: TODO] · [Write-up: TODO]

The same receipts go through three pipelines, each run on three model tiers. Arithmetic checks and agreement between pipelines decide what a person must review.

| | Pipeline | Reads the image with | Then |
|---|---|---|---|
| **A** | document model → LLM mapper | PaddleOCR-VL-1.6 on vLLM (GLM-OCR on Ollama for CPU runs) | a text LLM maps the text onto `Receipt` |
| **B** | vision-language model | the VLM itself | returns `Receipt` JSON directly |
| **C** | classic OCR → LLM mapper (the baseline) | Tesseract (`--psm 6`) | the same mapper prompt as A |

Model tiers: `claude-opus-5-5` (frontier), `claude-haiku-5-5` (cheaper, same provider), and small open models on Ollama or vLLM (`qwen3:4b-instruct` as mapper, `qwen3-vl:2b-instruct` as VLM).

## Results

**Headline table: pending the full runs** (hosted tiers need an API key; PaddleOCR-VL-1.6 needs a rented GPU). `evals/report.py --split test` writes it to `evals/results/summary_test.md`.

First measured numbers: a smoke run of the open tier on the first **10 CORD dev receipts**, on a CPU-only laptop (i5-8250U) priced at an assumed $0.34/hour. With n = 10, read these as "the pipeline works", not as a ranking.

| run | total | subtotal | tax | line-item F1 | all fields right | failed | $ / 1k pages | p50 s |
|---|---|---|---|---|---|---|---|---|
| A: GLM-OCR → qwen3:4b | 90% | 67% | 0% | 64% | 30% | 0 | $8.32 | 91 |
| B: qwen3-vl:2b | 70% | 0% | 0% | 41% | 30% | 1 | $5.29 | 61 |
| C: Tesseract → qwen3:4b | 30% | 17% | 0% | 20% | 10% | 0 | $1.71 | 16 |

What the smoke run already shows:
- **Reading quality drives the score.** A and C share the mapper model and prompt, and A's document model gets the total right three times as often as Tesseract.
- **Tax is 0% everywhere.** The small models leave it null or copy the tax *rate* ("10%"). The 2B vision model never fills in subtotal.
- **Small open models fail in their own ways.** One B receipt hit Ollama's "token repeat limit": a greedy-decoding loop, scored as a failure. On 1 of the 10 receipts, B also listed summary lines (NETI AMT, TAX AMT, TOTAL) as line items.
- **Two of the guide's four arithmetic rules misfire on correct labels.** They are dropped by calibration; see the table in DECISIONS.md.

## How it works

```mermaid
flowchart LR
  img[receipt image<br/>resized once, ≤1568 px] --> A1[PaddleOCR-VL / GLM-OCR] --> M[LLM mapper<br/>shared prompt]
  img --> C1[Tesseract] --> M
  img --> B[vision LLM]
  M --> R[Receipt JSON<br/>Pydantic-validated]
  B --> R
  R --> S[scoring vs gold<br/>evals/]
  R --> K[checks + agreement] --> Q{risk ≥ 0.5?}
  Q -- yes --> H[review queue<br/>correction → labeled data]
  Q -- no --> OK[auto-accept]
```

- **One schema** (`receipt_schema.py`): amounts stay as printed text, and `parse_amount` normalizes them the same way for every pipeline.
- **One wrapper for every model call** (`llm_budget.TrackedLLM`): it caches responses, records cost and latency, and stops at a USD budget. Reruns are free and identical.
- **Two adapters** (`models.py`): Claude through the Anthropic SDK with structured output, and an OpenAI-compatible client that covers both Ollama and vLLM.
- **Scoring** (`doc_metrics.py`, `evaluation.py`): only the fields a dataset labels; line items are matched one-to-one with the Hungarian algorithm.
- **Review routing** (`review.py`): rules calibrated on dev gold labels, plus the share of other runs that read a different total. Riskiest documents are reviewed first, which traces the accuracy-vs-review curve.

## Run it yourself

```bash
uv sync && sudo apt install tesseract-ocr          # or: brew install tesseract
uv run python evals/fetch_data.py                  # CORD + SROIE, frozen into evals/datasets/
scripts/setup_ollama.sh                            # open-tier models (no sudo, CPU is fine)
uv run python evals/run_eval.py --split dev --pipeline C --model qwen3:4b-instruct --limit 10
uv run python evals/report.py --split dev          # evals/results/summary_dev.md, curve, gallery
uv run uvicorn app.main:app                        # demo on http://localhost:8000
```

Hosted models need a key: `cp .env.example .env`, set `ANTHROPIC_API_KEY`, and prefix commands with `uv run --env-file .env`.
The demo defaults to `claude-haiku-5-5`. For a fully local demo, set `DEMO_MAPPER_MODEL=qwen3:4b-instruct DEMO_VLM_MODEL=qwen3-vl:2b-instruct DEMO_PARSER_MODEL=glm-ocr:q8_0`. In Docker: `docker compose up --build`.

### The full matrix

```bash
E="uv run --env-file .env python evals/run_eval.py --split test"
for m in claude-opus-5-5 claude-haiku-5-5; do
  $E --pipeline B --model $m; $E --pipeline C --model $m
  $E --pipeline A --model $m --parser PaddlePaddle/PaddleOCR-VL-1.6 --parser-url http://<gpu-host>:8000/v1
done
$E --pipeline B --model qwen3-vl:2b-instruct --usd-per-hour 0.34
$E --pipeline C --model qwen3:4b-instruct --usd-per-hour 0.34
$E --pipeline A --model qwen3:4b-instruct --parser PaddlePaddle/PaddleOCR-VL-1.6 --parser-url http://<gpu-host>:8000/v1 --usd-per-hour <gpu $/h>
uv run python evals/report.py --split test
```

Pipeline A on a rented GPU: `vllm serve PaddlePaddle/PaddleOCR-VL-1.6 --trust-remote-code`, then run every A variant in that one session. Raw outputs are saved per document, so scoring never needs the GPU again.
Hosted runs are capped by `--budget` (USD per model per run, default 5). Every run resumes where it stopped.

## Evaluation

- **Splits** (frozen in `evals/datasets/*.jsonl`, never edited):
  - `dev`: CORD v2 validation, 100 receipts
  - `test`: CORD v2 test (100) + the first 100 SROIE test receipts by key
  - `own`: your own receipt photos, private and git-ignored. Put the images in `evals/datasets/own/` and write `evals/datasets/own.jsonl`, one line per receipt: `{"doc_id": "own-001", "dataset": "own", "image": "own/001.jpg", "gold": {"merchant_name": ..., "date": ..., "line_items": [{"description": ..., "quantity": ..., "amount": ...}], "subtotal": ..., "tax": ..., "total": ...}}`. Blur card numbers and names first. This split checks whether public-benchmark scores are inflated by training-data contamination.
- **Metrics:**
  - amounts: exact after `parse_amount`
  - merchant and address: exact after `normalize_text`, plus ANLS
  - date: exact after day-first `normalize_date`
  - line items: F1, with names ≥ 0.8 similar and exact amounts
  - whole document: every labeled field right
  - cost: USD per 1,000 pages (tokens, plus hourly price × self-hosted seconds)
  - speed: p50 and p95 seconds per page, one page at a time
- **Reproduce:** the commands above. Each run is logged to MLflow (`uv run mlflow ui`) with the git commit, models, prompt version, split, metrics and cost.
- **Known limitations:**
  - `parse_amount` reads `.ddd` as thousands, which is right for rupiah and wrong for 3-decimal currencies.
  - Two of the four arithmetic rules are dropped because they misfire on correct labels (see DECISIONS.md).
  - Claude can't run at temperature 0; the response cache provides reproducibility instead.
  - CPU latency is not GPU latency.

## How I used AI

TODO (write this yourself). A starting point: Claude Code generated the first version of the code, tests, CI and these docs from my build guide. The guide's `doc_metrics.py`, `receipt_schema.py` and `llm_budget.py` were kept, with three changes: a fix to `parse_amount` for `Rp.` prefixes, a lock plus optional caching in `TrackedLLM` for the threaded demo, and `sroie_gold`. Verification: 60 unit tests, live smoke runs of all three pipelines on local models, and a rule calibration on gold labels. Then list what you rewrote, and anything you could not yet explain.

## What I'd do next

- Run the full matrix on `test` and `own`, including PaddleOCR-VL-1.6 on a rented GPU.
- Add `service_charge` and `discount` to the schema, so the arithmetic rules can come back.
- LoRA-tune a small VLM on the 800 CORD training receipts and compare it with pipeline B.
