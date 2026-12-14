# SPEC: docextract

## What it does

Runs the same receipt images through three extraction pipelines and measures which one reads receipts best, at what cost and speed:

- **A. Document model → LLM mapper:** PaddleOCR-VL-1.6 (or GLM-OCR) turns the image into text, and a text LLM maps that text onto the `Receipt` schema.
- **B. Vision-language model:** the image goes straight to a VLM that returns `Receipt` JSON.
- **C. Tesseract → LLM mapper:** classic OCR text, mapped by the same prompt as A. This is the baseline.

Each pipeline runs on three model tiers: a frontier hosted model, a cheaper hosted model, and a small open model.
Arithmetic checks and agreement between pipelines decide which documents go to a human review queue.

## Inputs

- **Eval:** frozen splits under `evals/datasets/`:
  - `dev`: CORD v2 validation (100)
  - `test`: CORD v2 test (100) + SROIE test (first 100 by key)
  - `own`: your own labeled receipt photos (30–50), added by hand
- **Demo:** one uploaded receipt image (JPEG/PNG, at most 5 MB).

## Outputs

- **Per run (one pipeline × one model × one split):**
  - `evals/results/raw/<run>.jsonl`: raw outputs keyed by document ID
  - `evals/results/<run>.csv`: per-document scores
  - an MLflow run with the git commit, models, prompt version, split, metrics and cost
- **Report** (`evals/report.py`): `summary.md` (results table and rule calibration), `review_curve.png` and `.csv`, and `gallery.md` (five receipts where the pipelines disagree).
- **Demo:** three columns of extracted fields, failed checks in red, and cost and time per pipeline, plus a review queue whose corrections are saved as labeled data.

## Metrics

| Metric | Rule |
|---|---|
| total, subtotal, tax | exact match after `parse_amount` |
| merchant name, address | exact match after `normalize_text`, plus ANLS (`text_score`) |
| date | exact match after `normalize_date` (day-first) |
| line items | `line_item_f1`; the field counts as correct only at F1 = 1 |
| whole document | every labeled field correct |
| cost | USD per 1,000 pages: token cost plus self-hosted hourly price × self-hosted seconds |
| speed | p50 / p95 seconds per successful page, one page at a time |

Only fields that a document's gold labels contain are scored. A failed extraction counts as wrong on every field.

## Non-goals

- Training or fine-tuning models (see the stretch goals in the guide).
- Multi-page documents, handwriting, and non-receipt documents.
- Converting amounts inside the models: amounts stay as printed text, and code normalizes them.
- Storing uploads: the demo keeps an image in memory only until it is reviewed.
