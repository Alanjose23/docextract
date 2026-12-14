# Decisions

## 2026-12-14: Amounts stay as printed text
Context: pipelines format numbers differently, and CORD writes rupiah as `43.636` or `30,000`.
Options: let each model convert amounts to numbers; keep strings and normalize in code.
Chose: strings in the schema, normalized once by `parse_amount`, because otherwise the eval measures each model's guess about number formats, not its reading.
Would change if: a downstream consumer needs typed numbers. Even then, convert after extraction, not inside the model.

## 2026-12-14: Score only the fields a document labels
Context: SROIE labels company, address, date and total. CORD labels line items, subtotal, tax and total, and some CORD receipts have no subtotal or tax label.
Options: score every field and treat a missing label as "should be null"; score only labeled fields.
Chose: only labeled fields (`score_document` skips a gold value that is missing or has no digits), because a missing label can mean either "not printed" or "not annotated".
Would change if: a dataset says explicitly which fields are absent. Then hallucinated fields should cost points.

## 2026-12-14: One OpenAI-compatible adapter for every open model
Context: open models run on Ollama (this CPU-only laptop) and on vLLM (a rented GPU).
Options: Ollama's native API plus a vLLM client; one OpenAI-compatible `/chat/completions` adapter for both.
Chose: one adapter (`openai_compat_call`), because both servers speak it, including images and JSON-schema output.
Cost: Ollama's OpenAI endpoint can't set the context length per request, so `scripts/setup_ollama.sh` starts the server with `OLLAMA_CONTEXT_LENGTH=8192`. The 4k default doesn't fit a receipt image plus the schema.
Would change if: a model needs server options that this endpoint can't pass.

## 2026-12-14: Pipeline A sends the whole receipt to the document model with its "OCR:" task prompt
Context: PaddleOCR-VL-1.6's full `paddleocr[doc-parser]` pipeline adds layout detection before recognition, and it needs PaddlePaddle on a GPU.
Options: the full layout pipeline; the VL model alone, served by vLLM, reading the whole page.
Chose: the VL model alone through vLLM, because a receipt is one column of text, and this keeps A on the same adapter as everything else. On the CPU laptop, GLM-OCR (`Text Recognition:`, via Ollama) stands in. It is the alternative the guide names, and its smoke run read CORD receipts cleanly.
Would change if: A's raw text shows scrambled line order or merged columns. Then switch to the full PaddleOCRVL pipeline, with vLLM as its recognition backend.

## 2026-12-14: Tesseract runs with `--psm 6`, not the default `--psm 3`
Context: the first live run of pipeline C read only two numbers off a CORD photo.
Options: psm 3 (default), 4, 6 or 11, measured on the first 20 dev receipts (test set untouched) by whether the printed total appears in the OCR text.
Result: psm 3: 7/20, psm 4: 7/20, psm 6: 12/20, psm 11: 13/20.
Chose: psm 6, because it is close to the best and keeps item and price on one line, which line items need. psm 11 scatters words.
Would change if: a full dev run shows psm 11 winning on line-item F1 as well.

## 2026-12-14: Arithmetic rules are calibrated on dev gold, and two of the guide's four are dropped
Context: the guide says to drop any rule that fails on more than about 5% of gold receipts.
Measured on gold labels:

| rule | dev (CORD validation) | test (CORD + SROIE) |
|---|---|---|
| missing total | 2.0% | 2.5% |
| items != subtotal | 7.0% | 3.0% |
| subtotal + tax != total | 17.0% | 9.5% |
| unreadable date | 0.0% | 0.0% |

Chose: keep "missing total" and "unreadable date"; drop the other two. Selection uses dev only, so the test set never tunes the router.
Why they fail: service charges (Rp 194,726 + Rp 20,446 tax ≠ Rp 224,908), rupiah rounding (18,181 + 1,818 = 19,999 ≠ 20,000), and tax-inclusive totals. Accepting "total = subtotal" as tax-inclusive fixed only 1 of 17 dev failures, so refinement doesn't pay without a service-charge field.
Would change if: the schema gains `service_charge` and `discount`. Then re-run the calibration.

## 2026-12-14: Review routing combines rules with agreement between runs
Context: the guide asks for a curve of review rate against accuracy on auto-accepted documents.
Chose: risk = (kept rules failed) + (share of the other runs on the same split whose total differs). Documents are reviewed from the riskiest down, which traces the curve. The default operating point reviews at risk ≥ 0.5, meaning a rule fails or at least half the other runs disagree. Failed extractions are always reviewed.
Would change if: per-field confidence (token log-probs) becomes available for every pipeline. A continuous score would give a smoother curve.

## 2026-12-14: Every pipeline sees the same resized JPEG
Context: Claude downsizes images past 1568 px on the long side, while local models and Tesseract would see full resolution.
Chose: shrink once to at most 1568 px and save as JPEG quality 90 (`prepare_image`), in both the eval and the demo, so the comparison is about models, not pixels.
Would change if: Tesseract on full-resolution images beats this by a clear margin on dev. Then report it as a separate C variant.

## 2026-12-14: Claude runs without temperature, at effort "low"
Context: the guide says temperature 0, but current Claude models reject sampling parameters with a 400.
Chose: no temperature, `effort: low` (extraction is not a reasoning task), and structured output with the `Receipt` schema. The response cache in `TrackedLLM` is what makes reruns identical and free. Opus gets server-side refusal fallbacks; Haiku has none.
Would change if: a dev run shows low effort losing accuracy against medium on the hard receipts.

## 2026-12-14: Data comes from parquet files, not the `datasets` library or FiftyOne
Context: `datasets` and the Voxel51 SROIE mirror (FiftyOne format) are heavy, and this laptop has about 5 GB of free disk.
Chose: `huggingface_hub` downloads only the needed parquet files (CORD validation and test, and the `jsdnrs/ICDAR2019-SROIE` test split), and `pyarrow` reads them. SROIE takes the first 100 test receipts by key, for a deterministic sample.
Would change if: SROIE's terms require the original ICDAR source for anything republished.

## 2026-12-14: Open models are the Qwen3 models already pulled
Context: the guide suggests Qwen 3.5-or-newer or Gemma 4. `qwen3:4b-instruct`, `qwen3-vl:2b-instruct` and `glm-ocr:q8_0` were already on disk, and about 5 GB was free.
Chose: these three for now. Swapping is a `--model` flag.
Would change if: there is room for a 4-8 GB pull. Then check the current Ollama tags for Qwen 3.5 or Gemma 4 and re-run the open tier.

## 2026-12-14: Self-hosted cost is hourly price × self-hosted seconds per page
Context: local and GPU models have no token price.
Chose: each document records the seconds spent in self-hosted stages (Tesseract, Ollama or vLLM). `--usd-per-hour` turns that into dollars, which equals the guide's "hourly price ÷ pages per hour × 1,000" for one-page-at-a-time processing. The CPU runs here assume $0.34/hour.
Would change if: we report batched throughput. Then cost per 1,000 pages must come from batch wall-clock time, not per-page latency.

## 2026-12-14: The demo keeps uploads in memory, and the review queue needs a token
Context: uploads can contain personal data, and anyone can reach a public demo.
Chose: no response cache in the app; flagged receipts wait in an in-memory queue (at most 50); only a reviewer's saved correction writes the image and its labels to `data/labeled/`. The review endpoints need `REVIEW_TOKEN`, or are open to localhost only when it is unset, so one visitor can never see another's receipt. Logs hold timings and costs, never fields or OCR text.
Would change if: the demo runs on more than one instance. The queue then needs shared storage with encryption and expiry.
