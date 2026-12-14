"""Frozen splits, per-document scoring, and per-run summary metrics."""
import json
from pathlib import Path

import numpy as np

from docextract.doc_metrics import line_item_f1, normalize_date, normalize_text, parse_amount, text_score

DATASETS = Path(__file__).resolve().parents[2] / "evals" / "datasets"
AMOUNTS = ("total", "subtotal", "tax")
TEXTS = ("merchant_name", "merchant_address")
FIELDS = (*AMOUNTS, *TEXTS, "date", "line_items")  # the boolean, per-field accuracy columns


def load_split(name: str, root: Path = DATASETS) -> list[dict]:
    """One dict per document: doc_id, dataset, image (path relative to root), gold."""
    return [json.loads(line) for line in (root / f"{name}.jsonl").read_text().splitlines() if line.strip()]


def score_document(pred: dict | None, gold: dict) -> dict:
    """Score only the fields this document's gold labels contain. pred=None (a failed extraction) is wrong everywhere."""
    p, s = pred or {}, {}
    for f in AMOUNTS:
        if parse_amount(gold.get(f)) is not None:  # a label with no digits can't be scored
            s[f] = parse_amount(p.get(f)) == parse_amount(gold[f])
    for f in TEXTS:
        if normalize_text(gold.get(f)):
            s[f] = normalize_text(p.get(f)) == normalize_text(gold[f])
            s[f"{f}_anls"] = text_score(p.get(f), gold[f])
    if gold.get("date") and (gold_date := normalize_date(gold["date"])):
        s["date"] = p.get("date") is not None and normalize_date(p["date"]) == gold_date
    if gold.get("line_items"):
        s["line_items_f1"] = line_item_f1(p.get("line_items") or [], gold["line_items"])["f1"]
        s["line_items"] = s["line_items_f1"] == 1.0
    s["doc_correct"] = all(s[f] for f in FIELDS if f in s)
    return s


def summarize(rows: list[dict]) -> dict:
    """rows: one raw run record per document, each with its 'scores'. Means are over the documents that label a field."""
    out = {"n": len(rows), "failures": sum(r["error"] is not None for r in rows)}
    for f in (*FIELDS, "merchant_name_anls", "merchant_address_anls", "line_items_f1", "doc_correct"):
        values = [r["scores"][f] for r in rows if f in r["scores"]]
        if values:
            out[f] = float(np.mean(values))
    ok = [r["latency_s"] for r in rows if r["error"] is None]  # a failure stops early, so its time would flatter p50
    if ok:
        out["p50_s"], out["p95_s"] = (float(x) for x in np.percentile(ok, [50, 95]))
    out["usd_per_1k_pages"] = 1000 * float(np.mean([r["cost_usd"] + r.get("hosting_usd", 0.0) for r in rows]))
    return out


def read_raw(path: Path) -> dict[str, dict]:
    """The latest record per document: a run file is append-only, and reruns retry failed documents."""
    if not path.exists():
        return {}
    records = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {r["doc_id"]: r for r in records}
