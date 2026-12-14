import math

import pytest

from docextract.evaluation import load_split, read_raw, score_document, summarize
from docextract.review import calibrate, disagreeing_fields, review_curve, risk, rule_of

CORD = {"line_items": [{"description": "ES TEH", "quantity": "1", "amount": "8.000"}],
        "subtotal": "8.000", "tax": None, "total": "8.000"}
SROIE = {"merchant_name": "OJC MARKETING SDN BHD", "merchant_address": "JOHOR", "date": "15/01/2019", "total": "193.00"}


def test_scores_only_labeled_fields():
    s = score_document({"total": "8,000", "subtotal": "8.000", "line_items": [{"description": "es teh", "amount": "8000"}]},
                       CORD)
    assert set(s) == {"total", "subtotal", "line_items", "line_items_f1", "doc_correct"}  # tax is unlabeled here
    assert s["doc_correct"]


def test_sroie_document_scoring():
    pred = {"merchant_name": "OJC MARKETING SDN. BHD.", "merchant_address": "JOHR", "date": "2019-01-15",
            "total": "RM 193.00"}
    s = score_document(pred, SROIE)
    assert s["merchant_name"] and s["date"] and s["total"]
    assert not s["merchant_address"] and 0 < s["merchant_address_anls"] < 1
    assert not s["doc_correct"]


def test_failed_extraction_is_wrong_everywhere():
    s = score_document(None, SROIE)
    assert not any(s[f] for f in ("merchant_name", "merchant_address", "date", "total", "doc_correct"))


def test_summarize():
    rows = [{"error": None, "latency_s": t, "cost_usd": 0.001, "hosting_usd": 0.001, "scores": {"total": ok, "doc_correct": ok}}
            for t, ok in [(1.0, True), (2.0, True), (3.0, False), (10.0, True)]]
    rows[2]["error"] = "boom"
    s = summarize(rows)
    assert s["total"] == 0.75 and s["failures"] == 1 and s["p50_s"] == 2.0  # latency over the 3 successes
    assert s["usd_per_1k_pages"] == pytest.approx(2.0)
    assert "date" not in s


def test_read_raw_keeps_latest_record(tmp_path):
    p = tmp_path / "run.jsonl"
    p.write_text('{"doc_id": "a", "error": "x"}\n{"doc_id": "a", "error": null}\n')
    assert read_raw(p)["a"]["error"] is None and read_raw(tmp_path / "none.jsonl") == {}


def test_frozen_splits_load():
    dev = load_split("dev")
    assert len(dev) == 100 and {"doc_id", "dataset", "image", "gold"} <= set(dev[0])


def test_calibrate_counts_false_alarms_on_gold():
    golds = [CORD, {**CORD, "total": "9.000"}, {**SROIE, "total": None}, SROIE]
    rates = calibrate(golds)
    assert rates["missing total"] == 0.25 and rates["subtotal + tax != total"] == 0.25 and rates["unreadable date"] == 0


def test_rule_names():
    assert rule_of("line items add up to 5, but subtotal says 6") == "items != subtotal"


def test_risk():
    rules = {"missing total"}
    mine = {"total": "8.000"}
    assert risk(None, [], rules) == math.inf
    assert risk(mine, [{"total": "8000"}, {"total": "8.000"}], rules) == 0.0
    assert risk(mine, [{"total": "9.000"}, None], rules) == 1.0
    assert risk({"total": None}, [{"total": None}], rules) == 1.0  # the missing-total rule, nobody disagrees


def test_review_curve_reviews_riskiest_first():
    points = review_curve([0.0, 0.0, 0.5, 1.0, math.inf], [True, True, False, True, False])
    assert points[0] == {"threshold": math.inf, "review_rate": 0.2, "accepted_accuracy": 0.75}
    assert points[-2] == {"threshold": 0.5, "review_rate": 0.6, "accepted_accuracy": 1.0}
    assert points[-1]["review_rate"] == 1.0 and points[-1]["accepted_accuracy"] is None


def test_disagreeing_fields():
    a = {"total": "8.000", "date": "15/01/2019", "merchant_name": "OJC"}
    b = {"total": "8000", "date": "2019-01-15", "merchant_name": "ojc."}
    assert disagreeing_fields([a, b, None]) == []
    assert disagreeing_fields([a, {**b, "total": "9.000"}]) == ["total"]
