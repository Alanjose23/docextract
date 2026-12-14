import json
from decimal import Decimal

import pytest

from docextract.doc_metrics import (
    cord_gold,
    line_item_f1,
    normalize_date,
    normalize_text,
    parse_amount,
    sroie_gold,
    text_score,
    validation_problems,
)
from docextract.receipt_schema import LineItem, Receipt


@pytest.mark.parametrize("text, expected", [
    ("43.636", "43636"),            # CORD: dot as thousands separator
    ("30,000", "30000"),
    ("1.234.567", "1234567"),
    ("RM 9.00", "9.00"),            # SROIE: currency prefix, two decimals
    ("RM9.00", "9.00"),
    ("$1,234.50", "1234.50"),
    ("1.234,50", "1234.50"),        # European decimal comma
    ("9,5", "9.5"),
    ("1234", "1234"),
    ("Rp. 43.636", "43636"),        # 'Rp.' leaves a leading dot once letters are stripped
    ("Rp 194,726", "194726"),
    ("-5.000", "-5000"),            # discount lines
    ("-RM 2.50", "-2.50"),
    ("Rp. -5.000", "-5000"),
    ("9.00 ", "9.00"),
])
def test_parse_amount(text, expected):
    assert parse_amount(text) == Decimal(expected)


@pytest.mark.parametrize("text", [None, "", "abc", "1.2.3", "12.3456", "--"])
def test_parse_amount_rejects_non_amounts(text):
    assert parse_amount(text) is None


def test_parse_amount_known_limit_three_decimals():
    # Documented trade-off: three digits after a separator always mean thousands (right for rupiah, wrong for KWD).
    assert parse_amount("1.500") == Decimal(1500)


def test_normalize_text_and_anls():
    assert normalize_text("  Ojc  Marketing, Sdn.Bhd ") == "OJC MARKETING SDN BHD"
    assert text_score("OJC MARKETING SDN BHD", "ojc marketing sdn. bhd.") == 1.0
    assert 0.5 <= text_score("OJC MARKETNG SDN BHD", "OJC MARKETING SDN BHD") < 1.0
    assert text_score("SOMETHING ELSE", "OJC MARKETING SDN BHD") == 0.0
    assert text_score(None, "") == 1.0


def test_normalize_date_day_first():
    assert normalize_date("15/01/2019") == "2019-01-15"
    assert normalize_date("05/01/2019") == "2019-01-05"
    assert normalize_date("15-01-2019 10:30") == "2019-01-15"
    assert normalize_date("not a date") is None
    assert normalize_date(None) is None


def test_line_item_f1():
    gold = [{"description": "ES TEH", "amount": "8.000"}, {"description": "NASI GORENG", "amount": "25.000"}]
    assert line_item_f1(gold, gold)["f1"] == 1.0
    reordered_and_noisy = [{"description": "nasi goreng.", "amount": "25,000"}, {"description": "ES TEH", "amount": "8000"}]
    assert line_item_f1(reordered_and_noisy, gold)["f1"] == 1.0
    wrong_amount = [{"description": "ES TEH", "amount": "9.000"}, {"description": "NASI GORENG", "amount": "25.000"}]
    assert line_item_f1(wrong_amount, gold) == {"precision": 0.5, "recall": 0.5, "f1": 0.5}
    extra = gold + [{"description": "CASH", "amount": "50.000"}]
    assert line_item_f1(extra, gold)["precision"] == pytest.approx(2 / 3)
    assert line_item_f1([], gold)["f1"] == 0.0
    assert line_item_f1([], [])["f1"] == 1.0


def test_cord_gold_single_item_menu_is_a_dict():
    gt = {"gt_parse": {"menu": {"nm": "-TICKET CP", "cnt": "2", "price": "60.000"},
                       "sub_total": {"subtotal_price": "60.000", "tax_price": "5.455"},
                       "total": {"total_price": "60.000"}}}
    assert cord_gold(json.dumps(gt)) == {
        "line_items": [{"description": "-TICKET CP", "quantity": "2", "amount": "60.000"}],
        "subtotal": "60.000", "tax": "5.455", "total": "60.000"}


def test_cord_gold_lists_and_missing_groups():
    gt = {"gt_parse": {"menu": [{"nm": ["A", "B"], "price": "1.000"}], "total": [{"total_price": "1.000"}]}}
    gold = cord_gold(json.dumps(gt))
    assert gold["line_items"] == [{"description": "A", "quantity": None, "amount": "1.000"}]
    assert gold["subtotal"] is None and gold["total"] == "1.000"


def test_sroie_gold():
    assert sroie_gold({"company": "OJC", "address": "JOHOR", "date": "15/01/2019", "total": "193.00"}) == {
        "merchant_name": "OJC", "merchant_address": "JOHOR", "date": "15/01/2019", "total": "193.00"}
    assert sroie_gold(None)["total"] is None


def test_validation_problems():
    good = Receipt(line_items=[LineItem(description="A", amount="10.000"), LineItem(description="B", amount="5.000")],
                   subtotal="15.000", tax="1.500", total="16.500", date="15/01/2019")
    assert validation_problems(good) == []
    bad = good.model_copy(update={"subtotal": "14.000", "date": "yesterday-ish"})
    assert [p.split(" ")[0] for p in validation_problems(bad)] == ["line", "subtotal", "date"]
    assert validation_problems(Receipt()) == ["missing total"]
