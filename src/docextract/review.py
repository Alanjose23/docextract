"""Review routing: arithmetic rules calibrated on gold labels, plus agreement between pipelines."""
import math

from docextract.doc_metrics import normalize_date, normalize_text, parse_amount, validation_problems
from docextract.receipt_schema import Receipt

MAX_GOLD_FAILURE = 0.05  # a rule that fails on more than 5% of correct labels is too strict to route on
ROUTE_AT = 0.5  # default operating point: a kept rule fails, or at least half the other pipelines disagree on the total
RULES = {"missing total": "missing total", "line items": "items != subtotal",
         "subtotal +": "subtotal + tax != total", "date is": "unreadable date"}  # problem prefix -> rule name
COMPARE = {"total": parse_amount, "subtotal": parse_amount, "tax": parse_amount,
           "date": normalize_date, "merchant_name": normalize_text}


def rule_of(problem: str) -> str:
    return next(name for prefix, name in RULES.items() if problem.startswith(prefix))


def calibrate(golds: list[dict]) -> dict[str, float]:
    """Share of gold receipts that fail each rule. Gold labels are right by definition, so every failure is a false alarm."""
    counts = dict.fromkeys(RULES.values(), 0)
    for gold in golds:
        for problem in validation_problems(Receipt.model_validate(gold)):
            counts[rule_of(problem)] += 1
    return {rule: n / len(golds) for rule, n in counts.items()}


def risk(receipt: dict | None, others: list[dict | None], rules: set[str]) -> float:
    """Failed kept rules (1 each) plus the share of other pipelines whose total differs. A failed extraction is always reviewed."""
    if receipt is None:
        return math.inf
    r = Receipt.model_validate(receipt)
    failed = sum(rule_of(p) in rules for p in validation_problems(r))
    totals = [parse_amount((o or {}).get("total")) for o in others]
    disagree = sum(t != parse_amount(r.total) for t in totals) / len(totals) if totals else 0.0
    return failed + disagree


def review_curve(risks: list[float], correct: list[bool]) -> list[dict]:
    """One point per risk threshold: review every document at or above it, auto-accept the rest."""
    points = []
    for t in sorted({*risks, math.inf}):
        accepted = [c for r, c in zip(risks, correct) if r < t]
        points.append({"threshold": t, "review_rate": (len(risks) - len(accepted)) / len(risks),
                       "accepted_accuracy": sum(accepted) / len(accepted) if accepted else None})
    return sorted(points, key=lambda p: p["review_rate"])


def disagreeing_fields(receipts: list[dict | None]) -> list[str]:
    """Fields on which the pipelines that returned a receipt read different values."""
    ok = [r for r in receipts if r]
    return [f for f, norm in COMPARE.items() if len({norm(r.get(f)) for r in ok}) > 1]
