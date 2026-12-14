"""Results table, rule calibration, review-rate curve and disagreement gallery for one split.

    uv run python evals/report.py --split test

Reads every evals/results/raw/<split>__*.jsonl run and writes, in evals/results/:
summary_<split>.md and .csv, review_curve_<split>.png and .csv, gallery_<split>.md.
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from docextract.doc_metrics import parse_amount
from docextract.evaluation import load_split, read_raw, score_document, summarize
from docextract.review import (
    MAX_GOLD_FAILURE,
    ROUTE_AT,
    calibrate,
    disagreeing_fields,
    review_curve,
    risk,
)

RESULTS = Path(__file__).parent / "results"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # fixed order
PIPELINES = {"A": "A: document model → mapper", "B": "B: vision model", "C": "C: Tesseract → mapper"}
COLUMNS = [  # (summary key, header, kind)
    ("n", "docs", "int"), ("failures", "failed", "int"), ("total", "total", "pct"), ("subtotal", "subtotal", "pct"),
    ("tax", "tax", "pct"), ("date", "date", "pct"), ("merchant_name", "merchant", "pct"),
    ("merchant_name_anls", "merchant ANLS", "pct"), ("merchant_address", "address", "pct"),
    ("merchant_address_anls", "address ANLS", "pct"), ("line_items_f1", "line-item F1", "pct"),
    ("doc_correct", "all fields right", "pct"), ("usd_per_1k_pages", "$ / 1k pages", "usd"),
    ("p50_s", "p50 s", "sec"), ("p95_s", "p95 s", "sec"), ("review_rate", "sent to review", "pct"),
    ("accepted_accuracy", "accuracy on accepted", "pct"),
]


def fmt(value, kind: str) -> str:
    if value is None:
        return "–"
    return {"int": f"{value}", "pct": f"{100 * value:.1f}%", "usd": f"${value:.2f}", "sec": f"{value:.1f}"}[kind]


def plot(curves: dict[str, list[dict]], split: str, path: Path) -> None:
    """One panel per pipeline, one line per model. Color follows the model across panels."""
    llm = {name: name.split("__", 1)[1].split("+")[-1] for name in curves}
    color = {m: SERIES[i % len(SERIES)] for i, m in enumerate(sorted(set(llm.values())))}
    pipes = sorted({name[0] for name in curves})
    fig, axes = plt.subplots(1, len(pipes), figsize=(4.4 * len(pipes), 3.8), sharey=True, squeeze=False)
    for ax, p in zip(axes[0], pipes):
        for name in sorted(n for n in curves if n[0] == p):
            pts = [q for q in curves[name] if q["accepted_accuracy"] is not None]
            ax.plot([100 * q["review_rate"] for q in pts], [100 * q["accepted_accuracy"] for q in pts],
                    color=color[llm[name]], lw=2, marker="o", ms=5, clip_on=False, label=name.split("__", 1)[1])
        ax.set_title(PIPELINES[p], loc="left", fontsize=10, color="#191919")
        ax.set_xlabel("Sent to review (%)", color="#666666")
        ax.set(xlim=(0, 100), ylim=(0, 100))
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors="#666666")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0][0].set_ylabel("All fields right, auto-accepted (%)", color="#666666")
    fig.suptitle(f"Accuracy on auto-accepted receipts vs. share sent to review ({split})", x=0.01, ha="left",
                 fontsize=11, color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def gallery(docs: dict, runs: dict, split: str, path: Path, k: int = 5) -> None:
    """The k receipts with the most distinct totals across runs."""
    def spread(d):
        receipts = [r[d]["receipt"] for r in runs.values() if d in r]
        return len({parse_amount((x or {}).get("total")) for x in receipts}), len(disagreeing_fields(receipts))
    shared = [d for d in docs if sum(d in r for r in runs.values()) > 1]
    picks = sorted(shared, key=lambda d: (spread(d), d), reverse=True)[:k]
    lines = [f"# Receipts where the pipelines disagree ({split})", ""]
    for d in picks:
        gold = docs[d]["gold"]
        lines += [f"## {d}", "", f'<img src="../datasets/{docs[d]["image"]}" width="320" alt="receipt {d}">', "",
                  (f"Gold: total `{gold.get('total')}`, subtotal `{gold.get('subtotal')}`, tax `{gold.get('tax')}`, "
                   f"date `{gold.get('date')}`, merchant `{gold.get('merchant_name')}`"), "",
                  "| run | total | subtotal | tax | date | merchant | items | error |", "|---|---|---|---|---|---|---|---|"]
        for name, records in runs.items():
            if d in records:
                r, err = records[d]["receipt"] or {}, (records[d]["error"] or "")[:80].replace("|", "/")
                lines.append(f"| {name} | {r.get('total')} | {r.get('subtotal')} | {r.get('tax')} | {r.get('date')} | "
                             f"{r.get('merchant_name')} | {len(r.get('line_items') or [])} | {err} |")
        lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    split = ap.parse_args().split

    docs = {d["doc_id"]: d for d in load_split(split)}
    runs = {p.stem.split("__", 1)[1]: read_raw(p) for p in sorted((RESULTS / "raw").glob(f"{split}__*.jsonl"))}
    if not runs:
        raise SystemExit(f"no runs for split {split} in {RESULTS / 'raw'}")

    # Rules are chosen on dev gold labels, so the test set never tunes the router.
    dev_rates, split_rates = calibrate([d["gold"] for d in load_split("dev")]), calibrate([d["gold"] for d in docs.values()])
    rules = {rule for rule, rate in dev_rates.items() if rate <= MAX_GOLD_FAILURE}

    table, curves = [], {}
    for name, records in runs.items():
        ids = [d for d in docs if d in records]
        rows = [{**records[d], "scores": score_document(records[d]["receipt"], docs[d]["gold"])} for d in ids]
        risks = [risk(records[d]["receipt"], [o[d]["receipt"] for n, o in runs.items() if n != name and d in o], rules)
                 for d in ids]
        correct = [r["scores"]["doc_correct"] for r in rows]
        accepted = [c for r, c in zip(risks, correct) if r < ROUTE_AT]
        summary = summarize(rows)
        summary["review_rate"] = (len(ids) - len(accepted)) / len(ids)
        summary["accepted_accuracy"] = sum(accepted) / len(accepted) if accepted else None
        table.append({"run": name, **summary})
        curves[name] = review_curve(risks, correct)

    md = [f"# Results: {split}", "",
          "| run | " + " | ".join(h for _, h, _ in COLUMNS) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
    md += ["| " + " | ".join([t["run"], *(fmt(t.get(k), kind) for k, _, kind in COLUMNS)]) + " |" for t in table]
    md += ["", (f"Routing: a document goes to review when a kept rule fails or at least {ROUTE_AT:.0%} of the other "
            "runs read a different total. Failed extractions always go to review."), "",
           "## Rule calibration on gold labels", "",
           f"A rule is kept if it fails on at most {MAX_GOLD_FAILURE:.0%} of dev gold receipts.", "",
           "| rule | dev gold failure rate |" + (f" {split} gold failure rate |" if split != "dev" else "")
           + " kept |", "|---|---|---|" + ("---|" if split != "dev" else "")]
    md += [f"| {rule} | {dev_rates[rule]:.1%} |" + (f" {split_rates[rule]:.1%} |" if split != "dev" else "")
           + f" {'yes' if rule in rules else 'no'} |" for rule in dev_rates]
    md += ["", f"![review curve](review_curve_{split}.png)", "", f"Disagreements: [gallery_{split}.md](gallery_{split}.md)"]
    (RESULTS / f"summary_{split}.md").write_text("\n".join(md) + "\n")

    keys = ["run", *(k for k, _, _ in COLUMNS)]
    with (RESULTS / f"summary_{split}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(table)
    with (RESULTS / f"review_curve_{split}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "threshold", "review_rate", "accepted_accuracy"])
        w.writerows([n, q["threshold"] if math.isfinite(q["threshold"]) else "inf", q["review_rate"],
                     q["accepted_accuracy"]] for n, c in curves.items() for q in c)
    plot(curves, split, RESULTS / f"review_curve_{split}.png")
    gallery(docs, runs, split, RESULTS / f"gallery_{split}.md")
    print("\n".join(md[:len(table) + 4]))
    print(f"wrote {RESULTS}/summary_{split}.md, review_curve_{split}.png, gallery_{split}.md")


if __name__ == "__main__":
    main()
