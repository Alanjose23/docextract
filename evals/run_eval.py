"""Run one pipeline with one model over a frozen split, score it, and log the run to MLflow.

    uv run python evals/run_eval.py --split dev --pipeline C --model claude-haiku-5-5 --limit 10 --budget 0.50
    uv run python evals/run_eval.py --split test --pipeline A --model qwen3:4b-instruct \\
        --parser PaddlePaddle/PaddleOCR-VL-1.6 --parser-url http://<gpu-host>:8000/v1 --usd-per-hour 0.80

Raw outputs go to evals/results/raw/<run>.jsonl (append-only, keyed by doc_id), so a rerun resumes:
documents that succeeded are skipped, failed ones are retried, and cached model calls cost nothing.
"""
import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

from docextract.evaluation import DATASETS, load_split, read_raw, score_document, summarize
from docextract.llm_budget import BudgetExceeded
from docextract.models import LOCAL_URL, make_llm
from docextract.pipelines import PROMPT_VERSION, extract

RESULTS = Path(__file__).parent / "results"
CACHE = Path(__file__).parents[1] / ".cache" / "llm_cache"
MAX_FAILURE_STREAK = 5  # stop early when the server is down or a model is missing, instead of failing 300 docs


def slug(model: str) -> str:
    return re.sub(r"[^\w.-]+", "_", model)


def git_commit() -> str:
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    return r.stdout.strip() or "uncommitted"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, help="dev, test or own")
    ap.add_argument("--pipeline", required=True, choices="ABC")
    ap.add_argument("--model", required=True, help="mapper for A and C, vision model for B")
    ap.add_argument("--parser", default="PaddlePaddle/PaddleOCR-VL-1.6", help="pipeline A's document model")
    ap.add_argument("--parser-url", default=LOCAL_URL, help="OpenAI-compatible server for the parser")
    ap.add_argument("--limit", type=int, help="first N documents only (smoke runs)")
    ap.add_argument("--budget", type=float, default=5.0, help="USD cap per hosted model in this process")
    ap.add_argument("--usd-per-hour", type=float, default=0.0, help="price of the machine running self-hosted stages")
    args = ap.parse_args()

    docs = load_split(args.split)[: args.limit]
    run = f"{args.split}__{args.pipeline}__" + (f"{slug(args.parser)}+" if args.pipeline == "A" else "") + slug(args.model)
    raw_path = RESULTS / "raw" / f"{run}.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    CACHE.parent.mkdir(exist_ok=True)

    llm = make_llm(args.model, args.budget, str(CACHE))
    parser = make_llm(args.parser, args.budget, str(CACHE), args.parser_url) if args.pipeline == "A" else None
    done = {d for d, r in read_raw(raw_path).items() if r["error"] is None}
    todo = [d for d in docs if d["doc_id"] not in done]
    print(f"{run}: {len(docs)} documents, {len(todo)} to run")

    streak = 0
    with raw_path.open("a") as f:
        for i, doc in enumerate(todo, 1):
            try:
                out = extract(args.pipeline, (DATASETS / doc["image"]).read_bytes(), llm, parser)
            except BudgetExceeded as e:
                print(f"budget reached, stopping: {e}")
                break
            out.update(doc_id=doc["doc_id"], hosting_usd=args.usd_per_hour * out["local_s"] / 3600)
            f.write(json.dumps(out) + "\n")
            f.flush()
            print(f"  [{i}/{len(todo)}] {doc['doc_id']} {out['latency_s']:.1f}s {out['error'] or 'ok'}")
            streak = streak + 1 if out["error"] else 0
            if streak == MAX_FAILURE_STREAK:
                sys.exit(f"{streak} documents failed in a row, stopping. Last error: {out['error']}")

    records = read_raw(raw_path)
    rows = [{**records[d["doc_id"]], "scores": score_document(records[d["doc_id"]]["receipt"], d["gold"])}
            for d in docs if d["doc_id"] in records]
    if not rows:
        sys.exit("no documents finished")
    summary = summarize(rows)

    csv_path = RESULTS / f"{run}.csv"
    columns = sorted({k for r in rows for k in r["scores"]})
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", *columns, "error", "cost_usd", "hosting_usd", "latency_s"])
        for r in rows:
            w.writerow([r["doc_id"], *(r["scores"].get(c, "") for c in columns),
                        r["error"] or "", r["cost_usd"], r["hosting_usd"], r["latency_s"]])
    for k, v in summary.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")

    import mlflow  # imported late: it is slow to load, and only needed once the run is done

    mlflow.set_experiment("docextract")
    with mlflow.start_run(run_name=run):
        mlflow.log_params({"git_commit": git_commit(), "split": args.split, "pipeline": args.pipeline,
                           "model": args.model, "parser": args.parser if args.pipeline == "A" else "",
                           "prompt_version": PROMPT_VERSION, "usd_per_hour": args.usd_per_hour, "limit": args.limit})
        mlflow.log_metrics(summary)
        mlflow.log_artifact(str(csv_path))
        mlflow.log_artifact(str(raw_path))


if __name__ == "__main__":
    main()
