"""Download CORD v2 and SROIE once and freeze them as evals/datasets/{dev,test}.jsonl plus resized JPEGs.

    uv run python evals/fetch_data.py               # dev and test
    uv run python evals/fetch_data.py --split dev   # dev only (the CI smoke eval)

A split's .jsonl is never rewritten once it exists (frozen test sets); missing images are re-created.
"""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from docextract.doc_metrics import cord_gold, sroie_gold
from docextract.evaluation import DATASETS
from docextract.pipelines import prepare_image

CORD = "naver-clova-ix/cord-v2"
SROIE = "jsdnrs/ICDAR2019-SROIE"  # parquet mirror of the ICDAR 2019 SROIE test set with company/date/address/total
SPLITS = {
    "dev": [(CORD, "data/validation-00000-of-00001-cc3c5779fe22e8ca.parquet", "cord-dev")],
    "test": [(CORD, "data/test-00000-of-00001-9c204eb3f4e11791.parquet", "cord-test"),
             (SROIE, "data/test-00000-of-00001.parquet", "sroie")],
}
SROIE_DOCS = 100  # the first 100 SROIE test receipts by key


def rows(repo: str, filename: str, prefix: str):
    """Yield (doc_id, dataset, image_bytes, gold) for one parquet file."""
    table = pq.read_table(hf_hub_download(repo, filename, repo_type="dataset")).to_pylist()
    if prefix == "sroie":
        for r in sorted(table, key=lambda r: r["key"])[:SROIE_DOCS]:
            yield f"sroie-{r['key']}", "sroie", r["image"]["bytes"], sroie_gold(r["entities"])
    else:
        for i, r in enumerate(table):
            yield f"{prefix}-{i:03d}", "cord", r["image"]["bytes"], cord_gold(r["ground_truth"])


def fetch(split: str) -> None:
    manifest = DATASETS / f"{split}.jsonl"
    frozen = manifest.exists()
    docs = []
    for source in SPLITS[split]:
        for doc_id, dataset, image_bytes, gold in rows(*source):
            image = Path("images") / f"{doc_id}.jpg"
            if not (DATASETS / image).exists():
                (DATASETS / image).parent.mkdir(parents=True, exist_ok=True)
                (DATASETS / image).write_bytes(prepare_image(image_bytes))
            docs.append({"doc_id": doc_id, "dataset": dataset, "image": str(image), "gold": gold})
    if frozen:
        print(f"{manifest} is frozen: kept as is, images checked")
    else:
        manifest.write_text("".join(json.dumps(d) + "\n" for d in docs))
        print(f"wrote {manifest}: {len(docs)} documents")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=SPLITS, action="append", help="default: all splits")
    for name in ap.parse_args().split or SPLITS:
        fetch(name)
