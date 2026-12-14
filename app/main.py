"""Demo: upload a receipt, see pipelines A, B and C side by side with failed checks and disagreements.

Flagged receipts wait in an in-memory review queue; a reviewer's correction is saved as labeled data.
Uploads are never written to disk unless a reviewer saves a correction.

    uv run --env-file .env uvicorn app.main:app --reload
"""
import json
import logging
import os
import secrets
import threading
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from docextract.doc_metrics import validation_problems
from docextract.llm_budget import BudgetExceeded
from docextract.models import LOCAL_URL, make_llm
from docextract.pipelines import extract, prepare_image
from docextract.receipt_schema import Receipt
from docextract.review import disagreeing_fields

PARSER = os.environ.get("DEMO_PARSER_MODEL", "PaddlePaddle/PaddleOCR-VL-1.6")
PARSER_URL = os.environ.get("PARSER_URL", LOCAL_URL)
MAPPER = os.environ.get("DEMO_MAPPER_MODEL", "claude-haiku-5-5")
VLM = os.environ.get("DEMO_VLM_MODEL", "claude-haiku-5-5")
DAILY_BUDGET = float(os.environ.get("DEMO_DAILY_BUDGET_USD", "1.00"))  # per distinct model, resets at midnight
UPLOADS_PER_HOUR = int(os.environ.get("DEMO_UPLOADS_PER_HOUR", "20"))  # per client IP
REVIEW_TOKEN = os.environ.get("REVIEW_TOKEN")  # unset: the review queue is open to localhost only
LABELED = Path(os.environ.get("LABELED_DIR", "data/labeled"))
MAX_BYTES = 5 * 1024 * 1024
QUEUE_SIZE = 50
BUDGET_MESSAGE = "The demo's budget for today is used up. Please try again tomorrow."

log = logging.getLogger("uvicorn.error")  # uvicorn configures this one; an own logger would print nothing
app = FastAPI(title="docextract demo")
_llms: dict = {}
_uploads: dict[str, deque] = defaultdict(deque)
queue: OrderedDict[str, dict] = OrderedDict()  # review items, newest last; the oldest drops when full
_queue_lock = threading.Lock()  # sync endpoints run in a thread pool


def llms() -> dict:
    """One TrackedLLM per model, rebuilt each day so the budget resets. No cache: uploads must not be kept."""
    today = date.today().isoformat()
    if _llms.get("day") != today:
        _llms.clear()
        _llms["day"] = today
        for model, url in ((MAPPER, LOCAL_URL), (VLM, LOCAL_URL), (PARSER, PARSER_URL)):
            _llms.setdefault(model, make_llm(model, DAILY_BUDGET, None, url))
    return _llms


def rate_limit(request: Request) -> None:
    # Behind a load balancer, run uvicorn with --proxy-headers so client.host is the real client.
    ip, now = request.client.host if request.client else "unknown", time.time()
    hits = _uploads[ip]
    while hits and now - hits[0] > 3600:
        hits.popleft()
    if len(hits) >= UPLOADS_PER_HOUR:
        raise HTTPException(429, f"Upload limit reached ({UPLOADS_PER_HOUR} per hour). Please try again later.")
    hits.append(now)


def reviewer(request: Request, x_review_token: str | None = Header(None)) -> None:
    if REVIEW_TOKEN:
        allowed = secrets.compare_digest(x_review_token or "", REVIEW_TOKEN)
    else:
        allowed = request.client is not None and request.client.host in ("127.0.0.1", "::1")
    if not allowed:
        raise HTTPException(403, "The review queue needs a review token.")


def run_pipeline(pipeline: str, image: bytes, llm, parser=None) -> dict:
    try:
        out = extract(pipeline, image, llm, parser)
    except BudgetExceeded:
        return {"receipt": None, "error": BUDGET_MESSAGE, "problems": [], "cost_usd": 0.0, "latency_s": 0.0}
    receipt = out["receipt"]
    return {"receipt": receipt, "error": out["error"], "cost_usd": out["cost_usd"], "latency_s": out["latency_s"],
            "problems": validation_problems(Receipt.model_validate(receipt)) if receipt else []}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.post("/api/extract", dependencies=[Depends(rate_limit)])
def extract_upload(file: Annotated[UploadFile, File()]) -> dict:
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The image is larger than 5 MB.")
    try:
        image = prepare_image(data)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "That file is not a readable image.")
    m = llms()
    jobs = {"A": (m[MAPPER], m[PARSER]), "B": (m[VLM], None), "C": (m[MAPPER], None)}
    with ThreadPoolExecutor(len(jobs)) as pool:
        futures = {p: pool.submit(run_pipeline, p, image, llm, parser) for p, (llm, parser) in jobs.items()}
        results = {p: f.result() for p, f in futures.items()}
    disagreements = disagreeing_fields([r["receipt"] for r in results.values()])
    review_id = None
    if disagreements or any(r["problems"] or r["error"] for r in results.values()):
        review_id = uuid.uuid4().hex[:12]
        with _queue_lock:
            queue[review_id] = {"image": image, "results": results, "disagreements": disagreements}
            while len(queue) > QUEUE_SIZE:
                queue.popitem(last=False)
    # Metadata only: receipts can carry personal data, so fields and OCR text are never logged.
    log.info("extract %s", json.dumps({p: {"ok": r["error"] is None, "s": round(r["latency_s"], 2),
                                           "usd": round(r["cost_usd"], 5)} for p, r in results.items()}))
    return {"results": results, "disagreements": disagreements, "review_id": review_id,
            "models": {"A": f"{PARSER} → {MAPPER}", "B": VLM, "C": f"Tesseract → {MAPPER}"}}


@app.get("/api/review", dependencies=[Depends(reviewer)])
def review_list() -> list[dict]:
    with _queue_lock:
        return [{"id": i, "results": it["results"], "disagreements": it["disagreements"]} for i, it in queue.items()]


@app.get("/api/review/{item_id}/image", dependencies=[Depends(reviewer)])
def review_image(item_id: str) -> Response:
    with _queue_lock:
        item = queue.get(item_id)
    if item is None:
        raise HTTPException(404, "No such review item.")
    return Response(item["image"], media_type="image/jpeg")


@app.post("/api/review/{item_id}", dependencies=[Depends(reviewer)])
def review_save(item_id: str, corrected: Receipt) -> dict:
    with _queue_lock:
        item = queue.get(item_id)
    if item is None:
        raise HTTPException(404, "No such review item.")
    LABELED.mkdir(parents=True, exist_ok=True)
    (LABELED / f"{item_id}.jpg").write_bytes(item["image"])
    with (LABELED / "labels.jsonl").open("a") as f:
        f.write(json.dumps({"doc_id": item_id, "image": f"{item_id}.jpg", "gold": corrected.model_dump()}) + "\n")
    with _queue_lock:  # only once the label is on disk, so a failed write keeps the item for another try
        queue.pop(item_id, None)
    return {"saved": item_id}
