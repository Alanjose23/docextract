import json

import pytest
from fastapi.testclient import TestClient

from app import main
from docextract.llm_budget import BudgetExceeded
from tests.conftest import FakeLLM

GOOD = json.dumps({"total": "9.00", "subtotal": "9.00", "date": "15/01/2019"})


@pytest.fixture
def client(monkeypatch, tmp_path):
    for name, value in {"LABELED": tmp_path / "labeled", "REVIEW_TOKEN": "secret", "UPLOADS_PER_HOUR": 3,
                        "MAPPER": "mapper-model", "VLM": "vlm-model", "PARSER": "parser-model"}.items():
        monkeypatch.setattr(main, name, value)
    main.queue.clear()
    main._uploads.clear()
    monkeypatch.setattr("docextract.pipelines.pytesseract.image_to_string", lambda im, config: "TOTAL 9.00")
    return TestClient(main.app)


def use_models(monkeypatch, mapper, vlm, parser=None):
    fakes = {main.MAPPER: mapper, main.VLM: vlm, main.PARSER: parser or FakeLLM("TOTAL 9.00", self_hosted=True)}
    monkeypatch.setattr(main, "llms", lambda: fakes)


def upload(client, data):
    return client.post("/api/extract", files={"file": ("r.jpg", data, "image/jpeg")})


def test_agreeing_pipelines_are_auto_accepted(client, monkeypatch, receipt_jpeg):
    use_models(monkeypatch, FakeLLM(GOOD), FakeLLM(GOOD))
    body = upload(client, receipt_jpeg).json()
    assert set(body["results"]) == {"A", "B", "C"}
    assert all(r["receipt"]["total"] == "9.00" and r["problems"] == [] for r in body["results"].values())
    assert body["review_id"] is None and body["disagreements"] == []


def test_disagreement_goes_to_review_and_correction_is_saved(client, monkeypatch, receipt_jpeg):
    use_models(monkeypatch, FakeLLM(GOOD), FakeLLM(json.dumps({"total": "8.00", "subtotal": "9.00"})))
    body = upload(client, receipt_jpeg).json()
    assert "total" in body["disagreements"] and body["review_id"]
    assert body["results"]["B"]["problems"]  # subtotal 9.00 + no tax != total 8.00

    assert client.get("/api/review").status_code == 403
    auth = {"X-Review-Token": "secret"}
    items = client.get("/api/review", headers=auth).json()
    assert [i["id"] for i in items] == [body["review_id"]]
    assert client.get(f"/api/review/{body['review_id']}/image", headers=auth).headers["content-type"] == "image/jpeg"

    saved = client.post(f"/api/review/{body['review_id']}", headers=auth, json={"total": "9.00", "subtotal": "9.00"})
    assert saved.status_code == 200 and client.get("/api/review", headers=auth).json() == []
    label = json.loads((main.LABELED / "labels.jsonl").read_text())
    assert label["gold"]["total"] == "9.00" and (main.LABELED / label["image"]).exists()


def test_budget_exhaustion_shows_a_clear_message(client, monkeypatch, receipt_jpeg):
    use_models(monkeypatch, FakeLLM(BudgetExceeded("spent")), FakeLLM(BudgetExceeded("spent")))
    body = upload(client, receipt_jpeg).json()
    assert all(r["error"] == main.BUDGET_MESSAGE for r in body["results"].values())


def test_rate_limit_and_bad_uploads(client, monkeypatch, receipt_jpeg):
    use_models(monkeypatch, FakeLLM(GOOD), FakeLLM(GOOD))
    assert upload(client, b"not an image").status_code == 400
    assert upload(client, b"x" * (main.MAX_BYTES + 1)).status_code == 413
    assert upload(client, receipt_jpeg).status_code == 200
    assert upload(client, receipt_jpeg).status_code == 429  # 3 uploads per hour in this test


def test_index_page(client):
    assert "Review queue" in client.get("/").text
