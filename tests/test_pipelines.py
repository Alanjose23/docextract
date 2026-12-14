import io
import json
import shutil
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from docextract import models, pipelines
from docextract.llm_budget import BudgetExceeded
from docextract.pipelines import MAPPER_PROMPT, SCHEMA, VLM_PROMPT, extract, prepare_image
from tests.conftest import FakeLLM

RECEIPT = json.dumps({"merchant_name": "OJC", "total": "9.00", "line_items": [{"description": "TEA", "amount": "9.00"}]})


def test_b_sends_image_and_schema(receipt_jpeg):
    vlm = FakeLLM(RECEIPT)
    out = extract("B", receipt_jpeg, vlm)
    assert out["error"] is None and out["receipt"]["total"] == "9.00"
    req = vlm.calls[0]
    assert req["prompt"] == VLM_PROMPT and req["image"] and req["schema"] == SCHEMA
    assert out["cost_usd"] == 0.001 and out["local_s"] == 0.0


def test_a_maps_parser_text_with_shared_prompt(receipt_jpeg):
    parser = FakeLLM("TOTAL {9.00}", model="PaddlePaddle/PaddleOCR-VL-1.6", self_hosted=True, cost=0.0)
    mapper = FakeLLM(RECEIPT)
    out = extract("A", receipt_jpeg, mapper, parser)
    assert parser.calls[0]["prompt"] == "OCR:" and "schema" not in parser.calls[0]
    assert mapper.calls[0]["prompt"] == MAPPER_PROMPT.replace("{ocr_text}", "TOTAL {9.00}")
    assert "image" not in mapper.calls[0]
    assert out["raw"] == {"ocr": "TOTAL {9.00}", "llm": RECEIPT}
    assert out["latency_s"] == 1.0 and out["local_s"] == 0.5


def test_c_uses_tesseract_text(receipt_jpeg, monkeypatch):
    monkeypatch.setattr(pipelines.pytesseract, "image_to_string", lambda im, config: "TOTAL 9.00")
    mapper = FakeLLM(RECEIPT)
    out = extract("C", receipt_jpeg, mapper)
    assert "TOTAL 9.00" in mapper.calls[0]["prompt"] and out["receipt"]["merchant_name"] == "OJC"
    assert out["local_s"] > 0


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract is not installed")
def test_real_tesseract_reads_text():
    im = Image.new("RGB", (900, 200), "white")
    ImageDraw.Draw(im).text((40, 60), "TOTAL 193.00", fill="black", font_size=60)
    buf = io.BytesIO()
    im.save(buf, "JPEG")
    out = extract("C", prepare_image(buf.getvalue()), FakeLLM(RECEIPT))
    assert "193" in out["raw"]["ocr"]


def test_bad_json_is_recorded_not_raised(receipt_jpeg):
    out = extract("B", receipt_jpeg, FakeLLM('{"total": 9.0}'))  # a number, not printed text
    assert out["receipt"] is None and out["error"].startswith("ValidationError")


def test_budget_exceeded_propagates(receipt_jpeg):
    with pytest.raises(BudgetExceeded):
        extract("B", receipt_jpeg, FakeLLM(BudgetExceeded("spent")))


def test_prepare_image_shrinks_and_reencodes():
    big = io.BytesIO()
    Image.new("RGBA", (3000, 1000)).save(big, "PNG")
    im = Image.open(io.BytesIO(prepare_image(big.getvalue())))
    assert im.format == "JPEG" and max(im.size) == 1568


def test_parser_prompts():
    assert pipelines.parser_prompt("glm-ocr:q8_0") == "Text Recognition:"
    assert pipelines.parser_prompt("PaddlePaddle/PaddleOCR-VL-1.6") == "OCR:"


def test_make_llm_routes_by_name():
    assert not models.make_llm("claude-haiku-5-5", 1, None).self_hosted
    assert models.make_llm("qwen3:4b-instruct", 1, None).self_hosted
    with pytest.raises(ValueError):
        models.make_llm("claude-unknown", 1, None)


def test_openai_compat_request(monkeypatch):
    sent = {}

    def fake_post(url, json, timeout):
        sent.update(url=url, body=json)
        return SimpleNamespace(is_error=False, json=lambda: {
            "choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}})
    monkeypatch.setattr(models.httpx, "post", fake_post)
    call = models.openai_compat_call("http://h:8000/v1")
    assert call(model="m", prompt="p", image="QUJD", schema={"type": "object"}) == ("{}", 7, 3)
    assert sent["url"] == "http://h:8000/v1/chat/completions" and sent["body"]["temperature"] == 0
    assert sent["body"]["messages"][0]["content"][0]["image_url"]["url"] == "data:image/jpeg;base64,QUJD"
    assert sent["body"]["response_format"]["json_schema"]["schema"] == {"type": "object"}


def fake_claude(stop_reason="end_turn"):
    sent = []

    def create(**kwargs):
        sent.append(kwargs)
        return SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text="{}")],
                               usage=SimpleNamespace(input_tokens=11, output_tokens=4))
    ns = SimpleNamespace(create=create)
    return SimpleNamespace(messages=ns, beta=SimpleNamespace(messages=ns)), sent


def test_claude_call_structured_output_and_fallbacks(monkeypatch):
    client, sent = fake_claude()
    monkeypatch.setattr(models, "_client", client)
    assert models.claude_call("claude-opus-5-5", "p", image="QUJD", schema=SCHEMA) == ("{}", 11, 4)
    assert sent[0]["fallbacks"] == "default" and sent[0]["output_config"]["format"]["type"] == "json_schema"
    assert sent[0]["messages"][0]["content"][0]["source"]["data"] == "QUJD"
    models.claude_call("claude-haiku-5-5", "p")  # Haiku has no server-side fallback
    assert "fallbacks" not in sent[1] and "format" not in sent[1]["output_config"]


def test_claude_refusal_raises(monkeypatch):
    client, _ = fake_claude("refusal")
    monkeypatch.setattr(models, "_client", client)
    with pytest.raises(RuntimeError, match="refusal"):
        models.claude_call("claude-haiku-5-5", "p")
