import io

import pytest
from PIL import Image, ImageDraw


class FakeLLM:
    """Stands in for TrackedLLM: same call shape and result keys, scripted replies, no network."""

    def __init__(self, reply, model="fake-model", self_hosted=False, cost=0.001):
        self.reply, self.model, self.self_hosted, self.cost, self.calls = reply, model, self_hosted, cost, []

    def __call__(self, **request):
        self.calls.append(request)
        text = self.reply(**request) if callable(self.reply) else self.reply
        if isinstance(text, BaseException):
            raise text
        return {"text": text, "tokens_in": 10, "tokens_out": 5, "cost_usd": self.cost, "latency_s": 0.5}


@pytest.fixture
def receipt_jpeg() -> bytes:
    im = Image.new("RGB", (400, 200), "white")
    ImageDraw.Draw(im).text((20, 20), "TOTAL 9.00", fill="black")
    out = io.BytesIO()
    im.save(out, "JPEG")
    return out.getvalue()
