"""Provider adapters for TrackedLLM.

Claude goes through the Anthropic SDK. Open models go through an OpenAI-compatible
server, which covers both Ollama (local, CPU) and vLLM (rented GPU) with one adapter.
"""
import os

import anthropic
import httpx

from docextract.llm_budget import TrackedLLM

# USD per 1M tokens (input, output): Anthropic list prices, checked 2026-11-03.
# Self-hosted models are free per token here: the eval charges them by the hour instead.
PRICES = {"claude-opus-5-5": (4.00, 20.00), "claude-haiku-5-5": (0.10, 0.50)}
LOCAL_URL = os.environ.get("LOCAL_LLM_URL", "http://localhost:11434/v1")  # vLLM: http://<gpu-host>:8000/v1
FALLBACK_MODELS = ("claude-opus-5", "claude-sonnet-5-5", "claude-fable")  # accept server-side refusal fallbacks
MAX_TOKENS = 8192  # token cap per request; thinking counts against it

_client = None


def claude_call(model, prompt, image=None, schema=None):
    global _client
    _client = _client or anthropic.Anthropic()
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image}}] if image else []
    content.append({"type": "text", "text": prompt})
    # Current Claude models reject temperature; the response cache is what makes eval reruns identical.
    output_config = {"effort": "low"}
    if schema:
        output_config["format"] = {"type": "json_schema", "schema": anthropic.transform_schema(schema)}
    kwargs = {"model": model, "max_tokens": MAX_TOKENS, "output_config": output_config,
              "messages": [{"role": "user", "content": content}]}
    if model.startswith(FALLBACK_MODELS):
        r = _client.beta.messages.create(**kwargs, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    else:
        r = _client.messages.create(**kwargs)
    # shortcut: a refusal or max_tokens stop raises before TrackedLLM records its billed tokens; fine while rare.
    if r.stop_reason in ("refusal", "max_tokens"):
        raise RuntimeError(f"Claude stopped with stop_reason={r.stop_reason}")
    text = next((b.text for b in r.content if b.type == "text"), None)
    if text is None:
        raise RuntimeError("Claude returned no text block")
    return text, r.usage.input_tokens, r.usage.output_tokens


def openai_compat_call(base_url):
    def call(model, prompt, image=None, schema=None):
        content = [{"type": "text", "text": prompt}]
        if image:
            content.insert(0, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}})
        body = {"model": model, "messages": [{"role": "user", "content": content}],
                "temperature": 0, "max_tokens": MAX_TOKENS}
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "receipt", "schema": schema}}
        r = httpx.post(f"{base_url}/chat/completions", json=body, timeout=900)  # CPU inference can take minutes
        if r.is_error:  # keep the server's own message: raise_for_status() drops it
            raise RuntimeError(f"{base_url} returned {r.status_code}: {r.text[:300]}")
        data = r.json()
        usage = data.get("usage") or {}
        return data["choices"][0]["message"]["content"], usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
    return call


def make_llm(model: str, budget_usd: float, cache_file: str | None, base_url: str = LOCAL_URL) -> TrackedLLM:
    """Claude models by name prefix; anything else is served by the OpenAI-compatible server at base_url."""
    if model.startswith("claude-"):
        if model not in PRICES:
            raise ValueError(f"No price for {model}: add it to PRICES in models.py")
        llm = TrackedLLM(claude_call, *PRICES[model], budget_usd, cache_file)
    else:
        llm = TrackedLLM(openai_compat_call(base_url.rstrip("/")), 0.0, 0.0, budget_usd, cache_file)
    llm.model, llm.self_hosted = model, not model.startswith("claude-")
    return llm
