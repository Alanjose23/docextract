#!/usr/bin/env bash
# Idempotent, no sudo: install Ollama under $OLLAMA_HOME, start it with an 8k context, pull the open-tier models.
# The context matters: Ollama's OpenAI-compatible endpoint can't set num_ctx per request, and a receipt image
# plus the schema does not fit in the 4k default.
set -euo pipefail

OLLAMA_HOME="${OLLAMA_HOME:-$HOME/.local/ollama}"
OLLAMA="$OLLAMA_HOME/bin/ollama"
MODELS="${MODELS:-glm-ocr:q8_0 qwen3-vl:2b-instruct qwen3:4b-instruct}"

if [ ! -x "$OLLAMA" ]; then
  command -v unzstd >/dev/null || { echo "error: unzstd not found; install zstd" >&2; exit 1; }
  mkdir -p "$OLLAMA_HOME"
  curl -fsSL https://ollama.com/download/ollama-linux-amd64.tar.zst | tar --use-compress-program=unzstd -x -C "$OLLAMA_HOME"
fi

if ! curl -s 127.0.0.1:11434/api/tags >/dev/null; then
  OLLAMA_CONTEXT_LENGTH=8192 nohup "$OLLAMA" serve > "$OLLAMA_HOME/serve.log" 2>&1 &
  for _ in $(seq 30); do curl -s 127.0.0.1:11434/api/tags >/dev/null && break; sleep 1; done
  curl -s 127.0.0.1:11434/api/tags >/dev/null || { echo "error: ollama did not start; see $OLLAMA_HOME/serve.log" >&2; exit 1; }
else
  echo "ollama is already running; if it was started without OLLAMA_CONTEXT_LENGTH=8192, restart it"
fi

for model in $MODELS; do "$OLLAMA" pull "$model"; done
