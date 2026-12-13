#!/bin/bash
# Serve a GGUF model on the Mac (Metal) with llama.cpp's OpenAI-compatible server on :8080.
#   serving/local/llama_server.sh                                  # Qwen3-4B, Q4_K_M, 4 slots
#   serving/local/llama_server.sh Qwen/Qwen3-1.7B-GGUF:Q8_0 8      # smaller model, 8 slots
# Mac has 16 GB unified memory: keep model files under 5 GB (no 8B models locally).
# The model downloads from Hugging Face on first run (cached in ~/Library/Caches/llama.cpp).
#
# Knobs worth experimenting with:
#   PARALLEL  number of request slots = max requests decoded together in one batch
#   CTX       context per slot; the KV cache is sized PARALLEL * CTX tokens
set -euo pipefail
MODEL=${1:-Qwen/Qwen3-4B-GGUF:Q4_K_M}
PARALLEL=${2:-4}
CTX=${CTX:-4096}
exec llama-server -hf "$MODEL" \
  --host 127.0.0.1 --port 8080 \
  --n-gpu-layers 999 \
  --parallel "$PARALLEL" \
  --ctx-size $((PARALLEL * CTX)) \
  --metrics \
  "${@:3}"
