#!/bin/bash
# Serve HippoRAG's local LLM and embedding model with vLLM Metal (Apple Silicon).
#
#   scripts/vllm_metal.sh [all|llm|embed]     (default: all; Ctrl-C stops them)
#
# Uses the Homebrew `vllm`, not the project's .venv: the `vllm` extra in
# pyproject.toml pins a Linux/CUDA release. HippoRAG only needs the HTTP API.
set -euo pipefail

LLM_MODEL="${LLM_MODEL:-mlx-community/Qwen3.5-9B-MLX-4bit}"
LLM_PORT="${LLM_PORT:-6578}"
EMBED_MODEL="${EMBED_MODEL:-mlx-community/Qwen3-Embedding-0.6B-8bit}"
EMBED_PORT="${EMBED_PORT:-6579}"
# Fractions of the GPU working set. Each server sizes itself as if it were
# alone, so keep the sum well below 1 to leave memory for other applications.
LLM_MEM="${LLM_MEM:-0.35}"
EMBED_MEM="${EMBED_MEM:-0.08}"

# Thinking is off because OpenIE needs short, parseable JSON replies.
serve_llm() {
  exec vllm serve "$LLM_MODEL" --host 127.0.0.1 --port "$LLM_PORT" \
    --gpu-memory-utilization "$LLM_MEM" \
    --max-model-len 16384 --max-num-batched-tokens 2048 --max-num-seqs 8 \
    --language-model-only \
    --default-chat-template-kwargs '{"enable_thinking": false}'
}

serve_embed() {
  export VLLM_ENABLE_V1_MULTIPROCESSING=0 # as documented for vLLM Metal pooling
  exec vllm serve "$EMBED_MODEL" --host 127.0.0.1 --port "$EMBED_PORT" \
    --runner pooling --gpu-memory-utilization "$EMBED_MEM" --max-model-len 4096
}

case "${1:-all}" in
  llm) serve_llm ;;
  embed) serve_embed ;;
  all)
    pids=()
    trap 'trap - EXIT INT TERM; kill "${pids[@]}" 2>/dev/null; wait' EXIT INT TERM
    (serve_llm) & pids+=($!)
    (serve_embed) & pids+=($!)
    # Stop both servers if either one exits (macOS bash 3.2 has no `wait -n`).
    while kill -0 "${pids[0]}" 2>/dev/null && kill -0 "${pids[1]}" 2>/dev/null; do sleep 2; done
    echo "A server exited; stopping the other one." >&2
    exit 1
    ;;
  *) echo "Usage: $0 [all|llm|embed]" >&2; exit 2 ;;
esac
