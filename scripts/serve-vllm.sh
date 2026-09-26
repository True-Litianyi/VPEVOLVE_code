#!/usr/bin/env bash
# Explicit invocation only; choose GPUs after inspecting current workloads.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
: "${VPEVOLVE_MODEL_PATH:?Set a local weights path under data/assets/models}"
: "${VPEVOLVE_MODEL_ID:?Set the exact served model ID used by the actor profile}"
: "${CUDA_VISIBLE_DEVICES:?Explicit GPU selection is required}"
: "${VPEVOLVE_TENSOR_PARALLEL:?Set tensor parallelism for the selected GPUs}"
: "${VPEVOLVE_GPU_MEMORY_UTILIZATION:?Set an explicit memory fraction after checking shared GPU capacity}"
test -d "$VPEVOLVE_MODEL_PATH"
exec "${VPEVOLVE_VLLM_EXECUTABLE:-vllm}" serve "$VPEVOLVE_MODEL_PATH" \
  --served-model-name "$VPEVOLVE_MODEL_ID" --host 127.0.0.1 \
  --port "${VPEVOLVE_MODEL_PORT:-8000}" \
  --tensor-parallel-size "$VPEVOLVE_TENSOR_PARALLEL" \
  --gpu-memory-utilization "$VPEVOLVE_GPU_MEMORY_UTILIZATION" \
  --max-model-len "${VPEVOLVE_MODEL_CONTEXT:-131072}" \
  --language-model-only --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --default-chat-template-kwargs '{"enable_thinking": false}' "$@"
