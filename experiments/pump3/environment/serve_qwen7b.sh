#!/usr/bin/env bash
set -euo pipefail
mode="${1:-}"
case "$mode" in
  off) cache_flag=--no-enable-prefix-caching ;;
  on) cache_flag=--enable-prefix-caching ;;
  *) echo 'Usage: bash serve_qwen7b.sh off|on (activate your Python environment first)'; exit 2 ;;
esac
export HF_HUB_DISABLE_XET=1
export OMP_NUM_THREADS=2
export VLLM_USE_V1=0
export VLLM_ATTENTION_BACKEND=XFORMERS
export VLLM_ENGINE_ITERATION_TIMEOUT_S=300
export VLLM_SERVER_DEV_MODE=1
unset VLLM_TORCH_PROFILER_DIR
exec vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ \
  --revision b25037543e9394b818fdfca67ab2a00ecc7dd641 \
  --tokenizer-revision b25037543e9394b818fdfca67ab2a00ecc7dd641 \
  --host 127.0.0.1 --port 8000 \
  --dtype half --quantization awq --load-format safetensors \
  --max-model-len 8192 --max-num-batched-tokens 8192 \
  --max-num-seqs 8 --gpu-memory-utilization 0.85 \
  --swap-space 0 --cpu-offload-gb 0 --enforce-eager \
  "$cache_flag" --no-enable-chunked-prefill \
  --disable-frontend-multiprocessing
