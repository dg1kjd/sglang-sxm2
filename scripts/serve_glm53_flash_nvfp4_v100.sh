#!/usr/bin/env bash
# Serve RadixArk/GLM-5.3-Flash-NVFP4 (W4A16 Marlin, FP16 activations and KV)
# on 8x V100-SXM2-32GB, one request at a time, MTP on by default.
# Experts are TP-sliced (GLM53_EP_SIZE=1): every rank does the same MoE work
# per token. With EP8 the other ranks waited on the one holding most routes.
#
# Usage (from the repo root):
#   GLM53_MODEL=/path/to/GLM-5.3-Flash-NVFP4 bash scripts/serve_glm53_flash_nvfp4_v100.sh
#
# Env overrides:
#   GLM53_MODEL=/path/to/GLM-5.3-Flash-NVFP4   (required)
#   SGLANG_V100_FETCH_WEIGHTS=0                (1: download the tested revision if GLM53_MODEL does not exist)
#   SGLANG_V100_VENV=/path/to/venv             (default: $HOME/sglang-v100-venv)
#   SGLANG_V100_HOST=0.0.0.0  SGLANG_V100_PORT=11435   (shared with the other V100 scripts)
#   GLM53_GPUS=0,1,2,3,4,5,6,7
#   GLM53_MTP_STEPS=3          (0 turns MTP off)
#   GLM53_CONTEXT_LENGTH / GLM53_MEM_FRACTION   (defaults follow GLM53_MTP_STEPS)
#   GLM53_MAMBA_SLOTS=12  GLM53_EP_SIZE=1
#   GLM53_VISION=1             (0 serves text only)
#   GLM53_VIDEO_MAX_TOKENS=32768   (all videos of one request together)
#   GLM53_EXTRA_ARGS="..."     (appended to the launch_server arguments)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${SGLANG_V100_VENV:-$HOME/sglang-v100-venv}"
[[ -x "$VENV/bin/python" ]] || VENV="${VIRTUAL_ENV:-${CONDA_PREFIX:-$VENV}}"
[[ -x "$VENV/bin/python" ]] || { echo "no venv at $VENV; set SGLANG_V100_VENV" >&2; exit 1; }
MODEL="${GLM53_MODEL:-}"
[[ -n "$MODEL" ]] || { echo "set GLM53_MODEL to the GLM-5.3-Flash-NVFP4 checkout" >&2; exit 1; }
# SGLANG_V100_FETCH_WEIGHTS=1: download the tested checkpoint (scripts/v100_weights.json) when GLM53_MODEL does not exist.
if [[ ! -e "$MODEL" && "${SGLANG_V100_FETCH_WEIGHTS:-0}" == 1 ]]; then
  "$VENV/bin/python" -I "$ROOT/scripts/fetch_weights_v100.py" glm53 "$MODEL"
fi
[[ -f "$MODEL/config.json" ]] || { echo "no config.json at $MODEL" >&2; exit 1; }

export CUDA_VISIBLE_DEVICES="${GLM53_GPUS:-0,1,2,3,4,5,6,7}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$VENV/bin:$CUDA_HOME/bin:$PATH"
export CC=/usr/bin/gcc-14 CXX=/usr/bin/g++-14 CUDAHOSTCXX=/usr/bin/g++-14
export NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-14"
export TORCH_CUDA_ARCH_LIST=7.0
export FLASHINFER_DISABLE_VERSION_CHECK=1
# NCCL_P2P_LEVEL stays unset: NCCL picks NVLink where it exists and PCIe P2P
# behind a PCIe switch; forcing NVL routes PCIe-only cards through host memory.
export NCCL_ALGO="${NCCL_ALGO:-allreduce:tree}"
export SGLANG_MAMBA_CONV_DTYPE=float16
export SGLANG_SM70_FORCE_FP16=1
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export SGLANG_OPT_USE_TILELANG_MHC_PRE=0
export SGLANG_OPT_USE_TILELANG_MHC_POST=0
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
export SGLANG_NUMA_BIND_V2=0
# Batch-1 decode on Volta HMMA for the NVFP4 dense, shared and routed experts.
export SGLANG_SM70_GLM_NVFP4_GEMV="${SGLANG_SM70_GLM_NVFP4_GEMV:-1}"
export SGLANG_SM70_GLM_NVFP4_MOE_DECODE="${SGLANG_SM70_GLM_NVFP4_MOE_DECODE:-1}"
# TP8 custom all-reduce is off (the mesh is two NVLink quads plus bridges);
# reduce inside each quad with custom AR, then across the bridge pair.
export SGLANG_DSV41_HIER_AR="${SGLANG_DSV41_HIER_AR:-1}"
export SGLANG_DSV41_HIER_AR_CA="${SGLANG_DSV41_HIER_AR_CA:-1}"
# Both steps in one push kernel, bitwise equal to the two custom-AR launches.
export SGLANG_DSV41_HIER_AR_PUSH="${SGLANG_DSV41_HIER_AR_PUSH:-1}"
# Batch-1 FP16 attention projections on the native GEMV instead of cuBLAS.
export SGLANG_SM70_DENSE_GEMV="${SGLANG_SM70_DENSE_GEMV:-1}"
export PYTHONPATH="$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"

# MTP: GLM53_MTP_STEPS=N (default 3) drafts N tokens per step with the checkpoint's
# layer 45; 0 turns it off. The draft's BF16 routed experts are quantized to NVFP4
# at load (2.4 -> 1.06 GB per rank); verify still decides every token.
# Context defaults stay below the KV pool each setting leaves (MTP 242880 at 0.935,
# no MTP 225600 at 0.88), so prompt + completion always fits.
# A running request pins 4 of the 12 KDA state slots and admission wants 3 free;
# the other slots and 2 states per conversation keep a long main session cached
# while a subagent runs (8 slots evicted it, a 100k re-prefill per subagent call).
GLM53_MTP_STEPS="${GLM53_MTP_STEPS:-3}"
SPEC_ARGS=()
MEM_FRACTION_DEFAULT=0.88
CONTEXT_LENGTH_DEFAULT=223232
if [[ "$GLM53_MTP_STEPS" -gt 0 ]]; then
  export SGLANG_NVFP4_CKPT_NVFP4_NEXTN_MOE="${SGLANG_NVFP4_CKPT_NVFP4_NEXTN_MOE:-1}"
  MEM_FRACTION_DEFAULT=0.935
  CONTEXT_LENGTH_DEFAULT=240640
  SPEC_ARGS=(--speculative-algorithm EAGLE --speculative-draft-model-path "$MODEL"
    --speculative-num-steps "$GLM53_MTP_STEPS" --speculative-eagle-topk 1
    --speculative-num-draft-tokens "$((GLM53_MTP_STEPS + 1))")
fi

# Vision: the tower's weights stay in pinned host memory and run per image or
# group of video frames (glm5_next.py); what stays on the GPU is ~20 MB per rank.
# The checkpoint's processor ships with transformers 5.19.
GLM53_VISION="${GLM53_VISION:-1}"
# A request with tools compiles GLM's tool-call grammar (~10 CPU-seconds) on every
# TP rank; with a shared directory one rank compiles and the others load it, and a
# tool set seen before loads from disk after a restart. Set it empty to turn it off.
export SGLANG_GRAMMAR_DISK_CACHE_DIR="${SGLANG_GRAMMAR_DISK_CACHE_DIR-$HOME/.cache/sglang/grammar}"

VISION_ARGS=()
# The embedding cache keeps an image that spans several prefill chunks from
# being encoded again for each chunk. In host memory it costs no KV pool
# (100 MB on the GPU would be ~7.4k tokens). Also set for text only: there
# --language-only still counts the model as multimodal, so the GPU cache's
# 100 MB default would be reserved for images it never takes.
export SGLANG_USE_HOST_VLM_CACHE="${SGLANG_USE_HOST_VLM_CACHE:-1}"
if [[ "$GLM53_VISION" == 0 ]]; then
  VISION_ARGS=(--language-only)
else
  "$VENV/bin/python" -c "import transformers.models.glm5_next.processing_glm5_next" 2>/dev/null || {
    echo "GLM-5.3 vision needs transformers>=5.19 in $VENV (requirements.txt);" \
      "GLM53_VISION=0 serves text only" >&2; exit 1; }
  # Image preprocessing on the GPU would put a CUDA context on the first card.
  export SGLANG_FORCE_CPU_IMAGE_PREPROCESSING="${SGLANG_FORCE_CPU_IMAGE_PREPROCESSING:-1}"
  # 512 MB per rank holds eight full-size images or two capped videos.
  export SGLANG_VLM_CACHE_SIZE_MB="${SGLANG_VLM_CACHE_SIZE_MB:-512}"
  # The checkpoint lets one video fill the whole context (240000 tokens). Every
  # rank holds a video's embedding on the GPU while it is prefilled, so cap it.
  VISION_ARGS=(--mm-process-config
    "{\"video\": {\"max_image_tokens\": ${GLM53_VIDEO_MAX_TOKENS:-32768}}}")
fi

# --sleep-on-idle: without it the eight idle scheduler loops keep ~5.3 cores
# busy (measured 2026-10-05).
exec "$VENV/bin/python" -m sglang.launch_server \
  --trust-remote-code \
  --model-path "$MODEL" \
  --served-model-name glm53-flash-nvfp4 \
  --reasoning-parser glm45 \
  --tool-call-parser glm47 \
  --dtype float16 \
  --quantization modelopt_fp4 \
  --fp4-gemm-backend marlin \
  --tensor-parallel-size 8 \
  --ep-size "${GLM53_EP_SIZE:-1}" \
  --attention-backend dsa \
  --linear-attn-backend triton \
  --kv-cache-dtype auto \
  --disable-custom-all-reduce \
  --disable-prefill-cuda-graph \
  --cuda-graph-bs-decode 1 \
  --max-running-requests 1 \
  --max-mamba-cache-size "${GLM53_MAMBA_SLOTS:-12}" \
  --mamba-full-memory-ratio 0.15 \
  --mamba-radix-cache-strategy extra_buffer \
  --chunked-prefill-size 2048 \
  --max-prefill-tokens 2048 \
  --warmups prefix_reuse,sampling \
  --sleep-on-idle \
  --context-length "${GLM53_CONTEXT_LENGTH:-$CONTEXT_LENGTH_DEFAULT}" \
  --mem-fraction-static "${GLM53_MEM_FRACTION:-$MEM_FRACTION_DEFAULT}" \
  --host "${SGLANG_V100_HOST:-0.0.0.0}" \
  --port "${SGLANG_V100_PORT:-11435}" \
  "${VISION_ARGS[@]}" "${SPEC_ARGS[@]}" ${GLM53_EXTRA_ARGS:-}
