#!/usr/bin/env bash
# Serve Qwen/Qwen4-35B-A3B (official BF16 checkpoint, run in fp16, or a ModelOpt
# NVFP4 export of it) on a
# 4x V100 NVLink domain. PLE table on the host (pinned, split across ranks),
# fp16 KV cache. Day-0 support from upstream PR #55182. No conda, no docker.
#
# Text only by default: the checkpoint's native tokenizer and VL processor
# are remote code (tokenization_qwen4.py, processing_qwen4.py). This script
# uses the Jinja tokenizer in tokenizer-compat/ and loads no remote code.
#
# Usage (from the repo root):
#   bash scripts/serve_qwen4_35b_a3b_v100.sh           # target-only
#   bash scripts/serve_qwen4_35b_a3b_v100.sh mtp       # + built-in MTP-3/4
#
# Env overrides:
#   QWEN4_MODEL=/path/to/Qwen4-35B-A3B   (required; a ModelOpt NVFP4 export works too)
#   SGLANG_V100_VENV=/path/to/venv       (default: $HOME/sglang-v100-venv)
#   QWEN4_GPUS=0,1,2,3                   (one 4-GPU NVLink domain)
#   SGLANG_V100_HOST=0.0.0.0 / SGLANG_V100_PORT=11435
#   QWEN4_MEM_FRACTION=0.93, QWEN4_HICACHE_RATIO=1.2, QWEN4_EXTRA_ARGS=
#   QWEN4_VISION=1                       (0 serves text only)
set -euo pipefail

MODE="${1:-target}"
case "$MODE" in target|mtp) ;; *) echo "mode must be 'target' or 'mtp'" >&2; exit 1;; esac

# Override with SGLANG_V100_VENV; defaults to a sibling venv or an already
# activated environment.
VENV="${SGLANG_V100_VENV:-$HOME/sglang-v100-venv}"
[[ -x "$VENV/bin/python" ]] || VENV="${VIRTUAL_ENV:-${CONDA_PREFIX:-$VENV}}"
[[ -x "$VENV/bin/python" ]] || { echo "no venv at $VENV; set SGLANG_V100_VENV" >&2; exit 1; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${QWEN4_MODEL:-}"
[[ -n "$MODEL" ]] || { echo "set QWEN4_MODEL to the Qwen/Qwen4-35B-A3B download" >&2; exit 1; }
# SGLANG_V100_FETCH_WEIGHTS=1: download the tested checkpoint (scripts/v100_weights.json) when QWEN4_MODEL does not exist.
if [[ ! -e "$MODEL" && "${SGLANG_V100_FETCH_WEIGHTS:-0}" == 1 ]]; then
  # A directory name with NVFP4 fetches local-inference-lab's NVFP4 export, any other Qwen's BF16 checkpoint.
  _fetch=qwen4; [[ "$(basename "$MODEL")" == *NVFP4* ]] && _fetch=qwen4-nvfp4
  "$VENV/bin/python" -I "$REPO/scripts/fetch_weights_v100.py" "$_fetch" "$MODEL"
fi
[[ -f "$MODEL/config.json" ]] || { echo "no config.json at $MODEL" >&2; exit 1; }
[[ -f "$MODEL/tokenizer-compat/tokenizer.json" ]] || { echo "no tokenizer-compat/ at $MODEL" >&2; exit 1; }

export CUDA_VISIBLE_DEVICES="${QWEN4_GPUS:-0,1,2,3}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
# The venv's bin must be on PATH, not just its python: the SM70 JIT kernels
# shell out to `ninja`, which is a venv-local binary with no system copy.
# Production gets away without it only because its JIT cache is warm.
export PATH="$VENV/bin:$CUDA_HOME/bin:$PATH"
# Runtime JIT kernels shell out to a bare `nvcc`, which defaults to the host
# `gcc` -- version 15 here, which ships no cc1plus (and CUDA 12.9 caps host
# support at GCC 14 anyway). Without this the SM70 JIT modules and the
# custom all-reduce fail to build, the latter silently falling back to NCCL.
# CUDA 12.x caps host-compiler support at GCC 14, and some distros default
# `gcc` to 15 -- sometimes without a cc1plus at all, so every JIT compile
# dies. Pick the newest complete GCC <= 14. NVCC_PREPEND_FLAGS is needed
# separately from CUDAHOSTCXX: the runtime JIT invokes a bare nvcc, which
# reads the former and not the latter.
for _v in 14 13 12; do
  if [[ -x "/usr/bin/g++-$_v" ]] && ls /usr/libexec/gcc/*/$_v/cc1plus >/dev/null 2>&1; then
    export CC="/usr/bin/gcc-$_v" CXX="/usr/bin/g++-$_v" CUDAHOSTCXX="/usr/bin/g++-$_v"
    export NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-$_v"
    break
  fi
done
export TORCH_CUDA_ARCH_LIST=7.0
# V100 runtime env (same set as the Qwen3.8-Flash-Next script)
export FLASHINFER_DISABLE_VERSION_CHECK=1
# NCCL_P2P_LEVEL stays unset: NCCL picks NVLink where it exists and PCIe P2P
# behind a PCIe switch; forcing NVL routes PCIe-only cards through host memory.
export SGLANG_CUSTOM_ALLREDUCE_ALGO=1stage
# 4x V100 PCIe-only (no NVLink, P2P via one PLX): SGLANG_CUSTOM_AR_ALLOW_PCIE=1
# (default off; one-shot push, 128 KiB cap). Do not set it on an NVLink mesh.
export SGLANG_MAMBA_CONV_DTYPE=float16
export SGLANG_MAMBA_SSM_DTYPE=float16
export SGLANG_SM70_FORCE_FP16=1
# Measured batch-one Volta projections and Qwen fusions. Set either to 0
# before launch to select the previous implementation for comparisons.
export SGLANG_SM70_DENSE_GEMV="${SGLANG_SM70_DENSE_GEMV:-1}"
export SGLANG_SM70_QWEN_FUSIONS="${SGLANG_SM70_QWEN_FUSIONS:-1}"
# A fresh prompt's first prefill chunk (no cached prefix, up to this many
# tokens) runs dense attention instead of QSA's top-2K selection; 0 = always
# sparse, for comparisons.
export SGLANG_SM70_QSA_DENSE_PREFILL_MAX_TOKENS="${SGLANG_SM70_QSA_DENSE_PREFILL_MAX_TOKENS:-8192}"
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
# No NUMA bind: with the host cache tier, binding each rank's memory to the
# GPUs' node swap-stormed.
export SGLANG_NUMA_BIND_V2=0
# V100 runtime pin is sglang-kernel 0.4.6.post1, not upstream 0.4.7.
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK="${SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK:-1}"
export PYTHONPATH="$REPO/python"
# hicache_storage.py defaults to /tmp/hicache. On this box /tmp is tmpfs, so an
# unset dir is a RAM allocation. Keep the file tier on disk.
export SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR="${SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR:-$HOME/hicache_storage}"
# Without the metadata cache, every disk-tier lookup lists the whole storage
# directory, so requests wait longer as it fills: a 600-token tool result
# waited 92-119 ms before prefill at 50-68k files, and 20 ms with the cache.
# The cache only remembers files that exist, and eviction drops them from it.
# A file removed behind its back ends that prefetch early (the rest is
# recomputed); it never yields wrong data.
export SGLANG_HICACHE_FILE_BACKEND_ENABLE_METADATA_CACHE="${SGLANG_HICACHE_FILE_BACKEND_ENABLE_METADATA_CACHE:-1}"
# The file tier has no size limit of its own and long prompts add gigabytes
# to it. Two limits; when either trips, the least recently used pages are
# deleted first. "0" turns a limit off.
# - MAX_SIZE caps the pages of each TP rank (every rank keeps its own pages), so
#   the directory holds up to 4 x this, 150 GB. Once a rank reaches it, it
#   trims to 90% (EVICTION_RATIO). With only the free-space floor, the tier
#   filled the disk down to that floor (277 GB on a 2 TB disk).
# - MIN_FREE_SPACE keeps this much of the filesystem free, for when models or
#   other trees on the same disk grow.
export SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE="${SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE:-37.5G}"
export SGLANG_HICACHE_FILE_BACKEND_MIN_FREE_SPACE="${SGLANG_HICACHE_FILE_BACKEND_MIN_FREE_SPACE:-64G}"
# The file tier outlives the engine, and it takes any stored page of the right
# size as valid. Its pages are keyed by the served name, which does not change
# with the weights, so the marker records the page epoch and the weights (a hash of
# config.json and the safetensors index). When either changes, this model's
# pages are removed once, at the next launch, and recomputed on demand. When a
# fix changes what a correct page holds, raise HICACHE_PAGE_EPOCH.
# Quantized exports (ModelOpt, hf_quant_config.json next to config.json): NVFP4
# experts run on the Volta NVFP4 MoE kernels, and MXFP8 dense layers (where the
# export has them) stay 8-bit on the SM70 tensor-core kernel.
quant_args=()
if [[ -f "$MODEL/hf_quant_config.json" ]]; then
  quant_args=(--quantization modelopt_fp4)
  export SGLANG_DSV41_MXFP8_W8A16="${SGLANG_DSV41_MXFP8_W8A16:-1}"
fi

SERVED_NAME=qwen4-35b-a3b
HICACHE_PAGE_EPOCH=1
_weights_id=$(cat "$MODEL/config.json" "$MODEL"/*.safetensors.index.json 2>/dev/null | sha256sum | cut -c1-16)
_page_mark="$HICACHE_PAGE_EPOCH weights $_weights_id"
_page_dir="$SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR"
_epoch_file="$_page_dir/.$SERVED_NAME.page-epoch"
mkdir -p "$_page_dir"
if [[ "$(cat "$_epoch_file" 2>/dev/null || true)" != "$_page_mark" ]]; then
  # Page files end in _<served name>_<rank>_<tp size>.bin, and since SGLang added the
  # KV dtype to the key (2026-11) in _<served name>-dtype_<dtype>_<rank>_<tp size>.bin.
  _removed=$(find "$_page_dir" -maxdepth 1 -type f \( -name "*_${SERVED_NAME}_*.bin" -o -name "*_${SERVED_NAME}-*.bin" \) -print -delete | wc -l)
  (( _removed == 0 )) || echo "HiCache file tier: removed $_removed files written under another page epoch or other weights from $_page_dir" >&2
  echo "$_page_mark" > "$_epoch_file"
fi

# Image input: the vision tower's weights stay in pinned host memory on V100 (the model
# moves them after loading), the image cache too, and images are preprocessed on the
# CPU, so no CUDA context lands on the first card and the KV pool keeps its size.
if [[ "${QWEN4_VISION:-1}" == 0 ]]; then
  vision_args=(--disable-multimodal)
else
  vision_args=()
  export SGLANG_USE_HOST_VLM_CACHE="${SGLANG_USE_HOST_VLM_CACHE:-1}"
  export SGLANG_FORCE_CPU_IMAGE_PREPROCESSING="${SGLANG_FORCE_CPU_IMAGE_PREPROCESSING:-1}"
fi

# Sizing starts from the Qwen3.8-Flash-Next script (same architecture family);
# not tuned for this checkpoint yet.
args=(
  --model-path "$MODEL"
  --tokenizer-path "$MODEL/tokenizer-compat"
  "${vision_args[@]}"
  --served-model-name "$SERVED_NAME"
  --dtype float16
  "${quant_args[@]}"
  --reasoning-parser qwen4
  --tool-call-parser qwen4
  --attention-backend tilelang_fa_v100
  --linear-attn-prefill-backend tilelang
  --linear-attn-decode-backend triton
  # fp16 KV even when an export asks for an FP8 KV cache: the model rounds K and V
  # to FP4 values (E4M3 block scales) before caching, which fp16 holds exactly,
  # and the Volta QSA kernels read fp16.
  --kv-cache-dtype float16
  --tensor-parallel-size 4
  --dp-size 1
  --host "${SGLANG_V100_HOST:-0.0.0.0}"
  --port "${SGLANG_V100_PORT:-11435}"
  --mem-fraction-static "${QWEN4_MEM_FRACTION:-0.93}"
  --context-length 1048576
  --max-running-requests 3
  --max-mamba-cache-size 20
  --chunked-prefill-size 4096
  --max-prefill-tokens 4096
  --enable-hierarchical-cache
  # Host tier at 1.2x each GPU pool (KV, sparse index, Mamba), so it stays larger than
  # the GPU pool for every checkpoint and mode. With a smaller host pool, write_back
  # eviction cannot back a long prefix up, and a ~1M prefill stopped with "Prefill out of memory".
  --hicache-ratio "${QWEN4_HICACHE_RATIO:-1.2}"
  --hicache-mem-layout page_first
  --hicache-storage-backend file
  --hicache-write-policy write_back
  --sleep-on-idle
  --cuda-graph-max-bs-decode 3
  --cuda-graph-bs-decode 1 2 3
  --disable-prefill-cuda-graph
  --mamba-radix-cache-strategy extra_buffer
  --mamba-full-memory-ratio 0.2
  --enable-cache-report
  --enable-metrics
  --ple-offload-embedding
  --warmups sampling
)
if [[ "$MODE" == mtp ]]; then
  # Built-in MTP-3/4 loads the MTP module from the same checkpoint.
  args+=(
    --speculative-algorithm EAGLE
    --speculative-draft-model-path "$MODEL"
    --speculative-num-steps 3
    --speculative-eagle-topk 1
    --speculative-num-draft-tokens 4
  )
fi

# Extra launch args appended at the end (space-separated); empty by default.
# Appended last, so they override the defaults above (last-wins). Use it to
# serve the 1-byte e5m2 KV instead of the fp16 default:
#   QWEN4_EXTRA_ARGS='--kv-cache-dtype fp8_e5m2'
# (pair with a lower --mem-fraction-static).
if [[ -n "${QWEN4_EXTRA_ARGS:-}" ]]; then
  read -r -a extra_args <<<"$QWEN4_EXTRA_ARGS"
  args+=("${extra_args[@]}")
fi

cd "$REPO"
exec "$VENV/bin/python" -m sglang.launch_server "${args[@]}"
