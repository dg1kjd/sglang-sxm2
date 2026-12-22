#!/usr/bin/env bash
# Serve meta-models/Muse-Glimmer-1.5-30B-NVFP4 (ModelOpt mixed NVFP4, served with
# fp16 activations) on V100s with tensor parallelism 2 or 4. Text, images and videos.
#
# Usage (from the repo root):
#   GLIMMER_MODEL=/path/to/Muse-Glimmer-1.5-30B-NVFP4 bash scripts/serve_muse_glimmer15_v100.sh
#   ... bash scripts/serve_muse_glimmer15_v100.sh dflash   # + the DFlash-2 assistant draft
#
# Env overrides:
#   GLIMMER_MODEL=/path/to/Muse-Glimmer-1.5-30B-NVFP4   (required)
#   SGLANG_V100_VENV=/path/to/venv                      (default: $HOME/sglang-v100-venv)
#   GLIMMER_DFLASH_MODEL=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant (dflash mode;
#                                                       default: next to GLIMMER_MODEL)
#   GLIMMER_DFLASH_BLOCK=8                              (dflash mode: tokens verified per step)
#   GLIMMER_TP=4                                        (4 or 2; at 4 each KV head is on two ranks)
#   GLIMMER_GPUS=0,1                                    (default: the first GLIMMER_TP GPUs)
#   GLIMMER_MAX_RUNNING=8                               (running requests)
#   GLIMMER_CONTEXT=1048576                             (context length)
#   GLIMMER_SWA_RATIO=0.1                               (sliding-window pool size / full pool size)
#   GLIMMER_VISION=1                                    (0 serves text only)
#   GLIMMER_VIDEO_MAX_FRAMES=256                        (sampled frames per video; two frames are at most 256 tokens)
#   SGLANG_V100_HOST=0.0.0.0  SGLANG_V100_PORT=11435
#   GLIMMER_MEM_FRACTION=0.88
#   GLIMMER_NVFP4_DENSE=1                               (0: Marlin's copy + the old GEMV instead of one packed copy;
#                                                        a set SGLANG_OPT_SM70_NVFP4_DENSE is kept when this is unset)
#   SGLANG_V100_FETCH_WEIGHTS=1                         (download a missing checkpoint, scripts/v100_weights.json)
#   GLIMMER_EXTRA_ARGS='...'                            (appended last; last wins)
set -euo pipefail

VENV="${SGLANG_V100_VENV:-$HOME/sglang-v100-venv}"
[[ -x "$VENV/bin/python" ]] || VENV="${VIRTUAL_ENV:-${CONDA_PREFIX:-$VENV}}"
[[ -x "$VENV/bin/python" ]] || { echo "no venv at $VENV; set SGLANG_V100_VENV" >&2; exit 1; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${GLIMMER_MODEL:-}"
[[ -n "$MODEL" ]] || { echo "set GLIMMER_MODEL to the Muse-Glimmer-1.5-30B-NVFP4 checkout" >&2; exit 1; }
# SGLANG_V100_FETCH_WEIGHTS=1: download the tested checkpoint (scripts/v100_weights.json) when GLIMMER_MODEL does not exist.
if [[ ! -e "$MODEL" && "${SGLANG_V100_FETCH_WEIGHTS:-0}" == 1 ]]; then
  "$VENV/bin/python" -I "$REPO/scripts/fetch_weights_v100.py" glimmer15 "$MODEL"
fi
[[ -f "$MODEL/config.json" ]] || { echo "no config.json at $MODEL" >&2; exit 1; }
MODE="${1:-target}"
case "$MODE" in target|dflash) ;; *) echo "mode must be 'target' or 'dflash'" >&2; exit 1;; esac
if [[ "$MODE" == dflash ]]; then
  DFLASH_MODEL="${GLIMMER_DFLASH_MODEL:-$(dirname "$MODEL")/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
  if [[ ! -e "$DFLASH_MODEL" && "${SGLANG_V100_FETCH_WEIGHTS:-0}" == 1 ]]; then
    "$VENV/bin/python" -I "$REPO/scripts/fetch_weights_v100.py" glimmer15-dflash2 "$DFLASH_MODEL"
  fi
  [[ -f "$DFLASH_MODEL/config.json" ]] || { echo "no DFlash-2 draft at $DFLASH_MODEL; set GLIMMER_DFLASH_MODEL" >&2; exit 1; }
fi

TP="${GLIMMER_TP:-4}"
[[ "$TP" == 2 || "$TP" == 4 ]] || { echo "GLIMMER_TP must be 2 or 4, got $TP" >&2; exit 1; }
if [[ -n "${GLIMMER_GPUS:-}" ]]; then
  IFS=, read -ra gpus <<< "$GLIMMER_GPUS"
else
  mapfile -t gpus < <(nvidia-smi --query-gpu=index --format=csv,noheader)
  gpus=("${gpus[@]:0:$TP}")
fi
(( ${#gpus[@]} == TP )) || { echo "GLIMMER_TP=$TP needs $TP GPUs, got ${gpus[*]}" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${gpus[*]}")"
echo "Muse Glimmer 1.5: TP $TP on GPUs $CUDA_VISIBLE_DEVICES"
MAX_RUNNING="${GLIMMER_MAX_RUNNING:-8}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
# The SM70 JIT kernels shell out to the venv's `ninja`.
export PATH="$VENV/bin:$CUDA_HOME/bin:$PATH"
# CUDA 12.x accepts host GCC up to 14; pick the newest complete one. The
# runtime JIT runs a bare nvcc, which reads NVCC_PREPEND_FLAGS, not CUDAHOSTCXX.
# All serve scripts share this block: FlashInfer's JIT cache is keyed by version
# and arch only, so a different compiler command rebuilds it on every switch.
for _v in 14 13 12; do
  if [[ -x "/usr/bin/g++-$_v" ]] && ls /usr/libexec/gcc/*/$_v/cc1plus >/dev/null 2>&1; then
    export CC="/usr/bin/gcc-$_v" CXX="/usr/bin/g++-$_v" CUDAHOSTCXX="/usr/bin/g++-$_v"
    export NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-$_v"
    break
  fi
done
export TORCH_CUDA_ARCH_LIST=7.0
export FLASHINFER_DISABLE_VERSION_CHECK=1
export SGLANG_SM70_FORCE_FP16=1
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
export SGLANG_NUMA_BIND_V2=0
# Batch 1-4 decode of the NVFP4 linears on Volta HMMA (GEMV); Marlin was 96% of a
# decode step (~230 us per call).
export SGLANG_SM70_GLM_NVFP4_GEMV="${SGLANG_SM70_GLM_NVFP4_GEMV:-1}"
# The NVFP4 linears keep one packed copy of the checkpoint weights instead of
# Marlin's (HMMA GEMV up to 128 rows, exact dequant + cuBLAS above): a third
# less weight memory, faster decode and prefill.
export SGLANG_OPT_SM70_NVFP4_DENSE="${GLIMMER_NVFP4_DENSE:-${SGLANG_OPT_SM70_NVFP4_DENSE:-1}}"
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK="${SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK:-1}"
export PYTHONPATH="$REPO/python"

# Vision: the tower's weights stay in pinned host memory and run per image or
# group of video frames (muse_glimmer.py); what stays on the GPU is ~10 MB per rank.
# The embedding cache goes to host memory too, for text only as well: on the GPU
# its 100 MB default would come out of the KV pool.
export SGLANG_USE_HOST_VLM_CACHE="${SGLANG_USE_HOST_VLM_CACHE:-1}"
if [[ "${GLIMMER_VISION:-1}" == 0 ]]; then
  vision_args=(--language-model-only)
else
  # Image preprocessing on the GPU would put a CUDA context on the first card.
  export SGLANG_FORCE_CPU_IMAGE_PREPROCESSING="${SGLANG_FORCE_CPU_IMAGE_PREPROCESSING:-1}"
  export SGLANG_VLM_CACHE_SIZE_MB="${SGLANG_VLM_CACHE_SIZE_MB:-512}"
  # The checkpoint takes 600 frames of a video, up to 76,800 tokens. Every rank
  # holds a video's embedding on the GPU while it is prefilled, so cap it.
  vision_args=(--mm-process-config
    "{\"video\": {\"num_frames\": ${GLIMMER_VIDEO_MAX_FRAMES:-256}}}")
fi

args=(
  --model-path "$MODEL"
  --served-model-name muse-glimmer-1.5-30b
  # V100 has no BF16 tensor cores; all linears run on marlin_v100 (W4A16).
  --dtype float16
  "${vision_args[@]}"
  --reasoning-parser muse
  --tool-call-parser muse
  --attention-backend tilelang_fa_v100
  # Upstream's auto picks marlin only on SM80-SM90; marlin_v100 serves SM70.
  --fp4-gemm-backend marlin
  --kv-cache-dtype auto
  # 39 of the 52 layers attend to the last 2,048 tokens only, and their slots
  # behind the window are freed as each chunk is cached. Upstream's 0.8 kept
  # ~70% of the pool memory for them.
  --swa-full-tokens-ratio "${GLIMMER_SWA_RATIO:-0.1}"
  # Two KV heads: at TP 4 consecutive ranks load the same one.
  --tensor-parallel-size "$TP"
  --host "${SGLANG_V100_HOST:-0.0.0.0}"
  --port "${SGLANG_V100_PORT:-11435}"
  --mem-fraction-static "${GLIMMER_MEM_FRACTION:-0.88}"
  --context-length "${GLIMMER_CONTEXT:-1048576}"
  --max-running-requests "$MAX_RUNNING"
  --chunked-prefill-size 4096
  --max-prefill-tokens 4096
  --cuda-graph-max-bs-decode "$MAX_RUNNING"
  --cuda-graph-bs-decode $(seq 1 "$MAX_RUNNING")
  --disable-prefill-cuda-graph
  --enable-cache-report
  --sleep-on-idle
  # Builds FlashInfer's sampling kernels before serving (JIT, ~90 s when cold).
  --warmups sampling
)

if [[ "$MODE" == dflash ]]; then
  # DFlash-2 assistant: 5 sliding-window layers (2,048) over five of the target's
  # hidden states, all proposals of a block in one pass (trained block: 16).
  # Its window equals the target's, so its KV lives on the target's
  # sliding-window slots (one draft row per SWA slot, not per full-pool token).
  args+=(
    --speculative-algorithm DFLASH
    --speculative-draft-model-path "$DFLASH_MODEL"
    --speculative-dflash-block-size "${GLIMMER_DFLASH_BLOCK:-8}"
    --speculative-use-block-verification
    --speculative-draft-attention-backend triton
    --speculative-draft-window-size 2048
  )
fi

if [[ -n "${GLIMMER_EXTRA_ARGS:-}" ]]; then
  read -r -a extra_args <<<"$GLIMMER_EXTRA_ARGS"
  args+=("${extra_args[@]}")
fi

cd "$REPO"
exec "$VENV/bin/python" -m sglang.launch_server "${args[@]}"
