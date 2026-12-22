#!/usr/bin/env bash
# Serve the thinker of adventists-ai/Sophon-Realtime-v2-29B on V100s: DuplexJev-27B
# (Qwen3.8-27B dense hybrid + Qwen3-ASR audio encoder + Qwen3.5 vision) in fp16 or
# 4-bit (W4A16) with tensor parallelism 4 on four NVLink-connected cards, behind an
# OpenAI chat API that reads requests as vLLM does (SGLANG_VLLM_CHAT_COMPAT), so
# clients written for Sophon's own serve.sh work unchanged. The speech recognizer
# its Live gateway uses, Qwen3-ASR-0.6B, runs on one card behind
# /v1/audio/transcriptions.
#
# scripts/serve_sophon_voice_v100.sh puts the voice (Sophon-TTS-Flash), the
# realtime gateway and a browser page around it: the whole voice assistant.
#
# Usage (from the repo root):
#   SOPHON_ROOT=~/models/Sophon-Realtime-v2-29B-4bit bash scripts/serve_sophon_realtime_v100.sh [thinker|asr]
#
# Modes:
#   thinker   the thinker, on $SOPHON_THINKER_HOST:$SOPHON_THINKER_PORT (default)
#   asr       the speech recognizer, on 127.0.0.1:$SOPHON_ASR_PORT
#
# Env overrides:
#   SOPHON_ROOT=/path/to/Sophon-Realtime-v2-29B-4bit
#                                               (thinker mode, required: a checkout with thinker/ and vision/,
#                                                the 4-bit build or the fp16 one, Sophon-Realtime-v2-29B)
#   SGLANG_V100_VENV=/path/to/venv              (default: $HOME/sglang-v100-venv)
#   SOPHON_GPUS=0,1,2,3                         (the thinker's four GPUs; one NVLink quad)
#   SOPHON_RUN_DIR=$HOME/.cache/sophon-v100     (the thinker+vision overlay)
#   SOPHON_THINKER_HOST=127.0.0.1  SOPHON_THINKER_PORT=8001
#   SOPHON_THINKER_MEM_FRACTION=0.70            (leaves room on the cards for a talker and the recognizer)
#   SOPHON_CONTEXT=16384                        (as Sophon's serve.sh: --max-model-len 16384)
#   SOPHON_MAX_RUNNING=16
#   SOPHON_IDENTITY=0                           (1: the identity LoRA from $SOPHON_ROOT/adapters, model name
#                                                sophon-thinker:sophon-identity; only the fp16 checkout has it)
#   SOPHON_THINKER_ROOT=$SOPHON_ROOT            (serve thinker/ and vision/ from another checkout: the 4-bit
#                                                weights with the fp16 checkout's identity LoRA)
#   SOPHON_SPEC=dflash                          (DFlash2 speculative decoding, draft SOPHON_DFLASH_MODEL
#                                                [$HOME/models/Qwen3.8-27B-DFlash2], SOPHON_DFLASH_BLOCK [8];
#                                                same greedy text; none: no speculation)
#   SOPHON_WARMUP=1                             (thinker: run typical audio request shapes once when ready)
#   SGLANG_V100_FETCH_WEIGHTS=1                 (download a missing checkpoint, scripts/v100_weights.json)
#   SOPHON_THINKER_EXTRA_ARGS='...'             (appended last; last wins)
#   SOPHON_ASR_MODEL=$HOME/models/Qwen3-ASR-0.6B
#   SOPHON_ASR_GPU=2  SOPHON_ASR_PORT=8004
#   SOPHON_ASR_MEM_FRACTION=0.08                (weights 1.9 GB + a small KV pool)
#   SOPHON_ASR_EXTRA_ARGS='...'                 (appended last)
set -euo pipefail

MODE="${1:-thinker}"
case "$MODE" in thinker|asr) ;; *) echo "unknown mode $MODE (thinker|asr)" >&2; exit 2;; esac

VENV="${SGLANG_V100_VENV:-$HOME/sglang-v100-venv}"
[[ -x "$VENV/bin/python" ]] || VENV="${VIRTUAL_ENV:-${CONDA_PREFIX:-$VENV}}"
[[ -x "$VENV/bin/python" ]] || { echo "no venv at $VENV; set SGLANG_V100_VENV" >&2; exit 1; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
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
export SGLANG_CUSTOM_ALLREDUCE_ALGO=1stage
export SGLANG_SM70_FORCE_FP16=1
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
export SGLANG_NUMA_BIND_V2=0
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK="${SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK:-1}"

if [[ "$MODE" == asr ]]; then
  ASR="${SOPHON_ASR_MODEL:-$HOME/models/Qwen3-ASR-0.6B}"
  if [[ ! -e "$ASR" && "${SGLANG_V100_FETCH_WEIGHTS:-0}" == 1 ]]; then
    "$VENV/bin/python" -I "$REPO/scripts/fetch_weights_v100.py" sophon-asr "$ASR"
  fi
  [[ -f "$ASR/config.json" ]] || { echo "no Qwen3-ASR checkout at $ASR; set SOPHON_ASR_MODEL" >&2; exit 1; }
  export CUDA_VISIBLE_DEVICES="${SOPHON_ASR_GPU:-2}"
  export PYTHONPATH="$REPO/python"
  aargs=(
    --model-path "$ASR"
    --served-model-name qwen3-asr
    --dtype float16
    --host 127.0.0.1
    --port "${SOPHON_ASR_PORT:-8004}"
    --mem-fraction-static "${SOPHON_ASR_MEM_FRACTION:-0.08}"
    --context-length 8192
    --max-running-requests 16
    --cuda-graph-max-bs-decode 16
    --sleep-on-idle
  )
  if [[ -n "${SOPHON_ASR_EXTRA_ARGS:-}" ]]; then
    read -r -a extra_args <<<"$SOPHON_ASR_EXTRA_ARGS"
    aargs+=("${extra_args[@]}")
  fi
  echo "Sophon ASR: GPU $CUDA_VISIBLE_DEVICES, 127.0.0.1:${SOPHON_ASR_PORT:-8004}"
  cd "$REPO"
  exec "$VENV/bin/python" -m sglang.launch_server "${aargs[@]}"
fi

ROOT="${SOPHON_ROOT:-}"
[[ -n "$ROOT" ]] || { echo "set SOPHON_ROOT to the Sophon-Realtime-v2-29B checkout" >&2; exit 1; }
if [[ ! -e "$ROOT" && "${SGLANG_V100_FETCH_WEIGHTS:-0}" == 1 ]]; then
  # A directory name with 4bit fetches the 4-bit build, any other the fp16 checkpoint's thinker, vision and adapters.
  _fetch=sophon; [[ "$(basename "$ROOT")" == *4bit* ]] && _fetch=sophon-4bit
  "$VENV/bin/python" -I "$REPO/scripts/fetch_weights_v100.py" "$_fetch" "$ROOT"
fi
[[ -d "$ROOT" ]] || { echo "no Sophon checkout at $ROOT" >&2; exit 1; }
ROOT="$(cd "$ROOT" && pwd)"
for f in thinker/config.json vision/config.json vision/audio/config.json; do
  [[ -f "$ROOT/$f" ]] || { echo "no $f in $ROOT" >&2; exit 1; }
done

IFS=, read -ra gpus <<< "${SOPHON_GPUS:-0,1,2,3}"
(( ${#gpus[@]} == 4 )) || { echo "SOPHON_GPUS needs four GPUs, got ${SOPHON_GPUS}" >&2; exit 1; }

# The thinker with the picture reader laid over it, as Sophon's serve.sh does:
# thinker/* then vision/* (config.json, visual weights index, audio/), as symlinks.
TROOT="${SOPHON_THINKER_ROOT:-$ROOT}"
[[ -f "$TROOT/thinker/config.json" && -f "$TROOT/vision/config.json" ]] || { echo "no thinker/ and vision/ under $TROOT" >&2; exit 1; }
RUN="${SOPHON_RUN_DIR:-$HOME/.cache/sophon-v100}"
TV="$RUN/thinker_vision"
rm -rf "$TV"; mkdir -p "$TV"
for f in "$TROOT/thinker"/*; do ln -s "$f" "$TV/"; done
for f in "$TROOT/vision"/*; do rm -f "$TV/$(basename "$f")"; ln -s "$f" "$TV/"; done

export CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${gpus[*]}")"
# Sophon's clients are written against vLLM's OpenAI server: content lists in
# vLLM's "string" format, add_generation_prompt, assistant "reasoning".
export SGLANG_VLLM_CHAT_COMPAT=1
export PYTHONPATH="$REPO/python"

MAX_RUNNING="${SOPHON_MAX_RUNNING:-16}"
args=(
  --model-path "$TV"
  --served-model-name sophon-thinker
  # V100 has no BF16 tensor cores; the audio projector runs in fp32 (models/duplexjev.py).
  --dtype float16
  --chat-template "$TV/chat_template_cowork.jinja"
  --attention-backend tilelang_fa_v100
  --linear-attn-prefill-backend tilelang
  --linear-attn-decode-backend triton
  --kv-cache-dtype auto
  # Four KV heads: TP 4 gives each rank one.
  --tensor-parallel-size 4
  --host "${SOPHON_THINKER_HOST:-127.0.0.1}"
  --port "${SOPHON_THINKER_PORT:-8001}"
  --mem-fraction-static "${SOPHON_THINKER_MEM_FRACTION:-0.70}"
  --context-length "${SOPHON_CONTEXT:-16384}"
  --max-running-requests "$MAX_RUNNING"
  --chunked-prefill-size 4096
  --max-prefill-tokens 4096
  --cuda-graph-max-bs-decode "$MAX_RUNNING"
  --cuda-graph-bs-decode $(seq 1 "$MAX_RUNNING")
  --disable-prefill-cuda-graph
  --mamba-radix-cache-strategy extra_buffer
  --enable-cache-report
  # Without it each rank busy-spins a core while idle.
  --sleep-on-idle
  # Builds FlashInfer's sampling kernels before serving (JIT, ~90 s when cold).
  --warmups sampling
)
SPEC="${SOPHON_SPEC:-dflash}"
if [[ "$SPEC" == dflash ]]; then
  # DFlash2 draft for the base model (z-lab/Qwen3.8-27B-DFlash2): 5 layers over the target's
  # hidden states (layers 5/19/33/47/61), a block of proposals in one pass, as the Qwen4 engine.
  DFLASH_MODEL="${SOPHON_DFLASH_MODEL:-$HOME/models/Qwen3.8-27B-DFlash2}"
  if [[ ! -e "$DFLASH_MODEL" && "${SGLANG_V100_FETCH_WEIGHTS:-0}" == 1 ]]; then
    "$VENV/bin/python" -I "$REPO/scripts/fetch_weights_v100.py" sophon-dflash2 "$DFLASH_MODEL"
  fi
  [[ -f "$DFLASH_MODEL/config.json" ]] || { echo "no DFlash2 draft at $DFLASH_MODEL; set SOPHON_DFLASH_MODEL (or SOPHON_SPEC=none)" >&2; exit 1; }
  args+=(
    --speculative-algorithm DFLASH
    --speculative-draft-model-path "$DFLASH_MODEL"
    --speculative-dflash-block-size "${SOPHON_DFLASH_BLOCK:-8}"
    --speculative-use-block-verification
    --speculative-draft-attention-backend triton
    --speculative-draft-window-size 2048
  )
elif [[ "$SPEC" != none ]]; then
  echo "SOPHON_SPEC must be dflash or none, got $SPEC" >&2; exit 1
fi
if [[ "${SOPHON_IDENTITY:-0}" == 1 ]]; then
  [[ -d "$ROOT/adapters/identity" ]] || { echo "no adapters/identity in $ROOT: point SOPHON_ROOT at the fp16 checkout (and SOPHON_THINKER_ROOT at the 4-bit one)" >&2; exit 1; }
  args+=(--enable-lora --lora-paths "sophon-identity=$ROOT/adapters/identity" --max-lora-rank 32 --max-device-loras 2)
fi
if [[ -n "${SOPHON_THINKER_EXTRA_ARGS:-}" ]]; then
  read -r -a extra_args <<<"$SOPHON_THINKER_EXTRA_ARGS"
  args+=("${extra_args[@]}")
fi

if [[ "${SOPHON_WARMUP:-1}" == 1 ]]; then
  # Once the server is ready, typical request shapes run once (scripts/sophon/warmup_thinker.py),
  # so the first real turn does not pay the Triton/TileLang compiles of the audio, LoRA and DFlash paths.
  TURL="http://127.0.0.1:${SOPHON_THINKER_PORT:-8001}"
  SPK=""; [[ "${SOPHON_IDENTITY:-0}" == 1 ]] && SPK="sophon-thinker:sophon-identity"
  (
    for _ in $(seq 1800); do
      "$VENV/bin/python" -I -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1] + '/health', timeout=2)" "$TURL" 2>/dev/null && break
      sleep 1
    done
    "$VENV/bin/python" -I "$REPO/scripts/sophon/warmup_thinker.py" "$TURL" sophon-thinker "$SPK"
  ) &
fi
echo "Sophon thinker: TP 4 on GPUs $CUDA_VISIBLE_DEVICES, ${SOPHON_THINKER_HOST:-127.0.0.1}:${SOPHON_THINKER_PORT:-8001}"
cd "$REPO"
exec "$VENV/bin/python" -m sglang.launch_server "${args[@]}"
