#!/usr/bin/env bash
# Container entrypoint. The first argument picks a model recipe; each runs the
# same serve script as a host install. Anything else runs as a command.
#
#   glm53            GLM-5.3-Flash, 8 GPUs, port 11435   (GLM53_MODEL)
#   qwen38 [mtp|target]
#                    Qwen3.8-Flash-Next, 4 GPUs, 11435   (FLASH_NEXT_MODEL)
#   qwen4 [dflash|mtp|target]
#                    Qwen4-35B-A3B, 4 GPUs, 11435        (QWEN4_MODEL)
#   glimmer15 [dflash|target]
#                    Muse-Glimmer-1.5-30B, 4 or 2 GPUs, 11435  (GLIMMER_MODEL)
#   dsv41            DeepSeek-V4.1-Flash-1214, 8 GPUs, 11435  (MODEL_PATH)
#   hy4              Hy4-flash, 8 GPUs, 11435            (HY4_MODEL)
#   sensenova        SenseNova-Loop-9B, 4 GPUs per copy, 11435  (SENSENOVA_MODEL)
#   sophon [thinker|asr]
#                    Sophon-Realtime-v2-29B: the thinker, 4 GPUs, 127.0.0.1:8001 (SOPHON_ROOT),
#                    or its speech recognizer, 1 GPU, 127.0.0.1:8004 (SOPHON_ASR_MODEL)
#   h3 [fl2va|ref2va]
#                    MiniMax-H3 video, 4 GPUs, 30010     (H3_MODEL)
#   smoke            kernel registration check only
#   --flag ...       plain `python -m sglang.launch_server --flag ...`
set -Eeuo pipefail

cd /opt/sglang

smoke() {
  if [[ "${SGLANG_V100_SKIP_STARTUP_CHECK:-0}" != 1 ]]; then
    bash scripts/smoke_v100.sh
  fi
}

case "${1:-}" in
  glm53)
    shift; smoke
    exec bash scripts/serve_glm53_flash_nvfp4_v100.sh "$@" ;;
  qwen38)
    shift; smoke
    [[ $# -gt 0 ]] || set -- mtp
    exec bash scripts/serve_qwen38_flash_next_nvfp4_v100.sh "$@" ;;
  qwen4)
    shift; smoke
    [[ $# -gt 0 ]] || set -- dflash
    exec bash scripts/serve_qwen4_35b_a3b_v100.sh "$@" ;;
  glimmer15)
    shift; smoke
    [[ $# -gt 0 ]] || set -- dflash
    exec bash scripts/serve_muse_glimmer15_v100.sh "$@" ;;
  dsv41)
    shift; smoke
    exec bash scripts/serve_dsv41_v100.sh "$@" ;;
  hy4)
    shift; smoke
    exec bash scripts/serve_hy4_flash_nvfp4_v100.sh "$@" ;;
  sensenova)
    shift; smoke
    exec bash scripts/serve_sensenova_loop_v100.sh "$@" ;;
  sophon)
    shift; smoke
    exec bash scripts/serve_sophon_realtime_v100.sh "$@" ;;
  h3)
    shift; smoke
    exec bash scripts/serve_minimax_h3_v100.sh "$@" ;;
  smoke)
    exec bash scripts/smoke_v100.sh ;;
  "" | -*)
    smoke
    exec python -m sglang.launch_server "$@" ;;
  *)
    exec "$@" ;;
esac
