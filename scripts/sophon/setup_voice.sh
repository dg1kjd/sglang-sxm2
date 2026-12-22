#!/usr/bin/env bash
# Install what the Sophon voice assistant needs besides this repo's engine venv:
#   sglang-omni   serves the voice, Sophon-TTS-Flash; our V100 patch is applied to a pinned commit
#   talker-engine the engine source the talker runs on: a pinned commit of this repo. sglang-omni calls the
#                 scheduler's internals, so it fits one engine version only (upstream pins sglang 1.0.0)
#   venv-voice    a small venv on top of the engine venv: the talker and the gateway run in it
#   searxng       the web search the assistant can use; a pinned commit in its own venv (NO_SEARCH=1 skips it)
# It downloads from github.com and PyPI, installs nothing system-wide and leaves the engine venv alone.
#
# Usage (from the repo root, after scripts/install_v100.sh):
#   bash scripts/sophon/setup_voice.sh
#
# Env overrides:
#   SGLANG_V100_VENV=$HOME/sglang-v100-venv     (the engine venv, Python 3.12)
#   SOPHON_VOICE_HOME=$HOME/sophon-voice        (where the above goes, ~750 MB)
#   NO_SEARCH=0
set -euo pipefail

OMNI_URL=https://github.com/sgl-project/sglang-omni.git
OMNI_REV=f8bdcbb73a5a2007fd2091cd8e00937f12f57d77
ENGINE_URL=https://github.com/dg1kjd/sglang-sxm2.git
ENGINE_REV=4e658eec6de6c0c91b07882331d74dd7020b325e
SEARX_URL=https://github.com/searxng/searxng.git
SEARX_REV=810901eb5506e1f62c0c57bf44c846e9361a78d0
# What the talker and the gateway import beyond the engine venv. Installed without dependencies, so that
# none of them replaces torch, transformers or numpy.
VOICE_PKGS=(
  accelerate==1.16.0 audioread==3.1.0 joblib==1.6.0 librosa==0.11.0 llvmlite==0.45.1 msgpack==1.1.2
  numba==0.62.1 onnxruntime==1.32.0 platformdirs==4.14.10 pooch==1.9.0 qwen-tts==0.1.1 sox==1.5.0
  soxr==1.0.0 websockets==15.0.1
)

die() { echo "setup_voice: $*" >&2; exit 1; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${SGLANG_V100_VENV:-$HOME/sglang-v100-venv}"
DEST="${SOPHON_VOICE_HOME:-$HOME/sophon-voice}"
[[ -x "$VENV/bin/python" ]] || die "no engine venv at $VENV: run scripts/install_v100.sh first, or set SGLANG_V100_VENV"
command -v git >/dev/null || die "git is missing"
UV="$(command -v uv || true)"; [[ -n "$UV" ]] || UV="$HOME/.local/bin/uv"
[[ -x "$UV" ]] || die "uv is missing (scripts/install_v100.sh installs it into ~/.local/bin)"
PYVER="$("$VENV/bin/python" -I -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
[[ "$PYVER" == 3.12 ]] || die "the engine venv has Python $PYVER, this needs 3.12"
mkdir -p "$DEST"
DEST="$(cd "$DEST" && pwd)"

# A checkout at exactly one commit (GitHub serves a single commit by its id).
checkout() {  # url commit dir
  if [[ ! -d "$3/.git" ]]; then git init -q "$3"; git -C "$3" remote add origin "$1"; fi
  git -C "$3" cat-file -e "$2^{commit}" 2>/dev/null || git -C "$3" fetch -q --depth 1 origin "$2"
  git -C "$3" -c advice.detachedHead=false checkout -q --force "$2"
  git -C "$3" clean -qfd
}

echo "== sglang-omni at ${OMNI_REV:0:10}, with sglang-omni-v100.patch"
checkout "$OMNI_URL" "$OMNI_REV" "$DEST/sglang-omni"
git -C "$DEST/sglang-omni" apply --whitespace=nowarn "$HERE/sglang-omni-v100.patch"

echo "== the talker's engine at ${ENGINE_REV:0:10} (python/ only)"
if [[ ! -d "$DEST/talker-engine/.git" ]]; then
  git init -q "$DEST/talker-engine"; git -C "$DEST/talker-engine" remote add origin "$ENGINE_URL"
fi
git -C "$DEST/talker-engine" config remote.origin.promisor true
git -C "$DEST/talker-engine" config remote.origin.partialclonefilter blob:none
git -C "$DEST/talker-engine" sparse-checkout set --no-cone /python/
checkout "$ENGINE_URL" "$ENGINE_REV" "$DEST/talker-engine"

echo "== venv-voice, on top of $VENV"
"$UV" venv -q --clear --python "$VENV/bin/python" "$DEST/venv-voice"
SITE="$("$VENV/bin/python" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
VSITE="$("$DEST/venv-voice/bin/python" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
printf 'import site; site.addsitedir("%s")\n' "$SITE" > "$VSITE/engine-venv.pth"
"$UV" pip install -q --python "$DEST/venv-voice/bin/python" --no-deps "${VOICE_PKGS[@]}"
# The talker applies sglang-omni's compatibility patches before it imports qwen-tts; so does this check.
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$DEST/talker-engine/python:$DEST/sglang-omni" "$DEST/venv-voice/bin/python" - > "$DEST/check.log" 2>&1 <<'PY' \
  || { tail -n 15 "$DEST/check.log" >&2; die "the voice venv does not import"; }
import aiohttp, librosa, numba, onnxruntime, torch, websockets
from sglang_omni.models.qwen3_tts.compat import apply_qwen_tts_transformers_compatibility_patches
apply_qwen_tts_transformers_compatibility_patches()
import qwen_tts
import sglang_omni.models.qwen3_tts.stages, sglang_omni.scheduling.omni_scheduler   # what needs the pinned engine
PY

if [[ "${NO_SEARCH:-0}" != 1 ]]; then
  echo "== SearXNG at ${SEARX_REV:0:10}"
  checkout "$SEARX_URL" "$SEARX_REV" "$DEST/searxng"
  "$UV" venv -q --clear --python "$VENV/bin/python" "$DEST/venv-searxng"
  "$UV" pip install -q --python "$DEST/venv-searxng/bin/python" -r "$DEST/searxng/requirements.txt"
fi
echo "done: $DEST"
