#!/usr/bin/env bash
# Reproducible host installer for SGLang on NVIDIA V100 (SM70).
# Run this script as a child process; do not source it from an SSH login shell.

if [[ ${BASH_SOURCE[0]} != "$0" ]]; then
  printf '[install_v100] Do not source this file; run: bash %q\n' \
    "${BASH_SOURCE[0]}" >&2
  return 2
fi

set -Eeuo pipefail

on_error() {
  local rc=$?
  printf '\n[install_v100] FAILED (exit %d) at line %d: %s\n' \
    "$rc" "${BASH_LINENO[0]}" "$BASH_COMMAND" >&2
  printf '[install_v100] Your login shell is still active; fix the error and rerun this script.\n' >&2
  exit "$rc"
}
trap on_error ERR

log() { printf '\n\033[1;34m[install_v100]\033[0m %s\n' "$*"; }
die() { printf '\n\033[1;31m[install_v100] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEPS_ROOT="${SGLANG_V100_DEPS_DIR:-$HOME/.cache/sglang-v100-sources}"
FLASHINFER_REV="c3c40a7b90b792fc59f90f8f55c9e2de9c1b6833"
# Pinned source revisions for the temporarily retained TurboMind component.
TURBOMIND_SOURCE_REV="6ada86ed64af6d1a7b3cb0f34df237fd86f06d48"
TURBOMIND_CUTLASS_REV="da5e086dab31d63815acafdac9a9c5893b1c69e2"

[[ -d "$REPO_ROOT/.git" ]] || die "$REPO_ROOT is not an SGLang-V100 checkout."

if [[ ${EUID} -eq 0 ]]; then
  SUDO=()
else
  command -v sudo >/dev/null || die "sudo is required to install system packages."
  SUDO=(sudo)
fi

log "Installing host compilers and build tools"
"${SUDO[@]}" apt-get update
"${SUDO[@]}" apt-get install -y \
  build-essential ca-certificates cmake curl ffmpeg git g++-12 g++-14 jq libnuma-dev \
  libssl-dev ninja-build pkg-config wget

# SGLang's Rust extensions are built with the toolchain rust/rust-toolchain.toml
# pins (1.92) or a newer one; distro cargo is often older, so fall back to a
# user-local rustup toolchain.
[[ -f "$HOME/.cargo/env" ]] && . "$HOME/.cargo/env"
# Without rustc the probe fails (127); under set -e that would end the script
# before the rustup fallback below.
rust_minor="$(rustc --version 2>/dev/null | sed -n 's/^rustc 1\.\([0-9]*\).*/\1/p' || true)"
if [[ -z "$rust_minor" ]] || (( rust_minor < 92 )); then
  log "Installing a Rust toolchain with rustup"
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --no-modify-path --profile minimal
  . "$HOME/.cargo/env"
fi

# CUDA 12.8 or 12.9 (CUDA 13 has no Volta). Use one that is installed already;
# otherwise install 12.8 from NVIDIA's apt repository for this Ubuntu release.
cuda_release() {
  [[ -x "$1/bin/nvcc" ]] || return 0
  "$1/bin/nvcc" --version 2>/dev/null | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p' || true
}
FOUND_CUDA=""
for dir in ${CUDA_HOME:-} /usr/local/cuda-12.9 /usr/local/cuda-12.8 /usr/local/cuda; do
  case "$(cuda_release "$dir")" in
    12.8|12.9) FOUND_CUDA="$dir"; break ;;
  esac
done
if [[ -z "$FOUND_CUDA" ]]; then
  # shellcheck disable=SC1091
  . /etc/os-release
  CUDA_REPO="ubuntu${VERSION_ID//./}"
  NO_CUDA12="Install CUDA 12.8 or 12.9 yourself (NVIDIA's runfile, toolkit only), then rerun."
  log "Installing CUDA 12.8 from NVIDIA's $CUDA_REPO repository"
  wget -q \
    "https://developer.download.nvidia.com/compute/cuda/repos/${CUDA_REPO}/x86_64/cuda-keyring_1.1-1_all.deb" \
    -O /tmp/cuda-keyring.deb \
    || die "NVIDIA has no CUDA repository for ${PRETTY_NAME:-this OS}. $NO_CUDA12"
  "${SUDO[@]}" dpkg -i /tmp/cuda-keyring.deb
  "${SUDO[@]}" apt-get update
  apt-cache show cuda-toolkit-12-8 >/dev/null 2>&1 \
    || die "NVIDIA's $CUDA_REPO repository has no CUDA 12.8, only CUDA 13. $NO_CUDA12"
  "${SUDO[@]}" apt-get install -y cuda-toolkit-12-8
  FOUND_CUDA=/usr/local/cuda-12.8
fi
log "CUDA $(cuda_release "$FOUND_CUDA") in $FOUND_CUDA"
# The serve scripts take CUDA_HOME, else /usr/local/cuda. When that is not a
# CUDA 12.8 or 12.9, they need CUDA_HOME set to this one (said at the end).
SERVE_CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
SERVE_CUDA_NOTE=""
case "$(cuda_release "$SERVE_CUDA_HOME")" in
  12.8|12.9) ;;
  *) SERVE_CUDA_NOTE="The serve scripts use CUDA_HOME, else /usr/local/cuda; $SERVE_CUDA_HOME is not CUDA 12.8 or 12.9 here. Before running them: export CUDA_HOME=$FOUND_CUDA"
     SERVE_CUDA_HOME="$FOUND_CUDA" ;;
esac

# A plain Python 3.12 venv, made by uv, where the serve scripts look by default.
# uv's own CPython build, not the distribution's: it carries the C headers
# (Python.h) that the kernel builds below and the JIT kernels at run time
# compile against. Ubuntu 24.04's python3.12 has none without python3.12-dev.
VENV="${SGLANG_V100_VENV:-$HOME/sglang-v100-venv}"
if [[ ! -x "$VENV/bin/python" ]]; then
  export PATH="$HOME/.local/bin:$PATH"
  if ! command -v uv >/dev/null 2>&1; then
    log "Installing uv into ~/.local/bin"
    curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
  fi
  log "Creating the Python 3.12 venv $VENV"
  uv venv --python 3.12 --managed-python --seed "$VENV" \
    || die "uv could not create $VENV; a uv older than 0.7 lacks --managed-python (run: uv self update)."
fi
"$VENV/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' \
  || die "$VENV is not a Python 3.12 environment; move it aside or set SGLANG_V100_VENV."
"$VENV/bin/python" -c 'import os, sys, sysconfig; sys.exit(not os.path.isfile(os.path.join(sysconfig.get_paths()["include"], "Python.h")))' \
  || die "$VENV's Python has no C headers (Python.h), which the kernel builds need. Install them (Ubuntu: sudo apt-get install python3.12-dev) or move the venv aside to let this script make one with uv's Python."
export VIRTUAL_ENV="$VENV"
export PATH="$VENV/bin:$PATH"

export CUDA_HOME="$FOUND_CUDA"
export PATH="$CUDA_HOME/bin:$PATH"
export CUDAHOSTCXX=/usr/bin/g++-12
export TORCH_CUDA_ARCH_LIST=7.0

# Use every CPU only when RAM can sustain that many compiler processes.  The
# previous unconditional nproc (88 jobs on the reference host, with no swap)
# could invoke the global OOM killer.  This is computed, never hard-coded to 8.
CPU_JOBS="$(nproc)"
MEM_AVAILABLE_KIB="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
MEM_JOBS=$(( (MEM_AVAILABLE_KIB - 16 * 1024 * 1024) / (4 * 1024 * 1024) ))
(( MEM_JOBS < 1 )) && MEM_JOBS=1
SAFE_JOBS="$CPU_JOBS"
(( MEM_JOBS < SAFE_JOBS )) && SAFE_JOBS="$MEM_JOBS"
export MAX_JOBS="${MAX_JOBS:-$SAFE_JOBS}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$MAX_JOBS}"
export NVCC_THREADS="${NVCC_THREADS:-1}"
log "Build parallelism: MAX_JOBS=$MAX_JOBS (CPU=$CPU_JOBS, RAM-safe=$SAFE_JOBS), NVCC_THREADS=$NVCC_THREADS"

# The validated V100 set, without resolution: upstream's pyproject pins target
# CUDA 13 and cannot resolve against torch 2.9.1 / cu128.
python -m pip install --upgrade pip
python -m pip install --no-deps -r "$REPO_ROOT/requirements.txt"
# The Rust radix tree needs torch >= 2.11 and is optional (the Python tree is
# the default backend).
SGLANG_BUILD_RUST_EXTS=multimodal,server \
  python -m pip install --no-deps --no-build-isolation -e "$REPO_ROOT/python"

prepare_patched_repo() {
  local name=$1 url=$2 rev=$3 destination=$4
  shift 4
  local backup_destination old_fingerprint patch_file patch_fingerprint stamp_file

  if (( $# > 0 )); then
    patch_fingerprint="$({ sha256sum "$@"; } | sha256sum | awk '{print $1}')"
  else
    patch_fingerprint="$(printf '%s' "$rev" | sha256sum | awk '{print $1}')"
  fi
  stamp_file="$destination/.sglang-v100-patches"

  # An installer-managed checkout is expected to be dirty because patches are
  # applied without creating commits. If those patches change, retain that
  # checkout verbatim and build a clean replacement rather than either
  # rejecting a normal upgrade or discarding possible local edits.
  if [[ -d "$destination/.git" ]] && [[ -f "$stamp_file" ]] && \
      [[ "$(<"$stamp_file")" != "$patch_fingerprint" ]] && \
      ! git -C "$destination" diff --quiet; then
    old_fingerprint="$(<"$stamp_file")"
    backup_destination="${destination}.sglang-v100-backup-${old_fingerprint:0:12}"
    [[ ! -e "$backup_destination" ]] || \
      die "managed dependency backup already exists: $backup_destination"
    log "Preserving previous patched $name checkout at $backup_destination"
    mv "$destination" "$backup_destination"
    stamp_file="$destination/.sglang-v100-patches"
  fi

  if [[ ! -d "$destination/.git" ]]; then
    log "Cloning $name at $rev"
    mkdir -p "$(dirname "$destination")"
    git clone "$url" "$destination"
    git -C "$destination" checkout --detach "$rev"
  elif [[ "$(git -C "$destination" rev-parse HEAD)" != "$rev" ]]; then
    git -C "$destination" diff --quiet && \
      git -C "$destination" diff --cached --quiet || \
      die "$destination has local changes; move it aside or set SGLANG_V100_DEPS_DIR."
    git -C "$destination" fetch origin "$rev"
    git -C "$destination" checkout --detach "$rev"
  fi

  if [[ -f "$stamp_file" ]] && [[ "$(<"$stamp_file")" == "$patch_fingerprint" ]]; then
    return
  fi
  git -C "$destination" diff --quiet && \
    git -C "$destination" diff --cached --quiet || \
    die "$destination has untracked installer patch state; remove it and rerun."

  for patch_file in "$@"; do
    git -C "$destination" apply --check "$patch_file" || \
      die "$name patch does not apply cleanly: $patch_file"
    git -C "$destination" apply "$patch_file"
  done
  printf '%s\n' "$patch_fingerprint" >"$stamp_file"
}

prepare_sparse_repo() {
  local name=$1 url=$2 rev=$3 destination=$4
  shift 4

  if [[ ! -d "$destination/.git" ]]; then
    log "Fetching the attributed $name source subset at $rev"
    mkdir -p "$(dirname "$destination")"
    git clone --filter=blob:none --sparse --no-checkout "$url" "$destination"
  elif [[ -n "$(git -C "$destination" status --porcelain)" ]]; then
    die "$destination has local changes; move it aside or set SGLANG_V100_DEPS_DIR."
  fi

  # Older git defaults to pattern mode, so ask for cone mode explicitly.
  git -C "$destination" sparse-checkout init --cone
  git -C "$destination" sparse-checkout set "$@"
  if [[ "$(git -C "$destination" rev-parse HEAD 2>/dev/null || true)" != "$rev" ]]; then
    git -C "$destination" fetch origin "$rev"
    git -C "$destination" checkout --detach "$rev"
  fi
}

FLASHINFER_DIR="$DEPS_ROOT/flashinfer-sm70"
prepare_patched_repo \
  FlashInfer https://github.com/haohervchb/flashinfer.git \
  "$FLASHINFER_REV" "$FLASHINFER_DIR" \
  "$REPO_ROOT/patches/flashinfer-sm70.patch" \
  "$REPO_ROOT/patches/flashinfer-sm70-cutile-optional.patch"
log "Installing the proven FlashInfer SM70 source"
python -m pip uninstall -y flashinfer-python flashinfer-cubin || true
python -m pip install --no-deps --no-build-isolation -e "$FLASHINFER_DIR"

# Attention is implemented in this repository's TileLang package. Uninstall a
# legacy external attention wheel from this environment if an older installer
# put one there; do not delete any user's source checkout.
python -m pip uninstall -y flash-attn-v100 flash_attn_v100 || true

TURBOMIND_SOURCE_DIR="$DEPS_ROOT/turbomind-sm70-source"
# All of csrc (452 files, 6.3 MB): the gemm sources include
# csrc/sm70_tile_runtime_signal.cuh, which a fresh clone with the
# narrower csrc/core, csrc/sm70_turbomind, csrc/moe cone missed (issue #5).
prepare_sparse_repo \
  "LMDeploy/1Cat TurboMind" https://github.com/1CatAI/1Cat-vLLM.git \
  "$TURBOMIND_SOURCE_REV" "$TURBOMIND_SOURCE_DIR" \
  LICENSE csrc

TURBOMIND_CUTLASS_DIR="$DEPS_ROOT/cutlass-turbomind"
prepare_patched_repo \
  CUTLASS https://github.com/NVIDIA/cutlass.git \
  "$TURBOMIND_CUTLASS_REV" "$TURBOMIND_CUTLASS_DIR"

log "Building the attributed TurboMind SM70 block-FP8 and FP16 MoE backend"
SGLANG_TURBOMIND_SM70_ROOT="$TURBOMIND_SOURCE_DIR" \
SGLANG_TURBOMIND_CUTLASS_ROOT="$TURBOMIND_CUTLASS_DIR" \
  python "$REPO_ROOT/scripts/build_sm70_turbomind.py"

if [[ ! -d "$HOME/cutlass/.git" ]]; then
  git clone --depth 1 --branch v4.2.1 \
    https://github.com/NVIDIA/cutlass.git "$HOME/cutlass"
fi
export CUTLASS_DIR="$HOME/cutlass"

# sglang-kernel's CMakeLists needs CMake >= 3.26; Ubuntu 22.04 ships 3.22.
if ! python - <<'PY'
import re, shutil, subprocess, sys

cmake = shutil.which("cmake")
out = subprocess.run([cmake, "--version"], capture_output=True, text=True).stdout if cmake else ""
match = re.search(r"(\d+)\.(\d+)", out)
sys.exit(0 if match and tuple(map(int, match.groups())) >= (3, 26) else 1)
PY
then
  log "Installing CMake >= 3.26 into the sglang-v100 environment"
  python -m pip install "cmake>=3.26"
  hash -r
fi

log "Building lean SM70-only sglang-kernel"
# Remove the newer-GPU wheel first so pip cannot leave an orphaned common_ops
# filename beside the locally built ABI3 module.
python -m pip uninstall -y sglang-kernel || true
# A prior in-place build can leave an ignored CPython .so inside the source
# package. pip then silently bundles it beside the fresh ABI3 SM70 extension.
find "$REPO_ROOT/python/sglang/kernels/aot/python/sgl_kernel" \
  -type f -name 'common_ops*.so' -delete
python - <<'PY'
import site
from pathlib import Path

for root in site.getsitepackages():
    for artifact in (Path(root) / "sgl_kernel").glob("*/common_ops*.so"):
        artifact.unlink()
PY
export CMAKE_ARGS="-DSGL_KERNEL_V100_ONLY=ON -DSGL_KERNEL_COMPILE_THREADS=$NVCC_THREADS"
python -m pip install --no-deps --no-build-isolation \
  "$REPO_ROOT/python/sglang/kernels/aot"

log "Restoring the CUDA 12 NCCL required by torch 2.9.1"
python -m pip uninstall -y nvidia-nccl-cu13 || true
python -m pip install --force-reinstall --no-deps nvidia-nccl-cu12==2.27.5

log "Building V100 Marlin GPTQ/AWQ kernels"
export MARLIN_V100_REPO="${MARLIN_V100_REPO:-$DEPS_ROOT/marlin-v100}"
export MARLIN_V100_REF="${MARLIN_V100_REF:-6d72a49939701d26b15b617a4cd2423174adb2d1}"
bash "$REPO_ROOT/scripts/setup_v100_marlin.sh"

# With the CUDA_HOME the serve scripts will use, so the first serve reuses its
# FlashInfer sampling build (about 90 s).
log "Running the SM70 smoke check and building FlashInfer's sampling module"
if ! CUDA_HOME="$SERVE_CUDA_HOME" SGLANG_V100_FLASHINFER_DIR="$FLASHINFER_DIR" \
  SGLANG_V100_PYTHON="$VENV/bin/python" bash "$REPO_ROOT/scripts/smoke_v100.sh"; then
  printf '\n[install_v100] All expensive builds completed successfully.\n' >&2
  printf '[install_v100] Rerun only validation (no rebuild) with:\n' >&2
  printf '  bash %q\n' "$REPO_ROOT/scripts/smoke_v100.sh" >&2
  exit 1
fi

[[ -z "$SERVE_CUDA_NOTE" ]] || log "$SERVE_CUDA_NOTE"
if [[ "$VENV" == "$HOME/sglang-v100-venv" ]]; then
  log "Complete. The serve scripts use $VENV; activate it with: source $VENV/bin/activate"
else
  log "Complete. Export SGLANG_V100_VENV=$VENV for the serve scripts and the smoke check."
fi
