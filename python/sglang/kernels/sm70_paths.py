"""Where the SM70 (V100) kernel artifacts live.

Two kinds, both of which sat under ``sglang/jit_kernel/`` before upstream retired
that package in RFC #29630:

- prebuilt extension modules (``_sm70_turbomind_v100.so`` and the two Marlin
  ``.so``), which are large out-of-band build outputs and are untracked --
  ``.gitignore`` excludes ``*.so``, so git will not move them for you;
- CUDA sources compiled on demand, which moved with the rest of the JIT tree.

This module is the single place that knows either location. It exists because
six call sites independently computed ``<...>/jit_kernel``, and every one of
them fails *silently*: the loaders report the kernel as unavailable rather than
raising, and the stock Marlin MoE path is an empty stub on SM70 that writes
nothing -- so a missed path produces wrong output, not a crash.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Sequence

_KERNELS_ROOT = Path(__file__).resolve().parent

# Overridable because container images install the prebuilt artifacts outside
# the source checkout (see docker/v100.Dockerfile).
_PREBUILT_DIR_ENV = "SGLANG_SM70_PREBUILT_DIR"


def _prebuilt_has_artifacts(path: Path) -> bool:
    return path.is_dir() and any(path.glob("_sm70_*.so"))


def _main_checkout_prebuilt() -> Path | None:
    """Locate gitignored ``*.so`` in the primary checkout.

    Linked worktrees do not copy untracked prebuilt extensions, so a merge
    worktree would otherwise search an empty directory and silently fall back
    to the SM70 Marlin stub (zero expert output).
    """
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=_KERNELS_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    common_path = Path(common)
    if not common_path.is_absolute():
        common_path = (_KERNELS_ROOT / common_path).resolve()
    if common_path.name == ".git":
        root = common_path.parent
    elif common_path.parent.name == ".git":
        root = common_path.parent.parent
    else:
        return None
    candidate = root / "python" / "sglang" / "kernels" / "prebuilt"
    return candidate if _prebuilt_has_artifacts(candidate) else None


def sm70_prebuilt_dir() -> Path:
    """Directory holding the prebuilt SM70 ``.so`` artifacts."""
    override = os.environ.get(_PREBUILT_DIR_ENV)
    if override:
        return Path(override)
    local = _KERNELS_ROOT / "prebuilt"
    if _prebuilt_has_artifacts(local):
        return local
    main_prebuilt = _main_checkout_prebuilt()
    if main_prebuilt is not None:
        return main_prebuilt
    return local


def sm70_prebuilt(name: str) -> Path:
    return sm70_prebuilt_dir() / name


def sm70_csrc(*parts: str) -> Path:
    """A CUDA source under the JIT tree, e.g. ``sm70_csrc("sm70_longctx_decode.cu")``."""
    return _KERNELS_ROOT.joinpath("jit", "csrc", *parts)


# Environment that changes the compiler command torch writes into build.ninja.
_JIT_BUILD_ENV = (
    "CUDA_HOME",
    "CC",
    "CXX",
    "CUDAHOSTCXX",
    "NVCC_PREPEND_FLAGS",
    "NVCC_APPEND_FLAGS",
    "TORCH_CUDA_ARCH_LIST",
)


def sm70_jit_build_dir(base: str, source: str, cuda_cflags: Sequence[str]) -> str:
    """``base/<key>``, created: one ``load_inline`` build directory per source,
    flags and compiler environment.

    torch keeps one build per directory, and a process that finds another's
    build lock there waits and then imports whatever that build produced. In one
    fixed directory, two checkouts with different sources would load each
    other's library, and a test run and a serve script with different host
    compilers would rebuild on every switch."""
    key = "\0".join(
        [source, *cuda_cflags, *(os.environ.get(name, "") for name in _JIT_BUILD_ENV)]
    )
    path = os.path.join(
        os.path.expanduser(base), hashlib.sha256(key.encode()).hexdigest()[:16]
    )
    os.makedirs(path, exist_ok=True)
    return path


def sm70_load_inline(
    name: str,
    base: str,
    source: str,
    cuda_cflags: Sequence[str],
    ldflags: Sequence[str] = (),
):
    """Build (or load the cached build of) one SM70 CUDA source as a Python module.

    The build directory is ``sm70_jit_build_dir(base, ...)``. torch waits forever
    on a ``lock`` file left by a process killed mid-build; under the flock of
    ``extension_build_lock`` such a file can only be stale and is removed first.
    ``ldflags`` (e.g. ``-lcublas``) are part of the build key.
    """
    from torch.utils.cpp_extension import load_inline

    from sglang.srt.utils.cpp_extension_loader import extension_build_lock

    build_directory = sm70_jit_build_dir(base, source, [*cuda_cflags, *ldflags])
    with extension_build_lock(Path(build_directory)):
        return load_inline(
            name=name,
            cpp_sources="",
            cuda_sources=source,
            functions=None,
            is_python_module=True,
            verbose=False,
            build_directory=build_directory,
            extra_cuda_cflags=list(cuda_cflags),
            extra_ldflags=list(ldflags),
        )
