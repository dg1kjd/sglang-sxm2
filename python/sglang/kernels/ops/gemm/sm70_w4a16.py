"""SM70 small-M W4A16 linear on TurboMind-packed uint4 weights.

Serves compressed-tensors int4 (symmetric, group 128) layers on V100 for decode and
DFlash verify batches, M <= 8 * MAX_TILES (see the header of
``gemm/sm70_w4a16_gemv.cuh``). Larger M stays on TurboMind's GEMM or dequant +
cuBLAS (``compressed_tensors_wNa16_sm70.py``), which read the same packed copy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

TILE_M = 8
MAX_TILES = 4
MAX_M = TILE_M * MAX_TILES

# (N, K) -> (words per lane load, warps per CTA, steps loaded ahead) by number of
# 8-row x tiles. kCols and warps fix the summation order; kUnroll is speed only. Warps differ
# between M buckets, so a row's bits can change between M <= 8 and larger M (no batch invariance
# across buckets, as with cuBLAS).
# Swept on V100-SXM2 (Sophon thinker = Qwen3.5-27B-type, TP4 per-rank shapes) over
# kCols {1,2,4} x warps {1..16} x kUnroll {1,2,4}; see
# test/manual/kernels/bench_sm70_w4a16.py.
_CONFIGS: dict[tuple[int, int], dict[int, tuple[int, int, int]]] = {
    (3584, 5120): {1: (4, 16, 1), 2: (2, 8, 1), 3: (4, 8, 1), 4: (2, 4, 2)},  # qkv
    (5120, 1536): {1: (4, 8, 1), 2: (2, 8, 1), 3: (4, 8, 1), 4: (2, 4, 1)},  # o / out
    (4096, 5120): {1: (4, 16, 1), 2: (4, 8, 2), 3: (4, 8, 1), 4: (2, 4, 2)},  # qkvz
    (8704, 5120): {1: (4, 8, 1), 2: (4, 4, 2), 3: (4, 4, 1), 4: (2, 2, 1)},  # gate_up
    (5120, 4352): {1: (4, 16, 1), 2: (4, 8, 2), 3: (2, 4, 2), 4: (2, 4, 1)},  # down
}


def config_for(n: int, k: int, tiles: int) -> tuple[int, int, int]:
    """(kCols, warps, kUnroll) for an (N, K) weight and x tile count."""
    by_tiles = _CONFIGS.get((n, k))
    if by_tiles is not None and tiles in by_tiles:
        return by_tiles[tiles]
    cols = 4 if tiles <= 2 else 2
    units = n // (8 * cols)
    steps = k // 32
    warps = max(1, min(16, steps // 4, -(-1280 // units)))
    return cols, warps, 2


@cache_once
def _module(cols: int, tiles: int, unroll: int) -> Module:
    cap = torch.cuda.get_device_capability()
    if cap != (7, 0):
        raise RuntimeError(f"sm70_w4a16 requires SM70 (V100); got SM{cap[0]}{cap[1]}")
    if cols not in (1, 2, 4) or not 1 <= tiles <= MAX_TILES or not 1 <= unroll <= 8:
        raise ValueError(f"sm70_w4a16: unsupported config cols={cols} tiles={tiles} unroll={unroll}")
    return load_jit(
        "sm70_w4a16_gemv",
        str(cols),
        str(tiles),
        str(unroll),
        cuda_files=["gemm/sm70_w4a16_gemv.cuh"],
        cuda_wrappers=[("linear", f"sglang::sm70_w4a16::linear<{cols}, {tiles}, {unroll}>")],
        extra_cuda_cflags=["-O3"],
    )


def prepare(n: int, k: int) -> None:
    """Build every kernel ``small_m_linear`` can pick for an (N, K) weight (JIT
    compiles outside CUDA graph capture)."""
    for tiles in range(1, MAX_TILES + 1):
        cols, _, unroll = config_for(n, k, tiles)
        _module(cols, tiles, unroll)


def small_m_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    config: Optional[tuple[int, int, int]] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """x [M, K] fp16 contiguous, 1 <= M <= MAX_M; weight int32 [K, N/8] and scales
    int32 [K/128, N] as returned by TurboMind ``uint4_prepare``. ``config``
    overrides the table (tests, tuning)."""
    m, k = x.shape
    n = scales.shape[1]
    tiles = -(-m // TILE_M)
    cols, warps, unroll = config_for(n, k, tiles) if config is None else config
    if out is None:
        out = torch.empty((m, n), dtype=torch.float16, device=x.device)
    _module(cols, tiles, unroll).linear(out, x, weight, scales, warps)
    return out
