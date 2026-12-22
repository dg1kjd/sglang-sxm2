"""Dense NVFP4 linears for SM70 (V100) from one resident weight copy.

The weight is kept once, in the "packed2" layout (one 288-byte record per
32-column tile and 16-wide K group: 4-bit codes + scale bytes; details in
``jit/csrc/sm70_nvfp4_dense.cu``), instead of Marlin's copy.

Coverage: SM70, fp16 activations [M, K] with K % 16 == 0, ModelOpt NVFP4
weights (e2m1 codes [N, K/2] uint8, e4m3 block scales [N, K/16], one fp32
global scale), any N (the last 32-column tile is zero padded), no bias.

- M <= 128: the HMMA GEMV, on 16-row chunks above 16 rows. Row-exact: the K
  split depends on the shape only, so a row's bits do not depend on M.
- M > 128: exact dequant to fp16 in runs of columns + cuBLAS fp32-accumulate
  GEMM (writing and re-reading the fp16 weight costs ~3.6x the packed bytes,
  so below ~160 rows re-reading the packed weight per 16 rows is cheaper).

Callers keep everything else on Marlin. GLM-5.3's batch-1..4 GEMV on Marlin
weights (``sm70_glm_nvfp4_gemv``) is a separate module and build; see
``apply_fp4_marlin_linear`` for why both exist.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import torch

from sglang.kernels.sm70_paths import sm70_csrc, sm70_load_inline
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_SRC_PATH = sm70_csrc("sm70_nvfp4_dense.cu")
_EXT = None
_LOAD_ATTEMPTED = False


def _load():
    global _EXT, _LOAD_ATTEMPTED
    if _EXT is not None:
        return _EXT
    if _LOAD_ATTEMPTED:
        return None
    _LOAD_ATTEMPTED = True
    if not _SRC_PATH.is_file():
        logger.warning("SM70 NVFP4 dense source missing: %s", _SRC_PATH)
        return None
    try:
        _EXT = sm70_load_inline(
            "sglang_sm70_nvfp4_dense",
            envs.SGLANG_SM70_NVFP4_DENSE_BUILD_DIR.get(),
            _SRC_PATH.read_text(),
            ["-O3", "--use_fast_math"],
            ldflags=["-lcublas"],
        )
    except Exception:
        logger.exception("SM70 NVFP4 dense extension failed to build")
        return None
    logger.info("SM70 (V100): NVFP4 dense kernels loaded.")
    return _EXT


DENSE_GEMV_MAX_ROWS = 16  # rows per GEMV launch
DENSE_ROW_EXACT_MAX_ROWS = 128  # GEMV chunks up to here, dequant + cuBLAS above
_DENSE_PREFETCH = 4
_DENSE_WARPS = 4
# fp16 rows dequantized per cuBLAS call. 32 MiB measured slower at M <= 256
# (more runs), 256 MiB no faster than 128 MiB (V100, Glimmer TP2 gate_up/down).
_DENSE_SCRATCH_BYTES = 128 << 20
_DENSE_SCRATCH_HEADER = 256
_DENSE_WORKSPACE_ROWS = 16
_DENSE_WORKSPACE_FLOATS = 1 << 20
_DENSE_COUNTERS = 4096
_LANE_COL = [
    ((lane >> 2) & 3) * 8 + (lane & 3) + (4 if lane & 16 else 0) for lane in range(32)
]


def pack_nvfp4_dense(weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """ModelOpt NVFP4 codes [N, K/2] uint8 (low nibble first) and e4m3 scales
    [N, K/16] -> packed2 int64 [ceil(N/32), K/16, 36]."""
    n, half_k = weight.shape
    if weight.dtype != torch.uint8 or half_k % 8 != 0:
        raise ValueError(
            f"expected uint8 [N, K/2] with K % 16 == 0, got {weight.dtype} {tuple(weight.shape)}"
        )
    groups = half_k // 8
    if weight_scale.dtype != torch.float8_e4m3fn or tuple(weight_scale.shape) != (
        n,
        groups,
    ):
        raise ValueError(
            f"expected e4m3 scales [{n}, {groups}], got {weight_scale.dtype} {tuple(weight_scale.shape)}"
        )
    scale16 = weight_scale.to(torch.float16)
    if bool((scale16 < 0).any()):
        raise ValueError("NVFP4 block scales must be non-negative")
    # fp16(s * 2^7) is exact for every e4m3 s; its bits 14..7 are the S0E5M3 byte.
    scale_bytes = (((scale16 * 128).view(torch.int16).to(torch.int32) << 1) >> 8) & 0xFF
    scale_bytes = scale_bytes.to(torch.uint8)
    tiles = (n + 31) // 32
    pad = tiles * 32 - n
    if pad:
        weight = torch.nn.functional.pad(weight, (0, 0, 0, pad))
        scale_bytes = torch.nn.functional.pad(scale_bytes, (0, 0, 0, pad))
    lane_col = torch.tensor(_LANE_COL, device=weight.device)
    words = weight.reshape(tiles, 32, groups, 8)[:, lane_col].permute(0, 2, 1, 3)
    scale_bytes = scale_bytes.reshape(tiles, 32, groups)[:, lane_col].permute(0, 2, 1)
    records = torch.cat(
        [words.reshape(tiles, groups, 256), scale_bytes], dim=2
    ).contiguous()
    return records.view(torch.int64)


class DenseBuffers:
    """Per-device scratch shared by every packed2 linear: the dequant rows for
    M > 16, the fp32 partials and per-tile counters of the split GEMV. Allocated
    once at load time, before CUDA graph capture, and never resized; calls on
    one stream use it in turn."""

    def __init__(self, device: torch.device):
        self.scratch = torch.empty(
            _DENSE_SCRATCH_HEADER + _DENSE_SCRATCH_BYTES,
            dtype=torch.uint8,
            device=device,
        )
        self.workspace = torch.empty(
            _DENSE_WORKSPACE_FLOATS, dtype=torch.float32, device=device
        )
        self.counters = torch.zeros(_DENSE_COUNTERS, dtype=torch.int32, device=device)


_DENSE_BUFFERS: dict[int, DenseBuffers] = {}


def dense_buffers(device: torch.device) -> DenseBuffers:
    index = device.index if device.index is not None else torch.cuda.current_device()
    buf = _DENSE_BUFFERS.get(index)
    if buf is None:
        buf = DenseBuffers(torch.device("cuda", index))
        _DENSE_BUFFERS[index] = buf
    return buf


# A block per SM short of this many leaves DRAM bandwidth unused (4 warps,
# 4-record ring; V100 measurement: 2-3 blocks per SM read at full speed).
_DENSE_SATURATING_BLOCKS = 2.5
# Fewer K groups per warp than this and the split's fixed costs show.
_DENSE_MIN_GROUPS_PER_WARP = 12


def _dense_wave_cost(units: int, resident: int, sms: int) -> float:
    """Relative time per unit of work for `units` equal blocks when `resident`
    fit at once: full waves run at full speed, a last wave with fewer than
    _DENSE_SATURATING_BLOCKS per SM as if it had that many."""
    full, rest = divmod(units, resident)
    cost = full * resident / sms
    if rest:
        cost += max(rest / sms, _DENSE_SATURATING_BLOCKS)
    return cost / units


@lru_cache(maxsize=None)
def dense_kblocks(
    tiles: int, groups: int, sms: int, warps: int = _DENSE_WARPS, blocks_per_sm: int = 0
) -> int:
    """Blocks per 32-column tile, from the shape only, never from M (row-exact):
    the smallest split within 2% of the best modelled time (whole waves, enough
    blocks per SM), each warp >= _DENSE_MIN_GROUPS_PER_WARP K groups, within the
    workspace and counters."""
    if blocks_per_sm <= 0:
        ext = _load()
        blocks_per_sm = (
            int(ext.dense_blocks_per_sm(warps, _DENSE_PREFETCH))
            if ext is not None
            else 4
        )
    resident = max(1, blocks_per_sm) * sms
    kmax = max(1, groups // (warps * _DENSE_MIN_GROUPS_PER_WARP))
    if tiles > _DENSE_COUNTERS:
        kmax = 1
    while (
        kmax > 1 and tiles * kmax * _DENSE_WORKSPACE_ROWS * 32 > _DENSE_WORKSPACE_FLOATS
    ):
        kmax -= 1
    costs = [_dense_wave_cost(tiles * kb, resident, sms) for kb in range(1, kmax + 1)]
    best = min(costs)
    return next(kb for kb, c in enumerate(costs, start=1) if c <= best * 1.02)


@lru_cache(maxsize=None)
def _sm_count(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def sm70_nvfp4_dense_available(device: torch.device) -> bool:
    """SM70 device and the extension builds."""
    if not torch.cuda.is_available() or device.type != "cuda":
        return False
    try:
        if torch.cuda.get_device_capability(device) != (7, 0):
            return False
    except (AssertionError, RuntimeError):
        return False
    return _load() is not None


def sm70_nvfp4_dense_linear(
    x: torch.Tensor,
    packed: torch.Tensor,
    global_scale: torch.Tensor,
    n: int,
    buffers: DenseBuffers,
) -> torch.Tensor:
    """y[M, n] = x[M, K] @ W^T for a packed2 W (global_scale: checkpoint's * 2^7)."""
    ext = _load()
    if ext is None:
        raise RuntimeError("SM70 NVFP4 dense kernels failed to load")
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.float16, device=x.device)
    if m == 0:
        return out
    if not x.is_contiguous() or x.data_ptr() % 16:
        # The kernels read 16-byte pieces of x; a fresh copy is aligned.
        x = x.clone(memory_format=torch.contiguous_format)
    tiles, groups = packed.shape[0], packed.shape[1]
    if m <= DENSE_ROW_EXACT_MAX_ROWS:
        index = (
            x.device.index
            if x.device.index is not None
            else torch.cuda.current_device()
        )
        kb = dense_kblocks(tiles, groups, _sm_count(index))
        for r in range(0, m, DENSE_GEMV_MAX_ROWS):
            ext.dense_gemv(
                x[r : r + DENSE_GEMV_MAX_ROWS],
                packed,
                global_scale,
                out[r : r + DENSE_GEMV_MAX_ROWS],
                n,
                buffers.workspace,
                buffers.counters,
                kb,
                _DENSE_WARPS,
                _DENSE_PREFETCH,
            )
    else:
        run_tiles = max(1, _DENSE_SCRATCH_BYTES // (32 * k * 2))
        ext.packed2_linear(
            x, packed, global_scale, out, 0, n, buffers.scratch, run_tiles
        )
    return out
