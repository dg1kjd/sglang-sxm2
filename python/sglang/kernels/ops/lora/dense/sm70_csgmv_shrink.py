"""SM70 (V100) chunked-SGMV LoRA shrink: fp16 ``x @ A^T`` on HMMA, fp32 accumulation.

Same contract as ``chunked_sgmv_lora_shrink_forward`` (``chunked_sgmv_shrink.py``),
which calls this first. Triton's ``tl.dot`` is an FMA loop on Volta and its grid
has no K parallelism, so a decode call costs 130-470 us there. This kernel cuts K
into chunks and adds the fp32 chunk partials in a fixed order, split over CTAs
for small batches and in a loop inside each CTA for large ones (see the header of
``jit/csrc/lora/sm70_csgmv_shrink.cu``). Triton was slower at every measured row
count (22-130x up to 4096 rows), so there is no row limit.

Coverage: compute capability 7.0; fp16 ``x`` and ``A``; ``N = num_slices *
max_rank <= 192``; ``K % 8 == 0``; 16-byte aligned ``x`` and ``A``; int32
``batch_info`` tensors with ``max_len`` set. Anything else returns None and the
caller keeps Triton.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Optional

import torch

from sglang.kernels.sm70_paths import sm70_csrc, sm70_load_inline
from sglang.srt.environ import envs
from sglang.srt.lora.utils import LoRABatchInfo, csgmv_segment_grid_size

logger = logging.getLogger(__name__)

_SRC_PATH = sm70_csrc("lora", "sm70_csgmv_shrink.cu")
_EXT = None
_LOAD_ATTEMPTED = False

MAX_N = 192
_ROWS_PER_TILE = 16
_COLS_PER_TILE = 16

# The kernel adds per-chunk partials of LOOP_KC values of K in chunk order,
# either split over CTAs (fast for small grids) or in a loop inside one CTA (no
# workspace, no counters). Both give the same bits at the same K chunk, and
# deterministic mode always takes this one, so its rows never depend on the
# batch whichever mode the row count selects.
LOOP_KC = 256
# Live 16 x 16 output tiles from which the loop is faster than split-K: the
# grid alone then keeps the 80 SMs busy. At the thinker's shapes on V100 the
# loop takes 1.1-2.3x the split-K time at 12-64 tiles, about 1x at 96 and
# 0.6-0.8x at 128-3072 (qkv at 2048 rows: 81 us against 116).
_LOOP_MIN_TILES = 96
# Guard on the fp32 split-K partials, N * ceil(K / kc) * 4 bytes per row; below
# _LOOP_MIN_TILES they take under 768 * K bytes (4 MB at K = 5120).
_MAX_WORKSPACE_BYTES = 64 << 20
_MAX_GRID_Z = 65535

# Split-K arrival counters (int32), zero between launches because the last CTA
# of each output tile resets its own. Launches that may run at the same time
# need separate counters. Launches on one stream never overlap (in a CUDA graph
# the nodes captured on one stream form a chain), so each stream gets its own
# region, e.g. the Qwen3.5 GDN input projections that a graph runs on two
# streams. Not covered: two graphs captured on one stream and replayed at the
# same time on different streams. A device's streams past _COUNTER_STREAMS take
# the loop. The LoRA backend also zeroes the counters every forward step
# (reset_sm70_csgmv_shrink_counters), so a broken counter costs one step.
_COUNTER_STREAMS = 32
_COUNTER_REGION_SIZE = 1 << 14
_counters: dict[int, torch.Tensor] = {}
_regions: dict[tuple[int, int], Optional[torch.Tensor]] = {}
_regions_used: dict[int, int] = {}
_UNSEEN = object()
_regions_lock = threading.Lock()
_capability: dict[int, bool] = {}


def _index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _is_sm70(device: torch.device) -> bool:
    index = _index(device)
    ok = _capability.get(index)
    if ok is None:
        ok = torch.cuda.get_device_capability(index) == (7, 0)
        _capability[index] = ok
    return ok


def sm70_csgmv_shrink_enabled(device: torch.device) -> bool:
    """The env switch is on and ``device`` is a V100 (the build is not checked)."""
    return (
        envs.SGLANG_ENABLE_SM70_LORA_SHRINK.get()
        and device.type == "cuda"
        and _is_sm70(device)
    )


def _load():
    global _EXT, _LOAD_ATTEMPTED
    if _EXT is not None:
        return _EXT
    if _LOAD_ATTEMPTED:
        return None
    _LOAD_ATTEMPTED = True
    if not _SRC_PATH.is_file():
        logger.warning(
            "SM70 LoRA shrink source missing: %s; using Triton.", _SRC_PATH
        )
        return None
    try:
        _EXT = sm70_load_inline(
            "sglang_sm70_csgmv_shrink",
            envs.SGLANG_SM70_LORA_BUILD_DIR.get(),
            _SRC_PATH.read_text(),
            ["-O3"],
        )
    except Exception:
        logger.warning(
            "SM70 LoRA shrink failed to build; using Triton.", exc_info=True
        )
        return None
    logger.info("SM70 (V100): csgmv LoRA shrink kernel loaded.")
    return _EXT


def _counter_buffer(index: int) -> torch.Tensor:
    buf = _counters.get(index)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            # The zero fill would become part of the graph and clear, on every
            # replay, counters that other streams' shrinks may be using.
            logger.warning(
                "SM70 LoRA shrink counters allocated during CUDA graph capture; "
                "call prepare_sm70_csgmv_shrink before capture."
            )
        buf = torch.zeros(
            _COUNTER_STREAMS * _COUNTER_REGION_SIZE,
            dtype=torch.int32,
            device=torch.device("cuda", index),
        )
        _counters[index] = buf
    return buf


def _counter_region(index: int) -> Optional[torch.Tensor]:
    """The counters of the current stream of device ``index``, or None for the
    device's streams past the first _COUNTER_STREAMS."""
    key = (index, torch._C._cuda_getCurrentRawStream(index))
    region = _regions.get(key, _UNSEEN)
    if region is not _UNSEEN:
        return region
    with _regions_lock:
        if key not in _regions:
            used = _regions_used.get(index, 0)
            if used < _COUNTER_STREAMS:
                start = used * _COUNTER_REGION_SIZE
                _regions[key] = _counter_buffer(index)[
                    start : start + _COUNTER_REGION_SIZE
                ]
                _regions_used[index] = used + 1
            else:
                logger.warning(
                    "SM70 LoRA shrink: more than %d streams on cuda:%d; this one "
                    "takes the slower loop mode.",
                    _COUNTER_STREAMS,
                    index,
                )
                _regions[key] = None
        return _regions[key]


def prepare_sm70_csgmv_shrink(device: torch.device) -> None:
    """Build or load the kernel and allocate the counters of ``device``.

    Call before CUDA graph capture, so neither happens inside it and a build
    failure is reported at startup."""
    if sm70_csgmv_shrink_enabled(device) and _load() is not None:
        _counter_buffer(_index(device))


def reset_sm70_csgmv_shrink_counters(device: torch.device) -> None:
    """Zero the counters in use on ``device``, on the current stream.

    Counters stay at zero on their own; this bounds the damage of any launch
    that broke that (e.g. two overlapping launches on one region) to one
    forward step. Call it where the batch's LoRA metadata is copied to the
    device: that stream position is ordered after the previous forward's
    shrinks and before the next ones (about 1 us for two streams on V100)."""
    if not _counters:  # never prepared: not a V100, or the switch is off
        return
    device = torch.device(device)
    if device.type != "cuda":
        return
    # A memset recorded into a graph would replay with it; the reset belongs to eager batch setup only.
    if torch.cuda.is_current_stream_capturing():
        return
    index = _index(device)
    buf = _counters.get(index)
    used = min(_regions_used.get(index, 0), _COUNTER_STREAMS)
    if buf is not None and used:
        buf[: used * _COUNTER_REGION_SIZE].zero_()


def _k_chunk(num_rows: int, k: int, deterministic: bool) -> int:
    """K per CTA in split-K, from a sweep of 128 / 256 / 512 on V100 at the
    thinker's TP-4 LoRA shapes (K = 1536, 4352, 5120; N = 32-96). At 1-4 rows
    the A loads dominate and more, smaller chunks spread them over more SMs; at
    16-128 rows the last CTA's gather of k_splits partials dominates, so long K
    takes fewer, larger chunks; from a few hundred rows the grid is large and
    256 balances the two. Deterministic mode fixes it, so a row's bits do not
    depend on the batch."""
    if deterministic:
        return LOOP_KC
    if num_rows <= 4:
        return 128
    if num_rows <= 8:
        return 256
    if num_rows <= 128:
        return 512 if k >= 4096 else 128
    return LOOP_KC


def _use_loop(num_rows: int, n_tiles: int, tiles: int, k_splits: int) -> bool:
    """Loop instead of split-K. ``tiles`` counts the grid's segment tiles,
    including the empty ones of padded batches; the live ones are about
    ``num_rows / 16``."""
    workspace = n_tiles * _COLS_PER_TILE * k_splits * num_rows * 4
    return (
        n_tiles * -(-num_rows // _ROWS_PER_TILE) >= _LOOP_MIN_TILES
        or n_tiles * tiles > _COUNTER_REGION_SIZE
        or workspace > _MAX_WORKSPACE_BYTES
    )


def sm70_csgmv_shrink(
    x: torch.Tensor,
    weights: torch.Tensor,
    batch_info: LoRABatchInfo,
    num_slices: int,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Shrink on SM70, or None when the inputs are outside the coverage above.

    ``out`` (``(S, N)`` fp16, contiguous) receives only the entries the contract
    defines; by default it is allocated with ``torch.empty``.
    """
    if x.dtype != torch.float16 or weights.dtype != torch.float16:
        return None
    if not sm70_csgmv_shrink_enabled(x.device):
        return None
    num_rows, k = x.shape
    n = weights.shape[1]
    if (
        n > MAX_N
        or k % 8
        or (x.data_ptr() | weights.data_ptr()) % 16
        or batch_info.max_len is None
    ):
        return None
    for t in (
        batch_info.seg_indptr,
        batch_info.weight_indices,
        batch_info.lora_ranks,
        batch_info.permutation,
    ):
        if t is None or t.dtype != torch.int32:
            return None
    ext = _load()
    if ext is None:
        return None

    if out is None:
        out = torch.empty((num_rows, n), dtype=x.dtype, device=x.device)
    seg_slots = csgmv_segment_grid_size(batch_info, num_tokens=num_rows)
    m_tiles = -(-batch_info.max_len // _ROWS_PER_TILE)
    tiles = seg_slots * m_tiles
    n_tiles = -(-n // _COLS_PER_TILE)
    kc = _k_chunk(num_rows, k, envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get())
    k_splits = math.ceil(k / kc)
    partials = counters = out  # unused by the kernel unless split-K
    loop = tiles > _MAX_GRID_Z
    if k_splits > 1 and not loop:
        region = None
        if not _use_loop(num_rows, n_tiles, tiles, k_splits):
            region = _counter_region(x.device.index)
        loop = region is None
        if not loop:
            counters = region
            partials = torch.empty(
                n_tiles * _COLS_PER_TILE * k_splits * num_rows,
                dtype=torch.float32,
                device=x.device,
            )
    if loop:
        kc = LOOP_KC
    ext.shrink(
        x,
        weights,
        out,
        partials,
        counters,
        batch_info.seg_indptr,
        batch_info.weight_indices,
        batch_info.lora_ranks,
        batch_info.permutation,
        num_slices,
        seg_slots,
        m_tiles,
        kc,
        loop,
    )
    return out
