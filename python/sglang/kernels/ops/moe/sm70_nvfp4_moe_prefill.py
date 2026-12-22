"""NVFP4 routed-expert MoE for prefill-sized batches on SM70 (V100), batch invariant.

Built for Qwen4-35B-A3B NVFP4 at TP4 (hidden 2048, 256 experts, top-8, I = 128
per rank). With SGLANG_OPT_SM70_NVFP4_MOE_PREFILL it replaces marlin_v100's
``fused_marlin_moe`` for every batch over the SM70 NVFP4 MoE decode kernels'
row limit (4; 16 in target verify and draft extend; dispatch in
``srt/layers/moe/moe_runner/marlin.py``): prefill chunks, extend, and decode or
verify batches of several requests. On V100 it is faster than Marlin from 2
rows to 8192 (Marlin wins only at 1 row, which the decode kernels serve). Other implementations of this contract: Marlin (kept
for other shapes and the default), the SM70 decode kernels (1-16 rows), the
Hunyuan-4 kernel (its own shapes, clamp and sum order).

Coverage: fp16 x [M, K] for M >= 1 (16-byte aligned, contiguous), int32 top-k
ids and fp32 weights [M, top_k], gated SiLU (``silu_and_mul``, no clamp), an
optional routed scaling factor. Weights are the SM70 Marlin NVFP4 packs read in
place: w13 int32 [E, K/16, 2 * 2I], w2 int32 [E, I/16, 2K], fp8 e4m3 scale
bytes [E, K/16, 2I] and [E, I/16, K], fp32 global scales [E]. Shapes: K and I
multiples of 32, 2I and K multiples of 64 whose 64-column tiles split into
warps of a CTA (``_col_config``). Ids outside [0, E) add zero (id -1 is the
CUDA-graph padding of our tree). Rejected, so left on ``fused_marlin_moe``:
other dtypes, bias, zero points, act-order, EP maps, the SwiGLU clamp, other
activations, uncombined output, a router weight on the input.

Numerics: Marlin's rounding points (gate_up fp16(acc * g13), the same
``silu_and_mul``, down fp16((acc * w) * g2), ``moe_sum_reduce_triton``'s fp32
route sum). Each 32-wide K stage of a dot product is its own fp32 HMMA chain
from zero, and the stage results are added with round-to-nearest fp32 adds in
ascending K order. Volta tensor cores truncate while they accumulate, so one
chain over all of K drifts toward zero; against an fp64 reference with the same
rounding points, the mean error of the per-stage chains is equal to or lower
than Marlin's at every tested M (5 to 8192 rows). The order is fixed by K
alone, whatever the tile height (``block_m``) or the other tokens, so within
the batches this op serves a token's output bits do not depend on M or on the
batch. Batches at or under the decode kernels' row limit run those kernels,
whose bits differ (as they did with Marlin). Marlin's own K grouping changes
with M, so the two agree to the last fp16 bit only now and then.

The op allocates its buffers per call (no module workspace), so it is safe on
several streams and inside CUDA graph capture once a tile height's kernels have
run: call ``sm70_nvfp4_moe_prefill_warmup`` (or the op once per tile height)
outside capture first; a first call inside a capture raises.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

BLOCK_MS = (16, 32, 48, 64)
# The tile heights select_block_m picks (48 and 64 are for tests and forced calls).
DISPATCH_BLOCK_MS = (16, 32)
_LOGGED: set[int] = set()
# (block_m, tile, shapes, device) whose kernels have run once outside capture.
_LAUNCHED: set[tuple] = set()
# Module name and source (a test harness may point them at a modified copy).
_JIT_NAME = "sm70_nvfp4_moe_prefill"
_CUDA_SOURCE = "moe/sm70_nvfp4_moe_prefill.cuh"


def _macro_cols(n: int) -> int:
    return 256 if n % 256 == 0 else (128 if n % 128 == 0 else 64)


def _col_config(n: int) -> Optional[tuple[int, int]]:
    """(warps per CTA, Marlin macro tile / 64) for an N-column GEMM, or None.

    A CTA covers whole Marlin macro tiles with one warp per 64 columns.
    """
    if n % 64 != 0 or n <= 0:
        return None
    sub = _macro_cols(n) // 64
    tiles = n // 64
    for wn in (4, 5, 6, 8, 2, 3, 7, 1):
        if tiles % wn == 0 and wn % sub == 0:
            return wn, sub
    return None


# block_m -> (gate_up, down) (warps along rows, column chunks per CTA,
# resident CTAs per SM for the register cap). The arithmetic of an element
# does not depend on these. Picked by timing on V100 at Qwen4 TP4 shapes
# (test/manual/kernels/bench_sm70_nvfp4_moe_prefill.py); 48 and 64 are for
# tests (they lose to 16 or 32 at every M timed).
_TILE_CONFIG = {
    16: ((1, 1, 3), (1, 2, 3)),
    32: ((1, 1, 2), (1, 8, 2)),
    48: ((2, 1, 1), (2, 8, 1)),
    64: ((2, 1, 1), (2, 8, 1)),
}
# Mean routes per expert below which a tile height is used, else 32. Timed on
# V100 at Qwen4 TP4 (E 256, top-k 8) with uniform and skewed routing: 16 wins
# below ~56 routes per expert (M 1792) with skewed routing; with uniform
# routing 32 wins by up to 11% at 22-28 routes per expert (M 700-900), where
# skewed routing makes it up to 49% slower.
_BLOCK_M_RULE = ((56.0, 16),)
_BLOCK_M_LARGE = 32


@cache_once
def _module(block_m: int, cfg1: tuple, cfg2: tuple) -> Module:
    """cfg = (warps along rows, warps along columns, macro tile / 64, chunks, occupancy)."""
    a1 = make_cpp_args(block_m, *cfg1)
    a2 = make_cpp_args(block_m, *cfg2)
    return load_jit(
        _JIT_NAME,
        *make_cpp_args(block_m, *cfg1, *cfg2),
        cuda_files=[_CUDA_SOURCE],
        cuda_wrappers=[
            ("gate_up", f"sm70_nvfp4_moe_prefill::gate_up<{a1}>"),
            ("down", f"sm70_nvfp4_moe_prefill::down<{a2}>"),
        ],
        # No contraction: the epilogue products round as Marlin's do.
        extra_cuda_cflags=["--fmad=false"],
    )


def select_block_m(num_tokens: int, top_k: int, num_experts: int) -> int:
    """Rows per CTA (and moe_align block size) from the mean routes per expert.

    Never changes the output bits; only the padding and the CTA count.
    """
    per_expert = num_tokens * top_k / num_experts
    for limit, bm in _BLOCK_M_RULE:
        if per_expert < limit:
            return bm
    return _BLOCK_M_LARGE


def sm70_nvfp4_moe_prefill_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        arch = current_arch().cuda
    except (AssertionError, RuntimeError):
        return False
    return arch is not None and arch.is_sm(7, 0)


def sm70_nvfp4_moe_prefill_eligible(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_scales: torch.Tensor,
    w13_global_scale: Optional[torch.Tensor],
    w2_global_scale: Optional[torch.Tensor],
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> bool:
    """True iff the tensors have shapes and dtypes this op serves.

    The caller checks the rest of the Marlin call (weight bits, zero points,
    bias, expert map, activation, clamp, combine options, input/output scales).
    """
    if hidden_states.dtype != torch.float16 or hidden_states.ndim != 2:
        return False
    m, k = (int(v) for v in hidden_states.shape)
    if m < 1 or k % 64 != 0 or not hidden_states.is_contiguous():
        return False
    if topk_ids.ndim != 2 or int(topk_ids.shape[0]) != m:
        return False
    top_k = int(topk_ids.shape[1])
    if top_k < 1 or topk_ids.dtype != torch.int32 or topk_ids.stride(1) != 1:
        return False
    if tuple(topk_weights.shape) != (m, top_k) or topk_weights.dtype != torch.float32:
        return False
    if w13.ndim != 3 or w2.ndim != 3 or w13.dtype != torch.int32:
        return False
    if w2.dtype != torch.int32:
        return False
    e = int(w13.shape[0])
    inter = int(w2.shape[1]) * 16
    if e < 1 or inter % 32 != 0 or inter < 32:
        return False
    if tuple(w13.shape) != (e, k // 16, 4 * inter):
        return False
    if tuple(w2.shape) != (e, inter // 16, 2 * k):
        return False
    if tuple(w13_scales.shape) != (e, k // 16, 2 * inter):
        return False
    if tuple(w2_scales.shape) != (e, inter // 16, k):
        return False
    if (
        w13_scales.dtype != torch.float8_e4m3fn
        or w2_scales.dtype != torch.float8_e4m3fn
    ):
        return False
    for g in (w13_global_scale, w2_global_scale):
        if g is None or g.dtype != torch.float32 or tuple(g.shape) != (e,):
            return False
    if _col_config(2 * inter) is None or _col_config(k) is None:
        return False
    for t in (hidden_states, w13, w2, w13_scales, w2_scales, w13_global_scale, w2_global_scale):
        if t.device != hidden_states.device or not t.is_contiguous():
            return False
    # 16-byte vector loads of x, the packs and the scale rows.
    return not (
        hidden_states.data_ptr() % 16
        or w13.data_ptr() % 16
        or w2.data_ptr() % 16
        or w13_scales.data_ptr() % 16
        or w2_scales.data_ptr() % 16
    )


def _align(topk_ids: torch.Tensor, block_m: int, num_experts: int):
    """moe_align_block_size with ids outside [0, E) in the -1 bucket."""
    from sglang.kernels.ops.moe.moe_align import moe_align_block_size

    numel = topk_ids.numel()
    if numel < num_experts + 1:
        max_padded = numel * block_m
    else:
        max_padded = numel + (num_experts + 1) * (block_m - 1)
    max_padded = (max_padded + 3) // 4 * 4
    dev = topk_ids.device
    sorted_ids = torch.empty((max_padded,), dtype=torch.int32, device=dev)
    expert_ids = torch.empty(
        ((max_padded + block_m - 1) // block_m,), dtype=torch.int32, device=dev
    )
    num_post_pad = torch.empty((1,), dtype=torch.int32, device=dev)
    cumsum = torch.empty((num_experts + 2,), dtype=torch.int32, device=dev)
    moe_align_block_size(
        topk_ids,
        num_experts + 1,
        block_m,
        sorted_ids,
        expert_ids,
        num_post_pad,
        cumsum,
        True,
        map_invalid_experts_to_sentinel=True,
    )
    return sorted_ids, expert_ids, num_post_pad


def _fit_chunks(nc: int, n: int, wn: int) -> int:
    """The largest chunk count <= nc that splits N's 64 * wn column groups evenly."""
    groups = n // (64 * wn)
    while groups % nc:
        nc -= 1
    return nc


def _tile_of(block_m: int, inter: int, hidden: int, tile=None) -> tuple:
    (wm1, nc1, occ1), (wm2, nc2, occ2) = tile or _TILE_CONFIG[block_m]
    wn1, sub1 = _col_config(2 * inter)
    wn2, sub2 = _col_config(hidden)
    nc1, nc2 = _fit_chunks(nc1, 2 * inter, wn1), _fit_chunks(nc2, hidden, wn2)
    return (wm1, wn1, sub1, nc1, occ1), (wm2, wn2, sub2, nc2, occ2)


def _modules_for(block_m: int, inter: int, hidden: int, tile=None) -> Module:
    return _module(block_m, *_tile_of(block_m, inter, hidden, tile))


def sm70_nvfp4_moe_prefill_warmup(
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_scales: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    top_k: int,
    block_ms: tuple[int, ...] = DISPATCH_BLOCK_MS,
) -> None:
    """Build, load and run each tile height's kernels once on these weights.

    Call outside CUDA graph capture (at weight load): a first call inside a
    capture raises. Most routes are on id -1, so the padding path runs too.
    """
    hidden = int(w2.shape[2]) // 2
    inter = int(w2.shape[1]) * 16
    e = int(w13.shape[0])
    dev = w13.device
    if all(
        (bm, _tile_of(bm, inter, hidden), inter, hidden, top_k, dev) in _LAUNCHED
        for bm in block_ms
    ):
        return
    # 16 and 17 tokens: both of Triton's row-count specializations of the
    # route sum. 129 tokens: over 1024 routes (at top-8), moe_align's
    # multi-block variant, a separate JIT module. Token 0 routes to experts
    # 0..top_k-1, the others to id -1.
    sizes = (16, 17, max(129, 1024 // top_k + 1))
    x = torch.zeros((sizes[-1], hidden), dtype=torch.float16, device=dev)
    ids = torch.full((sizes[-1], top_k), -1, dtype=torch.int32, device=dev)
    ids[0] = torch.arange(top_k, dtype=torch.int32, device=dev) % e
    wts = torch.zeros((sizes[-1], top_k), dtype=torch.float32, device=dev)
    for bm in block_ms:
        for m in sizes:
            sm70_nvfp4_moe_prefill(
                x[:m],
                w13,
                w2,
                w13_scales,
                w2_scales,
                w13_global_scale,
                w2_global_scale,
                ids[:m],
                wts[:m],
                block_m=bm,
                _log=False,
            )
    torch.cuda.current_stream(dev).synchronize()
    logger.info(
        "SM70 NVFP4 MoE prefill kernels ready: hidden=%d I=%d E=%d top_k=%d block_m=%s",
        hidden,
        inter,
        e,
        top_k,
        block_ms,
    )


def sm70_nvfp4_moe_prefill(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_scales: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    routed_scaling_factor: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
    block_m: Optional[int] = None,
    _tile=None,
    _log: bool = True,
) -> torch.Tensor:
    """Routed-expert sum; the caller checked ``eligible``.

    ``out`` (fp16 [M, K], contiguous) may alias ``hidden_states``: x is read
    only by the gate_up GEMM, before the route sum writes ``out``.
    ``block_m`` forces a tile height (16, 32, 48 or 64; same output bits).
    """
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.moe.fused_moe_triton_kernels import moe_sum_reduce_triton

    m, hidden = (int(v) for v in hidden_states.shape)
    e = int(w13.shape[0])
    inter = int(w2.shape[1]) * 16
    top_k = int(topk_ids.shape[1])
    if block_m is None:
        block_m = select_block_m(m, top_k, e)
    if _log and block_m not in _LOGGED:
        logger.info(
            "SM70 NVFP4 MoE prefill live: M=%d E=%d top_k=%d block_m=%d",
            m,
            e,
            top_k,
            block_m,
        )
        _LOGGED.add(block_m)
    tile = _tile_of(block_m, inter, hidden, _tile)
    key = (block_m, tile, inter, hidden, top_k, hidden_states.device)
    if key not in _LAUNCHED:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "sm70_nvfp4_moe_prefill: first call for block_m=%d inside CUDA "
                "graph capture; call sm70_nvfp4_moe_prefill_warmup outside "
                "capture first" % block_m
            )
        _LAUNCHED.add(key)
    module = _module(block_m, *tile)
    ids = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
    wts = topk_weights if topk_weights.is_contiguous() else topk_weights.contiguous()
    sorted_ids, expert_ids, num_post_pad = _align(ids, block_m, e)
    rows = sorted_ids.numel()
    routes = m * top_k
    dev = hidden_states.device
    # gate_up output (sorted order) is dead once silu_and_mul has read it, so
    # the down rows reuse its memory, as fused_marlin_moe's cache13 does.
    cache = torch.empty(
        (max(rows * 2 * inter, routes * hidden),), dtype=torch.float16, device=dev
    )
    gate_up = cache[: rows * 2 * inter].view(rows, 2 * inter)
    module.gate_up(
        gate_up,
        hidden_states,
        w13,
        w13_scales,
        w13_global_scale,
        sorted_ids,
        expert_ids,
        num_post_pad,
        top_k,
    )
    act = torch.empty((rows, inter), dtype=torch.float16, device=dev)
    silu_and_mul(
        gate_up,
        act,
        expert_ids,
        block_m,
        sorted_token_ids=sorted_ids,
        num_tokens_post_padded=num_post_pad,
        num_valid_tokens=routes,
    )
    down_rows = cache[: routes * hidden].view(routes, hidden)
    module.down(
        down_rows,
        act,
        w2,
        w2_scales,
        w2_global_scale,
        sorted_ids,
        expert_ids,
        num_post_pad,
        wts.view(-1),
        ids.view(-1),
    )
    if (
        out is None
        or out.dtype != torch.float16
        or out.shape != hidden_states.shape
        or not out.is_contiguous()
    ):
        out = torch.empty_like(hidden_states)
    moe_sum_reduce_triton(
        down_rows.view(m, top_k, hidden),
        out,
        1.0 if routed_scaling_factor is None else float(routed_scaling_factor),
        topk_ids=ids,
    )
    return out
