"""Native FP16 kernels for the small-batch hyperconnection mix on SM70.

Exact shapes only: Qwen3.8 Flash Next (hidden 2560, low rank 320) and
Qwen4-35B-A3B (hidden 2048, low rank 256), both with 4 branches. 1, 2 and 4
token rows use CUDA-core kernels for both shapes; 8, 12 and 16 rows use
tensor-core kernels for Qwen4 only.
"""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs

# Mix input width (4 branches x hidden) -> low rank of the down projection.
LOWRANK_BY_WIDTH = {10240: 320, 8192: 256}
# Token row counts of the tensor-core kernels, per mix input width.
MMA_ROWS_BY_WIDTH = {8192: (8, 12, 16)}
# Token row counts that take the gate path, per mix input width.
_GATE_ROWS_BY_WIDTH = {10240: (2, 4), 8192: (1, 2, 4, 8, 12, 16)}
# DownMma<S>::kSlices and kGroups in sm70_hc_batch.cuh, for Qwen4's shape.
_MMA_SLICES = 8
_MMA_GROUPS = 16


def _shape(width):
    return f"sglang::sm70_hc_batch::Shape<{width // 4}, {LOWRANK_BY_WIDTH[width]}>"


@cache_once
def _batch_module(width, rows):
    shape = _shape(width)
    return load_jit(
        "sm70_hc_batch",
        width,
        rows,
        cuda_files=["elementwise/sm70_hc_batch.cuh"],
        cuda_wrappers=[
            ("down", f"sglang::sm70_hc_batch::down_run<{shape}, {rows}>"),
            ("up", f"sglang::sm70_hc_batch::up_run<{shape}, {rows}>"),
        ],
        extra_cuda_cflags=["--fmad=false"],
    )


@cache_once
def _mma_module(width, rows):
    shape = _shape(width)
    return load_jit(
        "sm70_hc_mma",
        width,
        rows,
        cuda_files=["elementwise/sm70_hc_batch.cuh"],
        cuda_wrappers=[
            ("down", f"sglang::sm70_hc_batch::down_mma_run<{shape}, {rows}>"),
            ("up", f"sglang::sm70_hc_batch::up_mma_run<{shape}, {rows}>"),
        ],
        extra_cuda_cflags=["--fmad=false"],
    )


def new_mma_tickets(device) -> torch.Tensor:
    """Counters for one call site of the tensor-core down kernel. Every launch
    returns them to zero, so they persist; launches sharing them must stay in
    stream order. Allocate before graph capture."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "SM70 HC tickets must be allocated before CUDA graph capture; "
            "pass the call site's tickets"
        )
    return torch.zeros(_MMA_GROUPS, dtype=torch.int32, device=device)


def _mma_scratch(x: torch.Tensor, tickets: torch.Tensor | None):
    if tickets is None:
        # A call without a site of its own: fresh counters, eager only.
        tickets = new_mma_tickets(x.device)
    elif tickets.device != x.device or tickets.dtype != torch.int32:
        raise ValueError("SM70 HC tickets must be int32 on the input's device")
    slice_sums = torch.empty(
        (_MMA_SLICES, x.shape[0], LOWRANK_BY_WIDTH[x.shape[1]]),
        dtype=torch.float32,
        device=x.device,
    )
    return slice_sums, tickets


# Row counts per width whose down kernel pulls the up weight into L2, where that
# measured faster on V100. Qwen3.8's 6.25 MiB up weight does not fit the 6 MiB L2.
_PREFETCH_ROWS = {8192: (1, 2, 4, 8, 12, 16)}


def _l2(x: torch.Tensor, prefetch: torch.Tensor | None):
    return prefetch if x.shape[0] in _PREFETCH_ROWS.get(x.shape[1], ()) else None


def _is_mma(x: torch.Tensor) -> bool:
    return x.shape[0] in MMA_ROWS_BY_WIDTH.get(x.shape[1], ())


# `prefetch`: the up projection's weight, which the down kernel pulls into L2
# for the hc_up call that follows. `tickets`: the call site's new_mma_tickets,
# used at the tensor-core row counts.
def hc_down(
    x: torch.Tensor,
    weight: torch.Tensor,
    prefetch: torch.Tensor | None = None,
    tickets: torch.Tensor | None = None,
) -> torch.Tensor:
    output = torch.empty((x.shape[0], weight.shape[0]), device=x.device, dtype=x.dtype)
    if _is_mma(x):
        _mma_module(x.shape[1], x.shape[0]).down(
            x, weight, output, *_mma_scratch(x, tickets), _l2(x, prefetch)
        )
    else:
        _batch_module(x.shape[1], x.shape[0]).down(x, weight, output, _l2(x, prefetch))
    return output


def hc_up(
    activated: torch.Tensor, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    output = torch.empty((x.shape[0], x.shape[1] // 4), device=x.device, dtype=x.dtype)
    module = _mma_module if _is_mma(x) else _batch_module
    module(x.shape[1], x.shape[0]).up(activated, x, weight, output)
    return output


def gate_supported(x, weight):
    # The caller has already checked the exact SM70 mix geometry and dtype.
    return (
        envs.SGLANG_SM70_MTP_HC_GATE.get()
        and x.shape[0] in _GATE_ROWS_BY_WIDTH.get(x.shape[1], ())
        and weight.shape == (4, x.shape[1])
        and weight.device == x.device
        and weight.dtype == torch.float16
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
    )


@cache_once
def _gate_module(width, rows):
    # Match hc_combine's default FMA contraction. FP16 products in the down
    # projection are exact in FP32, so its explicit rounding is preserved.
    shape = _shape(width)
    down = "down_mma" if rows in MMA_ROWS_BY_WIDTH.get(width, ()) else "down"
    return load_jit(
        "sm70_hc_gate",
        width,
        rows,
        cuda_files=["elementwise/sm70_hc_gate.cuh"],
        cuda_wrappers=[
            ("down", f"sglang::sm70_hc_gate::{down}<{shape}, {rows}>"),
            ("apply", f"sglang::sm70_hc_gate::apply<{shape}>"),
        ],
    )


def hc_down_with_gate(x, weight, inject, prefetch=None, tickets=None):
    activated = torch.empty(
        (x.shape[0], weight.shape[0]), device=x.device, dtype=x.dtype
    )
    partials = torch.empty((x.shape[0], 8, 4), device=x.device, dtype=torch.float32)
    scratch = _mma_scratch(x, tickets) if _is_mma(x) else ()
    _gate_module(x.shape[1], x.shape[0]).down(
        x, weight, inject, activated, partials, *scratch, _l2(x, prefetch)
    )
    return activated, partials


def hc_apply_gate(y, residual, partials):
    output = torch.empty_like(residual)
    _gate_module(residual.shape[1], y.shape[0]).apply(y, residual, partials, output)
    return output
