"""Native FP16 kernels for the small-batch hyperconnection mix on SM70.

Exact shapes only: Qwen3.8 Flash Next (hidden 2560, low rank 320) and
Qwen4-35B-A3B (hidden 2048, low rank 256), both with 4 branches.
"""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs

# Mix input width (4 branches x hidden) -> low rank of the down projection.
LOWRANK_BY_WIDTH = {10240: 320, 8192: 256}
# Token row counts that take the gate path, per mix input width.
_GATE_ROWS_BY_WIDTH = {10240: (2, 4), 8192: (1, 2, 4)}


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


def hc_down(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    output = torch.empty((x.shape[0], weight.shape[0]), device=x.device, dtype=x.dtype)
    _batch_module(x.shape[1], x.shape[0]).down(x, weight, output)
    return output


def hc_up(
    activated: torch.Tensor, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    output = torch.empty((x.shape[0], x.shape[1] // 4), device=x.device, dtype=x.dtype)
    _batch_module(x.shape[1], x.shape[0]).up(activated, x, weight, output)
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
    return load_jit(
        "sm70_hc_gate",
        width,
        rows,
        cuda_files=["elementwise/sm70_hc_gate.cuh"],
        cuda_wrappers=[
            ("down", f"sglang::sm70_hc_gate::down<{shape}, {rows}>"),
            ("apply", f"sglang::sm70_hc_gate::apply<{shape}>"),
        ],
    )


def hc_down_with_gate(x, weight, inject):
    activated = torch.empty(
        (x.shape[0], weight.shape[0]), device=x.device, dtype=x.dtype
    )
    partials = torch.empty((x.shape[0], 8, 4), device=x.device, dtype=torch.float32)
    _gate_module(x.shape[1], x.shape[0]).down(x, weight, inject, activated, partials)
    return activated, partials


def hc_apply_gate(y, residual, partials):
    output = torch.empty_like(residual)
    _gate_module(residual.shape[1], y.shape[0]).apply(y, residual, partials, output)
    return output
