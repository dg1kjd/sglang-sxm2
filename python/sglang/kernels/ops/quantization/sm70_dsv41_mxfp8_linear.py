"""SM70 dense MXFP8 e4m3 + UE8M0 g32 linear (DeepSeek-V4.1-Flash, Qwen3.8 MXFP8).

M <= 32 runs a tensor-core kernel that reads the packed weight (about 1.03 bytes
per weight) and is batch invariant: a row of y is bitwise the same at every
M <= 32 (see the header of ``sm70_dsv41_mxfp8_linear.cuh``). Larger M dequants
into a transient fp16 weight (one fused kernel on SM70, the same bits as
``dequant_mxfp8_ue8m0_to_fp16``) and uses ``F.linear``. marlin_v100 FP8 has no
group-32; this is not Marlin W8A16.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.marlin_utils_fp8 import (
    dequant_mxfp8_ue8m0_to_fp16,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_K_GROUP = 32
_TILE_M = 8
_MAX_TILES = 4
MAX_M = _TILE_M * _MAX_TILES
_PREFILL_UNPACK_HEADROOM_B = 1024 * 1024 * 1024

# (N, K) -> warps per CTA, tuned on V100 at M = 1, 4 and 12 (Qwen3.8 TP4 and
# DeepSeek-V4.1 TP8 per-rank shapes). The warp count is part of the summation
# order, so it must never depend on M.
_WARPS: dict[tuple[int, int], int] = {
    (4096, 2560): 2,  # Qwen linear-attention qkvz
    (24, 2560): 12,  # Qwen linear-attention ba
    (2560, 1536): 3,  # Qwen linear-attention out, attention o
    (3584, 2560): 2,  # Qwen attention qkv
    (640, 2560): 12,  # Qwen indexer
    (320, 2560): 12,  # Qwen gate_up
    (2560, 160): 2,  # Qwen down
    (1792, 5120): 4,  # DSV4.1 wqkv_a
    (4096, 1280): 2,  # DSV4.1 wq_b, indexer wq_b
    (5120, 1024): 2,  # DSV4.1 wo_b
    (576, 5120): 12,  # DSV4.1 shared expert gate_up
    (5120, 288): 1,  # DSV4.1 shared expert down
    (25600, 6144): 4,  # DSV4.1 Engram wkv
    (1280, 5120): 8,  # DSV4.1 draft wq_a
    (512, 5120): 12,  # DSV4.1 draft wkv
    (5120, 15360): 4,  # DSV4.1 main_proj
}


def warps_for(n: int, k: int) -> int:
    """Warps per CTA for an (N, K) weight: the table, else about 1024 warps in
    total, at least 4 per CTA for long rows, and no warp without a K group."""
    w = _WARPS.get((n, k))
    if w is not None:
        return w
    groups = k // _K_GROUP
    ctas = -(-n // _TILE_M)
    w = max(round(1024 / ctas), 4 if groups >= 160 else 1)
    return max(1, min(16, w, -(-groups // 4)))


@cache_once
def _module() -> Module:
    cap = torch.cuda.get_device_capability()
    if cap[0] != 7:
        raise RuntimeError(
            f"sm70_dsv41_mxfp8_linear requires SM70 (Volta); got SM{cap[0]}{cap[1]}"
        )
    return load_jit(
        "sm70_dsv41_mxfp8_linear",
        cuda_files=["sm70_dsv41_mxfp8_linear.cuh"],
        cuda_wrappers=[
            (f"linear{t}", f"sm70_dsv41_mxfp8::linear<{t}>")
            for t in range(1, _MAX_TILES + 1)
        ]
        + [("dequant", "sm70_dsv41_mxfp8::dequant")],
        extra_include_paths=[str(KERNEL_PATH / "csrc")],
        extra_cuda_cflags=["-O3"],
    )


def sm70_dsv41_mxfp8_gemv_enabled() -> bool:
    return bool(envs.SGLANG_DSV41_MXFP8_W8A16.get())


@cache_once
def _is_sm70() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 7


def _as_bytes(t: torch.Tensor) -> torch.Tensor:
    if t.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
        return t.view(torch.uint8)
    return t


def _cache_unused_bytes(device: torch.device) -> int:
    """Bytes the caching allocator holds but has not handed out (reserved minus
    allocated). ``torch.cuda.memory_reserved`` / ``memory_allocated`` flatten the
    whole stats dict in Python, ~170 us per pair on a 2017 server CPU, which added
    ~60 ms to a short eager Qwen3.8 prefill; the raw stats take ~11 us."""
    stats = torch._C._cuda_memoryStats(device.index)
    return (
        stats["reserved_bytes"]["all"]["current"]
        - stats["allocated_bytes"]["all"]["current"]
    )


def _dequant_fp16(
    weight: torch.Tensor,
    scales: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if weight.is_cuda:
        # Release cached blocks only when the driver is below the headroom and
        # the cache cannot hold the unpacked weight either: emptying it on every
        # prefill linear (a large KV pool keeps the driver below the headroom)
        # sends every later allocation back to cudaMalloc and made Qwen4 prefill
        # CPU-bound. Cheap check first: this runs before every eager prefill
        # linear (~350 in a short Qwen3.8 turn).
        device = weight.device
        free_b, _ = torch.cuda.mem_get_info(device)
        if free_b < _PREFILL_UNPACK_HEADROOM_B and _cache_unused_bytes(device) < (
            weight.shape[0] * weight.shape[1] * 2
        ):
            torch.cuda.empty_cache()
    if (
        out_dtype == torch.float16
        and weight.is_cuda
        and weight.shape[-1] % _K_GROUP == 0
        and scales.numel() == weight.numel() // _K_GROUP
        and scales.dtype in (torch.uint8, torch.float8_e8m0fnu)
        and _is_sm70()
    ):
        n, k = weight.shape
        out = torch.empty((n, k), dtype=torch.float16, device=weight.device)
        _module().dequant(
            out,
            _as_bytes(weight).contiguous(),
            _as_bytes(scales).reshape(n, k // _K_GROUP).contiguous(),
        )
        return out
    return dequant_mxfp8_ue8m0_to_fp16(
        weight, scales, (1, 32), out_dtype=out_dtype
    )


def small_m_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    num_warps: Optional[int] = None,
) -> torch.Tensor:
    """x [M, K] fp16 contiguous, 1 <= M <= MAX_M; weight [N, K] e4m3 or uint8;
    scales [N, K/32] UE8M0 bytes. ``num_warps`` overrides the table (tests, tuning)."""
    m, k = x.shape
    n = weight.shape[0]
    y = torch.empty((m, n), dtype=torch.float16, device=x.device)
    tiles = -(-m // _TILE_M)
    fn = getattr(_module(), f"linear{tiles}")
    fn(
        y,
        x,
        _as_bytes(weight).contiguous(),
        _as_bytes(scales).reshape(n, k // _K_GROUP).contiguous(),
        warps_for(n, k) if num_warps is None else num_warps,
    )
    return y


def sm70_dsv41_mxfp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``F.linear``-shaped MXFP8: y = x @ W.dequant.T + bias."""
    if isinstance(x, tuple):
        x = x[0]
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    m, k = int(x2.shape[0]), int(x2.shape[1])
    n = int(weight.shape[0])
    out_shape = orig_shape[:-1] + (n,)
    if m == 0:
        return x.new_empty(out_shape)

    # The kernel reads x with 16-byte loads; a misaligned view takes the
    # dequant + F.linear path instead of failing.
    use_kernel = (
        sm70_dsv41_mxfp8_gemv_enabled()
        and x2.dtype == torch.float16
        and m <= MAX_M
        and k % _K_GROUP == 0
        and int(weight.shape[1]) == k
        and int(scales.numel()) == n * (k // _K_GROUP)
        and x2.is_cuda
        and _is_sm70()
    )
    if use_kernel:
        x2 = x2.contiguous()
        use_kernel = x2.data_ptr() % 16 == 0
    if use_kernel:
        y = small_m_linear(x2, weight, scales)
        if bias is not None:
            y = y + bias.to(dtype=y.dtype)
        return y.view(out_shape)

    fp16_w = _dequant_fp16(weight, scales, x.dtype)
    # Pad M to a multiple of 32 so prefill chunks share F.linear tiles.
    mp = (m + 31) // 32 * 32
    if mp != m:
        x_pad = x2.new_zeros((mp, k))
        x_pad[:m].copy_(x2)
        y = F.linear(x_pad, fp16_w, bias)
        return y[:m].view(out_shape)
    return F.linear(x, fp16_w, bias)
