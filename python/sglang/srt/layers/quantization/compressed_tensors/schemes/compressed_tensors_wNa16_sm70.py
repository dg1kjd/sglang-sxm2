# SPDX-License-Identifier: Apache-2.0
"""compressed-tensors W4A16 dense linears on SM70 (V100).

Coverage: ``pack-quantized`` int4, symmetric, ``strategy: group`` with group size
128, no activation reordering, fp16 activations, per-rank N a multiple of 32.
Anything else raises at scheme construction instead of reaching the stock Marlin
kernels, which are empty SM80+ stubs on SM70 and return zeros.

At load time the checkpoint tensors (int32 ``weight_packed`` [N, K/8], code =
q + 8, and ``weight_scale`` [N, K/128]) are converted once into TurboMind's SM70
uint4 layout with zero point 8 (``uint4_prepare``) and the originals are freed.
``(q - 8) * s`` is exact in fp16 for bf16-derived scales in fp16's normal range (a
few tiny GDN scales round by up to 2 %, as on the stock path), so all three kernels
below multiply by the same fp16 weights; they differ only in summation order.

GEMM dispatch by M (tokens), chosen from microbenchmarks on the Sophon thinker's
TP4 shapes (see ``_SMALL_M_MAX`` / ``_DENSE_MIN_M``):

* M <= ``_SMALL_M_MAX``: ``sm70_w4a16.small_m_linear`` (JIT, mma.m8n8k4 over the
  packed words). Decode and DFlash verify batches; TurboMind's GEMM and
  marlin_v100 are tile/launch bound there.
* ``_DENSE_MIN_M`` <= M: TurboMind dequantize into a per-device fp16 workspace
  allocated at load time, then cuBLAS. Prefill.
* otherwise: TurboMind ``awq_gemm_out``.

The dispatch depends on shapes only (no host sync, no allocation besides the
output), so it is CUDA-graph safe. The dense workspace is shared by all layers on
a device and assumes no two W4A16 linears with M >= ``_DENSE_MIN_M`` run
concurrently on different streams.
"""

from __future__ import annotations

import logging
import weakref
from functools import lru_cache
from typing import Callable, Optional

import torch
from compressed_tensors.quantization import ActivationOrdering

from sglang.srt.layers.parameter import BasevLLMParameter
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import (
    CompressedTensorsWNA16,
)
from sglang.srt.layers.quantization.utils import replace_parameter

logger = logging.getLogger(__name__)

__all__ = ["SM70CompressedTensorsWNA16", "sm70_wna16_backend_available"]

_GROUP_SIZE = 128
_TILE_N = 32  # TurboMind's SM70 column tile; the small-M kernel needs N % 32 == 0.

# Dispatch thresholds (see module docstring and the progress notes).
_SMALL_M_MAX = 32
_DENSE_MIN_M = 384


@lru_cache(maxsize=1)
def sm70_wna16_backend_available() -> bool:
    """True on SM70 when the prebuilt TurboMind SM70 ops (with uint4) load."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        return False
    from sglang.srt.hardware_backend.gpu.quantization.awq_kernels import (
        _load_sm70_turbomind_awq_ops,
    )

    if not _load_sm70_turbomind_awq_ops():
        return False
    ops = torch.ops.sglang_sm70_turbomind
    return all(
        hasattr(ops, name)
        for name in ("uint4_prepare", "awq_gemm_out", "awq_dequantize_out")
    )


class _DenseWorkspace:
    """fp16 scratch for dequantize + cuBLAS, shared by all layers on a device."""

    def __init__(self) -> None:
        self.buf: Optional[torch.Tensor] = None

    def reserve(self, numel: int, device: torch.device) -> None:
        if self.buf is None or self.buf.numel() < numel:
            self.buf = None
            self.buf = torch.empty(numel, dtype=torch.float16, device=device)

    def view(self, k: int, n: int) -> torch.Tensor:
        return self.buf[: k * n].view(k, n)


_DENSE_WORKSPACES: weakref.WeakValueDictionary[int, _DenseWorkspace] = (
    weakref.WeakValueDictionary()
)
_LAYOUT_CHECKED = False


def _load_weight_shape(param: torch.Tensor, loaded_weight: torch.Tensor, *_) -> None:
    if loaded_weight.dtype.is_floating_point or loaded_weight.shape != param.shape:
        raise ValueError(
            f"weight_shape must be an integer [2] tensor, got {loaded_weight.dtype} "
            f"{tuple(loaded_weight.shape)}"
        )
    param.data.copy_(loaded_weight)


def _dense_rows(x: torch.Tensor) -> torch.Tensor:
    """x as a contiguous, 16-byte aligned tensor: the small-M kernel and TurboMind's
    GEMM load x in 16-byte vectors (a misaligned view faults in TurboMind)."""
    if x.is_contiguous() and x.data_ptr() % 16 == 0:
        return x
    return x.clone(memory_format=torch.contiguous_format)


def _dense_workspace(device: torch.device) -> _DenseWorkspace:
    index = device.index if device.index is not None else torch.cuda.current_device()
    ws = _DENSE_WORKSPACES.get(index)
    if ws is None:
        ws = _DenseWorkspace()
        _DENSE_WORKSPACES[index] = ws
    return ws


def ct_int4_to_turbomind(
    packed: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """compressed-tensors int4 (int32 [N, K/8], nibble i of word w = K index 8w + i,
    code = q + 8; fp16 scales [N, K/128]) -> TurboMind SM70 uint4 with zero point 8:
    (weight int32 [K, N/8], scales int32 [K/128, N], k_ld, q_ld)."""
    n, k = packed.shape[0], packed.shape[1] * 8
    # Little-endian: byte j of a word holds nibbles 2j (low) and 2j + 1 (high).
    b = packed.contiguous().view(torch.uint8)  # [N, K/2]
    codes = torch.stack((b & 0xF, b >> 4), dim=-1).reshape(n, k)
    codes_kn = codes.t().contiguous()
    del b, codes
    s = scale.t().contiguous().to(torch.float16)  # [K/128, N]
    weight, scales, meta = torch.ops.sglang_sm70_turbomind.uint4_prepare(
        codes_kn, s, torch.full_like(s, 8.0), _GROUP_SIZE, False
    )
    return weight, scales, int(meta[0].item()), int(meta[1].item())


class SM70CompressedTensorsWNA16(CompressedTensorsWNA16):
    """CompressedTensorsWNA16 on SM70: TurboMind layout + M-dependent dispatch."""

    def __init__(
        self,
        strategy: str,
        num_bits: int,
        group_size: Optional[int] = None,
        symmetric: Optional[bool] = True,
        actorder: Optional[ActivationOrdering] = None,
    ):
        super().__init__(strategy, num_bits, group_size, symmetric, actorder)
        problems = []
        if num_bits != 4:
            problems.append(f"num_bits={num_bits} (only 4)")
        if strategy != "group" or self.group_size != _GROUP_SIZE:
            problems.append(
                f"strategy={strategy}, group_size={group_size} "
                f"(only group quantization with group_size={_GROUP_SIZE})"
            )
        if not symmetric:
            problems.append("asymmetric weights / zero points (only symmetric)")
        if actorder not in (None, False):
            problems.append(f"actorder={actorder} (no activation reordering)")
        if problems:
            raise NotImplementedError(
                "compressed-tensors WNA16 on SM70 (V100) supports int4 symmetric "
                f"group-{_GROUP_SIZE} weights without actorder only; this checkpoint "
                "has " + "; ".join(problems) + ". The stock Marlin kernels are SM80+ "
                "only and would return zeros on this GPU."
            )

    @classmethod
    def get_min_capability(cls) -> int:
        return 70 if sm70_wna16_backend_available() else 80

    def create_weights(
        self,
        layer: torch.nn.Module,
        output_size: int,
        input_size: int,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ):
        n = sum(output_partition_sizes)
        if params_dtype != torch.float16:
            raise NotImplementedError(
                f"compressed-tensors WNA16 on SM70 needs float16 activations, got "
                f"{params_dtype}; run with --dtype float16."
            )
        if n % _TILE_N or input_size_per_partition % _GROUP_SIZE:
            raise NotImplementedError(
                "compressed-tensors WNA16 on SM70 needs per-rank N % 32 == 0 and "
                f"K % 128 == 0, got N={n}, K={input_size_per_partition} "
                f"(partitions {output_partition_sizes}); try another tensor "
                "parallel size."
            )
        super().create_weights(
            layer,
            output_size,
            input_size,
            output_partition_sizes,
            input_size_per_partition,
            params_dtype,
            weight_loader,
            **kwargs,
        )
        # compressed-tensors writes weight_shape as int32, which the linear
        # loaders' copy_with_check refuses to widen into the int64 parameter.
        # Nothing reads it, so take any integer copy as is.
        layer.register_parameter(
            "weight_shape",
            BasevLLMParameter(
                data=torch.empty(2, dtype=torch.int64), weight_loader=_load_weight_shape
            ),
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from sglang.kernels.ops.gemm import sm70_w4a16

        if not sm70_wna16_backend_available():  # also loads the TurboMind ops
            raise RuntimeError(
                "compressed-tensors WNA16 on SM70 needs the prebuilt TurboMind SM70 "
                "ops (_sm70_turbomind_v100.so with uint4_prepare)."
            )
        layer.wna16_repacked = True
        packed = layer.weight_packed.data
        n, k = packed.shape[0], packed.shape[1] * 8
        weight, scales, k_ld, q_ld = ct_int4_to_turbomind(
            packed, layer.weight_scale.data
        )
        layer.sm70_w4a16_weight = weight
        layer.sm70_w4a16_scales = scales
        layer.sm70_w4a16_ld = (k_ld, q_ld)
        layer.sm70_w4a16_nk = (n, k)
        # The packed copy serves every M; free the checkpoint tensors.
        device = packed.device
        for name, dtype in (("weight_packed", torch.int32), ("weight_scale", torch.float16)):
            replace_parameter(
                layer,
                name,
                torch.nn.Parameter(
                    torch.empty(0, dtype=dtype, device=device), requires_grad=False
                ),
            )
        ws = _dense_workspace(device)
        ws.reserve(k * n, device)
        layer.sm70_w4a16_dense = ws
        # Compile the small-M kernels now, not during CUDA graph capture.
        sm70_w4a16.prepare(n, k)
        global _LAYOUT_CHECKED
        if not _LAYOUT_CHECKED:
            _check_layout(weight, scales, n, k, k_ld, q_ld)
            _LAYOUT_CHECKED = True

    def apply_weights(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor]
    ) -> torch.Tensor:
        from sglang.kernels.ops.gemm import sm70_w4a16

        n, k = layer.sm70_w4a16_nk
        x2 = x.reshape(-1, k)
        m = x2.shape[0]
        if m == 0:
            out = x2.new_empty((0, n))
        elif m <= _SMALL_M_MAX:
            out = sm70_w4a16.small_m_linear(
                _dense_rows(x2), layer.sm70_w4a16_weight, layer.sm70_w4a16_scales
            )
        elif m >= _DENSE_MIN_M:
            dense = layer.sm70_w4a16_dense.view(k, n)
            torch.ops.sglang_sm70_turbomind.awq_dequantize_out(
                dense, layer.sm70_w4a16_weight, layer.sm70_w4a16_scales, _GROUP_SIZE
            )
            out = torch.mm(x2, dense)
        else:
            out = x2.new_empty((m, n))
            k_ld, q_ld = layer.sm70_w4a16_ld
            torch.ops.sglang_sm70_turbomind.awq_gemm_out(
                out,
                _dense_rows(x2),
                layer.sm70_w4a16_weight,
                layer.sm70_w4a16_scales,
                _GROUP_SIZE,
                k_ld,
                q_ld,
                False,
            )
        if bias is not None:
            out.add_(bias)
        return out.view(*x.shape[:-1], n)


def _check_layout(
    weight: torch.Tensor, scales: torch.Tensor, n: int, k: int, k_ld: int, q_ld: int
) -> None:
    """The small-M kernel reads TurboMind's packed layout directly; make sure the
    loaded .so still produces it (one 8-row product against TurboMind's GEMM)."""
    from sglang.kernels.ops.gemm import sm70_w4a16

    gen = torch.Generator(device=weight.device).manual_seed(0)
    x = torch.randn(8, k, generator=gen, device=weight.device).half()
    ours = sm70_w4a16.small_m_linear(x, weight, scales).float()
    ref = torch.empty(8, n, dtype=torch.float16, device=weight.device)
    torch.ops.sglang_sm70_turbomind.awq_gemm_out(
        ref, x, weight, scales, _GROUP_SIZE, k_ld, q_ld, False
    )
    ref = ref.float()
    err = ((ours - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item()
    if not err < 1e-2:
        raise RuntimeError(
            "SM70 W4A16: the small-M kernel disagrees with TurboMind's GEMM on the "
            f"packed weight layout (relative error {err:.3g}); the prebuilt "
            "_sm70_turbomind_v100.so layout changed."
        )
