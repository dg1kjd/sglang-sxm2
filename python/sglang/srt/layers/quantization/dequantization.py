"""
Utilities to manage the dequantization of weights.
"""

from typing import Callable, Iterable, Optional, Tuple

import torch

from sglang.srt.layers.quantization.fp8_utils import (
    block_quant_dequant,
    inverse_transform_scale_ue8m0,
)
from sglang.srt.layers.quantization.kvfp4_tensor import E2M1_VALUES
from sglang.srt.layers.quantization.marlin_utils_fp8 import dequant_mxfp8_ue8m0_to_fp16
from sglang.srt.layers.utils.common import set_weight_attrs

NVFP4_BLOCK_SIZE = 16
_FP4_E2M1_LUT = torch.tensor(E2M1_VALUES, dtype=torch.float32)


def copy_missing_attrs(old: torch.Tensor, new: torch.Tensor) -> None:
    """Copies any attrs present in `old` but not in `new` to `new`"""
    new_attrs = set(dir(new))
    attrs_to_set = {}
    for attr in dir(old):
        if attr not in new_attrs:
            attrs_to_set[attr] = getattr(old, attr)
    set_weight_attrs(new, attrs_to_set)


def dequantize_fp8(
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    block_size: list[int],
    format_ue8m0: bool = False,
) -> torch.Tensor:
    """
    Dequantizes `w_q` to bfloat16.
    """
    if format_ue8m0:
        # TODO this is only needed for Blackwell
        w_s = inverse_transform_scale_ue8m0(w_s, mn=w_q.shape[-2])

    w_dequant = block_quant_dequant(
        w_q,
        w_s,
        block_size=block_size,
        dtype=torch.bfloat16,
    )

    return w_dequant


def dequantize_nvfp4(
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    w_s2: Optional[torch.Tensor],
    out_dtype: torch.dtype = torch.bfloat16,
    high_nibble_first: bool = False,
) -> torch.Tensor:
    """NVFP4 -> ``out_dtype``. ``w_q``: uint8 [..., out, in/2] packed e2m1
    (low nibble = even idx unless ``high_nibble_first``). ``w_s``: fp8 e4m3
    [..., out, in/16] per-block.
    ``w_s2``: optional fp32 per-tensor scalar that multiplies the per-block
    scale (ModelOpt / AMD Quark NVFP4)."""
    device = w_q.device
    *batch, out_dim, half_in = w_q.shape
    in_dim = half_in * 2

    low = (w_q & 0xF).to(torch.int64)
    high = (w_q >> 4).to(torch.int64)
    first, second = (high, low) if high_nibble_first else (low, high)
    lut = _FP4_E2M1_LUT.to(device=device, dtype=torch.float32)
    deq = torch.empty(*batch, out_dim, in_dim, dtype=torch.float32, device=device)
    deq[..., 0::2] = lut[first]
    deq[..., 1::2] = lut[second]

    scale = w_s.to(torch.float32)
    if w_s2 is not None:
        scale = scale * w_s2.to(torch.float32)
    scale = scale.repeat_interleave(NVFP4_BLOCK_SIZE, dim=-1)
    return (deq * scale).to(out_dtype)


# ModelOpt exports the UE8M0 scales of an MXFP8 weight under either name.
_BLOCK_SCALED_PARTS = {
    "weight": "weight",
    "weight_scale": "weight_scale",
    "weight_scale_inv": "weight_scale",
    "weight_scale_2": "weight_scale_2",
}


def decode_block_scaled_linears(
    weights: Iterable[Tuple[str, torch.Tensor]],
    dense_dtype: Callable[[str], Optional[torch.dtype]],
) -> Iterable[Tuple[str, torch.Tensor]]:
    """Decode the MXFP8 and NVFP4 linears that a model holds as dense weights.

    ``dense_dtype(module)`` is the dtype of the dense weight that ``module``'s
    tensors go to, or None to pass them on as they are. MXFP8 is an E4M3 weight
    with UE8M0 scales per 32 (``weight_scale`` or ``weight_scale_inv``); NVFP4
    is packed E2M1 with E4M3 scales per 16 and one ``weight_scale_2``. The parts
    may come in any order.
    """
    pending: dict[str, dict[str, torch.Tensor]] = {}
    for name, tensor in weights:
        module, _, part = name.rpartition(".")
        part = _BLOCK_SCALED_PARTS.get(part)
        dtype = dense_dtype(module) if part is not None else None
        if dtype is None or (
            part == "weight" and tensor.dtype not in (torch.float8_e4m3fn, torch.uint8)
        ):
            yield name, tensor
            continue
        parts = pending.setdefault(module, {})
        parts[part] = tensor
        if "weight" not in parts or "weight_scale" not in parts:
            continue
        # fp16 holds the products (weights are far from its range); other dense
        # dtypes get fp32 values and round in the parameter's own copy.
        out_dtype = torch.float16 if dtype == torch.float16 else torch.float32
        if parts["weight"].dtype == torch.float8_e4m3fn:
            dense = dequant_mxfp8_ue8m0_to_fp16(
                parts["weight"], parts["weight_scale"], (1, 32), out_dtype
            )
        elif "weight_scale_2" in parts:
            dense = dequantize_nvfp4(
                parts["weight"],
                parts["weight_scale"],
                parts["weight_scale_2"],
                out_dtype=out_dtype,
            )
        else:
            continue
        del pending[module]
        yield f"{module}.weight", dense
    if pending:
        raise ValueError(
            "incomplete quantized weights in the checkpoint: "
            + ", ".join(f"{m} has only {sorted(p)}" for m, p in pending.items())
        )
