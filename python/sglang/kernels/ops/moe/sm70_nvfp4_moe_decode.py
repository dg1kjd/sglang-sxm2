"""Small-batch Qwen3.8 / Qwen4 NVFP4 MoE decode specialized for SM70."""

from __future__ import annotations

import logging
import os
from typing import NamedTuple

import torch

from sglang.kernels.sm70_paths import sm70_csrc, sm70_load_inline
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# The .cu lives in the shared JIT csrc tree, not beside this wrapper: the
# wrapper moved to kernels/ops/moe/ while the sources moved to
# kernels/jit/csrc/ (RFC #29630).
_SRC_PATH = sm70_csrc("sm70_nvfp4_moe_decode.cu")
_EXT = None
_LOAD_ATTEMPTED = False


class _DecodeShape(NamedTuple):
    top_k: int
    intermediate: int
    split_k: int
    down_split_k: int


# Keyed by hidden size; must match the Qwen38Tp4 / Qwen4Tp4 structs in the .cu.
_DECODE_SHAPES = {
    2560: _DecodeShape(top_k=10, intermediate=160, split_k=40, down_split_k=5),
    2048: _DecodeShape(top_k=8, intermediate=128, split_k=32, down_split_k=4),
}


def sm70_nvfp4_moe_decode_enabled() -> bool:
    return os.environ.get("SGLANG_V100_NVFP4_MOE_DECODE", "1") == "1"


def sm70_nvfp4_moe_decode_available() -> bool:
    if not sm70_nvfp4_moe_decode_enabled() or not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.get_device_capability() == (7, 0)
    except (AssertionError, RuntimeError):
        return False


def _load_sm70_nvfp4_moe_decode_ops():
    global _EXT, _LOAD_ATTEMPTED
    if _EXT is not None:
        return _EXT
    if _LOAD_ATTEMPTED:
        return None
    _LOAD_ATTEMPTED = True
    if not _SRC_PATH.is_file():
        logger.warning("SM70 NVFP4 MoE decode source not found: %s", _SRC_PATH)
        return None

    try:
        _EXT = sm70_load_inline(
            "sglang_sm70_nvfp4_moe_v100",
            envs.SGLANG_V100_NVFP4_MOE_BUILD_DIR.get(),
            _SRC_PATH.read_text(),
            ["-O3", "--use_fast_math"],
        )
    except Exception:  # pragma: no cover - build failures are environment-specific
        logger.exception("SM70 NVFP4 MoE decode extension failed to build")
        return None
    logger.info_once("SM70 (V100): small-batch NVFP4 MoE decode kernel loaded.")
    return _EXT


def sm70_nvfp4_moe_decode(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_scales: torch.Tensor,
    w13_global: torch.Tensor,
    w2_global: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Run one of the exact TP4 M<=16 decode shapes: Qwen3.8 (H=2560, I=160,
    512 experts, top-10) or Qwen4-35B-A3B (H=2048, I=128, 256 experts, top-8)."""
    ext = _load_sm70_nvfp4_moe_decode_ops()
    if ext is None:
        raise RuntimeError("SM70 NVFP4 MoE decode extension is unavailable")
    shape = _DECODE_SHAPES[hidden_states.shape[1]]
    batch_size = hidden_states.shape[0]
    num_routes = batch_size * shape.top_k
    gate_up = 2 * shape.intermediate
    device = hidden_states.device
    # Must match vector_ok in decode(): the two-kernel path needs 16-byte operands
    # (w2_scales 8) and only per-route pre-activations; the fallback needs full scratch.
    aligned = all(
        t.data_ptr() % 16 == 0 for t in (hidden_states, w13, w2, w13_scales)
    ) and (w2_scales.data_ptr() % 8 == 0)
    if aligned:
        gate_up_partials = torch.empty(
            (num_routes, gate_up), dtype=torch.float32, device=device
        )
        activated = torch.empty((0,), dtype=torch.float16, device=device)
        # Rows > 4 run the expert-major path: per-route down products, folded
        # per token in a separate launch.
        down_partials = torch.empty(
            (num_routes, shape.down_split_k, hidden_states.shape[1])
            if batch_size > 4
            else (0,),
            dtype=torch.float32,
            device=device,
        )
    else:
        gate_up_partials = torch.empty(
            (shape.split_k, num_routes, gate_up), dtype=torch.float32, device=device
        )
        activated = torch.empty(
            (num_routes, shape.intermediate), dtype=torch.float16, device=device
        )
        down_partials = torch.empty(
            (num_routes, shape.down_split_k, hidden_states.shape[1]),
            dtype=torch.float32,
            device=device,
        )
    output = torch.empty_like(hidden_states)
    operands = (
        hidden_states,
        w13,
        w2,
        w13_scales,
        w2_scales,
        w13_global,
        w2_global,
        topk_ids,
        topk_weights,
        gate_up_partials,
        activated,
        down_partials,
        output,
    )
    if aligned:
        # Rows > 4: one 8-int32 work item row per route, written by gate_up.
        item_table = torch.empty(
            (num_routes if batch_size > 4 else 0, 8),
            dtype=torch.int32,
            device=device,
        )
        ext.decode(*operands, item_table)
    else:
        ext.decode_legacy(*operands)
    return output


def sm70_topk10_softmax(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Select and renormalize ten of 512 logits for up to four rows."""
    ext = _load_sm70_nvfp4_moe_decode_ops()
    if ext is None:
        raise RuntimeError("SM70 NVFP4 decode extension is unavailable")
    weights = torch.empty(
        (logits.shape[0], 10), dtype=torch.float32, device=logits.device
    )
    ids = torch.empty((logits.shape[0], 10), dtype=torch.int32, device=logits.device)
    ext.topk10_softmax(logits, weights, ids)
    return weights, ids
