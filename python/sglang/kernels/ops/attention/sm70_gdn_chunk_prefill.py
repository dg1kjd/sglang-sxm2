"""GDN (gated delta rule) chunked prefill on Volta tensor cores.

Coverage: SM70 only. K = V = 128, 64-token chunks. q, k ``[1, T, Hq, 128]`` fp16
(L2-normalized), v ``[1, T, Hv, 128]`` fp16 or the packed projection rows
``[T, 2*Hq*128 + Hv*128]`` (``packed_v``), chunk-local cumulative log-decay
``g_cumsum`` and ``beta`` ``[1, T, Hv]`` fp32, ``Hv % Hq == 0``. State pool
``[slots, Hv, 128, 128]`` fp16 or fp32 whose slots may be strided (each slot's
rows contiguous). Variable-length batches up to 65535 sequences; ``state_indices``,
``cu_seqlens``, ``chunk_indices`` and ``chunk_offsets`` are int32 and must come
from one ``cu_seqlens`` (``prepare_chunk_indices`` / ``prepare_chunk_offsets``,
chunk 64); the kernels cannot check their values without a device sync. The pool
slot of a new request must hold zeros (no ``has_initial_state`` flag). Rejects
other head sizes, bf16 and non-contiguous inputs.

Contract (the one of the TileLang pair ``_kkt_inverse_kernel`` +
``_chunk_forward_kernel`` in ``gdn_chunked_tilelang.py``): writes ``output``
``[1, T, Hv, 128]`` fp16, the final state into each sequence's pool slot in the
pool dtype, and the fp16 state at the start of every chunk into
``checkpoints[0, chunk_offsets[s] + j]`` (``[1, chunks, Hv, 128, 128]``; the hybrid
prefix cache reads it). Sequences with slot < 0 get zero output and leave the
pool alone.

Three kernels (structure ported from haohervchb/sglang-V100): (1) per chunk the
64x64 triangular inverse, decayed and beta-scaled; (2) the sequential
chunk-to-chunk state pass, ``v_new = A (V - exp(g) K H^T)``; (3) the output from
the stored chunk-start states. The arithmetic follows the TileLang pair step by
step (same fp16 roundings, MMA k-order and exp2f forms). Deterministic and
batch-invariant (no atomics, every CTA works on one sequence).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

from sglang.kernels.sm70_paths import sm70_csrc, sm70_load_inline
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_SRC_PATH = sm70_csrc("sm70_gdn_chunk_prefill.cu")
# No fused multiply-add contraction: the kernels spell out the ones they use.
CUDA_CFLAGS = ("-O3", "--fmad=false")
_EXT = None

CHUNK = 64
DIM = 128


def load_extension(
    source: str | None = None, name: str = "sglang_sm70_gdn_chunk_prefill"
):
    """Build (or load the cached build of) the CUDA source. ``source`` and ``name``
    let tests build modified copies into their own build directories."""
    global _EXT
    if source is None:
        if _EXT is None:
            _EXT = sm70_load_inline(
                name,
                envs.SGLANG_SM70_GDN_CHUNK_BUILD_DIR.get(),
                _SRC_PATH.read_text(),
                CUDA_CFLAGS,
            )
            logger.info("SM70 (V100): GDN chunked prefill (HMMA) kernels loaded.")
        return _EXT
    return sm70_load_inline(
        name, envs.SGLANG_SM70_GDN_CHUNK_BUILD_DIR.get(), source, CUDA_CFLAGS
    )


@dataclass
class Workspace:
    """Per-call intermediates: the decayed inverse ``[1, T, Hv, 64]`` and v_new
    ``[1, T, Hv, 128]``, fp16."""

    a: torch.Tensor
    v_new: torch.Tensor


def allocate_workspace(tokens: int, value_heads: int, device) -> Workspace:
    return Workspace(
        a=torch.empty(
            (1, tokens, value_heads, CHUNK), dtype=torch.float16, device=device
        ),
        v_new=torch.empty(
            (1, tokens, value_heads, DIM), dtype=torch.float16, device=device
        ),
    )


def sm70_gdn_chunk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_cumsum: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    chunk_offsets: torch.Tensor,
    output: torch.Tensor,
    checkpoints: torch.Tensor,
    packed_v: bool = False,
    workspace: Workspace | None = None,
    stages: int = 7,
    ext=None,
) -> None:
    """Run the chunked GDN forward in place (see the module docstring).

    ``checkpoints`` is required even when the caller does not keep them: kernel 3
    reads the chunk-start states from it. ``stages`` (bit 0/1/2 = kernel 1/2/3) and
    ``ext`` (a test build) are for benchmarks and tests.
    """
    if workspace is None:
        workspace = allocate_workspace(q.shape[1], g_cumsum.shape[2], q.device)
    (ext or load_extension()).run(
        q,
        k,
        v,
        g_cumsum,
        beta,
        state,
        state_indices,
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        workspace.a,
        workspace.v_new,
        checkpoints,
        output,
        float(scale),
        bool(packed_v),
        int(stages),
    )
