"""QSA sparse chunk-prefill on Volta for 4 query heads per KV head (Qwen4 at TP 4).

Coverage: SM70 only; q ``[rows, 4, 256]`` fp16; fp16 KV pool ``[slots, 1, 256]``;
one request per call (``req_indices`` and ``seq_lens`` hold one entry); int32
logical ``indices [rows, topk]`` of any width. Other head groups and the E5M2 byte
cache use ``sm70_cuda_qsa_prefill`` (srt/layers/attention/tilelang_fa_v100).

Same per-row contract as that per-query kernel: row ``i`` sits at position
``seq_len - rows + i``, reads entries ``[0, min(topk, visible))`` of its index row
and counts an entry ``e`` when ``0 <= e < visible`` and its token slot is
non-negative (``visible = min(seq_len, position + 1)``). The output differs from
the per-query kernel in rounding only: the 16 rows that share ``position // 16``
are computed together on tensor cores over the union of their selections, in
ascending position order. The result is the same on every run, and the same for a
row whether its chunk was split or not, as long as the split leaves its 16-row
group in one call. Index rows whose counted entries are strictly ascending (what
``ordered_topk`` plus block expansion gives) take that path; a group with any
other row runs each row's entries in row order instead (same contract, slower).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_LOG2E = 1.0 / math.log(2.0)


@cache_once
def _module() -> Module:
    return load_jit(
        "sm70_qsa_grouped_prefill",
        cuda_files=["attention/sm70_qsa_grouped_prefill.cuh"],
        cuda_wrappers=[("run", "Sm70QsaGroupedPrefill::run")],
        extra_cuda_cflags=["-O3"],
    )


def sm70_qsa_grouped_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    softmax_scale: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sparse attention of one request's chunk rows over the fp16 KV pool.

    ``req_to_token``, ``req_indices``, ``indices`` and ``seq_lens`` are int32;
    ``req_indices`` and ``seq_lens`` have one element. Returns ``out``
    (``[rows, 4, 256]`` fp16).
    """
    if out is None:
        out = torch.empty_like(q)
    # One flag per 16-row group (rows starting anywhere touch ceil(rows / 16) + 1).
    flags = torch.empty((q.shape[0] + 15) // 16 + 1, dtype=torch.int32, device=q.device)
    _module().run(
        q,
        k_cache,
        v_cache,
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        out,
        flags,
        softmax_scale * _LOG2E,
    )
    return out
