"""QSA sparse chunk-prefill test cases and a float64 reference.

The contract is the one of ``qsa_prefill_kernel`` (sm70_longctx_decode.cu) and
``sm70_qsa_grouped_prefill``: one request, query row ``i`` sits at position
``seq_len - rows + i`` and sees ``visible = min(seq_len, position + 1)`` tokens; it
reads entries ``[0, min(topk, visible))`` of its index row and counts an entry ``e``
when ``0 <= e < visible`` and ``req_to_token[req, e] >= 0``. Repeated entries count
again. A row with no counted entry is zero.
"""

from __future__ import annotations

import torch

DIM = 256
HEADS = 4  # query heads per KV head (Qwen4-35B-A3B at TP 4)
SCALE = DIM**-0.5
REQ = 1  # the request row of req_to_token the cases use (row 0 stays unused)


def make_case(
    prefix: int,
    rows: int,
    topk: int,
    *,
    seed: int,
    shared: float = 0.9,
    holes: int = 0,
    future: int = 0,
    missing_slots: int = 0,
    tail_garbage: bool = True,
) -> dict:
    """A chunk of ``rows`` queries after ``prefix`` earlier tokens.

    Each row selects blocks of 4 positions (QSA's compressed blocks), a fraction
    ``shared`` of them common to the rows of its 16-position group, plus its 3 most
    recent positions, ascending, then -1 padding. ``holes`` puts -1 at every
    ``holes``-th entry, ``future`` puts a position past the row's own (never
    counted; half of them the next one or two) at every ``future``-th entry, ``missing_slots`` maps every
    ``missing_slots``-th position to slot -1, and ``tail_garbage`` fills the entries
    past the row's own width with valid positions (never counted either).
    """
    gen = torch.Generator().manual_seed(seed)
    seq_len = prefix + rows
    pool = seq_len + 64
    req_to_token = torch.full((2, seq_len + 32), -1, dtype=torch.int32)
    req_to_token[REQ, :seq_len] = torch.randperm(pool, generator=gen)[:seq_len].int()
    if missing_slots:
        req_to_token[REQ, 5:seq_len:missing_slots] = -1
    indices = torch.full((rows, topk), -1, dtype=torch.int32)
    group_blocks: dict[int, torch.Tensor] = {}
    for i in range(rows):
        pos = prefix + i
        visible = pos + 1
        width = min(topk, visible)
        blocks = visible // 4
        tail = torch.arange(max(0, visible - 3), visible)
        budget = max(0, (width - tail.numel()) // 4)
        if budget >= blocks:
            sel = torch.arange(visible)
        else:
            base = group_blocks.get(pos // 16)
            if base is None:
                base = torch.randperm(blocks, generator=gen)
                group_blocks[pos // 16] = base
            common = base[: int(budget * shared)]
            taken = torch.zeros(blocks, dtype=torch.bool)
            taken[common] = True
            own = torch.randperm(blocks, generator=gen)
            own = own[~taken[own]][: budget - common.numel()]
            chosen = torch.cat([common, own]).sort().values
            sel = (chosen[:, None] * 4 + torch.arange(4)).flatten()
            sel = torch.unique(torch.cat([sel[sel < visible], tail]))
        sel = sel[:width].int()
        if holes and sel.numel() > holes:
            sel[holes - 1 :: holes] = -1
        if future and pos + 1 < seq_len and sel.numel() > future:
            n = sel[future - 1 :: future].numel()
            # Half right after the row's own position (an off-by-one mask counts
            # them), half anywhere later in the chunk.
            near = pos + 1 + torch.arange(n) % 2
            far = torch.randint(pos + 1, seq_len, (n,), generator=gen)
            sel[future - 1 :: future] = (
                torch.where(torch.arange(n) % 4 < 2, near, far)
                .clamp(max=seq_len - 1)
                .int()
            )
        indices[i, : sel.numel()] = sel
        if tail_garbage and width < topk:
            indices[i, width:] = torch.randint(
                0, seq_len, (topk - width,), generator=gen
            ).int()
    return dict(
        q=torch.randn(rows, HEADS, DIM, generator=gen).half().cuda(),
        k=torch.randn(pool, 1, DIM, generator=gen).half().cuda(),
        v=torch.randn(pool, 1, DIM, generator=gen).half().cuda(),
        req_to_token=req_to_token.cuda(),
        req_indices=torch.tensor([REQ], dtype=torch.int32).cuda(),
        indices=indices.cuda(),
        seq_lens=torch.tensor([seq_len], dtype=torch.int32).cuda(),
    )


def chunk_of(case: dict, begin: int, end: int) -> dict:
    """Rows [begin, end) of a case as their own call (seq_len ends at row end)."""
    rows = case["q"].shape[0]
    seq_len = int(case["seq_lens"][0])
    out = dict(case)
    out["q"] = case["q"][begin:end].contiguous()
    out["indices"] = case["indices"][begin:end].contiguous()
    out["seq_lens"] = torch.tensor(
        [seq_len - rows + end], dtype=torch.int32, device=case["q"].device
    )
    return out


def counted_entries(case: dict, row: int) -> torch.Tensor:
    """Token slots a row attends to, in row order (repeats kept)."""
    rows = case["q"].shape[0]
    seq_len = int(case["seq_lens"][0])
    topk = case["indices"].shape[1]
    visible = min(seq_len, seq_len - rows + row + 1)
    width = min(topk, max(0, visible))
    entries = case["indices"][row, :width].long()
    entries = entries[(entries >= 0) & (entries < visible)]
    req = int(case["req_indices"][0])
    slots = case["req_to_token"][req, entries].long()
    return slots[slots >= 0]


def reference(case: dict, scale: float = SCALE) -> torch.Tensor:
    """float64 softmax attention of every row over exactly its counted entries."""
    q = case["q"].double()
    k = case["k"][:, 0].double()
    v = case["v"][:, 0].double()
    out = torch.zeros(q.shape, dtype=torch.float64, device=q.device)
    for row in range(q.shape[0]):
        slots = counted_entries(case, row)
        if slots.numel() == 0:
            continue
        scores = q[row] @ k[slots].T * scale
        out[row] = scores.softmax(-1) @ v[slots]
    return out


def run_grouped(case: dict, scale: float = SCALE, op=None) -> torch.Tensor:
    if op is None:
        from sglang.kernels.ops.attention.sm70_qsa_grouped_prefill import (
            sm70_qsa_grouped_prefill as op,
        )

    return op(
        case["q"],
        case["k"],
        case["v"],
        case["req_to_token"],
        case["req_indices"],
        case["indices"],
        case["seq_lens"],
        scale,
    )


def run_per_query(case: dict, scale: float = SCALE) -> torch.Tensor:
    from sglang.srt.layers.attention.tilelang_fa_v100._decode_cuda import (
        sm70_cuda_qsa_prefill,
    )

    return sm70_cuda_qsa_prefill(
        case["q"],
        case["k"],
        case["v"],
        case["req_to_token"],
        case["req_indices"],
        case["indices"],
        case["seq_lens"],
        scale,
    )


def errors(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    """Max abs error, and max abs error over the largest reference magnitude."""
    err = (actual.double() - expected).abs().max().item()
    return err, err / max(expected.abs().max().item(), 1e-30)
