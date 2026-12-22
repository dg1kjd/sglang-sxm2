"""SM70 GDN chunked prefill on HMMA (sm70_gdn_chunk_prefill) against the TileLang pair.

The port follows the TileLang kernels' arithmetic step by step, so most checks are
bitwise against the frozen TileLang copy
(``sglang.test.kernels.gdn_chunk_tilelang_frozen``) or against the port itself
(checkpoints, resume, determinism, batch invariance). The float64 reference bounds
the absolute error. Each ``check_*`` takes an optional test build of the extension,
so the mutation runner
(test/manual/kernels/attention/mutate_sm70_gdn_chunk_prefill.py) reuses them.

Not registered for GPU CI (V100 worktree only).
"""

from __future__ import annotations

import dataclasses
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(
    est_time=240,
    stage="base-b-kernel-unit",
    runner_config="1-gpu-large",
    disabled="SM70 V100 worktree only; do not register GPU CI",
)


def _sm70() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 0)


def _g():
    from sglang.test.kernels import gdn_chunk_prefill

    return gdn_chunk_prefill


_BITS = {torch.float16: torch.int16, torch.bfloat16: torch.int16, torch.float32: torch.int32}


def _same(a: torch.Tensor, b: torch.Tensor, what: str) -> None:
    """Raw bits equal (torch.equal would let -0.0 match +0.0)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        raise AssertionError(f"{what}: {a.dtype}{tuple(a.shape)} vs {b.dtype}{tuple(b.shape)}")
    bits = _BITS.get(a.dtype)
    ra, rb = (a, b) if bits is None else (a.contiguous().view(bits), b.contiguous().view(bits))
    if not torch.equal(ra, rb):
        diff = (a.float() - b.float()).abs()
        diff = diff[torch.isfinite(diff)]
        raise AssertionError(
            f"{what}: {int((a != b).sum())} of {a.numel()} differ, "
            f"max {diff.max().item() if diff.numel() else float('nan'):.3g}"
        )


def _slice_case(case, length: int):
    """The first ``length`` tokens of a one-sequence case, same pool."""
    return dataclasses.replace(
        case,
        lengths=[length],
        mixed_qkv=case.mixed_qkv[:length].contiguous(),
        gate_a=case.gate_a[:length].contiguous(),
        gate_b=case.gate_b[:length].contiguous(),
        cu_seqlens=torch.tensor([0, length], dtype=torch.int32, device="cuda"),
    )


def _tail_case(case, start: int):
    """Tokens ``start..`` of a one-sequence case, same pool."""
    length = case.tokens - start
    return dataclasses.replace(
        case,
        lengths=[length],
        mixed_qkv=case.mixed_qkv[start:].contiguous(),
        gate_a=case.gate_a[start:].contiguous(),
        gate_b=case.gate_b[start:].contiguous(),
        cu_seqlens=torch.tensor([0, length], dtype=torch.int32, device="cuda"),
    )


# Cases for the bitwise comparison with TileLang: tails 1 and 63 tokens past a chunk,
# varlen with short and long sequences, Qwen4 (Hv 8) and Qwen3.8 (Hv 12) TP4 heads.
TILELANG_CASES = [
    dict(lengths=[64], value_heads=8, state_dtype=torch.float16, initial="random"),
    dict(lengths=[65], value_heads=8, state_dtype=torch.float16, initial="zero"),
    dict(lengths=[449], value_heads=12, state_dtype=torch.float16, initial="random"),
    dict(lengths=[1023], value_heads=8, state_dtype=torch.float32, initial="random"),
    dict(lengths=[73, 1000], value_heads=12, state_dtype=torch.float32, initial="zero"),
    dict(
        lengths=[503, 521, 1100],
        value_heads=8,
        state_dtype=torch.float16,
        initial="random",
        predictable=True,
    ),
]


def check_inverse_matches_tilelang(ext=None) -> None:
    from sglang.kernels.ops.attention import sm70_gdn_chunk_prefill as port
    from sglang.test.kernels.gdn_chunk_tilelang_frozen import frozen_kkt_inverse

    G = _g()
    ext = ext or port.load_extension()
    for lengths, hv in (([449], 8), ([73, 200, 64], 12)):
        case = G.make_case(lengths, hv, seed=3)
        prep = G.prepare(case)
        ours = torch.full((1, case.tokens, hv, 64), float("nan"), device="cuda")
        ours = ours.half()
        tables = (case.cu_seqlens, prep["chunk_indices"])
        ext.kkt_inverse(prep["k"], prep["beta"], *tables, ours)
        ref = frozen_kkt_inverse(prep["k"], prep["beta"], *tables)
        _same(ours, ref, f"inverse {lengths} Hv {hv}")


def check_matches_tilelang(ext=None) -> None:
    G = _g()
    for i, spec in enumerate(TILELANG_CASES):
        case = G.make_case(seed=10 + i, **spec)
        prep = G.prepare(case)
        a = G.run_port(case, prep, ext=ext)
        b = G.run_tilelang(case, prep)
        for name in ("output", "state", "checkpoints"):
            _same(a[name], b[name], f"{case.tag}: {name}")
    # v copied out of the projection rows (compact V; its own row stride).
    case = G.make_case(seed=99, **TILELANG_CASES[0])
    prep = G.prepare(case, compact_v=True)
    assert not prep["packed_v"] and prep["v"].dim() == 4, prep["v"].shape
    a = G.run_port(case, prep, ext=ext)
    b = G.run_tilelang(case, prep)
    for name in ("output", "state", "checkpoints"):
        _same(a[name], b[name], f"compact v {case.tag}: {name}")


def check_float64_error(ext=None) -> None:
    """Absolute error bound against the float64 reference (the TileLang pair's
    measured error is about the same; bounds have ~4x headroom)."""
    G = _g()
    case = G.make_case([73, 1100], 12, seed=5, state_dtype=torch.float32)
    prep = G.prepare(case)
    res = G.run_port(case, prep, ext=ext)
    e = G.errors(res, G.reference_float64(case, prep, from_raw=False), case)
    assert e["out_rms"] < 2e-5 and e["out_max"] < 5e-4, G.format_errors(e)
    assert e["state_rms"] < 2e-4 and e["state_max"] < 5e-3, G.format_errors(e)
    assert e["ckpt_rms"] < 2e-4 and e["ckpt_max"] < 5e-3, G.format_errors(e)


def check_checkpoints_are_chunk_starts(ext=None) -> None:
    """Checkpoint j equals the pool state after a run over the first 64 j tokens."""
    G = _g()
    case = G.make_case([4 * 64 + 17], 8, seed=6)
    full = G.run_port(case, G.prepare(case), ext=ext)
    slot = case.state_indices[0].item()
    for j in range(1, 5):
        part_case = _slice_case(case, 64 * j)
        part = G.run_port(part_case, G.prepare(part_case), ext=ext)
        _same(full["checkpoints"][0, j], part["state"][slot], f"checkpoint {j}")
    _same(full["checkpoints"][0, 0], case.initial_state[slot], "checkpoint 0")


def check_resume(ext=None) -> None:
    """With an fp32 pool, two calls split at a chunk boundary give the one-call
    result."""
    G = _g()
    case = G.make_case([5 * 64 + 9], 12, seed=7, state_dtype=torch.float32)
    full = G.run_port(case, G.prepare(case), ext=ext)
    head = _slice_case(case, 128)
    first = G.run_port(head, G.prepare(head), ext=ext)
    tail = _tail_case(case, 128)
    second = G.run_port(tail, G.prepare(tail), ext=ext, state=first["state"])
    _same(second["state"], full["state"], "final state after resume")
    joined = torch.cat([first["output"], second["output"]], 1)
    _same(joined, full["output"], "output")
    _same(second["checkpoints"], full["checkpoints"][:, 2:], "resumed checkpoints")


def check_deterministic(ext=None) -> None:
    G = _g()
    case = G.make_case([73, 1100, 64], 8, seed=8)
    prep = G.prepare(case)
    runs = [G.run_port(case, prep, ext=ext) for _ in range(3)]
    for r in runs[1:]:
        for name in ("output", "state", "checkpoints"):
            _same(r[name], runs[0][name], f"repeat {name}")


def check_batch_invariant(ext=None) -> None:
    """A sequence alone and inside a batch (other position, other pool slot)."""
    G = _g()
    batch = G.make_case([129, 700, 64, 1], 12, seed=9)
    prep = G.prepare(batch)
    res = G.run_port(batch, prep, ext=ext)
    cu = batch.cu_seqlens.tolist()
    offs = prep["chunk_offsets"].tolist()
    s = 1
    alone = dataclasses.replace(
        batch,
        lengths=[batch.lengths[s]],
        mixed_qkv=batch.mixed_qkv[cu[s] : cu[s + 1]].contiguous(),
        gate_a=batch.gate_a[cu[s] : cu[s + 1]].contiguous(),
        gate_b=batch.gate_b[cu[s] : cu[s + 1]].contiguous(),
        cu_seqlens=torch.tensor(
            [0, batch.lengths[s]], dtype=torch.int32, device="cuda"
        ),
        state_indices=batch.state_indices[s : s + 1].contiguous(),
    )
    one = G.run_port(alone, G.prepare(alone), ext=ext)
    slot = batch.state_indices[s].item()
    _same(one["output"][0], res["output"][0, cu[s] : cu[s + 1]], "output alone")
    _same(one["state"][slot], res["state"][slot], "state alone vs batch")
    _same(
        one["checkpoints"][0],
        res["checkpoints"][0, offs[s] : offs[s + 1]],
        "checkpoints alone vs batch",
    )


def check_padding_slot(ext=None) -> None:
    """Slot -1: zero output rows; pool slots outside state_indices stay untouched."""
    G = _g()
    case = G.make_case([200, 73, 449], 8, seed=11, padding=(1,))
    prep = G.prepare(case)
    res = G.run_port(case, prep, ext=ext)
    cu = case.cu_seqlens.tolist()
    rows = res["output"][0, cu[1] : cu[2]]
    assert torch.count_nonzero(rows) == 0, "padding rows not zero"
    used = {s for s in case.state_indices.tolist() if s >= 0}
    for slot in range(case.initial_state.shape[0]):
        if slot not in used:
            _same(res["state"][slot], case.initial_state[slot], f"slot {slot}")
    ref = G.run_tilelang(case, prep)
    for s in (0, 2):
        rows = slice(cu[s], cu[s + 1])
        _same(res["output"][0, rows], ref["output"][0, rows], f"sequence {s}")


def check_strided_pool(ext=None) -> None:
    """A pool whose slots are strided (as a view into a larger buffer)."""
    G = _g()
    case = G.make_case([300, 65], 8, seed=12)
    prep = G.prepare(case)
    dense = G.run_port(case, prep, ext=ext)
    slots, hv = case.initial_state.shape[:2]
    big = torch.zeros(
        slots, hv + 1, 128, 128, dtype=case.initial_state.dtype, device="cuda"
    )
    view = big[:, :hv]
    view.copy_(case.initial_state)
    strided = G.run_port(case, prep, ext=ext, state=view)
    _same(strided["state"], dense["state"], "strided pool state")
    _same(strided["output"], dense["output"], "strided pool output")
    assert torch.count_nonzero(big[:, hv]) == 0, "write past the head dim of a slot"


CHECKS = [
    check_inverse_matches_tilelang,
    check_matches_tilelang,
    check_float64_error,
    check_checkpoints_are_chunk_starts,
    check_resume,
    check_deterministic,
    check_batch_invariant,
    check_padding_slot,
    check_strided_pool,
]


@unittest.skipUnless(_sm70(), "needs an SM70 (V100) GPU")
class TestSm70GdnChunkPrefill(CustomTestCase):
    def test_inverse_matches_tilelang(self):
        check_inverse_matches_tilelang()

    def test_matches_tilelang(self):
        check_matches_tilelang()

    def test_float64_error(self):
        check_float64_error()

    def test_checkpoints_are_chunk_starts(self):
        check_checkpoints_are_chunk_starts()

    def test_resume(self):
        check_resume()

    def test_deterministic(self):
        check_deterministic()

    def test_batch_invariant(self):
        check_batch_invariant()

    def test_padding_slot(self):
        check_padding_slot()

    def test_strided_pool(self):
        check_strided_pool()

    def test_rejects_bad_inputs(self):
        from sglang.kernels.ops.attention import sm70_gdn_chunk_prefill as port

        G = _g()
        case = G.make_case([130], 8, seed=13)
        prep = G.prepare(case)
        chunks = prep["chunk_indices"].shape[0]
        good = dict(
            q=prep["q"],
            k=prep["k"],
            v=prep["v"],
            g_cumsum=prep["g"],
            beta=prep["beta"],
            scale=G.SCALE,
            state=case.initial_state.clone(),
            state_indices=case.state_indices,
            cu_seqlens=case.cu_seqlens,
            chunk_indices=prep["chunk_indices"],
            chunk_offsets=prep["chunk_offsets"],
            output=torch.empty(1, 130, 8, 128, device="cuda").half(),
            checkpoints=torch.empty(1, chunks, 8, 128, 128, device="cuda").half(),
            packed_v=True,
        )
        port.sm70_gdn_chunk_prefill(**good)
        bad = {
            "bf16 q": dict(q=prep["q"].bfloat16()),
            "fp16 g": dict(g_cumsum=prep["g"].half()),
            "head dim 64": dict(q=prep["q"][..., :64].contiguous()),
            "non-contiguous k": dict(
                k=prep["k"].transpose(1, 2).contiguous().transpose(1, 2)
            ),
            "Hv not a multiple of Hq": dict(
                g_cumsum=prep["g"][..., :6].contiguous(),
                beta=prep["beta"][..., :6].contiguous(),
            ),
            "int64 cu_seqlens": dict(cu_seqlens=case.cu_seqlens.long()),
            "short chunk_offsets": dict(
                chunk_offsets=prep["chunk_offsets"][:-1].contiguous()
            ),
            "state_indices size": dict(
                state_indices=torch.zeros(2, dtype=torch.int32, device="cuda")
            ),
            "bf16 state": dict(state=case.initial_state.bfloat16()),
            "state head dims": dict(state=case.initial_state[:, :4].contiguous()),
            "state inner strides": dict(state=case.initial_state.transpose(2, 3)),
            "few checkpoints": dict(
                checkpoints=good["checkpoints"][:, :1].contiguous()
            ),
            "fp32 output": dict(output=good["output"].float()),
            "misaligned v": dict(
                v=torch.empty(
                    prep["v"].numel() + 1, dtype=torch.float16, device="cuda"
                )[1:].view(prep["v"].shape)
            ),
            "packed v shape": dict(v=prep["v"][:, :-128].contiguous()),
        }
        for what, change in bad.items():
            with self.subTest(what), self.assertRaises(RuntimeError):
                port.sm70_gdn_chunk_prefill(**{**good, **change})


if __name__ == "__main__":
    unittest.main()
