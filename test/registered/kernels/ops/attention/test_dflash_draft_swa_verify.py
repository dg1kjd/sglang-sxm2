"""DFlash draft sliding-window verify attention.

``draft_swa_verify_fwd`` reads the new draft K/V in place and splits long
windows across programs. It must match a float64 torch reference for every tile
shape ``can_handle`` accepts, causal and non-causal, with and without a window,
both on the window rail (P <= W) and on a full prefix (P > W, where only the
last W keys are split), and must match ``extend_attention_fwd``, the path it
replaces.

ROCm runs it in bf16, SM70 (V100) in fp16. The SM70 run is not registered for
GPU CI (V100 worktree only).
"""

import unittest

import torch

from sglang.kernels.ops.attention.dflash_draft_swa_verify import (
    can_handle,
    draft_swa_verify_fwd,
)
from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")
register_cuda_ci(
    est_time=120,
    stage="base-b-kernel-unit",
    runner_config="1-gpu-large",
    disabled="SM70 V100 worktree only; do not register GPU CI",
)

DTYPE = torch.bfloat16 if is_hip() else torch.float16
WINDOW, PAGE = 4096, 64
TOL = 2e-2
# (hq, hkv, d, dv, L): G = hq / hkv and R = G * L_PAD span 16..128.
SHAPES = [
    # 128 rows at head_dim 256 does not fit SM70's shared memory.
    *([(16, 1, 256, 256, 8)] if is_hip() else []),
    (4, 1, 128, 128, 8),
    (8, 2, 128, 128, 8),
    (2, 1, 64, 64, 16),
    (16, 1, 256, 256, 1),
    (8, 1, 256, 128, 5),
    (16, 2, 128, 128, 16),
    (8, 2, 128, 128, 4),  # Muse Glimmer 1.5 draft at TP4
    (2, 2, 128, 128, 3),  # G = 1: the block is padded to 16 rows
]
SEQS = [1, 100, WINDOW - 1, WINDOW, WINDOW + 1, 3 * WINDOW + 77]
BATCHES = [
    [4096],
    [90000],
    [100],
    [4100],
    [5000, 64, 4096],
    [9000] * 4,
    [3000, 9000, 4096, 4095, 1, 70000, 4097, 20000],
    [6000] * 16,
]


def _case(seqs, hq, hkv, d, dv, l, window, full_prefix):
    """Strided q/k/v slices of one qkv projection, a KV pool and the prefix
    rail: the last min(seq, W) keys, or every key when ``full_prefix``."""
    bs, t = len(seqs), len(seqs) * l
    qkv = torch.randn(t, hq * d + hkv * (d + dv), device="cuda", dtype=DTYPE)
    q, k, v = qkv.split([hq * d, hkv * d, hkv * dv], dim=-1)
    prefix = [s if full_prefix or window <= 0 else min(s, window) for s in seqs]
    slots = sum(prefix) + 1
    kbuf = torch.randn(slots, hkv, d, device="cuda", dtype=DTYPE)
    vbuf = torch.randn(slots, hkv, dv, device="cuda", dtype=DTYPE)
    kv_indptr = torch.zeros(bs + 1, dtype=torch.int32, device="cuda")
    kv_indptr[1:] = torch.cumsum(torch.tensor(prefix, device="cuda"), 0)
    kv_indices = torch.randperm(slots, device="cuda")[: sum(prefix)]
    qo_indptr = torch.arange(0, (bs + 1) * l, l, dtype=torch.int32, device="cuda")
    return dict(
        q=q.view(t, hq, d),
        k=k.view(t, hkv, d),
        v=v.view(t, hkv, dv),
        k_buffer=kbuf,
        v_buffer=vbuf,
        qo_indptr=qo_indptr,
        kv_indptr=kv_indptr,
        kv_indices=kv_indices,
    )


def _torch_ref(c, window, sm_scale, causal=True):
    """float64. Row l of a request with P prefix keys sees prefix key n iff
    P + l <= n + W, and block key j (index P + j) iff l <= j + W and, causal,
    j <= l or, non-causal, j <= l + W."""
    q, k, v = c["q"], c["k"], c["v"]
    g = q.shape[1] // k.shape[1]
    out = torch.empty(*q.shape[:2], v.shape[-1], device="cuda", dtype=torch.float64)
    qo, kvp = c["qo_indptr"].tolist(), c["kv_indptr"].tolist()
    for b in range(len(qo) - 1):
        loc = c["kv_indices"][kvp[b] : kvp[b + 1]]
        rows = slice(qo[b], qo[b + 1])
        keys = torch.cat([c["k_buffer"][loc], k[rows]]).double()
        vals = torch.cat([c["v_buffer"][loc], v[rows]]).double()
        p, l = loc.numel(), rows.stop - rows.start
        row = torch.arange(l, device="cuda")[:, None]
        col = torch.arange(p + l, device="cuda")[None, :]
        vis = (col <= p + row) if causal else (col < p) | (col - p <= row + window)
        if not causal and window <= 0:
            vis = torch.ones_like(vis)
        if window > 0:
            vis &= p + row <= col + window
        scores = torch.einsum(
            "lhd,nhd->hln", q[rows].double(), keys.repeat_interleave(g, 1)
        )
        probs = (scores * sm_scale).masked_fill(~vis, float("-inf")).softmax(-1)
        out[rows] = torch.einsum("hln,nhd->lhd", probs, vals.repeat_interleave(g, 1))
    return out


def _accepts(c, l, causal=True):
    return can_handle(
        c["q"], c["k"], c["v"], c["k_buffer"], c["v_buffer"], c["qo_indptr"], l,
        causal=causal, sinks=None, logit_cap=0.0, xai_temperature_len=-1,
        score_mod=None,
    )  # fmt: skip


def _fused(c, l, window, n_splits=None, causal=True):
    o = c["q"].new_empty(*c["q"].shape[:2], c["v"].shape[-1])
    draft_swa_verify_fwd(
        c["q"], c["k"], c["v"], o, c["k_buffer"], c["v_buffer"], c["qo_indptr"],
        c["kv_indptr"], c["kv_indices"], l, c["q"].shape[-1] ** -0.5, window,
        n_splits=n_splits, causal=causal,
    )  # fmt: skip
    return o.double()


def _extend(c, l, window, causal=True):
    ref = torch.empty_like(c["q"])
    extend_attention_fwd(
        c["q"], c["k"].contiguous(), c["v"].contiguous(), ref,
        c["k_buffer"], c["v_buffer"], c["qo_indptr"], c["kv_indptr"],
        c["kv_indices"], None, causal, None, l, 1.0, 1.0, c["q"].shape[-1] ** -0.5,
        sliding_window_size=window, page_size=PAGE,
    )  # fmt: skip
    return ref.double()


class TestDFlashDraftSwaVerify(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)

    def _check(self, out, ref, msg):
        self.assertLess((out - ref).abs().max().item(), TOL, msg)

    def test_matches_torch_reference(self):
        for hq, hkv, d, dv, l in SHAPES:
            for window, full_prefix in ((WINDOW, False), (WINDOW, True), (0, True)):
                for causal in (True, False):
                    msg = (hq, hkv, d, dv, l, window, full_prefix, causal)
                    c = _case(SEQS, hq, hkv, d, dv, l, window, full_prefix)
                    self.assertTrue(_accepts(c, l, causal), msg)
                    ref = _torch_ref(c, window, d**-0.5, causal)
                    self._check(_fused(c, l, window, causal=causal), ref, msg)

    def test_full_prefix_split_matches_window_rail(self):
        # P > W: only the last W keys are split, so every split count over the
        # full prefix must give the rail's output.
        seqs = [WINDOW + 1, 2 * WINDOW + 63, 9000, 70000]
        torch.manual_seed(1)
        full = _case(seqs, 4, 1, 128, 128, 8, WINDOW, True)
        for causal in (True, False):
            ref = _torch_ref(full, WINDOW, 128**-0.5, causal)
            for n_splits in (1, 3, 8, 16, 64):
                out = _fused(full, 8, WINDOW, n_splits, causal)
                self._check(out, ref, (n_splits, causal))

    def test_matches_extend_attention(self):
        hq, hkv, d, l = 4, 1, 128, 8
        for seqs in BATCHES:
            c = _case(seqs, hq, hkv, d, d, l, WINDOW, False)
            for causal in (True, False):
                self.assertTrue(_accepts(c, l, causal))
                out = _fused(c, l, WINDOW, causal=causal)
                self._check(out, _extend(c, l, WINDOW, causal), (seqs[:4], causal))
                for n_splits in (8, 32):
                    self._check(
                        _fused(c, l, WINDOW, n_splits, causal),
                        out,
                        (seqs[:4], n_splits, causal),
                    )

    def test_window_smaller_than_block(self):
        # W < L: block rows lose block keys more than W away, as in
        # extend_attention_fwd (both directions when non-causal).
        hq, hkv, d, l = 4, 1, 128, 8
        for window in (1, 4, 7):
            c = _case([1, 5, 100, 4097], hq, hkv, d, d, l, window, False)
            for causal in (True, False):
                msg = (window, causal)
                self.assertTrue(_accepts(c, l, causal), msg)
                out = _fused(c, l, window, causal=causal)
                self._check(out, _torch_ref(c, window, d**-0.5, causal), msg)
                self._check(out, _extend(c, l, window, causal), ("extend", msg))


class TestDFlashDraftSwaVerifyCoverage(CustomTestCase):
    """The non-causal draft block of an all-sliding-window DFlash draft (Muse
    Glimmer 1.5: window 2048, 8 q / 2 KV heads per rank, head_dim 128): prefix
    lengths 0 / 1 / W-1 / W / W+1 / 10K, blocks 1-16, batches 1-8, against
    float64 and extend_attention_fwd."""

    W = 2048
    PREFIXES = [0, 1, W - 1, W, W + 1, 10000]
    BLOCKS = [1, 2, 3, 4, 5, 8, 13, 16]

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(2)

    def _check(self, out, ref, msg):
        self.assertLess((out - ref).abs().max().item(), TOL, msg)

    def _batches(self):
        yield from ([p] for p in self.PREFIXES)
        yield [0, 10000]
        yield [self.W - 1, 1, self.W + 1]
        yield [10000, self.W, 0, 1, 37]
        yield [0, 1, self.W - 1, self.W, self.W + 1, 10000, 3000, 517]

    def test_blocks_batches_prefixes(self):
        w = self.W
        for hq, hkv in ((8, 2), (4, 1), (16, 2)):
            for l in self.BLOCKS:
                for seqs in self._batches():
                    for full_prefix in (False, True):
                        c = _case(seqs, hq, hkv, 128, 128, l, w, full_prefix)
                        for causal in (False, True):
                            msg = (hq, hkv, l, seqs, full_prefix, causal)
                            self.assertTrue(_accepts(c, l, causal), msg)
                            out = _fused(c, l, w, causal=causal)
                            ref = _torch_ref(c, w, 128**-0.5, causal)
                            self._check(out, ref, msg)
                            if l in (1, 4, 16) and not full_prefix:
                                self._check(
                                    out, _extend(c, l, w, causal), ("extend", msg)
                                )


if __name__ == "__main__":
    unittest.main()
