"""SM70 small-M W4A16 linear (sm70_w4a16.small_m_linear) on TurboMind-packed int4.

- every per-rank linear of the Sophon thinker (Qwen3.5-27B-type, TP4) at
  M in {1, 2, 3, 4, 5, 8, 9, 16, 17, 24, 25, 32} with the tuned config: error vs
  fp32 x @ dequant(W).T within fp16 level (and within 2x of fp16 cuBLAS);
- identity rows reproduce dequant(W) exactly ((q - 8) * s is exact in fp16);
- every template variant (kCols 1/2/4, 1..4 x tiles, kUnroll 1/2/4, 1..16 warps)
  on a small shape; kUnroll and M never change a row's bits for fixed
  (kCols, warps); CUDA graph replay equals eager;
- bad shapes and out-of-range M raise.

Not registered for GPU CI (V100 worktree only).
"""

from __future__ import annotations

import itertools
import unittest

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(
    est_time=240,
    stage="base-b-kernel-unit",
    runner_config="1-gpu-large",
    disabled="SM70 V100 worktree only; do not register GPU CI",
)

G = 128
SHAPES = {  # per-rank (N, K) at TP4
    "qkv_proj": (3584, 5120),
    "o_proj/out_proj": (5120, 1536),
    "in_proj_qkvz": (4096, 5120),
    "gate_up_proj": (8704, 5120),
    "down_proj": (5120, 4352),
}
MS = (1, 2, 3, 4, 5, 8, 9, 16, 17, 24, 25, 32)


def _sm70() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 0)


def _turbomind():
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_sm70 import (
        sm70_wna16_backend_available,
    )

    return sm70_wna16_backend_available()


def make_weight(n: int, k: int, seed: int):
    """Checkpoint-format int4 (codes q + 8 in 0..15, bf16-exact scales) packed for
    TurboMind; returns (weight, scales, dequant fp32 [N, K])."""
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_sm70 import (
        ct_int4_to_turbomind,
    )

    gen = torch.Generator(device="cuda").manual_seed(seed)
    codes = torch.randint(0, 16, (n, k), generator=gen, device="cuda", dtype=torch.int32)
    scale = (torch.rand(n, k // G, generator=gen, device="cuda") * 0.03 + 0.002)
    scale = scale.to(torch.bfloat16).to(torch.float16)
    shifts = torch.arange(0, 32, 4, device="cuda", dtype=torch.int32)
    packed = (codes.view(n, k // 8, 8) << shifts).sum(-1, dtype=torch.int64)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
    weight, scales, _, _ = ct_int4_to_turbomind(packed, scale)
    dequant = (codes - 8).float() * scale.float().repeat_interleave(G, 1)
    return weight, scales, dequant


def rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref).abs().max() / ref.abs().max()).item()


@unittest.skipUnless(_sm70(), "SM70 (V100) only")
class TestSm70W4A16SmallM(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not _turbomind():
            raise unittest.SkipTest("prebuilt SM70 TurboMind ops unavailable")
        from sglang.kernels.ops.gemm import sm70_w4a16

        cls.k4 = sm70_w4a16

    def test_thinker_shapes(self):
        for name, (n, k) in SHAPES.items():
            weight, scales, dequant = make_weight(n, k, seed=n + k)
            self.k4.prepare(n, k)
            w16 = dequant.half()
            for m in MS:
                with self.subTest(shape=name, m=m):
                    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
                    ref = x.float() @ dequant.t()
                    out = self.k4.small_m_linear(x, weight, scales)
                    self.assertEqual(out.shape, (m, n))
                    err = rel_err(out, ref)
                    cublas = rel_err(F.linear(x, w16), ref)
                    self.assertLess(err, 2e-3)
                    self.assertLess(err, 2 * cublas + 2e-4, f"cuBLAS {cublas:.2e}")

    def test_identity_rows_exact(self):
        n, k = SHAPES["o_proj/out_proj"]
        weight, scales, dequant = make_weight(n, k, seed=1)
        eye = torch.eye(k, device="cuda", dtype=torch.float16)
        for r0 in range(0, 256, 32):
            out = self.k4.small_m_linear(eye[r0 : r0 + 32].contiguous(), weight, scales)
            torch.testing.assert_close(out, dequant.t()[r0 : r0 + 32].half(), rtol=0, atol=0)

    def test_template_variants(self):
        n, k = 1024, 1536
        weight, scales, dequant = make_weight(n, k, seed=2)
        x = torch.randn(32, k, device="cuda", dtype=torch.float16)
        ref = x.float() @ dequant.t()
        rows = {}
        for cols, warps, unroll, tiles in itertools.product(
            (1, 2, 4), (1, 3, 8, 16), (1, 2, 4), (1, 2, 3, 4)
        ):
            if warps * tiles * 64 * cols * 4 > 48 * 1024:
                continue
            m = 8 * tiles
            with self.subTest(cols=cols, warps=warps, unroll=unroll, tiles=tiles):
                out = self.k4.small_m_linear(
                    x[:m], weight, scales, config=(cols, warps, unroll)
                )
                self.assertLess(rel_err(out, ref[:m]), 2e-3)
                # A row's bits depend on (kCols, warps) only.
                first = rows.setdefault((cols, warps), out[:8].clone())
                torch.testing.assert_close(out[:8], first, rtol=0, atol=0)
                one = self.k4.small_m_linear(
                    x[:1], weight, scales, config=(cols, warps, unroll)
                )
                torch.testing.assert_close(one, out[:1], rtol=0, atol=0)

    def test_cuda_graph(self):
        n, k = SHAPES["down_proj"]
        weight, scales, _ = make_weight(n, k, seed=3)
        for m in (1, 8, 16, 32):
            x = torch.randn(m, k, device="cuda", dtype=torch.float16)
            eager = self.k4.small_m_linear(x, weight, scales)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.k4.small_m_linear(x, weight, scales)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self.k4.small_m_linear(x, weight, scales)
            x.copy_(torch.randn_like(x))
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(
                out, self.k4.small_m_linear(x, weight, scales), rtol=0, atol=0
            )
            self.assertFalse(torch.equal(out, eager))

    def test_rejects_bad_inputs(self):
        n, k = 1024, 1536
        weight, scales, _ = make_weight(n, k, seed=4)
        x = torch.randn(33, k, device="cuda", dtype=torch.float16)
        with self.assertRaises(Exception):
            self.k4.small_m_linear(x, weight, scales)  # M > 32
        with self.assertRaises(Exception):
            self.k4._module(4, 1, 1).linear(
                torch.empty(9, n, device="cuda", dtype=torch.float16),
                x[:9].contiguous(),
                weight,
                scales,
                8,
            )  # M = 9 on a one-tile kernel
        with self.assertRaises(Exception):
            self.k4.small_m_linear(x[:8, :1024].contiguous(), weight, scales)  # K mismatch
        with self.assertRaises(Exception):
            self.k4.small_m_linear(x[:8].float(), weight, scales)  # dtype
        with self.assertRaises(Exception):
            self.k4.small_m_linear(x[:8], weight, scales, config=(4, 17, 1))  # warps


if __name__ == "__main__":
    unittest.main()
