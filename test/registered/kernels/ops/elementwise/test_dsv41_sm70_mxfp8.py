"""SM70 dense MXFP8 GEMV vs fp32/UE8M0 dequant. Not registered for GPU CI."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.quantization.sm70_dsv41_mxfp8_linear import (
    _WARPS,
    MAX_M,
    _dequant_fp16,
    _module,
    small_m_linear,
    sm70_dsv41_mxfp8_linear,
    warps_for,
)
from sglang.srt.layers.quantization.marlin_utils_fp8 import (
    dequant_mxfp8_ue8m0_to_fp16,
    prepare_mxfp8_layer_for_sm70_marlin,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(
    est_time=30,
    stage="base-b-kernel-unit",
    runner_config="1-gpu-large",
    disabled="SM70 V100 worktree only; do not register GPU CI",
)


def _require_sm70():
    if not torch.cuda.is_available():
        raise unittest.SkipTest("CUDA required")
    if torch.cuda.get_device_capability()[0] != 7:
        raise unittest.SkipTest("SM70 required")


def _mxfp8_tensors(n, k, *, scale_byte=127, seed=0, device="cpu"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w_f = torch.randn(n, k, generator=g, dtype=torch.float32).clamp(-8, 8)
    weight = w_f.to(device=device, dtype=torch.float8_e4m3fn)
    scales = torch.full((n, k // 32), scale_byte, dtype=torch.uint8, device=device)
    return weight, scales


def _fp32_ref(x, weight, scales):
    n, k = weight.shape
    sf = torch.pow(
        torch.tensor(2.0, device=weight.device),
        scales.view(torch.uint8).to(dtype=torch.float32) - 127.0,
    )
    wf = weight.float() * sf.unsqueeze(-1).expand(-1, -1, 32).reshape(n, k)
    return x.float() @ wf.t()


def _fp64_ref(x, weight, scales):
    n, k = weight.shape
    sf = torch.exp2(scales.view(torch.uint8).double() - 127.0)
    wf = weight.double() * sf.repeat_interleave(32, dim=1)
    return x.double() @ wf.t()


def _random_mxfp8(n, k, scale_lo, scale_hi, *, full_range=False, seed=0):
    """Random e4m3 weights (randn * 0.5, or every finite byte incl. subnormals and -0)
    and random UE8M0 bytes in [scale_lo, scale_hi], on the GPU."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    if full_range:
        raw = torch.randint(
            0, 256, (n, k), generator=g, device="cuda", dtype=torch.uint8
        )
        raw[(raw & 0x7F) == 0x7F] = 0  # e4m3fn NaN
        weight = raw.view(torch.float8_e4m3fn)
    else:
        w = torch.randn(n, k, generator=g, device="cuda") * 0.5
        weight = w.to(torch.float8_e4m3fn)
    scales = torch.randint(
        scale_lo,
        scale_hi + 1,
        (n, k // 32),
        generator=g,
        device="cuda",
        dtype=torch.uint8,
    )
    return weight, scales


class TestDsv41Sm70Mxfp8Linear(CustomTestCase):
    def setUp(self):
        _require_sm70()
        self.dev = torch.device("cuda")

    def test_gemv_matches_fp32_dequant(self):
        for m, n, k, byte in (
            (1, 64, 64, 127),
            (2, 96, 128, 120),
            (3, 64, 64, 128),
            (4, 128, 96, 113),
            (1, 32, 64, 109),
        ):
            with self.subTest(m=m, n=n, k=k, byte=byte):
                weight, scales = _mxfp8_tensors(
                    n, k, scale_byte=byte, seed=m + n + k + byte, device=self.dev
                )
                x = torch.randn(m, k, dtype=torch.float16, device=self.dev)
                got = sm70_dsv41_mxfp8_linear(x, weight, scales)
                ref = _fp32_ref(x, weight, scales).to(torch.float16)
                torch.testing.assert_close(got, ref, rtol=2e-3, atol=2e-3)

    def test_gemv_matches_fp16_unpack_except_subnormal_scales(self):
        n, k = 64, 128
        weight, scales = _mxfp8_tensors(n, k, scale_byte=127, seed=9, device=self.dev)
        x = torch.randn(1, k, dtype=torch.float16, device=self.dev)
        got = sm70_dsv41_mxfp8_linear(x, weight, scales)
        w16 = dequant_mxfp8_ue8m0_to_fp16(weight, scales, (1, 32))
        ref = F.linear(x, w16)
        torch.testing.assert_close(got, ref, rtol=2e-3, atol=2e-3)

    def test_misaligned_input_falls_back(self):
        n, k = 64, 128
        weight, scales = _mxfp8_tensors(n, k, scale_byte=120, seed=5, device=self.dev)
        for m in (1, 12):
            with self.subTest(m=m):
                buf = torch.randn(m * k + 1, dtype=torch.float16, device=self.dev)
                x = buf[1:].view(m, k)
                self.assertNotEqual(x.data_ptr() % 16, 0)
                got = sm70_dsv41_mxfp8_linear(x, weight, scales)
                ref = _fp32_ref(x, weight, scales).to(torch.float16)
                torch.testing.assert_close(got, ref, rtol=2e-3, atol=2e-3)

    def test_byte_109_product_survives(self):
        n, k = 32, 64
        weight = torch.full((n, k), 16.0, device=self.dev).to(torch.float8_e4m3fn)
        scales = torch.full((n, k // 32), 109, dtype=torch.uint8, device=self.dev)
        x = torch.ones(1, k, dtype=torch.float16, device=self.dev)
        got = sm70_dsv41_mxfp8_linear(x, weight, scales)
        expected = k * (2.0 ** (109 - 127 + 4))
        self.assertTrue(torch.isfinite(got).all())
        torch.testing.assert_close(
            got, torch.full_like(got, expected), rtol=2e-3, atol=2e-3
        )

    def test_prepare_then_apply_roundtrip(self):
        n, k = 64, 64
        weight, _ = _mxfp8_tensors(n, k, scale_byte=128, seed=3, device="cpu")
        layer = torch.nn.Module()
        layer.weight_block_size = [32, 32]
        layer.weight = torch.nn.Parameter(weight, requires_grad=False)
        layer.weight_scale_inv = torch.nn.Parameter(
            torch.full((n // 32, k // 32), 128, dtype=torch.uint8).view(
                torch.float8_e8m0fnu
            ),
            requires_grad=False,
        )
        layer.orig_dtype = torch.float16
        prepare_mxfp8_layer_for_sm70_marlin(layer)
        self.assertTrue(layer._sm70_mxfp8_w8a16)
        x = torch.randn(1, k, dtype=torch.float16, device=self.dev)
        got = sm70_dsv41_mxfp8_linear(
            x, layer.weight.to(self.dev), layer.weight_scale_inv.to(self.dev)
        )
        w16 = dequant_mxfp8_ue8m0_to_fp16(
            layer.weight.to(self.dev), layer.weight_scale_inv.to(self.dev), (1, 32)
        )
        ref = F.linear(x, w16)
        torch.testing.assert_close(got, ref, rtol=2e-3, atol=2e-3)

    def test_m_above_max_uses_dequant_linear(self):
        n, k = 64, 64
        weight, scales = _mxfp8_tensors(n, k, scale_byte=127, seed=4, device=self.dev)
        m = MAX_M + 1
        x = torch.randn(m, k, dtype=torch.float16, device=self.dev)
        got = sm70_dsv41_mxfp8_linear(x, weight, scales)
        w16 = dequant_mxfp8_ue8m0_to_fp16(weight, scales, (1, 32))
        x_pad = torch.zeros(64, k, dtype=x.dtype, device=x.device)
        x_pad[:m] = x
        ref = F.linear(x_pad, w16)[:m]
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_fused_dequant_matches_torch_dequant(self):
        # Every finite e4m3 byte under every finite scale byte, bitwise (-0 included).
        n, k = 255, 256
        raw = torch.arange(256, dtype=torch.int32, device=self.dev).to(torch.uint8)
        raw = raw.repeat(n, 1)
        raw[(raw & 0x7F) == 0x7F] = 0
        weight = raw.view(torch.float8_e4m3fn)
        scales = torch.arange(n, dtype=torch.int32, device=self.dev).to(torch.uint8)
        scales = scales.view(n, 1).repeat(1, k // 32).contiguous()
        got = _dequant_fp16(weight, scales, torch.float16)
        ref = dequant_mxfp8_ue8m0_to_fp16(weight, scales, (1, 32))
        self.assertTrue(torch.equal(got.view(torch.int16), ref.view(torch.int16)))
        weight, scales = _random_mxfp8(1000, 1536, 100, 140, full_range=True, seed=5)
        got = _dequant_fp16(weight, scales.view(torch.float8_e8m0fnu), torch.float16)
        ref = dequant_mxfp8_ue8m0_to_fp16(weight, scales, (1, 32))
        self.assertTrue(torch.equal(got.view(torch.int16), ref.view(torch.int16)))

    def test_fused_dequant_second_grid_pass(self):
        # The grid is capped at 65536 blocks of 256 threads, 16 bytes each (2^28 bytes);
        # a larger weight is finished by the grid-stride loop. Row n - 1 is all second pass.
        n, k = 8193, 32768
        weight, scales = _random_mxfp8(n, k, 100, 140, full_range=True, seed=8)
        out = torch.full((n, k), float("nan"), dtype=torch.float16, device=self.dev)
        _module().dequant(out, weight.view(torch.uint8), scales)
        for rows in (slice(0, 2), slice(n - 2, n)):
            ref = dequant_mxfp8_ue8m0_to_fp16(weight[rows], scales[rows], (1, 32))
            self.assertTrue(
                torch.equal(out[rows].view(torch.int16), ref.view(torch.int16))
            )

    def test_rows_past_n_are_not_stored(self):
        # N % 8 != 0: a store of the last CTA's rows past N would land after the end
        # of y (last row of x) or in the next row's first columns (the other rows).
        n, k = 13, 64
        weight, scales = _random_mxfp8(n, k, 118, 124, seed=13)
        for m in (1, 8, 9, MAX_M):
            x = torch.randn(m, k, dtype=torch.float16, device=self.dev)
            buf = torch.full((m * n + 8,), 7.0, dtype=torch.float16, device=self.dev)
            y = buf[: m * n].view(m, n)
            linear = getattr(_module(), f"linear{-(-m // 8)}")
            linear(y, x, weight.view(torch.uint8), scales, warps_for(n, k))
            self.assertTrue(torch.equal(buf[m * n :], torch.full_like(buf[m * n :], 7.0)))
            self.assertTrue(torch.equal(y, small_m_linear(x, weight, scales)))

    def test_no_less_accurate_than_fp16_path(self):
        # fp16 path = dequant to fp16 + F.linear (SGLANG_DSV41_MXFP8_W8A16=0).
        # Bytes 104..112 are the dense DSV4.1 checkpoint range (fp16-subnormal weights).
        for n, k, lo, hi, full in (
            (4096, 2560, 118, 124, False),
            (2560, 1536, 118, 124, False),
            (1792, 5120, 104, 112, True),
            (5120, 1024, 104, 112, False),
            (24, 2560, 118, 124, False),
            (2560, 160, 118, 124, False),
            (21, 2560, 104, 112, True),
        ):
            weight, scales = _random_mxfp8(n, k, lo, hi, full_range=full, seed=n + k)
            w16 = dequant_mxfp8_ue8m0_to_fp16(weight, scales, (1, 32))
            for m in (1, 4, 8, 12, 32):
                with self.subTest(n=n, k=k, scales=(lo, hi), m=m):
                    x = torch.randn(m, k, dtype=torch.float16, device=self.dev)
                    ref = _fp64_ref(x, weight, scales)
                    err8 = (small_m_linear(x, weight, scales).double() - ref).abs()
                    err16 = (F.linear(x, w16).double() - ref).abs()
                    self.assertLessEqual(err8.max().item(), 1.05 * err16.max().item())
                    self.assertLessEqual(err8.mean().item(), 1.05 * err16.mean().item())

    def test_rows_bit_invariant_over_m_and_position(self):
        # A row of y must not depend on M or on the other rows (DSV4.1 verify T=6
        # and extend T=25 must agree bitwise on shared tokens).
        for n, k in ((24, 2560), (2560, 160), (13, 64), (4096, 1280), (5120, 288)):
            with self.subTest(n=n, k=k):
                weight, scales = _random_mxfp8(n, k, 110, 124, seed=n * k)
                x = torch.randn(MAX_M, k, dtype=torch.float16, device=self.dev)
                full = small_m_linear(x, weight, scales)
                for m in range(1, MAX_M + 1):
                    got = sm70_dsv41_mxfp8_linear(x[:m].contiguous(), weight, scales)
                    self.assertTrue(torch.equal(got, full[:m]), f"m={m}")
                single = small_m_linear(x[:1].contiguous(), weight, scales)
                others = torch.randn(MAX_M, k, dtype=torch.float16, device=self.dev)
                for pos in range(MAX_M):
                    for m in (pos + 1, MAX_M):
                        batch = others[:m].clone()
                        batch[pos] = x[0]
                        got = small_m_linear(batch, weight, scales)
                        self.assertTrue(
                            torch.equal(got[pos], single[0]), f"pos={pos} m={m}"
                        )

    def test_every_e4m3_value_and_scale_byte(self):
        # Row n holds every byte at k = byte; one-hot x picks single products, so
        # y must equal the fp16 rounding of the exact product: subnormals, -0, 448,
        # scale bytes 0 (2^-127), 104..112, 127 and 134.
        scale_bytes = [0, 104, 105, 106, 107, 108, 109, 110, 111, 112, 120, 127, 134]
        n, k = len(scale_bytes), 256
        raw = torch.arange(256, dtype=torch.int32, device=self.dev).to(torch.uint8)
        raw = raw.repeat(n, 1)
        raw[(raw & 0x7F) == 0x7F] = 0
        weight = raw.view(torch.float8_e4m3fn)
        scales = torch.tensor(scale_bytes, dtype=torch.uint8, device=self.dev)
        scales = scales.view(n, 1).repeat(1, k // 32).contiguous()
        eye = torch.eye(k, dtype=torch.float16, device=self.dev)
        for j0 in range(0, k, MAX_M):
            x = eye[j0 : j0 + MAX_M].contiguous()
            got = small_m_linear(x, weight, scales)
            ref = _fp64_ref(x, weight, scales).float().half()
            self.assertTrue(torch.equal(got, ref), f"columns {j0}..{j0 + MAX_M - 1}")
            neg_zero = (raw[:, j0 : j0 + MAX_M] == 0x80).t()
            self.assertTrue((got[neg_zero] == 0).all())

    def test_scale_applies_to_its_own_group(self):
        # Each 32-wide group gets a different scale byte; a shifted group index or a
        # swapped row would change these sums.
        n, k = 16, 512
        weight, _ = _random_mxfp8(n, k, 127, 127, seed=7)
        scales = (
            torch.arange(n * (k // 32), device=self.dev).view(n, k // 32) % 13 + 115
        ).to(torch.uint8)
        x = torch.randn(9, k, dtype=torch.float16, device=self.dev)
        ref = _fp64_ref(x, weight, scales)
        got = small_m_linear(x, weight, scales).double()
        torch.testing.assert_close(
            got, ref, rtol=2e-3, atol=1e-3 * ref.abs().max().item()
        )

    def test_table_shapes(self):
        for n, k in sorted(_WARPS):
            weight, scales = _random_mxfp8(n, k, 118, 124, seed=n + 3 * k)
            x = torch.randn(MAX_M, k, dtype=torch.float16, device=self.dev)
            full = small_m_linear(x, weight, scales)
            ref = _fp64_ref(x, weight, scales)
            rel = ((full.double() - ref).abs().max() / ref.abs().max()).item()
            with self.subTest(n=n, k=k):
                self.assertLess(rel, 2e-3)
                for m in (1, 5, 12):
                    got = small_m_linear(x[:m].contiguous(), weight, scales)
                    self.assertTrue(torch.equal(got, full[:m]), f"m={m}")
            del weight, scales, full, ref
            torch.cuda.empty_cache()

    def test_cuda_graph_replay(self):
        n, k = 4096, 2560
        weight, scales = _random_mxfp8(n, k, 118, 124, seed=11)
        x = torch.randn(6, k, dtype=torch.float16, device=self.dev)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            sm70_dsv41_mxfp8_linear(x, weight, scales)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y = sm70_dsv41_mxfp8_linear(x, weight, scales)
        x.copy_(torch.randn_like(x))
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(y, sm70_dsv41_mxfp8_linear(x, weight, scales)))

    def test_microbench_m1_vs_fp16_linear(self):
        n, k = 5120, 5120
        weight, scales = _mxfp8_tensors(n, k, scale_byte=127, seed=5, device=self.dev)
        x = torch.randn(1, k, dtype=torch.float16, device=self.dev)
        w16 = dequant_mxfp8_ue8m0_to_fp16(weight, scales, (1, 32))
        for _ in range(5):
            sm70_dsv41_mxfp8_linear(x, weight, scales)
            F.linear(x, w16)
        torch.cuda.synchronize()
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)
        starter.record()
        for _ in range(20):
            sm70_dsv41_mxfp8_linear(x, weight, scales)
        ender.record()
        torch.cuda.synchronize()
        gemv_ms = starter.elapsed_time(ender) / 20
        starter.record()
        for _ in range(20):
            F.linear(x, w16)
        ender.record()
        torch.cuda.synchronize()
        lin_ms = starter.elapsed_time(ender) / 20
        print(
            f"MXFP8 GEMV M=1 {n}x{k}: {gemv_ms:.3f} ms vs FP16 F.linear "
            f"{lin_ms:.3f} ms ({lin_ms / gemv_ms:.2f}x)"
        )
        self.assertTrue(torch.isfinite(sm70_dsv41_mxfp8_linear(x, weight, scales)).all())


if __name__ == "__main__":
    unittest.main()
