"""NVFP4 dense linears on SM70 from one packed copy (sm70_nvfp4_dense_linear).

For every Muse Glimmer 1.5 linear per rank at TP4 and TP2 (q / output gate,
k / v at N=128 and the old 256-column padding, the fused q+k+v+gate weight, o,
gate_up, down, lm_head), short K (16, 32, 48: fewer K groups than warps) and
M in {1, 2, 3, 4, 5, 8, 16, 17, 64, 128, 129, 4096}:

- error against an fp64 reference within the fp16 output rounding plus fp32
  accumulation, and few outputs that are not the fp64 value rounded to fp16;
- M <= 128 (the GEMV, on 16-row chunks above 16): every row bit for bit equal
  to the same row run alone;
- columns past n are not written (padded last tile, column offset, wider
  output rows);
- CUDA graph replay of the GEMV split across blocks (per-tile counters reset);
- the layer path: with SGLANG_OPT_SM70_NVFP4_DENSE, prepare_nvfp4_layer_for_marlin
  keeps one packed copy and apply_fp4_marlin_linear runs it; when marlin_v100
  is installed, the dense path is at least as accurate as Marlin against fp64.

Not registered for GPU CI (V100 worktree only).
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import NamedTuple

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(
    est_time=300,
    stage="base-b-kernel-unit",
    runner_config="1-gpu-large",
    disabled="SM70 V100 worktree only; do not register GPU CI",
)

MS = (1, 2, 3, 4, 5, 8, 16, 17, 64, 128, 129, 4096)
HIDDEN, INTER, HEAD_DIM, VOCAB = 6656, 19968, 128, 202048


class Shape(NamedTuple):
    name: str
    k: int
    n: int


def _glimmer_shapes(tp: int) -> tuple:
    q = 32 * HEAD_DIM // tp
    return (
        Shape(f"tp{tp}_q", HIDDEN, q),
        Shape(f"tp{tp}_kv", HIDDEN, HEAD_DIM),
        Shape(f"tp{tp}_qkvg", HIDDEN, 2 * q + 2 * HEAD_DIM),
        Shape(f"tp{tp}_o", q, HIDDEN),
        Shape(f"tp{tp}_gate_up", HIDDEN, 2 * INTER // tp),
        Shape(f"tp{tp}_down", INTER // tp, HIDDEN),
        Shape(f"tp{tp}_lm_head", HIDDEN, VOCAB // tp),
    )


SHAPES = (
    _glimmer_shapes(4)
    + _glimmer_shapes(2)
    + (
        Shape("kv_pad256", HIDDEN, 256),
        # Fewer K groups than the GEMV's 4 warps: idle warps add zeros.
        Shape("short_k16", 16, 96),
        Shape("short_k32", 32, 160),
        Shape("short_k48", 48, 1000),
    )
)

E2M1 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
# Reference columns per shape: the first and last tiles (the last one padded
# for lm_head at TP4) and a random sample in between.
REF_COLS = 768


def _sm70() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 0)


def _mod():
    from sglang.kernels.ops.gemm import sm70_nvfp4_dense

    return sm70_nvfp4_dense


class Weights(NamedTuple):
    codes: torch.Tensor  # uint8 [N, K/2], low nibble first
    scales: torch.Tensor  # e4m3 [N, K/16]
    gs: float  # global scale (checkpoint convention)
    packed: torch.Tensor
    cols: torch.Tensor  # reference columns
    w64: torch.Tensor  # fp64 [len(cols), K]


def _weights(shape: Shape, seed: int = 0) -> Weights:
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    n, k = shape.n, shape.k
    codes = torch.randint(
        0, 256, (n, k // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    # Mostly checkpoint-like block scales (0.125 .. 30), some anywhere in e4m3
    # including subnormals and zero (0x7f is NaN).
    sbytes = torch.randint(
        0x20, 0x60, (n, k // 16), dtype=torch.uint8, device="cuda", generator=gen
    )
    wild = torch.rand(n, k // 16, device="cuda", generator=gen) < 0.1
    sbytes = torch.where(
        wild,
        torch.randint(
            0, 0x7F, (n, k // 16), dtype=torch.uint8, device="cuda", generator=gen
        ),
        sbytes,
    )
    scales = sbytes.view(torch.float8_e4m3fn)
    gs = 1.0 / (24.0 * k**0.5)
    packed = _mod().pack_nvfp4_dense(codes, scales)
    picks = torch.randperm(n, device="cuda", generator=gen)[:REF_COLS]
    cols = torch.unique(
        torch.cat(
            [
                torch.arange(min(n, 40), device="cuda"),
                torch.arange(max(0, n - 40), n, device="cuda"),
                picks,
            ]
        )
    )
    return Weights(
        codes, scales, gs, packed, cols, _dequant64(codes[cols], scales[cols], gs)
    )


def _dequant64(codes: torch.Tensor, scales: torch.Tensor, gs: float) -> torch.Tensor:
    table = torch.tensor(E2M1, dtype=torch.float64, device=codes.device)
    nib = (
        torch.stack([codes & 0xF, codes >> 4], dim=-1)
        .reshape(codes.shape[0], -1)
        .long()
    )
    return table[nib] * scales.double().repeat_interleave(16, dim=1) * gs


def _gs_tensor(gs: float) -> torch.Tensor:
    # The kernels take the global scale times 2^7 (Marlin's processed value).
    return torch.tensor([gs * 128.0], dtype=torch.float32, device="cuda")


def _run(w: Weights, x: torch.Tensor, n: int) -> torch.Tensor:
    mod = _mod()
    return mod.sm70_nvfp4_dense_linear(
        x, w.packed, _gs_tensor(w.gs), n, mod.dense_buffers(x.device)
    )


def _ulp16(r: torch.Tensor) -> torch.Tensor:
    e = torch.floor(torch.log2(r.abs().clamp_min(2.0**-14)))
    return torch.pow(2.0, e - 10)


def _error_stats(y: torch.Tensor, x: torch.Tensor, w: Weights):
    """(worst error beyond half an fp16 ulp as a share of sum |x w|, share of
    outputs that are not the fp64 value rounded to fp16), on the reference columns."""
    ref = x.double() @ w.w64.T
    mag = x.double().abs() @ w.w64.abs().T
    got = y[:, w.cols].double()
    excess = ((got - ref).abs() - 0.5 * _ulp16(ref)).clamp_min(0) / mag.clamp_min(1e-30)
    not_rn = (got != ref.half().double()).double().mean()
    return float(excess.max()), float(not_rn)


def _bits(y: torch.Tensor) -> torch.Tensor:
    return y.view(torch.int16)


@unittest.skipUnless(_sm70(), "SM70 (V100) only")
class TestSm70Nvfp4Dense(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if _mod()._load() is None:
            raise unittest.SkipTest("SM70 NVFP4 kernels failed to build")

    def test_accuracy_and_rows(self):
        mod = _mod()
        for shape in SHAPES:
            w = _weights(shape)
            gen = torch.Generator(device="cuda")
            gen.manual_seed(1)
            x_all = torch.randn(max(MS), shape.k, device="cuda", generator=gen).half()
            alone = torch.cat(
                [
                    _run(w, x_all[i : i + 1], shape.n)
                    for i in range(mod.DENSE_ROW_EXACT_MAX_ROWS)
                ]
            )
            for m in MS:
                with self.subTest(shape=shape.name, m=m):
                    x = x_all[:m].contiguous()
                    y = _run(w, x, shape.n)
                    self.assertEqual(tuple(y.shape), (m, shape.n))
                    self.assertTrue(bool(torch.isfinite(y).all()))
                    excess, not_rn = _error_stats(y, x, w)
                    # fp32 accumulation over K: far below 2^-15 of sum |x w|.
                    self.assertLess(excess, 2.0**-15)
                    self.assertLess(not_rn, 0.02)
                    if m <= mod.DENSE_ROW_EXACT_MAX_ROWS:
                        self.assertTrue(
                            torch.equal(_bits(y), _bits(alone[:m])),
                            "row differs from its single-row run",
                        )
            del w
            torch.cuda.empty_cache()

    def test_columns_past_n_untouched(self):
        mod = _mod()
        ext = mod._load()
        bufs = mod.dense_buffers(torch.device("cuda"))
        for shape in (
            Shape("tp4_lm_head", HIDDEN, VOCAB // 4),
            Shape("odd", 1024, 1000),
        ):
            w = _weights(shape)
            for m in (1, 5, 16, 17, 64, 129):
                with self.subTest(shape=shape.name, m=m):
                    x = torch.randn(m, shape.k, device="cuda").half()
                    want = mod.sm70_nvfp4_dense_linear(
                        x, w.packed, _gs_tensor(w.gs), shape.n, bufs
                    )
                    out = torch.full(
                        (m, shape.n + 72), 7.0, dtype=torch.float16, device="cuda"
                    )
                    if m <= mod.DENSE_GEMV_MAX_ROWS:
                        tiles, groups = w.packed.shape[:2]
                        kb = mod.dense_kblocks(
                            tiles,
                            groups,
                            torch.cuda.get_device_properties(0).multi_processor_count,
                        )
                        ext.dense_gemv(
                            x,
                            w.packed,
                            _gs_tensor(w.gs),
                            out[:, 8:],
                            shape.n,
                            bufs.workspace,
                            bufs.counters,
                            kb,
                            4,
                            4,
                        )
                    else:
                        ext.packed2_linear(
                            x,
                            w.packed,
                            _gs_tensor(w.gs),
                            out,
                            8,
                            shape.n,
                            bufs.scratch,
                            7,
                        )
                    got = out[:, 8 : 8 + shape.n]
                    if m <= mod.DENSE_GEMV_MAX_ROWS:
                        self.assertTrue(torch.equal(_bits(got), _bits(want)))
                    else:
                        # cuBLAS picks its kernel by the run's shape: another
                        # run length can round the fp32 sum differently.
                        self.assertLess(_error_stats(got, x, w)[0], 2.0**-15)
                    self.assertTrue(bool((out[:, :8] == 7.0).all()))
                    self.assertTrue(bool((out[:, 8 + shape.n :] == 7.0).all()))

    def test_graph_replay(self):
        # k/v (13 blocks per tile) and q (5) run the cross-block reduction; the
        # counters must be back at zero after every launch.
        mod = _mod()
        for shape in (Shape("tp4_kv", HIDDEN, HEAD_DIM), Shape("tp4_q", HIDDEN, 1024)):
            w = _weights(shape)
            for m in (1, 4, 16, 40):
                with self.subTest(shape=shape.name, m=m):
                    x = torch.randn(m, shape.k, device="cuda").half()
                    gs = _gs_tensor(w.gs)
                    bufs = mod.dense_buffers(x.device)
                    out = mod.sm70_nvfp4_dense_linear(x, w.packed, gs, shape.n, bufs)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        out = mod.sm70_nvfp4_dense_linear(
                            x, w.packed, gs, shape.n, bufs
                        )
                    for seed in range(3):
                        x.copy_(
                            torch.randn(
                                m,
                                shape.k,
                                device="cuda",
                                generator=torch.Generator(device="cuda").manual_seed(
                                    seed
                                ),
                            ).half()
                        )
                        graph.replay()
                        torch.cuda.synchronize()
                        want = mod.sm70_nvfp4_dense_linear(
                            x, w.packed, gs, shape.n, bufs
                        )
                        self.assertTrue(torch.equal(_bits(out), _bits(want)))
                    self.assertEqual(int(bufs.counters.abs().sum()), 0)

    def test_layer_path_vs_marlin(self):
        from sglang.srt.environ import envs
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            _sm70_marlin_v100_gemm_op,
            apply_fp4_marlin_linear,
            prepare_nvfp4_layer_for_marlin,
        )

        def layer_for(w: Weights, shape: Shape) -> torch.nn.Module:
            layer = torch.nn.Module()
            layer.quant_config = SimpleNamespace(group_size=16)
            layer.output_size_per_partition = shape.n
            layer.input_size_per_partition = shape.k
            layer.params_dtype = torch.float16
            layer.weight = torch.nn.Parameter(w.codes.clone(), requires_grad=False)
            layer.weight_scale = torch.nn.Parameter(
                w.scales.clone(), requires_grad=False
            )
            layer.weight_global_scale = torch.nn.Parameter(
                torch.tensor(w.gs, dtype=torch.float32, device="cuda"),
                requires_grad=False,
            )
            return layer

        def apply(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
            return apply_fp4_marlin_linear(
                input=x,
                weight=layer.weight,
                weight_scale=layer.weight_scale,
                weight_global_scale=layer.weight_global_scale,
                workspace=layer.workspace,
                size_n=layer.output_size_per_partition,
                size_k=layer.input_size_per_partition,
                bias=None,
            )

        have_marlin = _sm70_marlin_v100_gemm_op() is not None
        # Keep every prepared layer alive: the GLM GEMV (Marlin path, M <= 4)
        # caches its pack by weight address, and a freed weight's address can
        # come back for the next layer of the same size.
        keep = []
        for shape in (
            Shape("tp4_q", HIDDEN, 1024),
            Shape("tp4_kv", HIDDEN, HEAD_DIM),
            Shape("tp2_down", INTER // 2, HIDDEN),
        ):
            w = _weights(shape)
            with envs.SGLANG_OPT_SM70_NVFP4_DENSE.override(True):
                dense = layer_for(w, shape)
                prepare_nvfp4_layer_for_marlin(dense)
            self.assertEqual(dense.weight.dtype, torch.int64)
            self.assertTrue(torch.equal(dense.weight, w.packed))
            marlin = None
            if have_marlin:
                with envs.SGLANG_OPT_SM70_NVFP4_DENSE.override(False):
                    marlin = layer_for(w, shape)
                    prepare_nvfp4_layer_for_marlin(marlin)
            keep += [dense, marlin]
            for m in (1, 3, 16, 17, 64, 129, 512):
                with self.subTest(shape=shape.name, m=m):
                    x = torch.randn(1, m, shape.k, device="cuda").half()
                    y = apply(dense, x)
                    self.assertEqual(tuple(y.shape), (1, m, shape.n))
                    x2 = x.reshape(m, shape.k)
                    y2 = y.reshape(m, shape.n)
                    self.assertTrue(torch.equal(_bits(y2), _bits(_run(w, x2, shape.n))))
                    if marlin is None:
                        continue
                    ref = x2.double() @ w.w64.T
                    ym = apply(marlin, x).reshape(m, shape.n)
                    err_dense = float(
                        (y2[:, w.cols].double() - ref).pow(2).mean().sqrt()
                    )
                    err_marlin = float(
                        (ym[:, w.cols].double() - ref).pow(2).mean().sqrt()
                    )
                    self.assertLessEqual(err_dense, err_marlin * 1.01 + 1e-12)


if __name__ == "__main__":
    unittest.main()
