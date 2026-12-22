"""SM70 W4A16 (compressed-tensors int4, symmetric, group 128) candidates on V100.

us per call on the Sophon thinker's TP4 per-rank linears, for:

  fp16_linear    F.linear on the dequantized fp16 weight (reference, 4x the bytes)
  marlin_u4b8    marlin_v100 dense marlin_gemm, uint4b8, logical scales
  marlin_u4zp    marlin_v100 dense marlin_gemm, uint4 with fp16 zero point 8 * s
  turbomind      TurboMind awq_gemm_out after uint4_prepare (zero point 8)
  tm_dequant_mm  TurboMind awq_dequantize_out + cuBLAS
  small_m        sm70_w4a16.small_m_linear (M <= 32), tuned config
  dispatch       SM70CompressedTensorsWNA16.apply_weights (what the server runs)

Each timed call uses a different weight copy (the copies exceed the 6 MB L2
several times) and a run of calls is captured in one CUDA graph and replayed, as
decode runs. --sweep times every small_m config instead.

  python test/manual/kernels/bench_sm70_w4a16.py [--ms 1,8,..] [--shapes gate_up_proj,..]
      [--names turbomind,small_m,..] [--sweep] [--json out.json]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math

import torch
import torch.nn.functional as F

G = 128
SHAPES = {  # per-rank (N, K) at TP4
    "qkv_proj": (3584, 5120),
    "o_proj": (5120, 1536),
    "in_proj_qkvz": (4096, 5120),
    "out_proj": (5120, 1536),
    "gate_up_proj": (8704, 5120),
    "down_proj": (5120, 4352),
}
DEFAULT_MS = (1, 2, 3, 4, 5, 8, 9, 16, 17, 24, 32, 64, 128, 256, 384, 512, 2048, 4096)
NAMES = ("fp16_linear", "marlin_u4b8", "marlin_u4zp", "turbomind", "tm_dequant_mm",
         "small_m", "dispatch")


class Copy:
    """One random checkpoint-format weight in every candidate's layout."""

    def __init__(self, n: int, k: int, names) -> None:
        from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_sm70 import (
            SM70CompressedTensorsWNA16,
        )

        codes = torch.randint(0, 16, (n, k), device="cuda", dtype=torch.int32)
        shifts = torch.arange(0, 32, 4, device="cuda", dtype=torch.int32)
        packed = (codes.view(n, k // 8, 8) << shifts).sum(-1, dtype=torch.int64)
        packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
        scale = (torch.rand(n, k // G, device="cuda") * 0.03 + 0.002).half()
        logical = scale.t().contiguous()
        if "fp16_linear" in names:
            self.fp16 = ((codes - 8).half() * scale.repeat_interleave(G, 1)).contiguous()
        if {"marlin_u4b8", "marlin_u4zp"} & set(names):
            from sglang.srt.layers.quantization.marlin_utils import _sm70_marlin_v100_repack_ops

            repack, _ = _sm70_marlin_v100_repack_ops()
            empty = torch.empty(0, dtype=torch.int32, device="cuda")
            self.marlin_q = repack(packed.t().contiguous(), empty, k, n, 4)
            self.marlin_s = logical
            self.marlin_zp = (logical * 8).contiguous()
        self.scheme = SM70CompressedTensorsWNA16("group", 4, G, True, None)
        self.layer = torch.nn.Module()
        with torch.device("cuda"):
            self.scheme.create_weights(self.layer, n, k, [n], k, torch.float16,
                                       lambda *a, **kw: None)
        self.layer.weight_packed.data.copy_(packed)
        self.layer.weight_scale.data.copy_(scale)
        self.scheme.process_weights_after_loading(self.layer)
        self.w = self.layer.sm70_w4a16_weight
        self.s = self.layer.sm70_w4a16_scales
        self.k_ld, self.q_ld = self.layer.sm70_w4a16_ld


class Candidates:
    def __init__(self, n: int, k: int) -> None:
        from sglang.kernels.ops.gemm import sm70_w4a16
        from sglang.srt.layers.quantization.marlin_utils import (
            _sm70_marlin_v100_gemm_op,
            marlin_make_workspace,
        )
        from sglang.srt.layers.quantization.utils import get_scalar_types

        self.n, self.k = n, k
        self.k4 = sm70_w4a16
        self.tm = torch.ops.sglang_sm70_turbomind
        self.marlin = _sm70_marlin_v100_gemm_op()
        self.ws = marlin_make_workspace(torch.device("cuda"))
        self.types = get_scalar_types()[1]
        self.dense = torch.empty(k, n, dtype=torch.float16, device="cuda")
        self.config = None

    def fp16_linear(self, x, c):
        return F.linear(x, c.fp16)

    def marlin_u4b8(self, x, c):
        return self.marlin(x, None, c.marlin_q, None, c.marlin_s, None, None, None, None,
                           None, self.ws, self.types.uint4b8.id, x.shape[0], self.n,
                           self.k, True, False, True, False)

    def marlin_u4zp(self, x, c):
        return self.marlin(x, None, c.marlin_q, None, c.marlin_s, None, None, c.marlin_zp,
                           None, None, self.ws, self.types.uint4.id, x.shape[0], self.n,
                           self.k, True, False, True, True)

    def turbomind(self, x, c):
        out = torch.empty(x.shape[0], self.n, dtype=torch.float16, device=x.device)
        self.tm.awq_gemm_out(out, x, c.w, c.s, G, c.k_ld, c.q_ld, False)
        return out

    def tm_dequant_mm(self, x, c):
        self.tm.awq_dequantize_out(self.dense, c.w, c.s, G)
        return x @ self.dense

    def small_m(self, x, c):
        if x.shape[0] > self.k4.MAX_M:
            raise ValueError("M > 32")
        return self.k4.small_m_linear(x, c.w, c.s, config=self.config)

    def dispatch(self, x, c):
        return c.scheme.apply_weights(c.layer, x, None)


def time_graph(fn, xs, copies, reps):
    for x, c in zip(xs, copies):
        fn(x, c)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for x, c in zip(xs, copies):
            fn(x, c)
        with torch.cuda.graph(graph, stream=stream):
            for x, c in zip(xs, copies):
                fn(x, c)
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    best = math.inf
    for _ in range(3):
        start.record()
        for _ in range(reps):
            graph.replay()
        end.record()
        end.synchronize()
        best = min(best, start.elapsed_time(end) * 1000 / (reps * len(xs)))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default=",".join(map(str, DEFAULT_MS)))
    ap.add_argument("--shapes", default=",".join(SHAPES))
    ap.add_argument("--names", default=",".join(NAMES))
    ap.add_argument("--sweep", action="store_true", help="time every small_m config")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    assert torch.cuda.get_device_capability() == (7, 0), "V100 only"
    ms = [int(v) for v in args.ms.split(",")]
    names = args.names.split(",")
    torch.manual_seed(0)
    results = {}
    for shape in args.shapes.split(","):
        n, k = SHAPES[shape]
        nc = max(2, math.ceil(64e6 / (n * k * 2)))
        copies = [Copy(n, k, names) for _ in range(nc)]
        cand = Candidates(n, k)
        w4 = n * k // 2 + n * k // G * 2
        bound = w4 / 800e3  # us at 800 GB/s
        print(f"\n== {shape} N={n} K={k} copies={nc}: int4+scales {w4 / 1e6:.2f} MB "
              f"(>= {bound:.1f} us at 800 GB/s)")
        if args.sweep:
            names_run = []
        else:
            names_run = names
            print("M     " + "".join(f"{nm:>14}" for nm in names_run))
        for m in ms:
            xs = [torch.randn(m, k, device="cuda", dtype=torch.float16) for _ in range(nc)]
            reps = 5 if m >= 512 else 20
            row = {}
            for nm in names_run:
                try:
                    row[nm] = time_graph(getattr(cand, nm), xs, copies, reps)
                except Exception:  # noqa: BLE001
                    row[nm] = float("nan")
            if args.sweep and m <= cand.k4.MAX_M:
                tiles = -(-m // 8)
                for cols, warps, unroll in itertools.product((1, 2, 4), (1, 2, 4, 8, 16), (1, 2, 4)):
                    if warps * tiles * 64 * cols * 4 > 48 * 1024 or n % (8 * cols):
                        continue
                    cand.config = (cols, warps, unroll)
                    row[f"{cols},{warps},{unroll}"] = time_graph(cand.small_m, xs, copies, reps)
                cand.config = None
                best = sorted(row.items(), key=lambda kv: kv[1])[:5]
                print(f"M={m:<4} " + "  ".join(f"({c}) {t:5.1f}" for c, t in best))
            elif not args.sweep:
                print(f"{m:<6}" + "".join(f"{row[nm]:14.1f}" for nm in names_run))
            results.setdefault(shape, {})[m] = row
        del copies, cand
        torch.cuda.empty_cache()
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
