"""Qwen4-35B-A3B NVFP4 routed experts at TP4 on SM70: Marlin against the prefill kernel.

One MoE layer per call (E = 256, top-8, hidden 2048, I = 128 per rank). Before
every timed call a 64 MB write evicts L2, so weights and activations come from
HBM as in a real layer of a long prompt. Per-kernel device times come from
torch.profiler (median over the iterations); "block" is the sum of every
kernel of one call, the time the layer's routed experts occupy the GPU.

Usage:
  python bench_sm70_nvfp4_moe_prefill.py [--impl marlin,prefill] [--m 170,4096]
      [--tile 64] [--skew] [--shape qwen38]

  --impl prefill16 (or 32, 48, 64) forces that tile height; "prefill" lets the
  op choose (or takes --tile).
"""

from __future__ import annotations

import argparse
import statistics
from collections import defaultdict

import torch

E = 256
H = 2048
I = 128
TOPK = 8
SHAPES_M = [170, 370, 850, 1024, 2450, 4004, 4096, 8192]
# (experts, top-k, hidden, I per rank) at TP4.
SHAPES = {"qwen4": (E, TOPK, H, I), "qwen38": (512, 10, 2560, 160)}


def make_layer(gen: torch.Generator, e: int = E, h: int = H, inter: int = I):
    import sglang.srt.layers.quantization  # noqa: F401  (import order)
    from sglang.srt.hardware_backend.gpu.quantization.gptq_kernels import (
        gptq_marlin_moe_repack,
    )
    from sglang.srt.layers.quantization.marlin_utils import (
        sm70_nvfp4_marlin_process_global_scale,
        sm70_nvfp4_marlin_process_scales,
    )

    out = []
    for n, k in ((2 * inter, h), (h, inter)):
        raw = torch.randint(
            0, 256, (e, n, k // 2), dtype=torch.uint8, device="cuda", generator=gen
        )
        scales = (torch.rand(e, n, k // 16, device="cuda", generator=gen) + 0.5).to(
            torch.float8_e4m3fn
        )
        gscale = torch.rand(e, device="cuda", generator=gen) * 0.01 + 0.005
        packed = gptq_marlin_moe_repack(
            raw.view(torch.int32).transpose(1, 2).contiguous(),
            torch.empty((e, 0), dtype=torch.int32, device="cuda"),
            k,
            n,
            4,
        )
        enc, factor = sm70_nvfp4_marlin_process_scales(
            scales.transpose(1, 2).contiguous(), torch.float16
        )
        g = sm70_nvfp4_marlin_process_global_scale(gscale, torch.float16) / factor
        del raw
        out.append((packed, enc, g))
    return out


def make_routes(m: int, gen: torch.Generator, skew: bool, e: int = E, topk: int = TOPK):
    if skew:
        # Zipf-like expert popularity (rank r has weight 1 / (r + 8)).
        pop = 1.0 / (torch.arange(e, device="cuda", dtype=torch.float32) + 8.0)
        pop = pop[torch.randperm(e, device="cuda", generator=gen)]
        ids = torch.multinomial(pop.expand(m, e), topk, replacement=False, generator=gen)
    else:
        ids = torch.argsort(torch.rand(m, e, device="cuda", generator=gen), dim=1)[
            :, :topk
        ]
    wts = torch.rand(m, topk, device="cuda", generator=gen) * 0.2 + 0.01
    return ids.int().contiguous(), wts


def run_marlin(x, layer, ids, wts):
    from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
        fused_marlin_moe,
    )

    (w13, s13, g13), (w2, s2, g2) = layer
    return fused_marlin_moe(
        hidden_states=x,
        w1=w13,
        w2=w2,
        w1_scale=s13,
        w2_scale=s2,
        gating_output=x.new_empty((x.shape[0], w13.shape[0]), dtype=torch.float32),
        topk_weights=wts,
        topk_ids=ids,
        global_num_experts=-1,
        expert_map=None,
        is_expert_parallel=False,
        w1_global_scale=g13,
        w2_global_scale=g2,
        workspace=None,
        num_bits=4,
        is_k_full=True,
        inplace=False,
        routed_scaling_factor=None,
        clamp_limit=None,
        activation="silu",
        is_gated=True,
    )


def run_prefill(x, layer, ids, wts, tile=None):
    from sglang.kernels.ops.moe.sm70_nvfp4_moe_prefill import sm70_nvfp4_moe_prefill

    (w13, s13, g13), (w2, s2, g2) = layer
    return sm70_nvfp4_moe_prefill(
        x, w13, w2, s13, s2, g13, g2, ids, wts, block_m=tile
    )


def classify(name: str) -> str:
    n = name.lower()
    if "bitwise_not" in n:
        return "flush"
    if "marlin" in n or "nvfp4_moe_prefill" in n or "grouped_gemm" in n:
        return "gemm"
    if "align" in n or "count_and_sort" in n or "sort" in n:
        return "align"
    if "silu" in n or "act_and_mul" in n or "activation" in n:
        return "act"
    if "sum_reduce" in n or "moe_sum" in n:
        return "sum"
    if "memset" in n or "zero" in n or ("fill" in n):
        return "fill"
    return "other:" + name[:60]


def profile(fn, iters: int = 20, warmup: int = 3):
    """Median per-category device time (ms) of one call, L2 flushed before each."""
    flush = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    from torch.profiler import ProfilerActivity
    from torch.profiler import profile as tprof

    with tprof(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            flush.bitwise_not_()
            fn()
        torch.cuda.synchronize()
    events = [
        e
        for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.CUDA and e.device_time > 0
    ]
    events.sort(key=lambda e: e.time_range.start)
    calls = []
    cur = None
    for e in events:
        cat = classify(e.name)
        if cat == "flush":
            cur = defaultdict(list)
            calls.append(cur)
            continue
        if cur is None:
            continue
        cur[cat].append(e.device_time / 1000.0)
    per_cat = defaultdict(list)
    for c in calls:
        gemms = c.get("gemm", [])
        if len(gemms) >= 2:
            per_cat["gate_up"].append(gemms[0])
            per_cat["down"].append(gemms[-1])
        for k, v in c.items():
            if k != "gemm":
                per_cat[k].append(sum(v))
        per_cat["block"].append(sum(sum(v) for v in c.values()))
    return {k: statistics.median(v) for k, v in per_cat.items()}


def wall(fn, iters: int = 20) -> float:
    """Median wall time per call (ms, CUDA events), L2 flushed before each."""
    flush = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        flush.fill_(1)
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    return statistics.median(times)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--impl", default="marlin")
    p.add_argument("--m", default=",".join(map(str, SHAPES_M)))
    p.add_argument("--tile", type=int, default=None)
    p.add_argument("--skew", action="store_true")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument(
        "--shape",
        default="qwen4",
        choices=sorted(SHAPES),
        help="qwen4: E 256, top-8, hidden 2048, I 128; qwen38: E 512, top-10, hidden 2560, I 160",
    )
    args = p.parse_args()
    assert torch.cuda.get_device_capability() == (7, 0), "SM70 (V100) only"
    e, topk, h, inter = SHAPES[args.shape]
    gen = torch.Generator(device="cuda")
    gen.manual_seed(0)
    layer = make_layer(gen, e, h, inter)
    impls = args.impl.split(",")
    print(
        f"{'impl':>8} {'M':>6} {'gate_up':>8} {'down':>8} {'act':>7} {'align':>7} "
        f"{'sum':>7} {'other':>7} {'block':>8} {'wall':>8}  (ms)"
    )
    for m in [int(v) for v in args.m.split(",")]:
        x = torch.randn(m, h, device="cuda", generator=gen).half()
        ids, wts = make_routes(m, gen, args.skew, e, topk)
        for impl in impls:
            if impl == "marlin":
                fn = lambda: run_marlin(x, layer, ids, wts)  # noqa: E731
            else:
                # "prefill" = the op's own tile choice (or --tile); "prefill32" forces 32.
                tile = int(impl[len("prefill"):]) if impl != "prefill" else args.tile
                fn = lambda: run_prefill(x, layer, ids, wts, tile)  # noqa: E731
            r = profile(fn, args.iters)
            w = wall(fn, args.iters)
            other = sum(v for k, v in r.items() if k.startswith("other") or k == "fill")
            print(
                f"{impl:>8} {m:>6} {r.get('gate_up', 0):8.3f} {r.get('down', 0):8.3f} "
                f"{r.get('act', 0):7.3f} {r.get('align', 0):7.3f} {r.get('sum', 0):7.3f} "
                f"{other:7.3f} {r.get('block', 0):8.3f} {w:8.3f}"
            )
            unknown = [k for k in r if k.startswith("other")]
            if unknown:
                print("   other kernels:", unknown)


if __name__ == "__main__":
    main()
