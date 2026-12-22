"""GDN chunked prefill on Volta: per-kernel times, TileLang pair vs the HMMA port.

Times one GDN layer's chunked core at TP 4 shapes (4 key heads; 8 value heads =
Qwen4-35B-A3B, 12 = Qwen3.8-Flash-Next), one sequence, packed V read in place
from the projection rows as in the engine, fp16 state pool:

- TileLang: ``_kkt_inverse_kernel`` + ``_chunk_forward_kernel`` at the value block
  and K reuse mode the engine picks;
- port: kernels 1, 2 and 3 of ``sm70_gdn_chunk_prefill`` (each alone, then the
  whole op), with and without prefix-cache checkpoints.

Each number is the median of CUDA-event times over repeated calls on the same
inputs (state reset before each call), so caches stay warm.

Run on a V100:
    python test/manual/kernels/attention/bench_sm70_gdn_chunk_prefill.py \
        --tokens 1024 4096 8192 --value-heads 8 12
"""

from __future__ import annotations

import argparse
import statistics

import torch

from sglang.kernels.ops.attention.fla.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from sglang.srt.layers.attention.linear.kernels import gdn_chunked_tilelang as gdn

Q_HEADS = 4
DIM = 128


def _timed(fn, reset, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        reset()
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iterations):
        reset()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def _inputs(tokens: int, value_heads: int, seed: int = 41):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    mixed_dim = 2 * Q_HEADS * DIM + value_heads * DIM
    mixed_qkv = (
        torch.randn(tokens, mixed_dim, device="cuda", generator=gen) * 0.1
    ).half()
    gate_a = (
        torch.randn(tokens, value_heads, device="cuda", generator=gen) * 0.1
    ).half()
    gate_b = (
        torch.randn(tokens, value_heads, device="cuda", generator=gen) * 0.1
    ).half()
    a_log = torch.randn(value_heads, device="cuda", generator=gen) * 0.1
    dt_bias = (torch.randn(value_heads, device="cuda", generator=gen) * 0.1).half()
    cu_seqlens = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
    chunk_indices = prepare_chunk_indices(cu_seqlens, 64).to(torch.int32).contiguous()
    chunk_offsets = prepare_chunk_offsets(cu_seqlens, 64).to(torch.int32).contiguous()
    q, k, v, g, beta = gdn.prepare_packed_gdn_sm70(
        mixed_qkv,
        gate_a,
        gate_b,
        q_heads=Q_HEADS,
        value_heads=value_heads,
        a_log=a_log,
        dt_bias=dt_bias,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        copy_v=False,
    )
    initial_state = (
        torch.randn(1, value_heads, DIM, DIM, device="cuda", generator=gen) * 0.01
    ).half()
    return dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        state=initial_state.clone(),
        state_indices=torch.zeros(1, device="cuda", dtype=torch.int32),
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )


def bench_tilelang(case, value_heads: int, warmup: int, iterations: int) -> dict:
    tokens = case["q"].shape[1]
    num_chunks = case["chunk_indices"].shape[0]
    value_block = gdn._default_value_block(1, value_heads, case["q"].device)
    results = {}
    for store in (False, True):
        inverse_kernel = gdn._get_kkt_inverse(Q_HEADS, value_heads)
        forward_kernel = gdn._get_chunk_forward(
            Q_HEADS,
            value_heads,
            store,
            False,
            value_block=value_block,
            packed_v=True,
            k_reuse_mode=3,
        )
        output = torch.empty(1, tokens, value_heads, DIM, device="cuda").half()
        checkpoints = torch.empty(
            1, num_chunks if store else 0, value_heads, DIM, DIM, device="cuda"
        ).half()
        inverse = inverse_kernel(
            case["k"], case["beta"], case["cu_seqlens"], case["chunk_indices"]
        )

        def reset():
            case["state"].copy_(case["initial_state"])

        def run_inverse():
            inverse_kernel(
                case["k"], case["beta"], case["cu_seqlens"], case["chunk_indices"]
            )

        def run_forward():
            forward_kernel(
                case["q"],
                case["k"],
                case["v"],
                inverse,
                case["g"],
                case["beta"],
                case["state"],
                case["state_indices"],
                case["cu_seqlens"],
                case["chunk_offsets"],
                DIM**-0.5,
                output,
                checkpoints,
            )

        def run_both():
            run_inverse()
            run_forward()

        tag = "ckpt" if store else "nockpt"
        if not store:
            results["kkt_inverse"] = _timed(run_inverse, reset, warmup, iterations)
        results[f"chunk_forward_{tag}"] = _timed(
            run_forward, reset, warmup, iterations
        )
        results[f"total_{tag}"] = _timed(run_both, reset, warmup, iterations)
    results["value_block"] = value_block
    return results


def bench_port(case, value_heads: int, warmup: int, iterations: int) -> dict:
    from sglang.kernels.ops.attention import sm70_gdn_chunk_prefill as port

    tokens = case["q"].shape[1]
    num_chunks = case["chunk_indices"].shape[0]
    results = {}

    def reset():
        case["state"].copy_(case["initial_state"])

    for store in (False, True):
        output = torch.empty(1, tokens, value_heads, DIM, device="cuda").half()
        checkpoints = torch.empty(
            1, num_chunks, value_heads, DIM, DIM, device="cuda"
        ).half()
        workspace = port.allocate_workspace(tokens, value_heads, "cuda")
        args = dict(
            q=case["q"],
            k=case["k"],
            v=case["v"],
            g_cumsum=case["g"],
            beta=case["beta"],
            scale=DIM**-0.5,
            state=case["state"],
            state_indices=case["state_indices"],
            cu_seqlens=case["cu_seqlens"],
            chunk_indices=case["chunk_indices"],
            chunk_offsets=case["chunk_offsets"],
            output=output,
            checkpoints=checkpoints,
            packed_v=True,
            workspace=workspace,
        )
        tag = "ckpt" if store else "nockpt"
        if not store:
            for stage in (1, 2, 3):
                results[f"kernel{stage}"] = _timed(
                    lambda stage=stage: port.sm70_gdn_chunk_prefill(
                        **args, stages=stage
                    ),
                    reset,
                    warmup,
                    iterations,
                )
        if store:
            call = lambda: port.sm70_gdn_chunk_prefill(**args)
        else:
            # Without checkpoints the engine wrapper still needs a chunk-state
            # buffer for kernel 3; it allocates one per call, as timed here.
            def call():
                ckpt = torch.empty(
                    1, num_chunks, value_heads, DIM, DIM, device="cuda"
                ).half()
                port.sm70_gdn_chunk_prefill(**{**args, "checkpoints": ckpt})

        results[f"total_{tag}"] = _timed(call, reset, warmup, iterations)
    return results


def floors(tokens: int, value_heads: int) -> dict:
    """Bytes and tensor work of one layer, the floor of the three-kernel design."""
    chunks = -(-tokens // 64)
    half = 2
    q_k = 2 * tokens * Q_HEADS * DIM * half
    v_in = tokens * value_heads * DIM * half
    gates = 2 * tokens * value_heads * 4
    out = tokens * value_heads * DIM * half
    state = 2 * value_heads * DIM * DIM * half
    minimal = q_k + v_in + gates + out + state
    a_buf = tokens * value_heads * 64 * half
    vnew = tokens * value_heads * DIM * half
    ckpt = chunks * value_heads * DIM * DIM * half
    # Kernel 1 reads K, g, beta and writes the decayed inverse A. Kernel 2 reads K
    # (per V block CTA: 8x from L2, counted once), V, A, g and writes v_new and
    # the chunk states. Kernel 3 reads Q, K, v_new, chunk states, g, writes O.
    design = (
        (q_k / 2 + gates + a_buf)
        + (q_k / 2 + v_in + a_buf + gates / 2 + vnew + ckpt + state)
        + (q_k + vnew + ckpt + gates / 2 + out)
    )
    # Tensor work per chunk and value head (2 * m * n * k each): K K^T 64x64x128,
    # inverse merges (small), K H 64x128x128, A delta 64x128x64, update
    # 128x128x64, Q K^T 64x64x128, Q H 64x128x128, S v_new 64x128x64.
    per = 2 * (
        64 * 64 * 128
        + 64 * 128 * 128
        + 64 * 128 * 64
        + 128 * 128 * 64
        + 64 * 64 * 128
        + 64 * 128 * 128
        + 64 * 128 * 64
    )
    flops = per * chunks * value_heads
    bw = 820e9  # V100 SXM2 HBM2, practical
    tc = 100e12  # V100 fp16 mma.sync, practical (125 peak)
    return dict(
        minimal_mib=minimal / 2**20,
        design_mib=design / 2**20,
        gflop=flops / 1e9,
        floor_bytes_ms=design / bw * 1e3,
        floor_minimal_ms=minimal / bw * 1e3,
        floor_tensor_ms=flops / tc * 1e3,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[1024, 4096, 8192])
    parser.add_argument("--value-heads", type=int, nargs="+", default=[8, 12])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument(
        "--only", choices=("all", "tilelang", "port"), default="all"
    )
    args = parser.parse_args()
    if torch.cuda.get_device_capability() != (7, 0):
        raise SystemExit("needs a V100 (SM70)")

    for value_heads in args.value_heads:
        for tokens in args.tokens:
            case = _inputs(tokens, value_heads)
            f = floors(tokens, value_heads)
            print(
                f"Hv={value_heads} T={tokens}: floor bytes {f['design_mib']:.1f} MiB "
                f"-> {f['floor_bytes_ms']:.3f} ms (minimal {f['minimal_mib']:.1f} MiB "
                f"-> {f['floor_minimal_ms']:.3f} ms), tensor {f['gflop']:.2f} GFLOP "
                f"-> {f['floor_tensor_ms']:.3f} ms"
            )
            if args.only in ("all", "tilelang"):
                r = bench_tilelang(case, value_heads, args.warmup, args.iterations)
                print(
                    f"  tilelang vb{r['value_block']}: kkt_inverse {r['kkt_inverse']:.3f}"
                    f"  chunk_forward {r['chunk_forward_nockpt']:.3f}"
                    f" (ckpt {r['chunk_forward_ckpt']:.3f})"
                    f"  total {r['total_nockpt']:.3f} (ckpt {r['total_ckpt']:.3f}) ms"
                )
            if args.only in ("all", "port"):
                r = bench_port(case, value_heads, args.warmup, args.iterations)
                print(
                    f"  port: kernel1 {r['kernel1']:.3f}  kernel2 {r['kernel2']:.3f}"
                    f"  kernel3 {r['kernel3']:.3f}  total {r['total_nockpt']:.3f}"
                    f" (ckpt {r['total_ckpt']:.3f}) ms"
                )


if __name__ == "__main__":
    main()
