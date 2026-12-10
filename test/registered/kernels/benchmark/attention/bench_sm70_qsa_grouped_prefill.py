"""QSA sparse chunk-prefill of one Qwen4-35B-A3B layer at TP 4 on SM70 (4 q heads
per KV head, head dim 256, fp16 KV, 2051 selected positions per row).

Providers, all with the same contract (one request, logical indices resolved
through req_to_token):

- ``grouped``: ``sm70_qsa_grouped_prefill``, 16 rows per position // 16 on tensor
  cores over the union of their selections (the default for this shape).
- ``per_query``: ``sm70_cuda_qsa_prefill``, one CTA per query row (the kernel it
  replaces here; still the one for Qwen3.8's 6 heads and E5M2 caches).
- ``packed_triton``: the generic path, every context token packed into a scratch
  buffer, then Triton sparse prefill.

Selections are synthetic: 512 blocks of 4 plus the 3 latest positions, ascending,
half of each row's blocks common to its 16-position group. Mean union per group:
2.1K, 6.0K, 14K and 5.9K positions for the first four shapes (indexer selections
of a real prompt measured 2.1K, 6.0K, 17K and 5.9K). Floors per call from those real
unions: tensor-core work 0.32 / 0.92 / 2.64 / 0.89 ms; reading each group's
union K and V from HBM once (no L2 reuse between groups) 0.60 / 1.74 / 5.0 /
1.69 ms.
"""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=240,
    stage="base-b-kernel-benchmark",
    runner_config="1-gpu-large",
    disabled="SM70 V100 worktree only; do not register GPU CI",
)

TOPK = 2051
# name -> (earlier context, query rows): a 4096-row chunk after 0, 4096, 30000 and
# 500000 tokens, and the second chunk of an 8100-token prompt. Past 128K tokens the
# backend runs the per-query kernel (qwen_sparse_attn_backend.
# _SM70_QSA_GROUPED_PREFILL_MAX_SEQ_LEN); the 500K shape shows why.
SHAPES = {
    "c4096_p0": (0, 4096),
    "c4096_p4096": (4096, 4096),
    "c4096_p30000": (30000, 4096),
    "p8100_chunk2": (4096, 4004),
    "c4096_p500000": (500000, 4096),
}
_CASES = {}


def _case(shape):
    if shape not in _CASES:
        from sglang.test.kernels.qsa_prefill import make_case

        prefix, rows = SHAPES[shape]
        _CASES[shape] = make_case(prefix, rows, TOPK, seed=0, shared=0.5)
    return _CASES[shape]


def _packed_triton(case, scale):
    import torch.nn.functional as F

    from sglang.srt.layers.attention.qsa.sparse_attn import (
        pack_qsa_prefill_kv,
        sparse_gqa_fwd_interface_triton_ck,
    )

    rows = case["q"].shape[0]
    seq_len = int(case["seq_lens"][0])
    cu_q = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    cu_k = F.pad(case["seq_lens"].cumsum(0), (1, 0)).int()
    packed_k, packed_v = pack_qsa_prefill_kv(
        k=case["k"],
        v=case["v"],
        req_to_token=case["req_to_token"],
        req_indices=case["req_indices"],
        cu_k=cu_k,
        total_k=seq_len,
        max_k=seq_len,
        output_dtype=torch.float16,
    )
    return sparse_gqa_fwd_interface_triton_ck(
        case["q"],
        packed_k,
        packed_v,
        case["indices"],
        cu_q,
        cu_k,
        case["seq_lens"],
        scale,
        max_q=rows,
    )


@marker.parametrize("shape", list(SHAPES), ["p8100_chunk2"])
@marker.benchmark("provider", ["grouped", "per_query", "packed_triton"])
def benchmark(shape: str, provider: str):
    if torch.cuda.get_device_capability() != (7, 0):
        marker.skip("SM70 (V100) only")
    from sglang.test.kernels.qsa_prefill import SCALE, run_grouped, run_per_query

    case = _case(shape)
    if provider == "grouped":
        fn = lambda: run_grouped(case, SCALE)
    elif provider == "per_query":
        fn = lambda: run_per_query(case, SCALE)
    else:
        fn = lambda: _packed_triton(case, SCALE)
    return marker.do_bench(
        fn,
        use_cuda_graph=False,
        warmup_iters=30,
        estimated_time_ms=400,
        disable_log_bandwidth=True,
    )


if __name__ == "__main__":
    benchmark.run()
