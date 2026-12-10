"""FP16 projections for 2-4 token rows (CUDA cores) and 5-16 rows (tensor cores)."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs

# (rows, output features, input features) -> (threads, lanes per output).
# Shapes where cuBLAS is faster deliberately stay on the existing path.
_CONFIGS = {
    (2, 24, 2560): (64, 32),
    (2, 640, 2560): (256, 32),
    (2, 1, 2560): (64, 32),
    (2, 2560, 2560): (128, 32),
    (4, 24, 2560): (64, 32),
    (4, 640, 2560): (128, 32),
    (4, 2560, 2560): (64, 32),
    (2, 4096, 2560): (256, 32),
    (4, 4096, 2560): (64, 32),
    (2, 3584, 2560): (64, 32),
    (4, 3584, 2560): (64, 32),
    (2, 2560, 1536): (64, 32),
    (4, 2560, 1536): (128, 16),
    (2, 320, 2560): (256, 32),
    (4, 320, 2560): (256, 32),
    (2, 2560, 160): (128, 8),
    (4, 2560, 160): (128, 8),
    (2, 512, 2560): (256, 32),
    (4, 512, 2560): (256, 32),
    (2, 62080, 2560): (128, 32),
    (4, 62080, 2560): (128, 32),
    # Qwen4-35B-A3B TP4, swept on V100 against cuBLAS;
    # (4, 1, 2048) stays on cuBLAS.
    (2, 256, 2048): (256, 32),
    (3, 256, 2048): (256, 32),
    (4, 256, 2048): (256, 32),
    (2, 16, 2048): (64, 32),
    (3, 16, 2048): (64, 32),
    (4, 16, 2048): (64, 32),
    (2, 2048, 128): (256, 8),
    (3, 2048, 128): (256, 8),
    (4, 2048, 128): (256, 8),
    (2, 1, 2048): (128, 32),
    (3, 1, 2048): (128, 32),
    (2, 62080, 2048): (64, 32),
    (3, 62080, 2048): (64, 32),
    (4, 62080, 2048): (64, 32),
    (2, 640, 2048): (64, 32),
    (3, 640, 2048): (256, 32),
    (4, 640, 2048): (128, 32),
    (2, 3072, 2048): (128, 16),
    (3, 3072, 2048): (128, 16),
    (4, 3072, 2048): (128, 16),
    (2, 2560, 2048): (128, 32),
    (3, 2560, 2048): (64, 32),
    (4, 2560, 2048): (128, 16),
    (2, 2048, 1024): (128, 32),
    (3, 2048, 1024): (128, 32),
    (4, 2048, 1024): (128, 32),
}


# (output features, input features) -> (warps along N, warps along K, K steps in flight)
# for 5-16 rows, swept on V100 against cuBLAS at 8, 12 and 16 rows with a cold L2.
# One config per shape, never per row count, so a row's result does not depend on
# how many rows share the call. The table is keyed by weight shape only: every fp16
# projection of a listed shape takes this kernel at 5-16 rows, whichever model owns
# it. Today that is Qwen4-35B-A3B TP4 (router, GDN b/a, shared expert down, lm_head,
# and GDN qkvz, which has the draft gate_up's shape) and its DFlash2 draft.
# sm70_fixed_order_gemm does the same arithmetic for up to 8 rows on any shape, FP8
# weights and bias; this kernel is faster on the shapes below and covers 9-16 rows.
# Shapes in sm70_dense_gemv._ROW_EXACT (GLM-5.3 TP8) must stay out: the draft's
# down projection (2048, 1536) is GLM's q_b, and GLM keeps cuBLAS at 5-16 rows.
_TC_CONFIGS = {
    (16, 2048): (1, 8, 4),
    (256, 2048): (1, 8, 4),
    (2048, 128): (4, 1, 2),
    (62080, 2048): (1, 4, 4),
    # Draft: qkv, o_proj, gate_up, conv kernel_projection, context fc whole
    # and split by output columns across four ranks.
    (768, 2048): (2, 4, 2),
    (2048, 512): (1, 2, 2),
    (3072, 2048): (1, 2, 2),
    (512, 2048): (1, 8, 2),
    (2048, 10240): (1, 4, 2),
    (512, 10240): (1, 16, 2),
}


def _tc_rows(rows):
    return 5 <= rows <= 16


def shape_supported(x, weight):
    return envs.SGLANG_SM70_MTP_SMALL_GEMM.get() and (
        (x.shape[0], *weight.shape) in _CONFIGS
        or (_tc_rows(x.shape[0]) and tuple(weight.shape) in _TC_CONFIGS)
    )


@cache_once
def _module(rows, threads, lanes):
    return load_jit(
        "sm70_small_gemm",
        rows,
        threads,
        lanes,
        cuda_files=["elementwise/sm70_small_gemm.cuh"],
        cuda_wrappers=[
            ("run", f"sglang::sm70_small_gemm::run<{rows},{threads},{lanes}>")
        ],
    )


@cache_once
def _tc_module(groups, warps_n, warps_k, steps):
    return load_jit(
        "sm70_small_gemm_tc",
        groups,
        warps_n,
        warps_k,
        steps,
        cuda_files=["elementwise/sm70_small_gemm_tc.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"sglang::sm70_small_gemm_tc::run<{groups},{warps_n},{warps_k},{steps}>",
            )
        ],
    )


def linear(x, weight):
    if _tc_rows(x.shape[0]):
        out = torch.empty(
            (x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device
        )
        groups = (x.shape[0] + 7) // 8
        _tc_module(groups, *_TC_CONFIGS[tuple(weight.shape)]).run(x, weight, out)
        return out
    threads, lanes = _CONFIGS[(x.shape[0], *weight.shape)]
    return linear_with(x, weight, threads, lanes)


def linear_with(x, weight, threads, lanes):
    """x has 2-4 rows; threads per block and lanes per output are explicit."""
    out = torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    _module(x.shape[0], threads, lanes).run(x, weight, out)
    return out
