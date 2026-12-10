import sys

import pytest
import torch

from sglang.kernels.ops.speculative.dflash import dflash_grouped_conv
from sglang.kernels.ops.speculative.dflash_grouped_conv import (
    conv_finish_add_rmsnorm,
    conv_finish_fp32_residual_applies,
)
from sglang.srt.models.dflash import _grouped_conv
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.parametrize("num_tokens", [0, 1, 2304])
@pytest.mark.parametrize("block_size,taps", [(8, 2), (5, 3)])
def test_matches_reference(num_tokens, block_size, taps):
    hidden_size, group_size = 7168, 16
    num_groups = hidden_size // group_size
    gen = torch.Generator(device="cuda").manual_seed(num_tokens * 10 + taps)
    hidden = torch.randn(
        num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    delta = torch.randn(
        num_tokens, taps, num_groups, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    base = torch.randn(
        taps, hidden_size, device="cuda", dtype=torch.bfloat16, generator=gen
    )

    out = dflash_grouped_conv(hidden, delta, base, block_size, group_size, taps)
    if num_tokens == 0:
        assert out.shape == hidden.shape
        return
    ref = _grouped_conv(hidden, delta, base, block_size, num_groups, group_size, taps)
    # The reference returns extra rows for a batch shorter than `taps - 1`.
    ref = ref[:num_tokens]
    if taps == 2:
        # The shipped DFlash2 drafts (conv_kernel_size 2) match bit for bit.
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
    else:
        torch.testing.assert_close(out, ref)


@pytest.mark.parametrize("num_tokens", [4, 8, 24])
@pytest.mark.parametrize("block_size", [4, 8])
def test_finish_add_rmsnorm_fp32_residual(num_tokens, block_size):
    # An FP16 draft (Qwen4 DFlash2 on V100): FP16 sublayer output, FP32 residual of
    # bf16-sized magnitude, deltas sliced from the [side, tap, group] projection.
    hidden_size, group_size, taps, eps = 2048, 16, 2, 1e-6
    num_groups = hidden_size // group_size
    gen = torch.Generator(device="cuda").manual_seed(num_tokens * 10 + block_size)

    def randn(*shape, dtype=torch.float16):
        return torch.randn(*shape, device="cuda", dtype=dtype, generator=gen)

    hidden = randn(num_tokens, hidden_size)
    projection = randn(num_tokens, 2, taps, num_groups)
    deltas = projection[:, 1]
    base = randn(taps, hidden_size)
    residual = randn(num_tokens, hidden_size, dtype=torch.float32) * 3e4
    weight = randn(hidden_size)
    assert conv_finish_fp32_residual_applies(
        hidden, residual, block_size=block_size, taps=taps, num_groups=num_groups
    )

    out, residual_out = conv_finish_add_rmsnorm(
        hidden, deltas, base, residual, weight, eps, block_size=block_size
    )
    conv = _grouped_conv(
        hidden.float(),
        deltas.float(),
        base.float(),
        block_size,
        num_groups,
        group_size,
        taps,
    )
    summed = conv + residual
    normed = summed * torch.rsqrt(summed.pow(2).mean(dim=-1, keepdim=True) + eps)
    assert out.dtype == torch.float16 and residual_out.dtype == torch.float32
    torch.testing.assert_close(residual_out, summed, rtol=1e-6, atol=1e-3)
    torch.testing.assert_close(out, (normed * weight.float()).half())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
