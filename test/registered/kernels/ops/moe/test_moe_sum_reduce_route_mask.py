"""moe_sum_reduce_triton with ``topk_ids``: routes with a negative expert id are
skipped, so their rows may hold anything (the SM70 Marlin MoE leaves them
unwritten) and the result equals the sum over a zero-filled input, bit for bit.
"""

from __future__ import annotations

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(
    est_time=30,
    stage="base-b-kernel-unit",
    runner_config="1-gpu-large",
    disabled="SM70 V100 worktree only; do not register GPU CI",
)


def _sum(x, scale, ids=None):
    from sglang.kernels.ops.moe.fused_moe_triton_kernels import moe_sum_reduce_triton

    out = torch.empty(x.shape[0], x.shape[2], device=x.device, dtype=x.dtype)
    moe_sum_reduce_triton(x, out, scale, topk_ids=ids)
    return out


@unittest.skipUnless(torch.cuda.is_available(), "CUDA only")
class TestMoeSumReduceRouteMask(CustomTestCase):
    def test_masked_equals_zero_filled(self):
        gen = torch.Generator(device="cuda").manual_seed(0)
        for m, topk, hidden, scale, id_dtype in [
            (1, 8, 2048, 1.0, torch.int32),
            (7, 8, 2048, 1.0, torch.int32),
            (4096, 8, 2048, 1.0, torch.int32),
            (33, 8, 2560, 2.5, torch.int64),
        ]:
            with self.subTest(m=m, topk=topk, hidden=hidden):
                ids = torch.randint(
                    0, 256, (m, topk), device="cuda", dtype=id_dtype, generator=gen
                )
                masked = torch.rand(m, topk, device="cuda", generator=gen) < 0.3
                masked[0, :] = True  # a token with every route masked
                ids[masked] = -1
                x = (
                    torch.randn(m, topk, hidden, device="cuda", generator=gen) * 4
                ).half()
                x[:, :, :5] = -0.0  # signed zeros must come out as before
                zero_filled = x.clone()
                zero_filled[masked] = 0
                garbage = x.clone()
                garbage[masked] = float("nan")

                ref = _sum(zero_filled, scale)
                out = _sum(garbage, scale, ids)
                self.assertTrue(torch.equal(out.view(torch.int16), ref.view(torch.int16)))

    def test_without_mask_garbage_shows(self):
        # The garbage above would reach the output without the mask, so the test
        # can fail.
        x = torch.full((4, 8, 2048), float("nan"), device="cuda").half()
        self.assertTrue(bool(_sum(x, 1.0).isnan().all()))


if __name__ == "__main__":
    unittest.main()
