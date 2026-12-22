"""``can_handle`` of the DFlash draft SWA verify kernel accepts only tiles the
kernel compiles: R = (hq / hkv) * L_PAD rows must be a power of two in [16, 128]
(tl.arange / tl.dot), where L_PAD pads the block to a power of two and to at
least 16 / G rows; off ROCm, R x head_dim must also fit SM70's shared memory.
Other shapes fall back instead of failing at JIT time. Causal and non-causal
blocks are both accepted."""

import unittest
from unittest import mock

import torch

from sglang.kernels.ops.attention import dflash_draft_swa_verify
from sglang.kernels.ops.attention.dflash_draft_swa_verify import can_handle
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _accepts(hq, hkv, l, d=128, bs=2, causal=True):
    def t(*shape):
        return torch.empty(*shape, dtype=torch.bfloat16, device="meta")

    return can_handle(
        t(bs * l, hq, d), t(bs * l, hkv, d), t(bs * l, hkv, d), t(64, hkv, d),
        t(64, hkv, d), torch.empty(bs + 1, device="meta"), l, causal=causal,
        sinks=None, logit_cap=0.0, xai_temperature_len=-1, score_mod=None,
    )  # fmt: skip


class TestDFlashDraftSwaVerifyCanHandle(CustomTestCase):
    def test_accepts_power_of_two_tiles(self):
        for hq, hkv, l in [
            (4, 1, 8),  # R = 32
            (16, 1, 1),  # R = 16
            (2, 1, 16),  # R = 32
            (8, 1, 5),  # L padded to 8: R = 64
            (32, 4, 16),  # R = 128
            (1, 1, 8),  # G = 1: L padded to 16, R = 16
            (4, 1, 2),  # L padded to 4: R = 16
            (8, 2, 1),  # L padded to 2: R = 16
        ]:
            for causal in (True, False):
                self.assertTrue(_accepts(hq, hkv, l, causal=causal), (hq, hkv, l))

    def test_rejects_tiles_the_kernel_cannot_compile(self):
        for hq, hkv, l in [
            (3, 1, 8),  # G = 3: R = 24
            (12, 2, 8),  # G = 6: R = 48
            (16, 1, 16),  # R = 256 > 128
            (4, 1, 17),  # L > 16
        ]:
            self.assertFalse(_accepts(hq, hkv, l), (hq, hkv, l))

    def test_sm70_shared_memory_cap(self):
        # 128 rows at head_dim 256 needs 160 KB of shared memory on SM70.
        with mock.patch.object(dflash_draft_swa_verify, "_IS_HIP", False):
            self.assertFalse(_accepts(16, 1, 8, d=256))
            self.assertTrue(_accepts(8, 1, 8, d=256))
        with mock.patch.object(dflash_draft_swa_verify, "_IS_HIP", True):
            self.assertTrue(_accepts(16, 1, 8, d=256))

    def test_gfx1250_stays_on_extend_kernel(self):
        with mock.patch.object(dflash_draft_swa_verify, "_IS_GFX1250", True):
            self.assertFalse(_accepts(4, 1, 8))


if __name__ == "__main__":
    unittest.main()
