"""Qwen4: MXFP8 / NVFP4 linears that the model holds as dense weights are decoded at load."""

import unittest

import torch

from sglang.srt.layers.quantization.dequantization import decode_block_scaled_linears
from sglang.srt.layers.quantization.modelopt_quant import ModelOptMixedPrecisionConfig
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
from sglang.srt.runtime_context import get_platform
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _e4m3(byte: int) -> float:
    exponent, mantissa = (byte >> 3) & 15, byte & 7
    value = (
        mantissa / 8 * 2.0**-6
        if exponent == 0
        else (1 + mantissa / 8) * 2.0 ** (exponent - 7)
    )
    return -value if byte & 0x80 else value


def _finite_e4m3_bytes(shape, generator):
    # 0x7F and 0xFF are NaN.
    magnitude = torch.randint(0, 0x7F, shape, generator=generator)
    sign = torch.randint(0, 2, shape, generator=generator) << 7
    return (magnitude | sign).to(torch.uint8)


class TestQwen4BlockScaledLoad(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.generator = torch.Generator().manual_seed(0)

    def _mxfp8(self, rows, cols):
        codes = _finite_e4m3_bytes((rows, cols), self.generator)
        # 2^-17 .. 2^-8, the range of real block scales.
        scales = torch.randint(
            110, 120, (rows, cols // 32), generator=self.generator
        ).to(torch.uint8)
        dense = torch.tensor(
            [
                [
                    _e4m3(int(codes[r, c])) * 2.0 ** (int(scales[r, c // 32]) - 127)
                    for c in range(cols)
                ]
                for r in range(rows)
            ],
            dtype=torch.float64,
        )
        return codes.view(torch.float8_e4m3fn), scales, dense

    def _nvfp4(self, rows, cols, scale_2):
        packed = torch.randint(
            0, 256, (rows, cols // 2), generator=self.generator
        ).to(torch.uint8)
        scales = _finite_e4m3_bytes((rows, cols // 16), self.generator) & 0x7F
        dense = torch.zeros((rows, cols), dtype=torch.float64)
        for r in range(rows):
            for c in range(cols):
                code = (int(packed[r, c // 2]) >> (4 * (c % 2))) & 15
                value = -E2M1[code & 7] if code & 8 else E2M1[code]
                dense[r, c] = value * _e4m3(int(scales[r, c // 16])) * scale_2
        return packed, scales.view(torch.float8_e4m3fn), dense

    def test_values_in_any_order(self):
        weight, scale, dense8 = self._mxfp8(6, 96)
        packed, scale4, dense4 = self._nvfp4(5, 64, 3.0517578125e-05)
        scale_2 = torch.tensor(3.0517578125e-05)
        plain = torch.ones(3, dtype=torch.bfloat16)
        checkpoint = [
            ("model.visual.b.weight_scale_2", scale_2),
            ("model.layers.0.q_proj.weight_scale", scale),
            ("lm_head.weight_scale", scale),
            ("model.visual.b.weight", packed),
            ("model.visual.b.bias", plain),
            ("lm_head.weight", weight),
            ("model.visual.b.weight_scale", scale4),
            ("model.visual.norm.weight", plain),
            ("model.visual.c.weight_scale_inv", scale),
            ("model.visual.c.weight", weight),
            ("model.layers.0.q_proj.weight", weight),
        ]
        for dtype in (torch.float16, torch.bfloat16):
            out = list(
                decode_block_scaled_linears(
                    iter(checkpoint),
                    lambda m: dtype if m == "lm_head" or "visual." in m else None,
                )
            )
            loaded = dict(out)
            self.assertEqual(len(out), len(loaded))
            self.assertEqual(
                set(loaded),
                {
                    "lm_head.weight",
                    "model.visual.b.weight",
                    "model.visual.b.bias",
                    "model.visual.c.weight",
                    "model.visual.norm.weight",
                    "model.layers.0.q_proj.weight",
                    "model.layers.0.q_proj.weight_scale",
                },
            )
            # Untouched tensors are the checkpoint's own.
            self.assertIs(loaded["model.layers.0.q_proj.weight"], weight)
            self.assertIs(loaded["model.layers.0.q_proj.weight_scale"], scale)
            self.assertIs(loaded["model.visual.norm.weight"], plain)
            for name, dense in (
                ("lm_head.weight", dense8),
                ("model.visual.b.weight", dense4),
                ("model.visual.c.weight", dense8),
            ):
                self.assertTrue(
                    torch.equal(loaded[name].to(dtype), dense.float().to(dtype)), name
                )

    def test_missing_scale_is_an_error(self):
        weight, scale, _ = self._mxfp8(2, 32)
        packed, scale4, _ = self._nvfp4(2, 32, 1.0)
        for tensors in (
            [("lm_head.weight", weight)],
            [("lm_head.weight_scale", scale)],
            [("lm_head.weight", packed), ("lm_head.weight_scale", scale4)],
        ):
            with self.assertRaisesRegex(ValueError, "lm_head has only"):
                list(decode_block_scaled_linears(tensors, lambda m: torch.float16))

    def test_lm_head_is_dense_on_sm70_only(self):
        mxfp8 = {"quant_algo": "MXFP8", "group_size": 32}
        config = ModelOptMixedPrecisionConfig.from_config(
            {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {"lm_head": mxfp8, "model.layers.0.o_proj": mxfp8},
            }
        )
        own = Qwen4ExpForConditionalGeneration.own_quant_config(None, config)
        self.assertEqual(config.resolve_quant_algo("lm_head"), "MXFP8")
        self.assertEqual(own.resolve_quant_algo("model.layers.0.o_proj"), "MXFP8")
        if get_platform().is_sm70:
            self.assertIsNone(own.resolve_quant_algo("lm_head"))
        else:
            self.assertIs(own, config)
        self.assertIsNone(
            Qwen4ExpForConditionalGeneration.own_quant_config(None, None)
        )


if __name__ == "__main__":
    unittest.main()
