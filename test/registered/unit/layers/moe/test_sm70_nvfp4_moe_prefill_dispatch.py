"""CPU unit tests for the Marlin runner's SM70 NVFP4 MoE prefill dispatch
(SGLANG_OPT_SM70_NVFP4_MOE_PREFILL): which batches and layers reach
sm70_nvfp4_moe_prefill, and that every other layer keeps its path."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.moe import sm70_nvfp4_moe_prefill as prefill_op
from sglang.srt.environ import envs
from sglang.srt.layers.moe.fused_moe_triton import fused_marlin_moe
from sglang.srt.layers.moe.moe_runner import marlin
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.marlin import (
    MarlinMoeQuantInfo,
    fused_experts_none_to_marlin,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# Qwen4-35B-A3B NVFP4 at TP4.
E, H, I, TOPK = 256, 2048, 128, 8


def _quant_info(e=E, h=H, inter=I, scale_dtype=torch.float8_e4m3fn, **kw):
    fields = dict(
        w13_qweight=torch.empty((e, h // 16, 4 * inter), dtype=torch.int32),
        w2_qweight=torch.empty((e, inter // 16, 2 * h), dtype=torch.int32),
        w13_scales=torch.empty((e, h // 16, 2 * inter), dtype=scale_dtype),
        w2_scales=torch.empty((e, inter // 16, h), dtype=scale_dtype),
        w13_g_idx_sort_indices=None,
        w2_g_idx_sort_indices=None,
        weight_bits=4,
        w13_global_scale=torch.ones(e),
        w2_global_scale=torch.ones(e),
    )
    fields.update(kw)
    return MarlinMoeQuantInfo(**fields)


def _runner_config(**kw):
    fields = dict(
        num_experts=E,
        num_local_experts=E,
        hidden_size=H,
        intermediate_size_per_partition=I,
        top_k=TOPK,
        activation="silu",
        is_gated=True,
    )
    fields.update(kw)
    return MoeRunnerConfig(**fields)


def _dispatch(m, h=H, topk=TOPK, e=E):
    return SimpleNamespace(
        hidden_states=torch.zeros((m, h), dtype=torch.float16),
        topk_output=SimpleNamespace(
            topk_weights=torch.full((m, topk), 0.125),
            topk_ids=(torch.arange(m * topk, dtype=torch.int32) % e).view(m, topk),
            router_logits=torch.zeros((m, e)),
        ),
    )


class TestSm70Nvfp4MoePrefillDispatch(CustomTestCase):
    def _route(self, dispatch, quant_info, config, enabled=True):
        """Which kernel took the call: 'prefill', 'decode' or 'marlin'."""
        seen = []

        def fake_prefill(x, *args, **kwargs):
            seen.append(("prefill", args, kwargs))
            return x.clone()

        def fake_decode(x, *args, **kwargs):
            seen.append(("decode", args, kwargs))
            return x.clone()

        def fake_marlin(*args, **kwargs):
            seen.append(("marlin", args, kwargs))
            return kwargs["hidden_states"].clone()

        from sglang.kernels.ops.moe import sm70_nvfp4_moe_decode

        with mock.patch.object(
            marlin, "_sm70_nvfp4_moe_prefill_enabled", return_value=enabled
        ), mock.patch.object(
            prefill_op, "sm70_nvfp4_moe_prefill", fake_prefill
        ), mock.patch.object(
            sm70_nvfp4_moe_decode, "sm70_nvfp4_moe_decode", fake_decode
        ), mock.patch.object(
            sm70_nvfp4_moe_decode, "sm70_nvfp4_moe_decode_available", return_value=True
        ), mock.patch.object(
            fused_marlin_moe, "fused_marlin_moe", fake_marlin
        ):
            fused_experts_none_to_marlin(dispatch, quant_info, config)
        self.assertEqual(len(seen), 1)
        return seen[0]

    def test_qwen4_prefill_batches_take_the_op(self):
        for m in (5, 16, 300, 4096):
            kind, args, kwargs = self._route(_dispatch(m), _quant_info(), _runner_config())
            self.assertEqual(kind, "prefill", m)
        # Decode-sized batches keep the decode kernels.
        for m in (1, 4):
            kind, _, _ = self._route(_dispatch(m), _quant_info(), _runner_config())
            self.assertEqual(kind, "decode", m)

    def test_routed_scale_is_passed(self):
        kind, args, _ = self._route(
            _dispatch(64), _quant_info(), _runner_config(routed_scaling_factor=2.5)
        )
        self.assertEqual(kind, "prefill")
        self.assertEqual(args[8], 2.5)

    def test_switch_off_keeps_marlin(self):
        kind, _, _ = self._route(
            _dispatch(300), _quant_info(), _runner_config(), enabled=False
        )
        self.assertEqual(kind, "marlin")

    def test_other_layers_keep_their_paths(self):
        cases = {
            "swiglu clamp": (_dispatch(300), _quant_info(), _runner_config(swiglu_limit=7.0)),
            "expert map": (
                _dispatch(300),
                _quant_info(expert_map=torch.arange(E)),
                _runner_config(),
            ),
            "EP slice": (_dispatch(300), _quant_info(), _runner_config(num_experts=512)),
            "router weight on input": (
                _dispatch(300),
                _quant_info(),
                _runner_config(apply_router_weight_on_input=True),
            ),
            "no combine": (_dispatch(300), _quant_info(), _runner_config(no_combine=True)),
            "gelu": (_dispatch(300), _quant_info(), _runner_config(activation="gelu")),
            "bias": (
                _dispatch(300),
                _quant_info(w13_bias=torch.zeros(E, 2 * I)),
                _runner_config(),
            ),
            "act order": (
                _dispatch(300),
                _quant_info(w13_g_idx=torch.zeros(E, H, dtype=torch.int32)),
                _runner_config(),
            ),
            "wide output scale": (
                _dispatch(300),
                _quant_info(),
                _runner_config(wide_output_scale=0.5),
            ),
            # Qwen3.8-Flash-Next (hidden 2560, 512 experts, top-10, I = 160).
            "Qwen3.8": (
                _dispatch(300, h=2560, topk=10, e=512),
                _quant_info(e=512, h=2560, inter=160),
                _runner_config(
                    num_experts=512,
                    num_local_experts=512,
                    hidden_size=2560,
                    intermediate_size_per_partition=160,
                    top_k=10,
                ),
            ),
        }
        for name, (d, q, c) in cases.items():
            kind, _, _ = self._route(d, q, c)
            self.assertEqual(kind, "marlin", name)

    def test_glm_hy4_and_mxfp4_shapes_never_reach_the_op(self):
        """GLM (hidden 4096), Hunyuan-4 (1536, top-16) and E8M0-scaled MXFP4
        layers fail the hidden-size table or the scale dtype before the op."""
        called = []
        with mock.patch.object(
            prefill_op,
            "sm70_nvfp4_moe_prefill",
            side_effect=lambda *a, **k: called.append(1),
        ), mock.patch.object(
            marlin, "_sm70_nvfp4_moe_prefill_enabled", return_value=True
        ):
            self.assertNotIn(4096, marlin._SM70_NVFP4_PREFILL_HIDDEN)
            self.assertNotIn(1536, marlin._SM70_NVFP4_PREFILL_HIDDEN)
            x = torch.zeros((300, H), dtype=torch.float16)
            ids = torch.zeros((300, TOPK), dtype=torch.int32)
            wts = torch.zeros((300, TOPK))
            q = _quant_info(scale_dtype=torch.float8_e8m0fnu)
            self.assertFalse(
                prefill_op.sm70_nvfp4_moe_prefill_eligible(
                    x,
                    q.w13_qweight,
                    q.w2_qweight,
                    q.w13_scales,
                    q.w2_scales,
                    q.w13_global_scale,
                    q.w2_global_scale,
                    ids,
                    wts,
                )
            )
        self.assertEqual(called, [])

    def test_switch_is_read_once(self):
        marlin._sm70_nvfp4_moe_prefill_enabled.cache_clear()
        self.addCleanup(marlin._sm70_nvfp4_moe_prefill_enabled.cache_clear)
        with mock.patch.object(
            prefill_op, "sm70_nvfp4_moe_prefill_available", return_value=True
        ):
            with envs.SGLANG_OPT_SM70_NVFP4_MOE_PREFILL.override(True):
                self.assertTrue(marlin._sm70_nvfp4_moe_prefill_enabled())
            # Cached: a later change does not flip a running process.
            with envs.SGLANG_OPT_SM70_NVFP4_MOE_PREFILL.override(False):
                self.assertTrue(marlin._sm70_nvfp4_moe_prefill_enabled())
            marlin._sm70_nvfp4_moe_prefill_enabled.cache_clear()
            self.assertFalse(marlin._sm70_nvfp4_moe_prefill_enabled())
        self.assertFalse(envs.SGLANG_OPT_SM70_NVFP4_MOE_PREFILL.get())

    def test_warmup_only_for_served_layers(self):
        calls = []
        layer = SimpleNamespace(
            w13_weight=torch.empty((E, H // 16, 4 * I), dtype=torch.int32),
            w2_weight=torch.empty((E, I // 16, 2 * H), dtype=torch.int32),
            w13_weight_scale=torch.empty((E, H // 16, 2 * I), dtype=torch.float8_e4m3fn),
            w2_weight_scale=torch.empty((E, I // 16, H), dtype=torch.float8_e4m3fn),
            w13_scale2=torch.ones(E),
            w2_scale2=torch.ones(E),
        )
        with mock.patch.object(
            prefill_op,
            "sm70_nvfp4_moe_prefill_warmup",
            side_effect=lambda *a: calls.append(a[-1]),
        ):
            with mock.patch.object(
                marlin, "_sm70_nvfp4_moe_prefill_enabled", return_value=False
            ):
                marlin.maybe_warmup_sm70_nvfp4_moe_prefill(layer, TOPK)
            self.assertEqual(calls, [])
            with mock.patch.object(
                marlin, "_sm70_nvfp4_moe_prefill_enabled", return_value=True
            ):
                marlin.maybe_warmup_sm70_nvfp4_moe_prefill(layer, TOPK)
                self.assertEqual(calls, [TOPK])
                glm = SimpleNamespace(**vars(layer))
                glm.w2_weight = torch.empty((E, I // 16, 2 * 4096), dtype=torch.int32)
                marlin.maybe_warmup_sm70_nvfp4_moe_prefill(glm, TOPK)
                self.assertEqual(calls, [TOPK])


if __name__ == "__main__":
    unittest.main()
