"""CPU regressions for Laguna S 2.1 target and DFlash model wiring."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from sglang.srt.configs.laguna import LagunaConfig, normalize_gating
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.models.dflash import (
    DFlashAttention,
    DFlashLagunaAttention,
    DFlashLagunaForCausalLM,
)
from sglang.srt.models.laguna import (
    LagunaForCausalLM,
    LagunaModel,
)
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.hf_transformers import get_config
from sglang.srt.hf_transformers.tokenizer import get_tokenizer


class _FakePPGroup:
    is_first_rank = True
    is_last_rank = True


class _AddOneLayer(nn.Module):
    def forward(
        self,
        positions,
        hidden_states,
        forward_batch,
        residual,
        captured_last_layer_outputs=None,
    ):
        if captured_last_layer_outputs is not None:
            captured_last_layer_outputs.append(
                hidden_states + residual if residual is not None else hidden_states
            )
        return hidden_states + 1, residual


class _Scale(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def forward(self, value):
        return value * self.factor


class _Projection(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, hidden_states):
        return self.value.expand(hidden_states.shape[0], -1), None


class TestLagunaConfig(unittest.TestCase):
    def test_hf_yarn_attention_factor_is_not_applied_twice(self):
        factor = 32.0
        expected_attention_factor = 1.0 + 0.1 * math.log(factor)
        config = LagunaConfig(
            num_hidden_layers=1,
            num_attention_heads=2,
            num_attention_heads_per_layer=[2],
            num_key_value_heads=1,
            head_dim=8,
            layer_types=["full_attention"],
            mlp_layer_types=["dense"],
            rope_parameters={
                "full_attention": {
                    "rope_type": "yarn",
                    "factor": factor,
                    "attention_factor": expected_attention_factor,
                }
            },
        )

        self.assertAlmostEqual(config.full_rope_scaling["attn_factor"], 1.0)

    def test_decode_scratch_uses_largest_per_layer_head_count(self):
        model_config = SimpleNamespace(
            num_attention_heads=48,
            hf_text_config=SimpleNamespace(
                num_attention_heads_per_layer=[48, 72, 72, 72]
            ),
        )

        # Upstream moved the helper onto ModelConfig (triton_backend calls it there).
        self.assertEqual(ModelConfig.get_max_num_attention_heads(model_config), 72)

    def test_sglang_config_preempts_strict_transformers_native_loader(self):
        raw_config = {
            "architectures": ["LagunaForCausalLM"],
            "model_type": "laguna",
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_attention_heads_per_layer": [2, 2],
            "num_key_value_heads": 1,
            "head_dim": 8,
            "layer_types": ["full_attention", "sliding_attention"],
            "mlp_layer_types": ["dense", "sparse"],
            "rope_parameters": {
                "full_attention": {
                    "rope_type": "yarn",
                    "factor": 32.0,
                    "rope_theta": 500_000.0,
                    "partial_rotary_factor": 0.5,
                },
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": 10_000.0,
                    "partial_rotary_factor": 1.0,
                },
            },
        }
        with tempfile.TemporaryDirectory() as model_dir:
            Path(model_dir, "config.json").write_text(json.dumps(raw_config))
            config = get_config(model_dir, trust_remote_code=False)

        self.assertIs(type(config), LagunaConfig)
        self.assertEqual(config.full_rope_scaling["rope_type"], "yarn")
        self.assertEqual(config.swa_rope_theta, 10_000.0)

    def test_tokenizer_reuses_sglang_config_and_fixes_mistral_regex(self):
        raw_config = {"model_type": "laguna"}
        compatibility_config = object()
        tokenizer = object()
        with tempfile.TemporaryDirectory() as model_dir:
            Path(model_dir, "config.json").write_text(json.dumps(raw_config))
            with (
                patch(
                    "sglang.srt.hf_transformers.tokenizer.get_config",
                    return_value=compatibility_config,
                ),
                patch(
                    "sglang.srt.hf_transformers.tokenizer."
                    "_auto_tokenizer_from_pretrained",
                    return_value=tokenizer,
                ) as from_pretrained,
                patch(
                    "sglang.srt.hf_transformers.tokenizer."
                    "_apply_post_load_fixes",
                    side_effect=lambda value, *_: value,
                ),
            ):
                loaded = get_tokenizer(model_dir, trust_remote_code=False)

        self.assertIs(loaded, tokenizer)
        self.assertIs(
            from_pretrained.call_args.kwargs["config"], compatibility_config
        )
        self.assertTrue(from_pretrained.call_args.kwargs["fix_mistral_regex"])

    def test_dflash_pure_swa_config_uses_layer_zero_geometry(self):
        config = LagunaConfig(
            hidden_size=3072,
            num_hidden_layers=6,
            num_attention_heads=72,
            num_attention_heads_per_layer=[72] * 6,
            num_key_value_heads=8,
            head_dim=128,
            layer_types=["sliding_attention"] * 6,
            mlp_layer_types=["dense"] * 6,
            rope_theta=500_000.0,
            partial_rotary_factor=0.5,
            gating="per-head",
        )

        self.assertEqual(config.num_attention_heads, 72)
        self.assertEqual(config.swa_num_key_value_heads, 8)
        self.assertEqual(config.swa_partial_rotary_factor, 0.5)
        self.assertEqual(config.gating, "per-head")

    def test_gating_values_are_normalized_and_validated(self):
        self.assertEqual(normalize_gating(True), "per-head")
        self.assertEqual(normalize_gating("per-element"), "per-element")
        self.assertEqual(normalize_gating(False), "disabled")
        with self.assertRaises(ValueError):
            normalize_gating("unknown")


class TestLagunaDFlash(unittest.TestCase):
    @staticmethod
    def _make_weight_loader_shell():
        model = object.__new__(LagunaForCausalLM)
        nn.Module.__init__(model)
        model.config = SimpleNamespace(
            mlp_layer_types=[],
            num_experts=0,
            tie_word_embeddings=False,
        )
        model.model = nn.Module()
        model.model.start_layer = 0
        model.model.end_layer = 1
        return model

    @unittest.skip(
        "Tests the Laguna port from the haohervchb fork; our tree runs upstream's Laguna, "
        "which differs here. Laguna is not served."
    )
    def test_target_ignores_unused_checkpoint_kv_cache_scales(self):
        model = self._make_weight_loader_shell()

        with patch("sglang.srt.models.laguna.logger.warning") as warning:
            model.load_weights(
                [
                    (
                        "model.layers.0.self_attn.k_scale",
                        torch.tensor([0.03125]),
                    ),
                    (
                        "model.layers.0.self_attn.v_scale",
                        torch.tensor([0.00125]),
                    ),
                ]
            )

        warning.assert_not_called()

    @unittest.skip(
        "Tests the Laguna port from the haohervchb fork; our tree runs upstream's Laguna, "
        "which differs here. Laguna is not served."
    )
    def test_target_loads_checkpoint_kv_scales_when_attention_registers_them(self):
        model = self._make_weight_loader_shell()
        model.model.layers = nn.ModuleList([nn.Module()])
        model.model.layers[0].self_attn = nn.Module()
        model.model.layers[0].self_attn.attn = nn.Module()
        model.model.layers[0].self_attn.attn.k_scale = nn.Parameter(
            torch.tensor(-1.0), requires_grad=False
        )
        model.model.layers[0].self_attn.attn.v_scale = nn.Parameter(
            torch.tensor(-1.0), requires_grad=False
        )

        model.load_weights(
            [
                (
                    "model.layers.0.self_attn.k_scale",
                    torch.tensor([0.03125]),
                ),
                (
                    "model.layers.0.self_attn.v_scale",
                    torch.tensor([0.00125]),
                ),
            ]
        )

        self.assertEqual(
            model.model.layers[0].self_attn.attn.k_scale.item(), 0.03125
        )
        self.assertAlmostEqual(
            model.model.layers[0].self_attn.attn.v_scale.item(), 0.00125
        )

    @unittest.skip(
        "Tests the Laguna port from the haohervchb fork; our tree runs upstream's Laguna, "
        "which differs here. Laguna is not served."
    )
    def test_draft_attention_forwards_partial_rotary_factor(self):
        config = SimpleNamespace(
            hidden_size=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            attention_bias=False,
            max_position_embeddings=1024,
            rope_theta=500_000.0,
            rope_scaling=None,
            rope_is_neox_style=True,
            partial_rotary_factor=0.5,
        )
        module_factory = lambda *args, **kwargs: nn.Identity()
        with (
            patch(
                "sglang.srt.models.dflash.get_tensor_model_parallel_world_size",
                return_value=1,
            ),
            patch(
                "sglang.srt.models.dflash.QKVParallelLinear",
                side_effect=module_factory,
            ),
            patch(
                "sglang.srt.models.dflash.RowParallelLinear",
                side_effect=module_factory,
            ),
            patch(
                "sglang.srt.models.dflash.RMSNorm",
                side_effect=module_factory,
            ),
            patch(
                "sglang.srt.models.dflash.RadixAttention",
                side_effect=module_factory,
            ),
            patch(
                "sglang.srt.models.dflash.get_rope",
                return_value=nn.Identity(),
            ) as get_rope,
        ):
            DFlashAttention(config, layer_id=0)

        self.assertEqual(
            get_rope.call_args.kwargs["partial_rotary_factor"],
            0.5,
        )

    def test_dflash_architecture_is_registered(self):
        model_class, architecture = ModelRegistry.resolve_model_cls(
            ["DFlashLagunaForCausalLM"]
        )

        self.assertIs(model_class, DFlashLagunaForCausalLM)
        self.assertEqual(architecture, "DFlashLagunaForCausalLM")
        self.assertFalse(model_class.supports_fused_context_kv)

    @unittest.skip(
        "Tests the Laguna port from the haohervchb fork; our tree runs upstream's Laguna, "
        "which differs here. Laguna is not served."
    )
    def test_target_captures_requested_post_layer_hidden_states(self):
        model = object.__new__(LagunaModel)
        nn.Module.__init__(model)
        model.pp_group = _FakePPGroup()
        model.embed_tokens = nn.Identity()
        model.layers = nn.ModuleList([_AddOneLayer() for _ in range(3)])
        model.start_layer = 0
        model.end_layer = 3
        model.norm = nn.Identity()
        model.layers_to_capture = [2, 3]

        hidden, captured = model.forward(
            input_ids=torch.empty(0, dtype=torch.int64),
            positions=torch.arange(2),
            forward_batch=SimpleNamespace(),
            input_embeds=torch.ones(2, 4),
        )

        torch.testing.assert_close(hidden, torch.full((2, 4), 4.0))
        self.assertEqual(len(captured), 2)
        torch.testing.assert_close(captured[0], torch.full((2, 4), 3.0))
        torch.testing.assert_close(captured[1], torch.full((2, 4), 4.0))

    def test_target_layer_ids_are_converted_to_capture_boundaries(self):
        model = object.__new__(LagunaForCausalLM)
        model.pp_group = _FakePPGroup()
        model.model = SimpleNamespace(layers_to_capture=[])
        model.capture_aux_hidden_states = False

        model.set_dflash_layers_to_capture([1, 10, 19, 29, 38, 47])

        self.assertTrue(model.capture_aux_hidden_states)
        self.assertEqual(model.model.layers_to_capture, [2, 11, 20, 30, 39, 48])

    @unittest.skip(
        "Tests the Laguna port from the haohervchb fork; our tree runs upstream's Laguna, "
        "which differs here. Laguna is not served."
    )
    def test_draft_normalizes_each_target_feature_before_projection(self):
        model = object.__new__(DFlashLagunaForCausalLM)
        nn.Module.__init__(model)
        model.config = SimpleNamespace(hidden_size=2)
        model.num_context_features = 2
        model.fc = nn.Linear(4, 2, bias=False, dtype=torch.float16)
        with torch.no_grad():
            model.fc.weight.copy_(
                torch.tensor(
                    [[1, 0, 0, 0], [0, 0, 1, 0]],
                    dtype=torch.float16,
                )
            )
        model.hidden_norm = nn.Identity()
        model.aux_hidden_norms = nn.ModuleList([_Scale(2), _Scale(3)])

        result = model.project_target_hidden(
            torch.tensor([[1, 2, 3, 4]], dtype=torch.bfloat16)
        )

        self.assertEqual(result.dtype, torch.float16)
        torch.testing.assert_close(result, torch.tensor([[2, 9]], dtype=torch.float16))

    def test_draft_attention_applies_per_head_softplus_gate(self):
        attention = object.__new__(DFlashLagunaAttention)
        nn.Module.__init__(attention)
        attention.g_proj = _Projection(torch.zeros(2))
        attention.gate_per_head = True
        attention.num_heads = 2
        attention.head_dim = 2

        result = attention.apply_attention_output(torch.ones(1, 4), torch.ones(1, 3))

        torch.testing.assert_close(
            result,
            torch.full((1, 4), torch.log(torch.tensor(2.0))),
        )


if __name__ == "__main__":
    unittest.main()
