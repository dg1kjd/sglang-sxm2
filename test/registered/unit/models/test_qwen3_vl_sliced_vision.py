"""The Qwen3-VL tower gives the same features when a large input runs in slices.

Regression: a 3840x2160 picture needed about 840 MiB of temporaries on every GPU
and a 16.8 megapixel one over 1.4 GiB, more than the KV pool leaves free, so the
engine died on the first large picture after a long prompt. On SM70 the tower now
uploads, embeds and projects such an input slice by slice.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
from torch.func import functional_call

from sglang.srt.configs.qwen3_vl import Qwen3VLVisionConfig
from sglang.srt.layers.attention.vision import (
    TILELANG_V100_HEAD_DIM,
    VisionTileLangV100Attention,
)
from sglang.srt.layers.dp_attention import initialize_dp_attention_flags
from sglang.srt.layers.offloader import OffloaderV1
from sglang.srt.layers.rotary_embedding import base as rotary_base
from sglang.srt.managers.mm_schedule import _can_skip_pre_embed_feature_move
from sglang.srt.models import qwen3_vl
from sglang.srt.models.qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeVisionModel,
)
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

HIDDEN, HEADS, PATCH_ROW = 96, 4, 3 * 2 * 4 * 4
GRIDS = {
    "one picture": [[1, 10, 14]],
    "pictures of different sizes": [[1, 4, 6], [1, 12, 8], [1, 2, 2]],
    "a video and a picture": [[5, 4, 6], [1, 8, 10]],
}


class _DenseAttention(nn.Module):
    """What the Volta kernel computes, on any device: per-sequence attention."""

    def __init__(self):
        super().__init__()
        self.sequences, self.widths = [], []

    def forward(self, q, k, v, cu_seqlens, softmax_scale=None, **kwargs):
        softmax_scale = softmax_scale or q.shape[-1] ** -0.5
        bounds = cu_seqlens.tolist()
        self.sequences.append(bounds[-1])
        self.widths.append(q.shape[-1])
        parts = []
        for start, stop in zip(bounds[:-1], bounds[1:]):
            rows_q, rows_k, rows_v = (t[start:stop].transpose(0, 1) for t in (q, k, v))
            scores = rows_q @ rows_k.transpose(1, 2) * softmax_scale
            parts.append((scores.softmax(-1) @ rows_v).transpose(0, 1))
        return torch.cat(parts)


def _keep_weights_away(module):
    """What OffloaderV1 does to a module, without a GPU: the weights are only
    there while `forward` runs."""
    weights = {name: p.detach().clone() for name, p in module.named_parameters()}
    for parameter in module.parameters():
        parameter.data = torch.full_like(parameter, float("nan"))
    original_forward = module.forward

    def forward(*args, **kwargs):
        module.forward = original_forward
        output = functional_call(module, weights, args=args, kwargs=kwargs)
        module.forward = forward
        return output

    module.forward = forward


def _is_volta():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 0)


class TestSlicedVisionTower(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        server_args = ServerArgs(model_path="dummy")
        publish(server_args, role="test")
        get_parallel().override_permanently(
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True)
        )
        initialize_dp_attention_flags(server_args)
        torch.manual_seed(0)

    def _tower(self, *, deepstack=(), device="cpu", dtype=torch.float32):
        config = Qwen3VLVisionConfig(
            depth=3,
            hidden_size=HIDDEN,
            intermediate_size=160,
            num_heads=HEADS,
            patch_size=4,
            out_hidden_size=40,
            num_position_embeddings=64,
            deepstack_visual_indexes=list(deepstack),
        )
        # Without a GPU the rotary table otherwise asks for vLLM's kernel.
        with (
            torch.device(device),
            patch.object(rotary_base, "_is_cpu", device == "cpu"),
        ):
            tower = Qwen3VLMoeVisionModel(config)
        for parameter in tower.parameters():
            nn.init.normal_(parameter, std=0.05)
        tower = tower.to(device=device, dtype=dtype).eval().requires_grad_(False)
        if device == "cpu":
            self.attention = _DenseAttention()
            for block in tower.blocks:
                block.attn.qkv_backend = self.attention
        return tower

    @staticmethod
    def _pixels(grid):
        return torch.randn(sum(t * h * w for t, h, w in grid), PATCH_ROW)

    def _compare(self, tower, *, rtol, atol, slice_patches=16):
        for name, grid in GRIDS.items():
            with self.subTest(name):
                pixels = self._pixels(grid)
                grid_thw = torch.tensor(grid)
                expected = tower(pixels, grid_thw)
                pieces = pixels.split([t * h * w for t, h, w in grid])
                with patch.object(
                    qwen3_vl, "_SM70_VISION_SLICE_PATCHES", slice_patches
                ):
                    actual = tower._forward_sliced(list(pieces), grid_thw)
                self.assertEqual(actual.dtype, expected.dtype)
                torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)

    def test_same_features_as_the_whole_input(self):
        self._compare(self._tower(), rtol=1e-4, atol=1e-5)

    def test_same_deepstack_features(self):
        self._compare(self._tower(deepstack=(0, 2)), rtol=1e-4, atol=1e-5)

    @staticmethod
    def _offloaded_modules(tower):
        return (*tower.blocks, tower.merger, *tower.deepstack_merger_list)

    def test_weights_that_an_offloader_keeps_on_the_host(self):
        """Regression: Qwen4 on SM70 holds the blocks and mergers in host memory;
        a slice met them there and the engine died."""
        tower = self._tower(deepstack=(0, 2))
        for module in self._offloaded_modules(tower):
            _keep_weights_away(module)
        self._compare(tower, rtol=1e-4, atol=1e-5)

    def test_position_embeddings_are_bit_identical(self):
        """The table is put into patch order before the lookup, not after."""
        tower = self._tower(dtype=torch.float16)
        tower.patch_embed.proj.bias.data.zero_()
        embedded = []
        for block in tower.blocks:
            block.forward_sliced = lambda x, *args: embedded.append(x.clone())
        for name, grid in GRIDS.items():
            with (
                self.subTest(name),
                patch.object(qwen3_vl, "_SM70_VISION_SLICE_PATCHES", 16),
            ):
                embedded.clear()
                tower._forward_sliced([torch.zeros_like(self._pixels(grid))], grid)
                expected = tower.fast_pos_embed_interpolate_from_list(grid)
                self.assertTrue(torch.equal(embedded[0], expected))

    def test_attention_holds_one_picture_or_one_slice_of_frames(self):
        """A long video must not need attention memory for all its frames."""
        tower = self._tower()
        self.attention.sequences.clear()
        self.attention.widths.clear()
        grid = [[8, 4, 4], [1, 10, 10]]
        with patch.object(qwen3_vl, "_SM70_VISION_SLICE_PATCHES", 32):
            tower._forward_sliced([self._pixels(grid)], grid)
        self.assertEqual(self.attention.sequences[:5], [32, 32, 32, 32, 100])
        self.assertEqual(set(self.attention.widths), {TILELANG_V100_HEAD_DIM})

    def test_only_large_inputs_on_volta_are_sliced(self):
        tower = self._tower()
        attention = tower.blocks[0].attn
        attention.qkv_backend = VisionTileLangV100Attention.__new__(
            VisionTileLangV100Attention
        )
        attention.takes_plain_qkv = True
        large = qwen3_vl._SM70_SLICED_VISION_MIN_PATCHES + 4
        volta = dict(dtype=torch.float16, device=torch.device("cuda", 0))
        cases = [
            (large, volta, (7, 0), True),
            (large - 4, volta, (7, 0), False),
            (large, volta, (9, 0), False),
            (large, {**volta, "dtype": torch.float32}, (7, 0), False),
            (large, {**volta, "device": torch.device("cpu")}, (7, 0), False),
        ]
        for patches, placement, capability, expected in cases:
            with (
                self.subTest(patches=patches, capability=capability, **placement),
                patch.multiple(Qwen3VLMoeVisionModel, **placement),
                patch.object(
                    qwen3_vl, "get_device_capability", return_value=capability
                ),
            ):
                self.assertEqual(tower.slices_input(patches), expected)
        with (
            patch.multiple(Qwen3VLMoeVisionModel, **volta),
            patch.object(qwen3_vl, "get_device_capability", return_value=(7, 0)),
        ):
            attention.takes_plain_qkv = False
            self.assertFalse(tower.slices_input(large))

    def test_host_pixels_reach_a_slicing_tower_without_a_gpu_copy(self):
        class Visual(Qwen3VLMoeVisionModel):
            device, dtype = torch.device("meta"), torch.float16
            uploaded = sliced = None

            def __init__(self):
                nn.Module.__init__(self)

            def slices_input(self, patches):
                return patches > 4

            def _forward_sliced(self, features, grid_thw):
                self.sliced = features

            def __call__(self, pixel_values, *, grid_thw):
                self.uploaded = pixel_values

        def run(patches):
            model = Qwen3VLForConditionalGeneration.__new__(
                Qwen3VLForConditionalGeneration
            )
            nn.Module.__init__(model)
            model.visual, model.use_data_parallel = Visual(), False
            items = [
                SimpleNamespace(
                    feature=torch.ones(patches, 3),
                    image_grid_thw=torch.tensor([[1, 1, patches]]),
                )
                for _ in range(2)
            ]
            model.get_image_feature(items)
            return model.visual, items

        visual, items = run(4)
        self.assertIsNone(visual.uploaded)
        self.assertTrue(all(a is b.feature for a, b in zip(visual.sliced, items)))
        visual, _ = run(2)
        self.assertIsNone(visual.sliced)
        self.assertEqual(visual.uploaded.device.type, "meta")

    def test_models_with_this_tower_upload_their_own_pixels(self):
        """Without an entry, the scheduler first copies the FP32 pixels whole."""
        from sglang.srt.models.duplexjev import (
            DuplexJevVision35ForConditionalGeneration,
        )
        from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
        from sglang.srt.models.sensenova_loop import (
            SenseNovaLoopForConditionalGeneration,
        )

        for model_class in (
            Qwen4ExpForConditionalGeneration,
            SenseNovaLoopForConditionalGeneration,
            DuplexJevVision35ForConditionalGeneration,
        ):
            model = model_class.__new__(model_class)
            for name in ("get_image_feature", "get_video_feature"):
                self.assertTrue(_can_skip_pre_embed_feature_move(getattr(model, name)))

    @unittest.skipUnless(_is_volta(), "needs an SM70 GPU")
    def test_volta_kernel_gives_the_same_features(self):
        tower = self._tower(device="cuda", dtype=torch.float16)
        self.assertIsInstance(
            tower.blocks[0].attn.qkv_backend, VisionTileLangV100Attention
        )
        self._compare(tower, rtol=2e-2, atol=2e-2)

    @unittest.skipUnless(_is_volta(), "needs an SM70 GPU")
    def test_volta_kernel_with_weights_in_host_memory(self):
        tower = self._tower(deepstack=(0, 2), device="cuda", dtype=torch.float16)
        grid = GRIDS["pictures of different sizes"]
        pixels = [self._pixels(grid)]
        with patch.object(qwen3_vl, "_SM70_VISION_SLICE_PATCHES", 16):
            expected = tower._forward_sliced(pixels, grid)
            offloader = OffloaderV1(cpu_offload_max_bytes=1 << 62)
            for module in self._offloaded_modules(tower):
                offloader.maybe_offload_to_cpu(module)
                self.assertTrue(all(p.is_cpu for p in module.parameters()))
            actual = tower._forward_sliced(pixels, grid)
        self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
