"""The Muse Glimmer vision tower matches Transformers, and its 1.5 additions hold.

Transformers' tower reads the position grid row by row, which is what 1.5 asks for
(``use_ij_pos_encoding``). The checks around it: 1.0 checkpoints keep their swapped
lookup, a long video gives the same features in chunks, video patches are averaged
before the pixel shuffle, and the last MLP does not overflow in fp16.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
from transformers.models.muse_glimmer.configuration_muse_glimmer import (
    MuseGlimmerVisionConfig as HFVisionConfig,
)
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerVisionModel as HFVisionModel,
)

from sglang.srt.configs.muse_glimmer import MuseGlimmerVisionConfig
from sglang.srt.layers.dp_attention import initialize_dp_attention_flags
from sglang.srt.managers.mm_schedule import _can_skip_pre_embed_feature_move
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models import muse_glimmer
from sglang.srt.models.muse_glimmer import (
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerVisionModel,
    split_frame_groups,
)
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

PATCH, SIDE = 4, 6
PATCH_ROW = 2 * 3 * PATCH * PATCH
SIZES = dict(
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=5,
    num_attention_heads=4,
    patch_size=PATCH,
    pos_emb_height=SIDE,
    pos_emb_width=SIDE,
    max_position_embeddings=SIDE * SIDE,
)
# The last grid is larger than the window (SIDE patches) in both directions.
GRIDS = {
    "one picture": [[1, 4, 8]],
    "pictures of different sizes": [[1, 2, 6], [1, 8, 4], [1, 2, 2]],
    "a video and a large picture": [[5, 4, 8], [1, 12, 16]],
}


def _pixels(grid):
    return torch.randn(sum(t * h * w for t, h, w in grid), PATCH_ROW)


class TestMuseGlimmerVision(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        # Tensors stay on the CPU here, also on a machine with GPUs.
        server_args = ServerArgs(model_path="dummy", mm_attention_backend="sdpa")
        publish(server_args, role="test")
        get_parallel().override_permanently(
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True)
        )
        initialize_dp_attention_flags(server_args)
        torch.manual_seed(0)

    def _towers(self, *, use_ij_pos_encoding=True):
        """The Transformers tower with random weights, and ours with the same ones."""
        reference_config = HFVisionConfig(
            **SIZES, rope_parameters={"rope_type": "axial", "rope_theta": 10000.0}
        )
        reference_config._attn_implementation = "eager"
        reference = HFVisionModel(reference_config).eval().requires_grad_(False)
        for parameter in reference.parameters():
            nn.init.normal_(parameter, std=0.1)
        tower = self._tower(use_ij_pos_encoding=use_ij_pos_encoding)
        self._load(tower, reference.state_dict())
        return reference, tower

    def _tower(self, *, dtype=torch.float32, **config):
        config = MuseGlimmerVisionConfig(
            **SIZES, attention_types=HFVisionConfig(**SIZES).layer_types, **config
        )
        with set_default_torch_dtype(dtype):
            tower = MuseGlimmerVisionModel(config)
        return tower.eval().requires_grad_(False)

    def _load(self, tower, state):
        """Through the model's own name handling and weight loaders."""
        shell = MuseGlimmerForConditionalGeneration.__new__(
            MuseGlimmerForConditionalGeneration
        )
        nn.Module.__init__(shell)
        shell.vision_tower, shell.dense_vision_weights = tower, False
        shell.checkpoint_norms_are_absolute = False
        with self.assertNoLogs(muse_glimmer.logger, "WARNING"):
            shell.load_weights(
                (f"model.vision_tower.{name}", weight) for name, weight in state.items()
            )

    def test_same_features_as_transformers(self):
        reference, tower = self._towers()
        for name, grid in GRIDS.items():
            with self.subTest(name):
                pixels, grid_thw = _pixels(grid), torch.tensor(grid)
                torch.testing.assert_close(
                    tower(pixels, grid_thw),
                    reference(pixels, grid_thw).last_hidden_state,
                    rtol=1e-4,
                    atol=1e-4,
                )

    def test_version_1_0_swaps_height_and_width_in_the_position_lookup(self):
        lookup = muse_glimmer.muse_glimmer_bilinear_pos_embed_lookup
        table = torch.randn(SIDE * SIDE, 3)

        def embed(grid, use_ij):
            indices, weights = lookup(torch.tensor([grid]), SIDE, use_ij)
            return (table[indices] * weights[:, :, None]).sum(0)

        self.assertTrue(torch.equal(embed([1, 4, 8], False), embed([1, 8, 4], True)))
        self.assertFalse(torch.allclose(embed([1, 4, 8], False), embed([1, 4, 8], True)))
        # Row by row: the second patch lies to the right of the first.
        indices, weights = lookup(torch.tensor([[1, SIDE, SIDE]]), SIDE, True)
        self.assertEqual((indices * weights).sum(0).tolist(), list(range(SIDE * SIDE)))

    def test_chunks_give_the_same_features(self):
        _, tower = self._towers()
        encode, encoded = tower.encode, []

        def record(pixels, grid_thw):
            encoded.append(len(pixels))
            return encode(pixels, grid_thw)

        grid = [[5, 4, 8], [1, 8, 4], [3, 4, 4]]
        pixels, grid_thw = _pixels(grid), torch.tensor(grid)
        for pool_size in (1, 2):
            with self.subTest(pool_size=pool_size), patch.object(
                tower, "encode", record
            ):
                expected = tower(pixels, grid_thw, pool_size)
                self.assertEqual(encoded, [len(pixels)])
                encoded.clear()
                with patch.object(muse_glimmer, "_VISION_CHUNK_PATCHES", 64):
                    actual = tower(pixels, grid_thw, pool_size)
                self.assertEqual(encoded, [64, 64, 64, 48])
                encoded.clear()
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    def test_scheduler_leaves_the_upload_to_the_tower(self):
        """Else a long video's pixels sit on the GPU whole before the first chunk."""
        model = MuseGlimmerForConditionalGeneration.__new__(
            MuseGlimmerForConditionalGeneration
        )
        for name in ("get_image_feature", "get_video_feature"):
            self.assertTrue(_can_skip_pre_embed_feature_move(getattr(model, name)))

    def test_split_keeps_every_group_whole_and_in_order(self):
        grid = [[5, 2, 4], [1, 10, 10], [2, 1, 3]]
        for max_patches in (1, 8, 20, 46, 1000):
            with self.subTest(max_patches=max_patches):
                chunks = [
                    chunk.tolist()
                    for chunk in split_frame_groups(torch.tensor(grid), max_patches)
                ]
                groups = [
                    [h, w] for chunk in chunks for t, h, w in chunk for _ in range(t)
                ]
                self.assertEqual(groups, [[h, w] for t, h, w in grid for _ in range(t)])
                for chunk in chunks:
                    patches = sum(t * h * w for t, h, w in chunk)
                    alone = len(chunk) == 1 and chunk[0][0] == 1
                    self.assertTrue(patches <= max_patches or alone, chunk)

    def test_video_patches_are_averaged_per_group(self):
        grid = torch.tensor([[2, 4, 8], [1, 4, 4]])
        rows = [
            torch.stack(
                torch.meshgrid(
                    torch.arange(t) * 100.0,
                    torch.arange(h) * 10.0,
                    torch.arange(w) * 1.0,
                    indexing="ij",
                ),
                dim=-1,
            ).flatten(0, 2)
            for t, h, w in grid.tolist()
        ]
        pooled, pooled_grid = MuseGlimmerVisionModel.average_pool(
            torch.cat(rows), grid, 2
        )
        self.assertEqual(pooled_grid.tolist(), [[2, 2, 4], [1, 2, 2]])
        self.assertEqual(len(pooled), 20)
        self.assertEqual(pooled[0].tolist(), [0.0, 5.0, 0.5])
        self.assertEqual(pooled[1].tolist(), [0.0, 5.0, 2.5])
        self.assertEqual(pooled[4].tolist(), [0.0, 25.0, 0.5])
        self.assertEqual(pooled[8].tolist(), [100.0, 5.0, 0.5])
        self.assertEqual(pooled[16].tolist(), [0.0, 5.0, 0.5])

    def test_only_videos_are_pooled(self):
        calls = []

        class Tower(nn.Module):
            def forward(self, pixels, grid_thw, pool_size):
                calls.append((len(pixels), grid_thw.tolist(), pool_size))
                return pixels

        model = MuseGlimmerForConditionalGeneration.__new__(
            MuseGlimmerForConditionalGeneration
        )
        nn.Module.__init__(model)
        model.vision_tower = Tower()
        model.vision_adapter = model.perception_emb_norm = nn.Identity()
        model.vision_projection = lambda features: (features, None)
        model.config = SimpleNamespace(
            vision_config=MuseGlimmerVisionConfig(video_compression_ratio=4)
        )

        def items(name, grids):
            return [
                SimpleNamespace(
                    feature=torch.zeros(t * h * w, 3),
                    **{name: torch.tensor([[t, h, w]])},
                )
                for t, h, w in grids
            ]

        model.get_image_feature(items("image_grid_thw", [[1, 4, 4], [1, 2, 4]]))
        model.get_video_feature(items("video_grid_thw", [[3, 4, 4]]))
        self.assertEqual(
            calls,
            [(24, [[1, 4, 4], [1, 2, 4]], 1), (48, [[3, 4, 4]], 2)],
        )

    def test_compression_ratio_must_be_a_square(self):
        for ratio in (0, -4, 2, 8):
            with self.subTest(ratio), self.assertRaises(ValueError):
                MuseGlimmerVisionConfig(video_compression_ratio=ratio)

    def test_last_mlp_survives_fp16(self):
        """The real one reaches ~200,000; the largest fp16 number is 65,504."""
        tower = self._tower(dtype=torch.float16, use_ij_pos_encoding=True)
        for parameter in tower.parameters():
            nn.init.normal_(parameter, std=0.1)
        tower.layers[-1].mlp.fc2.bias.data[:8] = 200_000.0
        grid = [[1, 4, 8]]
        features = tower(_pixels(grid), torch.tensor(grid))
        self.assertEqual(features.dtype, torch.float16)
        self.assertTrue(features.isfinite().all())
        self.assertEqual(
            {p.dtype for p in tower.layers[-1].mlp.parameters()}, {torch.float32}
        )
        self.assertEqual(
            {p.dtype for p in tower.layers[:-1].parameters()}, {torch.float16}
        )

    def test_block_scaled_vision_weights_load_as_dense_ones(self):
        """On Volta the tower keeps dense weights; text layers stay quantized."""
        shell = MuseGlimmerForConditionalGeneration.__new__(
            MuseGlimmerForConditionalGeneration
        )
        nn.Module.__init__(shell)
        shell.vision_tower, shell.dense_vision_weights = self._tower(), True
        shell.checkpoint_norms_are_absolute = False
        values = torch.randint(-4, 5, (64, 96)) / 4.0
        exponents = torch.randint(-3, 4, (64, 3))
        fc2 = "model.vision_tower.layers.0.mlp.fc2"
        text = "model.language_model.layers.0.mlp.down_proj"
        quantized = {
            "weight": values.to(torch.float8_e4m3fn),
            "weight_scale_inv": (exponents + 127).to(torch.uint8),
        }
        seen = {}
        loads_text = MuseGlimmerForConditionalGeneration.__mro__[1].load_weights

        def record(model, weights):
            seen.update(weights)
            loads_text(
                model, ((k, v) for k, v in seen.items() if k.startswith("model.vision"))
            )

        with patch.object(
            MuseGlimmerForConditionalGeneration.__mro__[1], "load_weights", record
        ):
            shell.load_weights(
                (f"{module}.{part}", tensor)
                for module in (fc2, text)
                for part, tensor in quantized.items()
            )
        expected = values * torch.exp2(exponents.float()).repeat_interleave(32, 1)
        self.assertTrue(
            torch.equal(shell.vision_tower.layers[0].mlp.fc2.weight, expected)
        )
        self.assertEqual(
            {name for name in seen if name.startswith(text)},
            {f"{text}.weight", f"{text}.weight_scale_inv"},
        )
        self.assertEqual(seen[f"{text}.weight"].dtype, torch.float8_e4m3fn)


if __name__ == "__main__":
    unittest.main()
