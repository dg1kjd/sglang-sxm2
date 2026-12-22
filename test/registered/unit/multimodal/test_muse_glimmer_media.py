"""Muse Glimmer pictures and videos become the prompt and the pixels of the reference.

synthetic picture / mp4 -> MuseGlimmerMultimodalProcessor
    == Transformers' MuseGlimmerProcessor: token ids, patch grids, pixel values

Transformers ships the 1.0 processor. A 1.5 checkpoint also averages 2x2 video
patches, so its frames align to twice the patch block; the reference gets that as
``merge_size=4``.

Regression: pictures had no ``<|image_start|>`` / ``<|image_end|>`` around their
tokens, which the model was trained with.
"""

import asyncio
import json
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from transformers.models.muse_glimmer.image_processing_muse_glimmer import (
    MuseGlimmerImageProcessor as HFImageProcessor,
)
from transformers.models.muse_glimmer.processing_muse_glimmer import (
    MuseGlimmerProcessor as HFProcessor,
)
from transformers.models.muse_glimmer.video_processing_muse_glimmer import (
    MuseGlimmerVideoProcessor as HFVideoProcessor,
)
from transformers.video_utils import VideoMetadata

from sglang.srt.configs.muse_glimmer import MuseGlimmerConfig
from sglang.srt.configs.muse_glimmer_processing import (
    MuseGlimmerProcessor,
    make_video_processor,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.muse_glimmer import (
    MuseGlimmerMultimodalProcessor,
    load_video_frames,
    sample_frame_indices,
)
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.video_decoder import VideoDecoderWrapper
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

_SPECIAL = [
    "<|patch|>",
    "<|image_start|>",
    "<|image_end|>",
    "<|video|>",
    "<|vid_start|>",
    "<|vid_end|>",
    "<|vid_frame_separator|>",
]
_VIDEO_CONFIG = {"max_video_frame_tokens": 24, "num_frames": 16, "fps": 2.0}
_IMAGE_CONFIG = {"max_image_tokens": 60}
_SOURCE_FPS, _SOURCE_FRAMES = 24, 78


def _tokenizer():
    words = ["[UNK]", "[PAD]", "describe", "and", "Time", ":", ".", "s", *_SPECIAL]
    backend = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]")
    )
    backend.add_tokens([str(digit) for digit in range(10)])
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]"
    )
    tokenizer.add_special_tokens({"additional_special_tokens": _SPECIAL})
    return tokenizer


@pytest.fixture(scope="module")
def video_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "gradient.mp4"
    height, width = 130, 210
    rows, cols = np.mgrid[0:height, 0:width]
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=_SOURCE_FPS)
        stream.height, stream.width, stream.pix_fmt = height, width, "yuv420p"
        for index in range(_SOURCE_FRAMES):
            frame = np.stack(
                [
                    (rows * 2 + index * 3) % 256,
                    (cols + index * 5) % 256,
                    (rows + cols + index * 7) % 256,
                ],
                axis=-1,
            ).astype(np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, "rgb24")))
        container.mux(stream.encode())
    return str(path)


@pytest.fixture
def pictures():
    rows, cols = np.mgrid[0:300, 0:420]
    wide = np.stack([rows % 256, cols % 256, (rows + cols) % 256], -1).astype(np.uint8)
    # The second one is small enough to keep its size, up to the patch block.
    return [Image.fromarray(wide), Image.fromarray(wide[:90, :60])]


@pytest.fixture
def processor(tmp_path):
    """The processor a server builds for a 1.5 checkpoint."""
    tokenizer = _tokenizer()
    tokenizer.save_pretrained(tmp_path)
    (tmp_path / "processor_config.json").write_text(
        json.dumps(
            {
                "image_processor": {
                    "image_processor_type": "MuseGlimmerImageProcessor",
                    **_IMAGE_CONFIG,
                },
                "video_processor": {
                    "video_processor_type": "MuseGlimmerVideoProcessor",
                    "video_compression_ratio": 4,
                    **_VIDEO_CONFIG,
                },
            }
        )
    )
    reset_context()
    server_args = ServerArgs(
        model_path="dummy", mm_preprocessing_device="cpu", mm_process_config={}
    )
    publish(server_args, role="test")
    yield MuseGlimmerMultimodalProcessor(
        MuseGlimmerConfig(),
        server_args,
        MuseGlimmerProcessor.from_pretrained(str(tmp_path)),
        "auto",
        skip_mm_pool=True,
    )
    reset_context()


def _reference():
    return HFProcessor(
        image_processor=HFImageProcessor(**_IMAGE_CONFIG),
        video_processor=HFVideoProcessor(merge_size=4, **_VIDEO_CONFIG),
        tokenizer=_tokenizer(),
    )


def _run(processor, prompt, images=None, videos=None):
    return asyncio.run(
        processor.process_mm_data_async(
            image_data=images,
            input_text=prompt,
            request_obj=SimpleNamespace(video_data=videos),
        )
    )


def _runs_of(token_id, input_ids):
    """(start, end) of each run of a token, both inclusive."""
    hits = [i for i, token in enumerate(input_ids) if token == token_id]
    starts = [i for i in hits if i == 0 or input_ids[i - 1] != token_id]
    ends = [i for i in hits if i + 1 == len(input_ids) or input_ids[i + 1] != token_id]
    return list(zip(starts, ends))


def _vocab(name):
    return _tokenizer().convert_tokens_to_ids(name)


@pytest.mark.parametrize("tokenized", [False, True], ids=["text", "token ids"])
def test_pictures_match_transformers(processor, pictures, tokenized):
    prompt = "describe <|patch|> and <|patch|> describe"
    expected = _reference()(
        text=[prompt], images=pictures, return_tensors="pt", device="cpu"
    )
    sent = _tokenizer()(prompt)["input_ids"] if tokenized else prompt

    output = _run(processor, sent, images=pictures)

    ids = output.input_ids
    assert ids == expected["input_ids"][0].tolist()
    items = output.mm_items
    assert [item.modality for item in items] == [Modality.IMAGE] * 2
    grids = torch.cat([item.image_grid_thw for item in items])
    assert torch.equal(grids, expected["image_grid_thw"])
    pixels = torch.cat([item.feature for item in items])
    assert torch.allclose(pixels.float(), expected["pixel_values"], atol=1e-3)
    # The model fills the picture tokens only, not the markers around them.
    runs = _runs_of(_vocab("<|patch|>"), ids)
    assert [item.offsets for item in items] == [[run] for run in runs]
    for start, end in runs:
        assert ids[start - 1] == _vocab("<|image_start|>")
        assert ids[end + 1] == _vocab("<|image_end|>")


def test_video_matches_transformers(processor, video_path):
    prompt = "describe <|video|> and"
    reference = _reference()
    metadata = VideoMetadata(
        total_num_frames=_SOURCE_FRAMES,
        fps=float(_SOURCE_FPS),
        duration=_SOURCE_FRAMES / _SOURCE_FPS,
    )
    indices = reference.video_processor.sample_frames(metadata, temporal_patch_size=2)
    metadata.frames_indices = indices
    decoded = torch.as_tensor(
        VideoDecoderWrapper(video_path).get_frames_at(indices.tolist())
    )
    expected = reference(
        text=[prompt],
        videos=[decoded.permute(0, 3, 1, 2)],
        video_metadata=[metadata],
        do_sample_frames=False,
        return_metadata=True,
        return_tensors="pt",
    )

    output = _run(processor, prompt, videos=[video_path])

    ids = output.input_ids
    assert ids == expected["input_ids"][0].tolist()
    (item,) = output.mm_items
    assert item.modality == Modality.VIDEO
    assert torch.equal(item.video_grid_thw, expected["video_grid_thw"])
    # 78 frames at 24 fps hold 6 at 2 fps, in groups of two.
    grid_t, grid_h, grid_w = item.video_grid_thw[0].tolist()
    assert grid_t == 3
    assert torch.allclose(
        item.feature.float(), expected["pixel_values_videos"], atol=1e-3
    )
    runs = _runs_of(_vocab("<|video|>"), ids)
    assert item.offsets == runs
    # One token for 4x4 patches: 2x2 averaged, then 2x2 merged.
    assert [end - start + 1 for start, end in runs] == [grid_h * grid_w // 16] * 3


def test_picture_and_video_in_one_request(processor, pictures, video_path):
    output = _run(
        processor,
        "describe <|video|> and <|patch|>",
        images=pictures[:1],
        videos=[video_path],
    )

    assert {item.modality for item in output.mm_items} == {
        Modality.IMAGE,
        Modality.VIDEO,
    }
    for item in output.mm_items:
        name = "<|patch|>" if item.modality == Modality.IMAGE else "<|video|>"
        assert item.offsets == _runs_of(_vocab(name), output.input_ids)


def test_server_setting_caps_the_frames(processor, video_path):
    processor.video_config = {"num_frames": 4}
    (item,) = _run(processor, "<|video|>", videos=[video_path]).mm_items
    assert item.video_grid_thw[0, 0] == 2


def test_frame_sampling_matches_transformers():
    reference = HFVideoProcessor()
    for total in (2, 3, 7, 24, 78, 301, 1000, 14_400):
        for source_fps in (12.0, 23.976, 24.0, 29.97, 60.0):
            for num_frames in (2, 16, 256):
                expected = reference.sample_frames(
                    VideoMetadata(total_num_frames=total, fps=source_fps),
                    temporal_patch_size=2,
                    num_frames=num_frames,
                    fps=2.0,
                ).tolist()
                actual = sample_frame_indices(total, source_fps, 2.0, num_frames, 2)
                # Transformers takes the points in FP32, which can land just
                # below a whole number.
                assert len(actual) == len(expected)
                assert max(abs(a - b) for a, b in zip(actual, expected)) <= 1


def test_one_frame_video_fills_a_group():
    assert sample_frame_indices(1, 24.0, 2.0, 16, 2) == [0, 0]


def test_long_videos_are_decoded_in_pieces(video_path, monkeypatch):
    """Frames are resized as they are decoded; the result does not change."""
    video_processor = make_video_processor(
        {"video_compression_ratio": 4, **_VIDEO_CONFIG}
    )
    whole, metadata = load_video_frames(
        VideoDecoderWrapper(video_path), video_processor, {"fps": 6.0}
    )
    monkeypatch.setattr(
        "sglang.srt.multimodal.processors.muse_glimmer._DECODE_CHUNK_BYTES",
        3 * 130 * 210 * 3,
    )
    pieces, _ = load_video_frames(
        VideoDecoderWrapper(video_path), video_processor, {"fps": 6.0}
    )
    assert len(metadata["frames_indices"]) == len(whole) == 16
    assert whole.dtype == torch.uint8
    assert torch.equal(whole, pieces)
