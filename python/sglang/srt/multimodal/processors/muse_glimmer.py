# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""SGLang multimodal processor for Muse Glimmer (images and videos)."""

import asyncio
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from sglang.srt.managers.req_types import MultimodalProcessorOutput
from sglang.srt.models.muse_glimmer import MuseGlimmerForConditionalGeneration
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor as SGLangBaseProcessor,
)
from sglang.srt.multimodal.processors.base_processor import (
    MultimodalSpecialTokens,
)
from sglang.srt.utils.video_decoder import VideoDecoderWrapper

# Decoded frames held before they are resized. A 4K frame is 24 MB.
_DECODE_CHUNK_BYTES = 256 << 20
_DEFAULT_SOURCE_FPS = 24.0
# These choose the frames, which happens here and not in the HF processor.
_SAMPLING_KEYS = ("fps", "num_frames")


def sample_frame_indices(
    total_frames: int, source_fps: float, fps: float, num_frames: int, step: int
) -> List[int]:
    """Evenly spaced frames, a multiple of ``step`` (a frame may repeat)."""
    count = min(int(total_frames * fps / source_fps), num_frames, total_frames)
    count = max(step, count // step * step)
    indices = torch.linspace(0, total_frames - 1, count, dtype=torch.float64)
    return indices.long().tolist()


def load_video_frames(
    video, video_processor, config: dict
) -> Tuple[torch.Tensor, dict]:
    """Sample, decode and resize one video.

    Returns uint8 frames (T, C, H, W) and their metadata. The frames already have
    the size that ``video_processor`` would give them, so that a long video never
    sits in memory at full resolution.
    """
    fps = float(config.get("fps") or video_processor.fps)
    num_frames = int(config.get("num_frames") or video_processor.num_frames)
    max_tokens = int(
        config.get("max_video_frame_tokens") or video_processor.max_video_frame_tokens
    )
    if isinstance(video, VideoDecoderWrapper):
        total_frames = len(video)
        source_fps = video.avg_fps or _DEFAULT_SOURCE_FPS
        indices = sample_frame_indices(
            total_frames,
            source_fps,
            fps,
            num_frames,
            video_processor.temporal_patch_size,
        )
        height, width = video.frame_shape
        step = max(1, _DECODE_CHUNK_BYTES // (height * width * 3))
        chunks = (
            video.get_frames_as_tensor(indices[start : start + step])
            for start in range(0, len(indices), step)
        )
    else:
        # Frames the caller has already sampled, at ``fps``.
        frames = torch.as_tensor(np.asarray(video))
        total_frames = len(frames)
        source_fps = fps
        indices = list(range(total_frames))
        chunks = (frames,)
    frames = torch.cat(
        [
            video_processor.resize(
                chunk.cpu().permute(0, 3, 1, 2),
                resample=video_processor.resample,
                patch_size=video_processor.patch_size,
                merge_size=video_processor.merge_size,
                max_tokens=max_tokens,
            )
            for chunk in chunks
        ]
    )
    metadata = {
        "total_num_frames": total_frames,
        "fps": source_fps,
        "duration": total_frames / source_fps,
        "video_backend": "sglang",
        "frames_indices": indices,
    }
    return frames, metadata


class MuseGlimmerMultimodalProcessor(SGLangBaseProcessor):
    models = [MuseGlimmerForConditionalGeneration]
    # The tower casts the pixels to its own dtype before anything else.
    pixel_values_in_model_dtype = True
    video_preprocessing_device = "cpu"

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)

        self.image_token_id = _processor.image_token_id
        self.image_start_token_id, self.image_end_token_id = (
            _processor.tokenizer.convert_tokens_to_ids(
                [_processor.image_start_token, _processor.image_end_token]
            )
        )

        self.mm_tokens = MultimodalSpecialTokens(
            image_token=_processor.image_token,
            image_token_id=self.image_token_id,
            video_token=_processor.video_token,
            video_token_id=_processor.video_token_id,
        ).build(_processor)

    def _expand_input_ids(
        self,
        original_ids: List[int],
        counts: List[int],
        placeholder_token_id: Optional[int],
    ) -> List[int]:
        """Like the base class, with each image between its start and end token."""
        ids = super()._expand_input_ids(
            original_ids, [count + 2 for count in counts], placeholder_token_id
        )
        position = 0
        for count in counts:
            position = ids.index(placeholder_token_id, position)
            ids[position] = self.image_start_token_id
            ids[position + count + 1] = self.image_end_token_id
            position += count + 2
        return ids

    async def process_mm_data_async(
        self,
        image_data: List[Union[str, bytes, Dict]],
        input_text,
        request_obj,
        *args,
        **kwargs,
    ):
        base_output = await self.load_mm_data(
            prompt=input_text,
            image_data=image_data,
            video_data=getattr(request_obj, "video_data", None),
            multimodal_tokens=self.mm_tokens,
        )
        video_kwargs = {}
        if base_output.videos and not isinstance(base_output.videos[0], dict):
            base_output.videos, metadata = await self._load_videos(base_output.videos)
            video_kwargs = {
                "video_metadata": metadata,
                "do_sample_frames": False,
                "processor_video_config": {
                    key: value
                    for key, value in self.video_config.items()
                    if key not in _SAMPLING_KEYS
                },
            }
        mm_items, input_ids, _ = await self.process_and_combine_mm_data_async(
            base_output, self.mm_tokens, **video_kwargs
        )
        return MultimodalProcessorOutput(
            input_ids=input_ids.tolist(),
            mm_items=mm_items,
            im_token_id=self.image_token_id,
            video_token_id=self.mm_tokens.video_token_id,
        )

    async def _load_videos(self, videos: list) -> Tuple[List[torch.Tensor], List[dict]]:
        loop = asyncio.get_running_loop()
        try:
            loaded = await asyncio.gather(
                *(
                    loop.run_in_executor(
                        self.io_executor,
                        load_video_frames,
                        video,
                        self._processor.video_processor,
                        self.video_config,
                    )
                    for video in videos
                )
            )
        finally:
            for video in videos:
                close = getattr(video, "close", None)
                if callable(close):
                    close()
        frames, metadata = zip(*loaded)
        return list(frames), list(metadata)
