# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Prompt and audio processing for DuplexJev (Sophon-Realtime-v2 thinker).

The same maths as the vendor's vLLM processor (``duplexjev_vllm.processing``):
Whisper 128-bin log-mel at hop 160 over each clip (a clip is only padded up to
two hops unless the checkpoint sets ``audio_align``), and every ``<|audio|>`` in
the prompt expanded into the clip's soft tokens, counted per 30 s chunk.
Pictures go through the Qwen-VL processor unchanged; audio tokens take plain
text positions.
"""

import asyncio
import copy
import os
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from transformers import WhisperFeatureExtractor

from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang.srt.models.duplexjev import (
    AUDIO_CHUNK_FRAMES,
    DuplexJevVision35ForConditionalGeneration,
    duplexjev_audio_token_counts,
    load_duplexjev_audio_config,
)
from sglang.srt.multimodal.media_io import load_audio
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor

AUDIO_PLACEHOLDER = "<|audio|>"
HOP = 160
SAMPLE_RATE = 16000


class DuplexJevMultimodalProcessor(QwenVLImageProcessor):
    models = [DuplexJevVision35ForConditionalGeneration]
    # The audio path is DuplexJev's own; the transformers backend can't serve it.
    supports_transformers_backend = False

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        model_path = server_args.model_path
        self.audio_cfg = load_duplexjev_audio_config(model_path)
        self.dj_audio_token_id = int(
            getattr(hf_config, "audio_token_index", None)
            or self.audio_cfg["audio_token_index"]
        )
        self.audio_stack = int(self.audio_cfg.get("stack_factor", 2))
        self.audio_align = bool(self.audio_cfg.get("audio_align", False))
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(
            os.path.join(model_path, "audio")
        )
        self._tok = self._processor.tokenizer
        if self._tok.convert_tokens_to_ids(AUDIO_PLACEHOLDER) != self.dj_audio_token_id:
            raise ValueError(
                f"{AUDIO_PLACEHOLDER} is not token {self.dj_audio_token_id} in this tokenizer"
            )

    # -- audio --------------------------------------------------------------

    def _pad_clip(self, a: np.ndarray) -> np.ndarray:
        if not self.audio_align:
            return a if len(a) >= 2 * HOP else np.pad(a, (0, 2 * HOP - len(a)))
        step = HOP * 8 * self.audio_stack
        n = -(-max(len(a), 2 * HOP) // step) * step
        return np.pad(a, (0, n - len(a))) if n > len(a) else a

    def _clip_features(self, audio) -> Tuple[torch.Tensor, int]:
        """(log-mel ``(n_mels, frames)``, soft-token count) of one clip."""
        a = self._pad_clip(np.asarray(audio, dtype=np.float32).reshape(-1))
        x = self.feature_extractor(
            [a],
            sampling_rate=SAMPLE_RATE,
            padding="longest",
            pad_to_multiple_of=HOP,
            truncation=False,
            return_attention_mask=True,
            return_tensors="pt",
        )
        frames = int(torch.as_tensor(x.attention_mask)[0].sum())
        mel = torch.as_tensor(x.input_features)[0, :, :frames].contiguous()
        chunks = [
            min(AUDIO_CHUNK_FRAMES, frames - off)
            for off in range(0, frames, AUDIO_CHUNK_FRAMES)
        ]
        return mel, sum(duplexjev_audio_token_counts(chunks, self.audio_cfg))

    async def _load_clips(self, audio_data: Sequence) -> List[Tuple[torch.Tensor, int]]:
        loop = asyncio.get_running_loop()

        def one(src):
            if isinstance(src, dict):  # AudioData-like {"url": ...}
                src = src.get("url")
            src = getattr(src, "url", src)
            if isinstance(src, (np.ndarray, torch.Tensor)):
                wav = np.asarray(src, dtype=np.float32)
            else:
                wav = load_audio(src, sr=SAMPLE_RATE)
            return self._clip_features(wav)

        return list(
            await asyncio.gather(
                *(loop.run_in_executor(self.io_executor, one, src) for src in audio_data)
            )
        )

    # -- prompt -------------------------------------------------------------

    def _prompt_ids(self, input_text: Union[str, List[int]]) -> List[int]:
        if isinstance(input_text, list):
            return list(input_text)
        # As the vendor processor: the text between placeholders is tokenized
        # piece by piece.
        parts = self._tok(input_text.split(AUDIO_PLACEHOLDER), add_special_tokens=False)[
            "input_ids"
        ]
        ids: List[int] = []
        for i, part in enumerate(parts):
            if i:
                ids.append(self.dj_audio_token_id)
            ids.extend(part)
        return ids

    def _expand_audio(
        self, ids: List[int], counts: List[int]
    ) -> Tuple[List[int], List[Tuple[int, int]], List[Tuple[int, int]]]:
        """Expand each audio placeholder id into its clip's tokens.

        Returns the new ids, each clip's inclusive (start, end) and, for moving
        other items' offsets, the (old index, added tokens) of each placeholder.
        """
        out: List[int] = []
        spans: List[Tuple[int, int]] = []
        shifts: List[Tuple[int, int]] = []
        k = 0
        for i, t in enumerate(ids):
            if t != self.dj_audio_token_id:
                out.append(t)
                continue
            if k >= len(counts):
                raise ValueError("The prompt has more audio placeholders than audio clips.")
            n = counts[k]
            spans.append((len(out), len(out) + n - 1))
            shifts.append((i, n - 1))
            out.extend([self.dj_audio_token_id] * n)
            k += 1
        if k != len(counts):
            raise ValueError(
                f"The prompt has {k} audio placeholders for {len(counts)} audio clips."
            )
        return out, spans, shifts

    @staticmethod
    def _shift(pos: int, shifts: List[Tuple[int, int]]) -> int:
        return pos + sum(n for i, n in shifts if i < pos)

    def _audio_items(self, clips, spans) -> List[MultimodalDataItem]:
        items = []
        for (mel, n), (s, e) in zip(clips, spans):
            item = MultimodalDataItem(
                modality=Modality.AUDIO,
                offsets=[(s, e)],
                format=MultimodalInputFormat.PROCESSOR_OUTPUT,
                feature=mel,
            )
            item.audio_frames = mel.shape[-1]
            item.audio_tokens = n
            items.append(item)
        return items

    async def process_mm_data_async(
        self,
        image_data,
        input_text,
        request_obj,
        *args,
        **kwargs,
    ):
        audio_data = kwargs.pop("audio_data", None)
        if audio_data is None:
            audio_data = getattr(request_obj, "audio_data", None)
        if not audio_data:
            return await super().process_mm_data_async(
                image_data, input_text, request_obj, *args, **kwargs
            )
        if getattr(request_obj, "video_data", None):
            raise ValueError("DuplexJev takes audio with pictures, not with video.")

        clips = await self._load_clips(audio_data)
        counts = [n for _, n in clips]

        if not image_data:
            ids, spans, _ = self._expand_audio(self._prompt_ids(input_text), counts)
            mm_items = self._finalize_mm_items(self._audio_items(clips, spans), images=None)
            n = len(ids)
            positions = torch.arange(n, dtype=torch.long).unsqueeze(0).expand(3, -1)
            return MultimodalProcessorOutput(
                input_ids=ids,
                padded_input_ids=MultimodalProcessorOutput.build_padded_input_ids(
                    ids, mm_items
                ),
                mm_items=mm_items,
                im_start_id=self.vision_start_token_id,
                im_end_id=self.vision_end_token_id,
                im_token_id=self.mm_tokens.image_token_id,
                video_token_id=self.mm_tokens.video_token_id,
                audio_token_id=self.dj_audio_token_id,
                mrope_positions=positions.clone(),
                mrope_position_delta=torch.tensor([0], dtype=torch.long),
            )

        # Pictures: the Qwen-VL path builds the prompt with one placeholder token
        # per clip, then the clips are expanded and the pictures' offsets moved.
        vl_req = copy.copy(request_obj)
        vl_req.audio_data = None
        vl = await super().process_mm_data_async(
            image_data, input_text, vl_req, *args, **kwargs
        )
        ids, spans, shifts = self._expand_audio(list(vl.input_ids), counts)
        for item in vl.mm_items:
            item.offsets = [
                (self._shift(s, shifts), self._shift(e, shifts)) for s, e in item.offsets
            ]
        mm_items = list(vl.mm_items) + self._finalize_mm_items(
            self._audio_items(clips, spans), images=None
        )
        positions, delta = self.compute_mrope_positions(ids, mm_items)
        vl.input_ids = ids
        vl.mm_items = mm_items
        vl.padded_input_ids = MultimodalProcessorOutput.build_padded_input_ids(
            ids, mm_items
        )
        vl.audio_token_id = self.dj_audio_token_id
        vl.mrope_positions = positions
        vl.mrope_position_delta = delta
        return vl
