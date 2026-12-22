# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""DuplexJev-27B, the thinker of Sophon-Realtime-v2: speech (and pictures) in, text out.

A Qwen3.5 dense hybrid language model (Qwen3.8-27B: gated-delta-net + gated full
attention) with
- the Qwen3-ASR audio encoder up to its final LayerNorm (no proj1/proj2 head),
- an Ultravox-style projector: stack 2 encoder frames, RMSNorm, Linear,
  ``a * silu(g)``, RMSNorm, Linear,
- the unchanged Qwen3.5 vision tower and merger (``visual.safetensors``).

Checkpoint layout (``DuplexJevVision35ForConditionalGeneration``): the thinker
shards (``language_model.model.*``, ``language_model.lm_head.*``,
``audio_tower.*``, ``multi_modal_projector.*``) plus ``visual.safetensors``
(``model.visual.*``), a Qwen3.5 ``config.json`` and ``audio/config.json`` (the
Ultravox config of the audio path). Audio soft tokens take plain text positions
(M-RoPE sees them as text), as in training. Reference implementation: the
vendor's vLLM plugin ``duplexjev_vllm`` (Apache-2.0).
"""

import json
import logging
import math
import os
from array import array
from functools import lru_cache
from typing import Iterable, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.srt.configs.qwen3_5 import Qwen3_5Config
from sglang.srt.configs.qwen3_omni import Qwen3OmniMoeAudioEncoderConfig
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.managers.mm_utils import pad_mm_tokens
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from sglang.srt.models.qwen3_omni_moe import Qwen3OmniMoeAudioEncoder
from sglang.srt.models.qwen3_vl import _require_vision
from sglang.srt.multimodal.mrope_rope_index import _get_feat_extract_output_lengths
from sglang.srt.runtime_context import get_model

logger = logging.getLogger(__name__)

AUDIO_PREFIXES = ("audio_tower.", "multi_modal_projector.")
# Mel frames per encoder call: the vendor processor cuts audio into 30 s chunks
# and the encoder sees each chunk on its own (attention windows restart there).
AUDIO_CHUNK_FRAMES = 3000


@lru_cache(maxsize=4)
def load_duplexjev_audio_config(model_path: str) -> dict:
    """``audio/config.json`` of a DuplexJev vision checkpoint (an Ultravox config)."""
    path = os.path.join(model_path, "audio", "config.json")
    if not os.path.isfile(path):
        raise ValueError(
            f"{model_path} has no audio/config.json; a DuplexJev vision checkpoint "
            "keeps the config of its audio path there"
        )
    with open(path) as f:
        return json.load(f)


def duplexjev_audio_token_counts(chunk_frames: List[int], cfg: dict) -> List[int]:
    """Audio soft tokens per 30 s chunk, as the vendor processor counts them.

    ``audio_full_length`` checkpoints (DuplexJev-27B) use every encoder frame
    (13 per 100 mel frames), the others ``ceil(mel / (8 * stack))``.
    """
    stack = int(cfg.get("stack_factor", 2))
    if cfg.get("audio_full_length", False):
        enc = _get_feat_extract_output_lengths(torch.tensor(chunk_frames)).tolist()
        return [-(-int(n) // stack) for n in enc]
    return [-(-int(n) // (8 * stack)) for n in chunk_frames]


class _Passthrough(nn.Module):
    """Stands in for a ReplicatedLinear: returns ``(x, None)``."""

    def forward(self, x):
        return x, None


class DuplexJevAudioEncoder(Qwen3OmniMoeAudioEncoder):
    """The Qwen3-ASR audio encoder up to ``ln_post`` (DuplexJev has no proj head)."""

    def __init__(self, config, quant_config=None):
        super().__init__(config, quant_config=None)
        self.proj1 = _Passthrough()
        self.act = nn.Identity()
        self.proj2 = _Passthrough()


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, dtype=torch.float32):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))
        self.eps = eps

    def forward(self, x):
        v = x.float().pow(2).mean(-1, keepdim=True)
        return (x.float() * torch.rsqrt(v + self.eps)).to(x.dtype) * self.weight


class DuplexJevProjector(nn.Module):
    """Ultravox feed-forward projector with SwiGLU (``x[:d] * silu(x[d:])``) and ln_mid.

    Kept in fp32: its 8192-wide SwiGLU product can exceed the fp16 range before
    ``ln_mid`` brings it back, and it only ever sees a few hundred tokens.
    """

    def __init__(self, din: int, hidden: int, dout: int):
        super().__init__()
        f32 = torch.float32
        self.ln_pre = _RMSNorm(din, dtype=f32)
        self.linear_1 = nn.Linear(din, hidden, bias=False, dtype=f32)
        self.ln_mid = _RMSNorm(hidden // 2, dtype=f32)
        self.linear_2 = nn.Linear(hidden // 2, dout, bias=False, dtype=f32)

    def forward(self, x):
        h = self.linear_1(self.ln_pre(x.float()))
        a, g = h.chunk(2, dim=-1)
        return self.linear_2(self.ln_mid(a * F.silu(g)))


class DuplexJevVision35ForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    def __init__(
        self,
        config: Qwen3_5Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__(config, quant_config, prefix)
        acfg = load_duplexjev_audio_config(get_model().model_path)
        self.audio_cfg = acfg
        enc = dict(acfg["audio_config"])
        enc.pop("model_type", None)
        enc.pop("architectures", None)
        self.stack_factor = int(acfg.get("stack_factor", 2))
        self.audio_token_index = int(
            getattr(config, "audio_token_index", acfg["audio_token_index"])
        )
        self.audio_tower = DuplexJevAudioEncoder(Qwen3OmniMoeAudioEncoderConfig(**enc))
        self.multi_modal_projector = DuplexJevProjector(
            enc["d_model"] * self.stack_factor,
            int(acfg["hidden_size"]),
            int(config.text_config.hidden_size),
        )

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        if mm_inputs and any(not item.is_audio() for item in mm_inputs.mm_items):
            _require_vision(self)
        return pad_mm_tokens(input_ids, mm_inputs)

    def get_audio_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        """Audio soft-token embeddings of ``items``, concatenated in item order.

        Each item is one clip, ``feature`` its log-mel ``(n_mels, frames)``. The
        clip is cut into 30 s chunks that the encoder sees separately; each
        chunk's encoder frames are stacked in pairs (an odd last frame is paired
        with zeros) and projected.
        """
        tower = self.audio_tower
        dev = self.multi_modal_projector.linear_1.weight.device
        dtype = tower.conv2d1.weight.dtype
        feats, frames = [], []
        for item in items:
            mel = item.feature
            if mel.dim() == 3:
                mel = mel.squeeze(0)
            total = mel.shape[-1]
            for off in range(0, total, AUDIO_CHUNK_FRAMES):
                n = min(AUDIO_CHUNK_FRAMES, total - off)
                feats.append(mel[:, off : off + n])
                frames.append(n)
        x = torch.cat(feats, dim=-1).to(device=dev, dtype=dtype)
        lens = torch.tensor(frames, dtype=torch.long, device=dev)
        h = tower(x, feature_lens=lens).last_hidden_state
        h = h.reshape(-1, h.shape[-1])  # the encoder keeps a leading batch dim of 1
        enc_lens = _get_feat_extract_output_lengths(lens).tolist()
        ntok = duplexjev_audio_token_counts(frames, self.audio_cfg)
        stacked = []
        for c, n in zip(h.split(enc_lens), ntok):
            pad = -c.shape[0] % self.stack_factor
            if pad:
                c = F.pad(c, (0, 0, 0, pad))
            stacked.append(c.reshape(-1, c.shape[-1] * self.stack_factor)[:n])
        emb = self.multi_modal_projector(torch.cat(stacked))
        return emb.to(self.model.embed_tokens.weight.dtype)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        params = dict(self.named_parameters(remove_duplicate=False))
        audio_loaded: Set[str] = set()
        qkv = (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"))

        def load_audio(name: str, w: torch.Tensor) -> None:
            if name.startswith("audio_tower."):
                name = name.replace(".self_attn.out_proj.", ".self_attn.proj.")
                for shard_name, shard_id in qkv:
                    if f".self_attn.{shard_name}." in name:
                        name = name.replace(shard_name, "qkv_proj")
                        params[name].weight_loader(params[name], w, shard_id)
                        audio_loaded.add(name)
                        return
            if name not in params:
                raise ValueError(f"unexpected DuplexJev audio weight {name}")
            p = params[name]
            getattr(p, "weight_loader", default_weight_loader)(p, w)
            audio_loaded.add(name)

        def language_and_vision():
            for name, w in weights:
                if name.startswith(AUDIO_PREFIXES):
                    load_audio(name, w)
                    continue
                if name.startswith("language_model.model."):
                    name = "model.language_model." + name[len("language_model.model.") :]
                elif name.startswith("language_model.lm_head."):
                    name = name[len("language_model.") :]
                yield name, w

        loaded = set(super().load_weights(language_and_vision()))
        missing = [
            k for k in params if k.startswith(AUDIO_PREFIXES) and k not in audio_loaded
        ]
        if missing:
            raise ValueError(f"DuplexJev audio weights missing: {missing[:8]}")
        return loaded | audio_loaded


EntryClass = [DuplexJevVision35ForConditionalGeneration]
