"""Assembly helpers shared by models that carry a QSA indexer.

Models stay free of backend-wrapping details: they build their indexer via
``build_qsa_indexer`` and fetch per-forward indexer metadata through
``get_qsa_indexer_metadata``.  Hybrid wrappers expose ``get_indexer_metadata``
themselves; the unwrap here only remains as a compatibility fallback.
"""

from __future__ import annotations

from sglang.srt.layers.attention.qsa.config import (
    QSA_VARIANT_COMPRESSED,
    parse_qsa_profile,
)


def build_qsa_indexer(
    config,
    *,
    layer_id: int,
    quant_config=None,
    prefix: str = "",
    rotary_emb=None,
):
    """Construct the indexer module matching ``config``'s QSA profile."""

    profile = parse_qsa_profile(config)
    if profile is None:
        raise ValueError(
            "build_qsa_indexer requires a config with a QSA indexer schema"
        )
    if profile.variant == QSA_VARIANT_COMPRESSED:
        # Compressed indexer reuses the layer's Qwen4-Exp RoPE (mrope).
        from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

        return QSAIndexer(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=prefix,
            rotary_emb=rotary_emb,
        )
    # Tokenwise (Qwen3Next-DSA): the Lightning Indexer owns its plain RoPE.
    from sglang.srt.layers.attention.qsa.dsa_indexer import QwenDSAIndexer

    return QwenDSAIndexer(
        config=config,
        layer_id=layer_id,
        quant_config=quant_config,
        prefix=prefix,
    )


def get_qsa_indexer_metadata(attn_backend, layer_id: int, forward_batch):
    """Fetch indexer metadata from the backend serving this forward."""

    backend = attn_backend.resolve(forward_batch.forward_mode)
    metadata = backend.get_indexer_metadata(layer_id, forward_batch)
    if metadata is None:
        raise RuntimeError("QSA backend did not provide indexer metadata")
    return metadata


__all__ = [
    "build_qsa_indexer",
    "get_qsa_indexer_metadata",
]
