"""Dev-only capture of the SM70 chunked GDN prefill inputs (off in prod).

With ``SGLANG_DEBUG_GDN_CAPTURE_DIR`` set, TP rank 0 counts, per layer id in
``SGLANG_DEBUG_GDN_CAPTURE_LAYERS`` (comma-separated), the chunked GDN prefill calls
of at least ``SGLANG_DEBUG_GDN_CAPTURE_MIN_TOKENS`` tokens from 0, and saves the calls
whose number is in ``SGLANG_DEBUG_GDN_CAPTURE_CALLS`` (default "0": the first), one
``torch.save`` file per call: the packed conv output rows, the gate inputs and
parameters, the pool state of every referenced slot before the call, the slot ids
and cu_seqlens. The chunk tables, q/k/v, g and beta follow from these through the
production preparation; ``test/manual/kernels/attention/replay_sm70_gdn_capture.py``
replays a file through both chunk kernels and the float64 reference.

Each capture copies its tensors to the host (a device sync); the settings are read
once per process.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
_calls: dict[int, int] = {}


@lru_cache(maxsize=1)
def _settings():
    directory = envs.SGLANG_DEBUG_GDN_CAPTURE_DIR.get()
    if not directory:
        return None
    layers = frozenset(int(x) for x in envs.SGLANG_DEBUG_GDN_CAPTURE_LAYERS.get())
    calls = frozenset(int(x) for x in envs.SGLANG_DEBUG_GDN_CAPTURE_CALLS.get())
    return directory, layers, calls, envs.SGLANG_DEBUG_GDN_CAPTURE_MIN_TOKENS.get()


def _tp_rank() -> int:
    from sglang.srt.runtime_context import get_parallel

    try:
        return get_parallel().tp_rank
    except RuntimeError:  # not written in this process (unit tests, one process)
        return 0


def maybe_capture(
    layer_id: int | None,
    *,
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    store_checkpoints: bool,
) -> None:
    settings = _settings()
    if settings is None or layer_id is None:
        return
    directory, layers, calls, min_tokens = settings
    tokens = mixed_qkv.shape[0]
    if layer_id not in layers or tokens < min_tokens:
        return
    if torch.cuda.is_current_stream_capturing() or _tp_rank() != 0:
        return
    call = _calls.get(layer_id, 0)
    _calls[layer_id] = call + 1
    if call not in calls:
        return
    slots = cache_indices.to(torch.long)
    initial_states = ssm_states[slots.clamp(min=0)]
    payload = dict(
        version=FORMAT_VERSION,
        layer_id=int(layer_id),
        call=call,
        scale=float(scale),
        store_checkpoints=bool(store_checkpoints),
        value_heads=int(ssm_states.shape[-3]),
        mixed_qkv=mixed_qkv.detach().contiguous().cpu(),
        gate_a=a.detach().contiguous().cpu(),
        gate_b=b.detach().contiguous().cpu(),
        a_log=A_log.detach().float().cpu(),
        dt_bias=dt_bias.detach().cpu(),
        cu_seqlens=query_start_loc.detach().to(torch.int32).cpu(),
        state_indices=cache_indices.detach().to(torch.int32).cpu(),
        # Pool state of each referenced slot before the call (row i for sequence i;
        # rows of slot -1 sequences hold slot 0 and are unused).
        initial_states=initial_states.detach().cpu(),
    )
    os.makedirs(directory, exist_ok=True)
    name = f"gdn_tp{_tp_rank()}_layer{layer_id:03d}_call{call:03d}_t{tokens}.pt"
    path = os.path.join(directory, name)
    # Whole files only: a reader never sees a half-written capture.
    tmp = f"{path}.tmp{os.getpid()}"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    logger.info(
        "GDN capture: layer %d call %d, %d tokens -> %s", layer_id, call, tokens, path
    )
