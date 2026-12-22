"""GDN chunked prefill test cases, a float64 token-by-token reference and error metrics.

Shared by the kernel tests of ``sm70_gdn_chunk_prefill`` (HMMA port) and the frozen
TileLang copy (``gdn_chunk_tilelang_frozen``), the mutation runner and the replay of
captured activations. Contract: ``chunked_gdn_sm70`` (gdn_chunked_tilelang.py).

The reference runs the gated delta rule one token at a time in float64,
    S <- exp(g_t) S;  S <- S + beta_t (v_t - S k_t) k_t^T;  o_t = scale S q_t,
with S the ``[V, K]`` state, from either
- the raw fp16 inputs (``from_raw=True``): q, k L2-normalized as
  ``x / sqrt(sum(x^2) + 1e-6)``, g = -exp(A_log) softplus(a + dt_bias) (softplus
  threshold 20), beta = sigmoid(b), all in float64; this measures the whole path
  including the shared preparation kernels; or
- the prepared kernel inputs (``from_raw=False``): the fp16 q/k and fp32 chunk-local
  cumulative g and beta the chunk kernels consume, exactly widened; this isolates the
  chunk kernels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

Q_HEADS = 4
DIM = 128
CHUNK = 64
SCALE = DIM**-0.5


@dataclass
class Case:
    lengths: list[int]
    value_heads: int
    mixed_qkv: torch.Tensor  # [T, 2*Hq*128 + Hv*128] fp16
    gate_a: torch.Tensor  # [T, Hv] fp16
    gate_b: torch.Tensor  # [T, Hv] fp16
    a_log: torch.Tensor  # [Hv] fp32
    dt_bias: torch.Tensor  # [Hv] fp16
    cu_seqlens: torch.Tensor  # [N+1] int32
    state_indices: torch.Tensor  # [N] int32, -1 = padding
    initial_state: torch.Tensor  # [slots, Hv, 128, 128] pool dtype
    tag: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def tokens(self) -> int:
        return sum(self.lengths)


def make_case(
    lengths: list[int],
    value_heads: int,
    *,
    seed: int,
    state_dtype: torch.dtype = torch.float16,
    initial: str = "random",
    predictable: bool = False,
    padding: tuple[int, ...] = (),
    slots: int | None = None,
    device: str = "cuda",
) -> Case:
    """Random inputs with gate statistics like Qwen4's GDN layers.

    Per value head, exp(A_log) spans 0.08..12 and dt_bias -7..-1 (Qwen4 layers 0, 20
    and 38 cover 0.005..237 and -10..+3), gate_a ~ N(0, 1): per-token log-decay from
    about -1e-4 (long memory) to about -3. ``predictable`` makes v a fixed linear map
    of the normalized k plus 5% noise, so the state learns to predict v and the
    corrected values are much smaller than v (the case the review asks about).
    ``initial``: "random" (state ~ N(0, 0.05)) or "zero". ``padding`` lists sequence
    positions that get slot -1.
    """
    gen = torch.Generator().manual_seed(seed)
    tokens = sum(lengths)
    hq, hv = Q_HEADS, value_heads
    qk = torch.randn(tokens, 2 * hq * DIM, generator=gen) * 0.5
    if predictable:
        k_raw = qk[:, hq * DIM :].view(tokens, hq, DIM).double()
        k_norm = k_raw / torch.sqrt((k_raw * k_raw).sum(-1, keepdim=True) + 1e-6)
        maps = torch.randn(hv, DIM, DIM, generator=gen, dtype=torch.float64) * (
            0.8 / math.sqrt(DIM)
        )
        heads_per_key = hv // hq
        k_per_value = k_norm[:, torch.arange(hv) // heads_per_key]  # [T, Hv, K]
        v = torch.einsum("hvk,thk->thv", maps, k_per_value) * 8.0
        v = v + 0.05 * v.std() * torch.randn(v.shape, generator=gen, dtype=torch.float64)
        v = v.float().reshape(tokens, hv * DIM)
    else:
        v = torch.randn(tokens, hv * DIM, generator=gen) * 0.5
    mixed_qkv = torch.cat([qk, v], dim=1).half()
    a_log = torch.empty(hv).uniform_(-2.5, 2.5, generator=gen)
    dt_bias = torch.empty(hv).uniform_(-7.0, -1.0, generator=gen).half()
    gate_a = torch.randn(tokens, hv, generator=gen).half()
    gate_b = torch.randn(tokens, hv, generator=gen).half()
    n = len(lengths)
    slots = slots if slots is not None else n + 3
    # Distinct, shuffled slots; the rest of the pool must stay untouched.
    perm = torch.randperm(slots, generator=gen)[:n].to(torch.int32)
    for p in padding:
        perm[p] = -1
    if initial == "zero":
        pool = torch.zeros(slots, hv, DIM, DIM)
    else:
        pool = torch.randn(slots, hv, DIM, DIM, generator=gen) * 0.05
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    to = dict(device=device)
    return Case(
        lengths=list(lengths),
        value_heads=hv,
        mixed_qkv=mixed_qkv.to(**to).contiguous(),
        gate_a=gate_a.to(**to).contiguous(),
        gate_b=gate_b.to(**to).contiguous(),
        a_log=a_log.to(**to),
        dt_bias=dt_bias.to(**to),
        cu_seqlens=cu.to(**to),
        state_indices=perm.to(**to),
        initial_state=pool.to(dtype=state_dtype, **to).contiguous(),
        tag=f"lens={lengths} Hv={hv} {initial}{' predictable' if predictable else ''} "
        f"{str(state_dtype).replace('torch.', '')}",
    )


def prepare(case: Case, *, compact_v: bool = False) -> dict:
    """The production preparation (``prepare_packed_gdn_sm70``) and index tables.
    ``compact_v``: v copied out to ``[1, T, Hv, 128]`` instead of read from the
    packed projection rows."""
    from sglang.kernels.ops.attention.fla.index import (
        prepare_chunk_indices,
        prepare_chunk_offsets,
    )
    from sglang.srt.layers.attention.linear.kernels.gdn_chunked_tilelang import (
        prepare_packed_gdn_sm70,
    )

    cu = case.cu_seqlens
    chunk_indices = prepare_chunk_indices(cu, CHUNK).to(torch.int32).contiguous()
    chunk_offsets = prepare_chunk_offsets(cu, CHUNK).to(torch.int32).contiguous()
    q, k, v, g, beta = prepare_packed_gdn_sm70(
        case.mixed_qkv,
        case.gate_a,
        case.gate_b,
        q_heads=Q_HEADS,
        value_heads=case.value_heads,
        a_log=case.a_log,
        dt_bias=case.dt_bias,
        cu_seqlens=cu,
        chunk_indices=chunk_indices,
        copy_v=compact_v,
    )
    return dict(
        packed_v=not compact_v,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )


def reference_float64(case: Case, prepared: dict | None, *, from_raw: bool) -> dict:
    """Token-by-token float64 result: ``output [T, Hv, 128]``, ``final_states``
    (``{sequence: [Hv, V, K]}``) and ``checkpoints [chunks, Hv, V, K]`` (the state at
    each chunk start, in ``chunk_offsets`` order). Padding sequences are skipped."""
    hq, hv = Q_HEADS, case.value_heads
    tokens = case.tokens
    dev = case.mixed_qkv.device
    f64 = torch.float64
    if from_raw:
        x = case.mixed_qkv.to(f64)
        q = x[:, : hq * DIM].view(tokens, hq, DIM)
        k = x[:, hq * DIM : 2 * hq * DIM].view(tokens, hq, DIM)
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        v = x[:, 2 * hq * DIM :].view(tokens, hv, DIM)
        gx = case.gate_a.to(f64) + case.dt_bias.to(f64)
        softplus = torch.where(gx <= 20, torch.log1p(torch.exp(gx)), gx)
        g_tok = -torch.exp(case.a_log.to(f64)) * softplus  # [T, Hv]
        beta = torch.sigmoid(case.gate_b.to(f64))
    else:
        q = prepared["q"][0].to(f64)
        k = prepared["k"][0].to(f64)
        v = case.mixed_qkv[:, 2 * hq * DIM :].to(f64).view(tokens, hv, DIM)
        g_cum = prepared["g"][0].to(f64)
        beta = prepared["beta"][0].to(f64)
        # Per-token decay from the chunk-local inclusive cumsum (exact in float64).
        g_tok = g_cum.clone()
        starts = torch.zeros(tokens, dtype=torch.bool, device=dev)
        cu = case.cu_seqlens.tolist()
        for s in range(len(case.lengths)):
            starts[torch.arange(cu[s], cu[s + 1], CHUNK, device=dev)] = True
        g_tok[1:] = torch.where(starts[1:, None], g_cum[1:], g_cum[1:] - g_cum[:-1])
    heads_per_key = hv // hq
    key_of_value = torch.arange(hv, device=dev) // heads_per_key
    q = q[:, key_of_value]  # [T, Hv, K]
    k = k[:, key_of_value]
    out = torch.zeros(tokens, hv, DIM, dtype=f64, device=dev)
    finals: dict[int, torch.Tensor] = {}
    ckpts: list[torch.Tensor] = []
    cu = case.cu_seqlens.tolist()
    slots = case.state_indices.tolist()
    decay = torch.exp(g_tok)
    for s in range(len(case.lengths)):
        begin, end = cu[s], cu[s + 1]
        if slots[s] < 0:
            ckpts.extend([None] * (-(-(end - begin) // CHUNK)))
            continue
        state = case.initial_state[slots[s]].to(f64).clone()  # [Hv, V, K]
        for t in range(begin, end):
            if (t - begin) % CHUNK == 0:
                ckpts.append(state.clone())
            state.mul_(decay[t][:, None, None])
            pred = torch.einsum("hvk,hk->hv", state, k[t])
            delta = (v[t] - pred) * beta[t][:, None]
            state.add_(delta[:, :, None] * k[t][:, None, :])
            out[t] = torch.einsum("hvk,hk->hv", state, q[t]) * SCALE
        finals[s] = state
    return dict(output=out, final_states=finals, checkpoints=ckpts)


def run_port(case: Case, prepared: dict, *, ext=None, state: torch.Tensor | None = None):
    """The HMMA port on the case; returns output, pool and checkpoints."""
    from sglang.kernels.ops.attention import sm70_gdn_chunk_prefill as port

    state = case.initial_state.clone() if state is None else state
    tokens, hv = case.tokens, case.value_heads
    output = torch.full((1, tokens, hv, DIM), float("nan"), device=state.device).half()
    chunks = prepared["chunk_indices"].shape[0]
    checkpoints = torch.full((1, chunks, hv, DIM, DIM), float("nan"), device=state.device)
    checkpoints = checkpoints.half()
    port.sm70_gdn_chunk_prefill(
        prepared["q"],
        prepared["k"],
        prepared["v"],
        prepared["g"],
        prepared["beta"],
        scale=SCALE,
        state=state,
        state_indices=case.state_indices,
        cu_seqlens=case.cu_seqlens,
        chunk_indices=prepared["chunk_indices"],
        chunk_offsets=prepared["chunk_offsets"],
        output=output,
        checkpoints=checkpoints,
        packed_v=prepared.get("packed_v", True),
        ext=ext,
    )
    return dict(output=output, state=state, checkpoints=checkpoints)


def run_tilelang(case: Case, prepared: dict, *, state: torch.Tensor | None = None):
    """The frozen TileLang pair on the case (output rows of padding sequences are
    left unwritten by that kernel and read back as NaN here)."""
    from sglang.test.kernels.gdn_chunk_tilelang_frozen import run_frozen_tilelang

    state = case.initial_state.clone() if state is None else state
    tokens, hv = case.tokens, case.value_heads
    output = torch.full((1, tokens, hv, DIM), float("nan"), device=state.device).half()
    chunks = prepared["chunk_indices"].shape[0]
    checkpoints = torch.full((1, chunks, hv, DIM, DIM), float("nan"), device=state.device)
    checkpoints = checkpoints.half()
    run_frozen_tilelang(
        prepared["q"],
        prepared["k"],
        prepared["v"],
        prepared["g"],
        prepared["beta"],
        scale=SCALE,
        state=state,
        state_indices=case.state_indices,
        cu_seqlens=case.cu_seqlens,
        chunk_indices=prepared["chunk_indices"],
        chunk_offsets=prepared["chunk_offsets"],
        output=output,
        checkpoints=checkpoints,
        packed_v=prepared.get("packed_v", True),
    )
    return dict(output=output, state=state, checkpoints=checkpoints)


def _max_rms(diff: torch.Tensor) -> tuple[float, float]:
    if diff.numel() == 0:
        return 0.0, 0.0
    return diff.abs().max().item(), diff.pow(2).mean().sqrt().item()


def errors(result: dict, ref: dict, case: Case) -> dict:
    """Max and RMS error of output, final state and checkpoints against the float64
    reference (real sequences only), plus the RMS of each reference quantity."""
    cu = case.cu_seqlens.tolist()
    slots = case.state_indices.tolist()
    real_rows = torch.cat(
        [
            torch.arange(cu[s], cu[s + 1])
            for s in range(len(case.lengths))
            if slots[s] >= 0
        ]
    ).to(result["output"].device)
    out_k = result["output"][0, real_rows].double()
    out_r = ref["output"][real_rows]
    st_k = torch.stack([result["state"][slots[s]] for s in ref["final_states"]]).double()
    st_r = torch.stack(list(ref["final_states"].values()))
    keep = [i for i, c in enumerate(ref["checkpoints"]) if c is not None]
    ck_k = result["checkpoints"][0, keep].double()
    ck_r = torch.stack([ref["checkpoints"][i] for i in keep])
    om, orms = _max_rms(out_k - out_r)
    sm, srms = _max_rms(st_k - st_r)
    cm, crms = _max_rms(ck_k - ck_r)
    return dict(
        out_max=om,
        out_rms=orms,
        state_max=sm,
        state_rms=srms,
        ckpt_max=cm,
        ckpt_rms=crms,
        out_ref_rms=out_r.pow(2).mean().sqrt().item(),
        state_ref_rms=st_r.pow(2).mean().sqrt().item(),
    )


def format_errors(e: dict) -> str:
    return (
        f"out {e['out_max']:.3e}/{e['out_rms']:.3e} (ref rms {e['out_ref_rms']:.2e})  "
        f"state {e['state_max']:.3e}/{e['state_rms']:.3e} (ref rms {e['state_ref_rms']:.2e})  "
        f"ckpt {e['ckpt_max']:.3e}/{e['ckpt_rms']:.3e}"
    )
