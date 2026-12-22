"""Split-KV, GQA-packed sliding-window attention for the DFlash draft block.

All q heads sharing a KV head are packed into one tile, and the window is split
across programs whose partials are merged with a log-sum-exp combine (an extra
program runs the block-block part). Masking matches ``extend_attention_fwd``
with ``SLIDING_WINDOW_SIZE = W`` and ``IS_CAUSAL``: query row l of a request
with P window keys sees prefix key n iff ``P + l <= n + W``; block key j iff
``l <= j + W`` and, causal, ``j <= l`` or, non-causal, ``j <= l + W``. Results
equal it up to fp32 summation order.

Coverage: ROCm (except gfx1250) and SM70 (V100), where Triton has no
tensor-core dot and the generic extend kernel spills (one program per q head
walking the whole window). fp16/bf16 KV, head_dim 64/128/256, G = hq / hkv a
power of two, block length 1..16, at most 128 rows per tile (G x the block
padded to a power of two, and to at least 16 rows). Everything else falls back
to ``extend_attention_fwd`` (``can_handle``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_gfx1250_supported, is_hip

_IS_HIP = is_hip()
# gfx1250 keeps softmax weights in fp32 for P.V in extend_attention_fwd; this
# kernel's P.V is bf16, so that arch stays on the extend kernel.
_IS_GFX1250 = _IS_HIP and is_gfx1250_supported()
_AMD_KW = {"waves_per_eu": 2, "matrix_instr_nonkdim": 16} if _IS_HIP else {}


@triton.jit
def _draft_swa_stage1(
    Q,  # [T, Hq, D] (strided)
    K_Ext,  # [T, Hkv, D] (strided) block keys
    V_Ext,
    stride_kt,
    stride_kht,
    stride_vt,
    stride_vht,
    K_Buffer,  # [slots, Hkv, D]
    V_Buffer,  # [slots, Hkv, Dv]
    qo_indptr,
    kv_indptr,
    kv_indices,
    Att_Out,  # [BS, Hq, N_SPLITS, L_PAD, Dv] fp32
    Att_Lse,  # [BS, Hq, N_SPLITS, L_PAD] fp32
    sm_scale,
    stride_qt,
    stride_qh,
    stride_kbs,
    stride_kh,
    stride_vbs,
    stride_vh,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    SLIDING_WINDOW: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    G: tl.constexpr,
    L_PAD: tl.constexpr,
    N_SPLITS: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    LB: tl.constexpr,
):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    s = tl.program_id(2)
    R: tl.constexpr = G * L_PAD

    offs_r = tl.arange(0, R)
    row_l = offs_r % L_PAD
    row_h = kvh * G + offs_r // L_PAD
    offs_d = tl.arange(0, D)
    offs_dv = tl.arange(0, DV)

    q_start = tl.load(qo_indptr + b)
    l_ext = tl.load(qo_indptr + b + 1) - q_start
    mask_r = row_l < l_ext
    kv_start = tl.load(kv_indptr + b)
    P = tl.load(kv_indptr + b + 1) - kv_start

    n_start = 0
    if SLIDING_WINDOW > 0:
        # Keys below P - W are invisible to every row (row 0 sees n >= P - W),
        # so only the last min(P, W) keys are split across programs.
        n_start = tl.maximum(P - SLIDING_WINDOW, 0)
    per_split = tl.cdiv(tl.cdiv(P - n_start, N_SPLITS), BLOCK_N) * BLOCK_N
    n_lo = n_start + per_split * s
    n_hi = tl.minimum(n_lo + per_split, P)

    m_i = tl.zeros([R], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([R], dtype=tl.float32)
    acc = tl.zeros([R, DV], dtype=tl.float32)

    if s == N_SPLITS:
        # Extra split: block-block attention (keys = the L block tokens).
        q = tl.load(
            Q
            + (q_start + row_l)[:, None] * stride_qt
            + row_h[:, None] * stride_qh
            + offs_d[None, :],
            mask=mask_r[:, None],
            other=0.0,
        )
        offs_j = tl.arange(0, LB)
        mask_j = offs_j < l_ext
        ke = tl.load(
            K_Ext
            + (q_start + offs_j)[None, :] * stride_kt
            + kvh * stride_kht
            + offs_d[:, None],
            mask=mask_j[None, :],
            other=0.0,
        )
        qk = tl.dot(q, ke.to(q.dtype)) * sm_scale  # [R, LB]
        vis = mask_r[:, None] & mask_j[None, :]
        if IS_CAUSAL:
            vis = vis & (offs_j[None, :] <= row_l[:, None])
        if SLIDING_WINDOW > 0:
            vis = vis & (row_l[:, None] <= offs_j[None, :] + SLIDING_WINDOW)
            if not IS_CAUSAL:
                vis = vis & (offs_j[None, :] <= row_l[:, None] + SLIDING_WINDOW)
        qk = tl.where(vis, qk, float("-inf"))
        ve = tl.load(
            V_Ext
            + (q_start + offs_j)[:, None] * stride_vt
            + kvh * stride_vht
            + offs_dv[None, :],
            mask=mask_j[:, None],
            other=0.0,
        )
        m_i = tl.max(qk, 1)
        m_safe = tl.where(m_i == float("-inf"), 0.0, m_i)
        p = tl.exp(qk - m_safe[:, None])
        l_i = tl.sum(p, 1)
        acc = tl.dot(p.to(ve.dtype), ve)
    elif n_hi > n_lo:
        q = tl.load(
            Q
            + (q_start + row_l)[:, None] * stride_qt
            + row_h[:, None] * stride_qh
            + offs_d[None, :],
            mask=mask_r[:, None],
            other=0.0,
        )
        q = q.to(K_Buffer.dtype.element_ty)
        for start_n in tl.range(n_lo, n_hi, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < n_hi
            loc = tl.load(kv_indices + kv_start + offs_n, mask=mask_n, other=0)
            k = tl.load(
                K_Buffer
                + loc[None, :] * stride_kbs
                + kvh * stride_kh
                + offs_d[:, None],
                mask=mask_n[None, :],
                other=0.0,
            )
            qk = tl.dot(q, k) * sm_scale  # [R, BLOCK_N]
            vis = mask_n[None, :] & mask_r[:, None]
            if SLIDING_WINDOW > 0:
                vis = vis & ((P + row_l)[:, None] <= offs_n[None, :] + SLIDING_WINDOW)
            qk = tl.where(vis, qk, float("-inf"))
            v = tl.load(
                V_Buffer
                + loc[:, None] * stride_vbs
                + kvh * stride_vh
                + offs_dv[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp(m_i - m_safe)
            p = tl.exp(qk - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

    has = l_i > 0.0
    out = acc / tl.where(has, l_i, 1.0)[:, None]
    lse = tl.where(has, m_i + tl.log(tl.where(has, l_i, 1.0)), float("-inf"))
    tl.store(
        Att_Out
        + b * stride_ob
        + row_h[:, None] * stride_oh
        + s * stride_os
        + row_l[:, None] * stride_ol
        + offs_dv[None, :],
        out,
        mask=mask_r[:, None],
    )
    tl.store(
        Att_Lse + b * stride_lb + row_h * stride_lh + s * stride_ls + row_l,
        lse,
        mask=mask_r,
    )


@triton.jit
def _draft_swa_stage2(
    Att_Out,
    Att_Lse,
    O,
    qo_indptr,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    stride_ot,
    stride_oh_out,
    L_PAD: tl.constexpr,
    NS: tl.constexpr,  # N_SPLITS + 1 (last = block-block part)
    NS_PAD: tl.constexpr,
    DV: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs_l = tl.arange(0, L_PAD)
    offs_s = tl.arange(0, NS_PAD)
    offs_dv = tl.arange(0, DV)
    q_start = tl.load(qo_indptr + b)
    l_ext = tl.load(qo_indptr + b + 1) - q_start
    mask_l = offs_l < l_ext
    lse = tl.load(
        Att_Lse
        + b * stride_lb
        + h * stride_lh
        + offs_s[:, None] * stride_ls
        + offs_l[None, :],
        mask=(offs_s[:, None] < NS) & mask_l[None, :],
        other=float("-inf"),
    )
    m = tl.max(lse, 0)
    m_safe = tl.where(m == float("-inf"), 0.0, m)
    den = tl.sum(tl.exp(lse - m_safe[None, :]), 0)
    o = tl.zeros([L_PAD, DV], dtype=tl.float32)
    base_lse = Att_Lse + b * stride_lb + h * stride_lh + offs_l
    base_ao = (
        Att_Out
        + b * stride_ob
        + h * stride_oh
        + offs_l[:, None] * stride_ol
        + offs_dv[None, :]
    )
    for si in range(NS):
        lse_s = tl.load(base_lse + si * stride_ls, mask=mask_l, other=float("-inf"))
        w_s = tl.exp(lse_s - m_safe)
        ao_s = tl.load(
            base_ao + si * stride_os,
            mask=mask_l[:, None] & (lse_s > float("-inf"))[:, None],
            other=0.0,
        )
        o += ao_s * w_s[:, None]
    o = o / tl.where(den > 0, den, 1.0)[:, None]
    tl.store(
        O
        + (q_start + offs_l)[:, None] * stride_ot
        + h * stride_oh_out
        + offs_dv[None, :],
        o.to(O.dtype.element_ty),
        mask=mask_l[:, None],
    )


# Rows of the GQA-packed tile (G q heads x L_PAD block tokens): tl.arange needs
# a power of two and tl.dot at least 16; 128 bounds the per-program tile.
_MIN_ROWS, _MAX_ROWS = 16, 128
# SM70's FMA dot stages its operands in shared memory (96 KB): 128 rows at
# head_dim 256 asks for 160 KB, 64 rows at 256 or 128 rows at 128 fit.
_MAX_ROWS_X_DIM_CUDA = 128 * 128


def _block_rows(g: int, max_len_extend: int) -> int:
    """L_PAD: the block padded to a power of two, and to at least
    ``_MIN_ROWS / g`` rows so that a short block still fills a 16-row dot (the
    padded rows are masked)."""
    return max(triton.next_power_of_2(max_len_extend), -(-_MIN_ROWS // g))


def can_handle(
    q,
    k,
    v,
    k_buffer,
    v_buffer,
    qo_indptr,
    max_len_extend,
    *,
    causal,
    sinks,
    logit_cap,
    xai_temperature_len,
    score_mod,
) -> bool:
    """Shapes only; the caller decides the platform (see the module docstring).
    ``causal`` may be either: both masks are implemented."""
    if _IS_GFX1250:
        return False
    if sinks is not None or score_mod is not None:
        return False
    if logit_cap and logit_cap > 0:
        return False
    if xai_temperature_len is not None and xai_temperature_len > 0:
        return False
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        return False
    hq, hkv, d, dv = q.shape[1], k.shape[1], q.shape[2], v.shape[2]
    if hkv == 0 or hq % hkv:
        return False
    g = hq // hkv
    if g & (g - 1):
        return False
    if k.shape[2] != d or k_buffer.shape[2] != d or v_buffer.shape[2] != dv:
        return False
    if k_buffer.shape[1] != hkv or v_buffer.shape[1] != hkv:
        return False
    if d not in (64, 128, 256) or dv not in (64, 128, 256):
        return False
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        return False
    if k_buffer.stride(-1) != 1 or v_buffer.stride(-1) != 1:
        return False
    if k_buffer.dtype not in (torch.bfloat16, torch.float16):
        return False
    try:
        mle = int(max_len_extend)
    except (TypeError, ValueError):
        return False
    bs = qo_indptr.shape[0] - 1
    if bs < 1 or mle < 1 or mle > 16 or q.shape[0] != bs * mle:
        return False
    rows = g * _block_rows(g, mle)
    if not _IS_HIP and rows * max(d, dv) > _MAX_ROWS_X_DIM_CUDA:
        return False
    return _MIN_ROWS <= rows <= _MAX_ROWS and rows & (rows - 1) == 0


def _launch_config(bs: int, rows: int):
    """(n_splits, block_n, num_warps). ROCm keeps its tuned launch. SM70 dots
    run on FMA units, so smaller key tiles and more splits spread a request's
    window over more SMs (measured on V100 at G 4, block 4, head_dim 128)."""
    if _IS_HIP:
        return (16 if bs <= 8 else 8), 64, 4
    if bs == 1:
        n_splits = 32
    elif bs <= 4:
        n_splits = 16
    else:
        n_splits = 8
    return n_splits, 32, 4 if rows <= 32 else 8


def draft_swa_verify_fwd(
    q,
    k,
    v,
    o,
    k_buffer,
    v_buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    max_len_extend,
    sm_scale,
    sliding_window_size,
    n_splits=None,
    block_n=None,
    num_warps=None,
    *,
    causal=True,
):
    """q: [T, Hq, D]; k/v: [T, Hkv, D] (may be strided column slices);
    o: [T, Hq, Dv] output. kv_indptr/kv_indices describe the (window) prefix.
    Call only on shapes ``can_handle`` accepts.
    """
    bs = qo_indptr.shape[0] - 1
    hq, hkv, d, dv = q.shape[1], k.shape[1], q.shape[2], v.shape[2]
    g = hq // hkv
    l_pad = _block_rows(g, int(max_len_extend))
    cfg_splits, cfg_block_n, cfg_warps = _launch_config(bs, g * l_pad)
    n_splits = cfg_splits if n_splits is None else n_splits
    block_n = cfg_block_n if block_n is None else block_n
    num_warps = cfg_warps if num_warps is None else num_warps
    att_lse = torch.empty(
        (bs, hq, n_splits + 1, l_pad), dtype=torch.float32, device=q.device
    )
    att_out = att_lse.new_empty((*att_lse.shape, dv))
    sw = (
        int(sliding_window_size)
        if sliding_window_size and sliding_window_size > 0
        else 0
    )
    _draft_swa_stage1[(bs, hkv, n_splits + 1)](
        q,
        k,
        v,
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        att_out,
        att_lse,
        sm_scale,
        q.stride(0),
        q.stride(1),
        k_buffer.stride(0),
        k_buffer.stride(1),
        v_buffer.stride(0),
        v_buffer.stride(1),
        att_out.stride(0),
        att_out.stride(1),
        att_out.stride(2),
        att_out.stride(3),
        att_lse.stride(0),
        att_lse.stride(1),
        att_lse.stride(2),
        SLIDING_WINDOW=sw,
        IS_CAUSAL=bool(causal),
        G=g,
        L_PAD=l_pad,
        N_SPLITS=n_splits,
        D=d,
        DV=dv,
        BLOCK_N=block_n,
        LB=max(16, l_pad),
        num_warps=num_warps,
        num_stages=1,
        **_AMD_KW,
    )
    _draft_swa_stage2[(bs, hq)](
        att_out,
        att_lse,
        o,
        qo_indptr,
        att_out.stride(0),
        att_out.stride(1),
        att_out.stride(2),
        att_out.stride(3),
        att_lse.stride(0),
        att_lse.stride(1),
        att_lse.stride(2),
        o.stride(0),
        o.stride(1),
        L_PAD=l_pad,
        NS=n_splits + 1,
        NS_PAD=triton.next_power_of_2(n_splits + 1),
        DV=dv,
        num_warps=2,
        num_stages=1,
    )
    return o
