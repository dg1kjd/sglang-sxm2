import math

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="TileLang GDN kernels require an NVIDIA V100",
)


def _inputs(lengths, state_dtype=torch.float32, value_heads=12):
    torch.manual_seed(17)
    q_heads, key_dim, value_dim = 4, 128, 128
    tokens = sum(lengths)
    mixed_qkv = (
        torch.randn(
            tokens,
            2 * q_heads * key_dim + value_heads * value_dim,
            device="cuda",
            dtype=torch.float16,
        )
        * 0.15
    ).contiguous()
    gate_a = (
        torch.randn(tokens, value_heads, device="cuda", dtype=torch.float16) * 0.2
    ).contiguous()
    gate_b = (torch.randn_like(gate_a) * 0.2).contiguous()
    a_log = torch.randn(value_heads, device="cuda", dtype=torch.float32) * 0.1
    dt_bias = torch.randn(value_heads, device="cuda", dtype=torch.float16) * 0.1
    cu_seqlens = torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()],
        device="cuda",
        dtype=torch.int32,
    )
    state_indices = torch.tensor(
        [3, 1][: len(lengths)], device="cuda", dtype=torch.int32
    )
    state = (
        torch.randn(
            5,
            value_heads,
            value_dim,
            key_dim,
            device="cuda",
            dtype=torch.float32,
        )
        * 0.01
    ).to(state_dtype)
    return (
        mixed_qkv,
        gate_a,
        gate_b,
        a_log,
        dt_bias,
        cu_seqlens,
        state_indices,
        state,
    )


def _reference(
    mixed_qkv,
    gate_a,
    gate_b,
    a_log,
    dt_bias,
    cu_seqlens,
    initial_state,
    state_indices,
):
    from sglang.kernels.ops.attention.linear.fused_gdn_gating import (
        fused_gdn_gating,
    )
    from sglang.kernels.ops.attention.fla.fused_recurrent import (
        fused_recurrent_gated_delta_rule,
    )

    q_heads, value_heads, key_dim, value_dim = 4, 12, 128, 128
    tokens = mixed_qkv.shape[0]
    q, k, v = torch.split(
        mixed_qkv,
        [q_heads * key_dim, q_heads * key_dim, value_heads * value_dim],
        dim=-1,
    )
    q = q.view(1, tokens, q_heads, key_dim)
    k = k.view(1, tokens, q_heads, key_dim)
    v = v.view(1, tokens, value_heads, value_dim)
    gate, beta = fused_gdn_gating(a_log, gate_a, gate_b, dt_bias)
    return fused_recurrent_gated_delta_rule(
        q,
        k,
        v,
        gate,
        beta,
        scale=1 / math.sqrt(key_dim),
        initial_state=initial_state[state_indices].clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens.to(torch.int64),
        use_qk_l2norm_in_kernel=True,
    )


@pytest.mark.parametrize(
    ("lengths", "implementation", "state_dtype"),
    [
        ([73, 439], "packed_recurrent_gdn_sm70", torch.float32),
        ([503, 521], "packed_chunked_gdn_sm70", torch.float32),
        ([73, 439], "packed_recurrent_gdn_sm70", torch.float16),
        ([503, 521], "packed_chunked_gdn_sm70", torch.float16),
    ],
)
def test_tilelang_packed_gdn_matches_recurrent_reference(
    lengths, implementation, state_dtype
):
    pytest.importorskip("tilelang")
    from sglang.srt.layers.attention.linear.kernels import gdn_chunked_tilelang

    args = _inputs(lengths, state_dtype)
    (
        mixed_qkv,
        gate_a,
        gate_b,
        a_log,
        dt_bias,
        cu_seqlens,
        state_indices,
        initial_state,
    ) = args
    state = initial_state.clone()
    function = getattr(gdn_chunked_tilelang, implementation)
    output, checkpoints = function(
        mixed_qkv,
        gate_a,
        gate_b,
        q_heads=4,
        value_heads=12,
        a_log=a_log,
        dt_bias=dt_bias,
        scale=128**-0.5,
        state=state,
        state_indices=state_indices,
        cu_seqlens=cu_seqlens,
    )
    expected_output, expected_state = _reference(
        mixed_qkv,
        gate_a,
        gate_b,
        a_log,
        dt_bias,
        cu_seqlens,
        initial_state,
        state_indices,
    )

    assert checkpoints is None
    torch.testing.assert_close(
        output.float(), expected_output.float(), rtol=0, atol=1e-5
    )
    torch.testing.assert_close(
        state[state_indices],
        expected_state.to(state_dtype),
        rtol=2e-4 if state_dtype == torch.float32 else 1e-3,
        atol=6e-5 if state_dtype == torch.float32 else 1e-3,
    )
    torch.testing.assert_close(
        state[[0, 2, 4]], initial_state[[0, 2, 4]], rtol=0, atol=0
    )


def test_default_value_block_fills_the_gpu_in_one_wave(monkeypatch):
    """Unset SGLANG_V100_GDN_VALUE_BLOCK: 16 value columns per chunk-forward CTA
    while all CTAs fit on the GPU at once, else 32; both give the same bits."""
    pytest.importorskip("tilelang")
    from sglang.srt.layers.attention.linear.kernels import gdn_chunked_tilelang as gdn

    device = torch.device("cuda")
    assert gdn._sm_count(torch.cuda.current_device()) == 80  # V100 SXM2
    assert gdn._default_value_block(1, 8, device) == 16  # 64 CTAs at 16 columns
    assert gdn._default_value_block(2, 8, device) == 32  # 128
    assert gdn._default_value_block(1, 12, device) == 32  # 96

    chosen = []
    real = gdn._get_chunk_forward

    def recording(*args, **kwargs):
        chosen.append(kwargs["value_block"])
        return real(*args, **kwargs)

    monkeypatch.setattr(gdn, "_get_chunk_forward", recording)
    results = []
    for value_block in (None, "32"):
        if value_block is None:
            monkeypatch.delenv("SGLANG_V100_GDN_VALUE_BLOCK", raising=False)
        else:
            monkeypatch.setenv("SGLANG_V100_GDN_VALUE_BLOCK", value_block)
        (
            mixed_qkv,
            gate_a,
            gate_b,
            a_log,
            dt_bias,
            cu_seqlens,
            state_indices,
            initial_state,
        ) = _inputs([1031], value_heads=8)
        state = initial_state.clone()
        output, _ = gdn.packed_chunked_gdn_sm70(
            mixed_qkv,
            gate_a,
            gate_b,
            q_heads=4,
            value_heads=8,
            a_log=a_log,
            dt_bias=dt_bias,
            scale=128**-0.5,
            state=state,
            state_indices=state_indices,
            cu_seqlens=cu_seqlens,
        )
        results.append((output, state))

    assert chosen == [16, 32]
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)


def test_tilelang_recurrent_gdn_writes_chunk_entry_checkpoints():
    pytest.importorskip("tilelang")
    from sglang.kernels.ops.attention.linear.fused_gdn_gating import (
        fused_gdn_gating,
    )
    from sglang.kernels.ops.attention.fla.fused_recurrent import (
        fused_recurrent_gated_delta_rule,
    )
    from sglang.srt.layers.attention.linear.kernels.gdn_chunked_tilelang import (
        packed_recurrent_gdn_sm70,
    )

    args = _inputs([73, 184])
    (
        mixed_qkv,
        gate_a,
        gate_b,
        a_log,
        dt_bias,
        cu_seqlens,
        state_indices,
        initial_state,
    ) = args
    state = initial_state.clone()
    output, checkpoints = packed_recurrent_gdn_sm70(
        mixed_qkv,
        gate_a,
        gate_b,
        q_heads=4,
        value_heads=12,
        a_log=a_log,
        dt_bias=dt_bias,
        scale=128**-0.5,
        state=state,
        state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        store_checkpoints=True,
    )

    q, k, v = torch.split(mixed_qkv, [512, 512, 1536], dim=-1)
    q = q.view(1, -1, 4, 128)
    k = k.view(1, -1, 4, 128)
    v = v.view(1, -1, 12, 128)
    gate, beta = fused_gdn_gating(a_log, gate_a, gate_b, dt_bias)
    expected_output = torch.empty_like(output)
    expected_checkpoints = []
    final_states = []
    for sequence in range(2):
        begin = int(cu_seqlens[sequence])
        end = int(cu_seqlens[sequence + 1])
        current = initial_state[state_indices[sequence]].unsqueeze(0).clone()
        for chunk_begin in range(begin, end, 64):
            chunk_end = min(chunk_begin + 64, end)
            expected_checkpoints.append(current[0].half())
            chunk_output, current = fused_recurrent_gated_delta_rule(
                q[:, chunk_begin:chunk_end],
                k[:, chunk_begin:chunk_end],
                v[:, chunk_begin:chunk_end],
                gate[:, chunk_begin:chunk_end],
                beta[:, chunk_begin:chunk_end],
                scale=128**-0.5,
                initial_state=current,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            expected_output[:, chunk_begin:chunk_end].copy_(chunk_output)
        final_states.append(current[0])

    torch.testing.assert_close(
        output.float(), expected_output.float(), rtol=0, atol=1e-5
    )
    torch.testing.assert_close(
        checkpoints[0],
        torch.stack(expected_checkpoints),
        rtol=2e-4,
        atol=6e-5,
    )
    torch.testing.assert_close(
        state[state_indices],
        torch.stack(final_states),
        rtol=2e-4,
        atol=6e-5,
    )


@pytest.mark.parametrize("store_checkpoints", [False, True])
@pytest.mark.parametrize("state_dtype", [torch.float16, torch.float32])
def test_hmma_chunked_gdn_matches_tilelang_through_dispatch(
    store_checkpoints, state_dtype
):
    """SGLANG_OPT_SM70_GDN_CHUNK_HMMA=1 routes packed_chunked_gdn_sm70 to the HMMA
    kernels: the same bits as the TileLang pair for real sequences, zero output rows
    for a padding sequence (slot -1), and its pool slot untouched."""
    pytest.importorskip("tilelang")
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.linear.kernels import gdn_chunked_tilelang as gdn

    (
        mixed_qkv,
        gate_a,
        gate_b,
        a_log,
        dt_bias,
        _,
        _,
        initial_state,
    ) = _inputs([503, 77, 521], state_dtype, value_heads=8)
    cu_seqlens = torch.tensor([0, 503, 580, 1101], device="cuda", dtype=torch.int32)
    state_indices = torch.tensor([3, -1, 1], device="cuda", dtype=torch.int32)
    results = {}
    for hmma in (False, True):
        state = initial_state.clone()
        with envs.SGLANG_OPT_SM70_GDN_CHUNK_HMMA.override(hmma):
            gdn._chunk_hmma_enabled.cache_clear()
            try:
                output, checkpoints = gdn.packed_chunked_gdn_sm70(
                    mixed_qkv,
                    gate_a,
                    gate_b,
                    q_heads=4,
                    value_heads=8,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    scale=128**-0.5,
                    state=state,
                    state_indices=state_indices,
                    cu_seqlens=cu_seqlens,
                    store_checkpoints=store_checkpoints,
                )
            finally:
                gdn._chunk_hmma_enabled.cache_clear()
        results[hmma] = (output, checkpoints, state)

    out_tl, ckpt_tl, state_tl = results[False]
    out_hm, ckpt_hm, state_hm = results[True]
    real = torch.cat([torch.arange(0, 503), torch.arange(580, 1101)]).cuda()
    assert torch.equal(out_hm[:, real], out_tl[:, real])
    assert torch.count_nonzero(out_hm[:, 503:580]) == 0
    assert torch.equal(state_hm, state_tl)
    assert torch.equal(state_hm[[0, 2, 4]], initial_state[[0, 2, 4]])
    if store_checkpoints:
        # Chunks 0-7 and 10-18 belong to the real sequences (8 + 2 + 9 chunks).
        keep = torch.tensor([*range(0, 8), *range(10, 19)]).cuda()
        assert ckpt_hm.shape == ckpt_tl.shape == (1, 19, 8, 128, 128)
        assert torch.equal(ckpt_hm[:, keep], ckpt_tl[:, keep])
    else:
        assert ckpt_hm is None and ckpt_tl is None


def test_gdn_capture_replays_the_engine_call(tmp_path):
    """The dev capture hook (SGLANG_DEBUG_GDN_CAPTURE_*) saves the second chunked call
    of a layer; the replay loader rebuilds it and the TileLang pair reproduces the
    engine call's output and final state bit for bit."""
    pytest.importorskip("tilelang")
    import importlib.util
    import pathlib

    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.linear.kernels import gdn_capture
    from sglang.srt.layers.attention.linear.kernels.gdn_tilelang import (
        TileLangGDNKernel,
    )
    from sglang.test.kernels import gdn_chunk_prefill as G

    replay_path = (
        pathlib.Path(__file__).resolve().parents[4]
        / "manual/kernels/attention/replay_sm70_gdn_capture.py"
    )
    spec = importlib.util.spec_from_file_location("gdn_replay", replay_path)
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)

    (
        mixed_qkv,
        gate_a,
        gate_b,
        a_log,
        dt_bias,
        cu_seqlens,
        state_indices,
        initial_state,
    ) = _inputs([600, 77], torch.float16, value_heads=8)
    state = initial_state.clone()
    kernel = TileLangGDNKernel()
    outputs, states = [], []
    with (
        envs.SGLANG_DEBUG_GDN_CAPTURE_DIR.override(str(tmp_path)),
        envs.SGLANG_DEBUG_GDN_CAPTURE_LAYERS.override("5"),
        envs.SGLANG_DEBUG_GDN_CAPTURE_CALLS.override("1"),
        envs.SGLANG_DEBUG_GDN_CAPTURE_MIN_TOKENS.override(512),
    ):
        gdn_capture._settings.cache_clear()
        gdn_capture._calls.clear()
        try:
            for layer_id in (5, 6, 5):  # layer 5: calls 0 and 1; layer 6 not listed
                states.append(state.clone())
                out, _, _ = kernel.packed_extend(
                    mixed_qkv,
                    gate_a,
                    gate_b,
                    A_log=a_log,
                    dt_bias=dt_bias,
                    scale=128**-0.5,
                    ssm_states=state,
                    cache_indices=state_indices,
                    query_start_loc=cu_seqlens,
                    layer_id=layer_id,
                )
                outputs.append(out)
        finally:
            gdn_capture._settings.cache_clear()
            gdn_capture._calls.clear()

    files = sorted(tmp_path.iterdir())
    assert [f.name for f in files] == ["gdn_tp0_layer005_call001_t677.pt"]
    case = replay.load_case(str(files[0]))
    assert case.lengths == [600, 77] and case.value_heads == 8
    slots = state_indices.long()
    assert torch.equal(case.initial_state, states[2][slots])
    replayed = G.run_tilelang(case, G.prepare(case))
    assert torch.equal(replayed["output"], outputs[2])
    assert torch.equal(replayed["state"][[0, 1]], state[slots])


def test_request_count_and_slot_count_share_one_kernel():
    """One build serves every batch size and state pool; a batch gives the bits of its
    requests run alone."""
    pytest.importorskip("tilelang")
    from sglang.srt.layers.attention.linear.kernels import gdn_chunked_tilelang as gdn

    mixed_qkv, gate_a, gate_b, a_log, dt_bias, _, _, initial_state = _inputs([60])

    def run(lengths, slots, state):
        total = sum(lengths)
        output, _ = gdn.packed_recurrent_gdn_sm70(
            mixed_qkv[:total].contiguous(),
            gate_a[:total].contiguous(),
            gate_b[:total].contiguous(),
            q_heads=4,
            value_heads=12,
            a_log=a_log,
            dt_bias=dt_bias,
            scale=128**-0.5,
            state=state,
            state_indices=torch.tensor(slots, device="cuda", dtype=torch.int32),
            cu_seqlens=torch.tensor(
                [0, *torch.tensor(lengths).cumsum(0).tolist()],
                device="cuda",
                dtype=torch.int32,
            ),
        )
        return output

    alone = initial_state.clone()
    first = run([20], [3], alone)
    builds = gdn._get_packed_recurrent.cache_info().misses

    larger_pool = torch.cat([initial_state, initial_state])
    batch = run([20, 17, 23], [3, 1, 9], larger_pool)

    assert gdn._get_packed_recurrent.cache_info().misses == builds
    torch.testing.assert_close(batch[:, :20], first, rtol=0, atol=0)
    torch.testing.assert_close(larger_pool[3], alone[3], rtol=0, atol=0)
    torch.testing.assert_close(larger_pool[2], initial_state[2], rtol=0, atol=0)
