from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner

_PHYSICAL_OFFSET = 100


def _make_runner():
    state = SimpleNamespace(pool=Mock(), ckpt_pool=None, copy=Mock(), own_state=None)
    state_ids = SimpleNamespace(ids=lambda ids: ids + _PHYSICAL_OFFSET)
    return SimpleNamespace(
        req_to_token_pool=SimpleNamespace(
            holds_state_slots=True, state_sub_pool="state"
        ),
        is_draft_worker=False,
        token_to_kv_pool_allocator=SimpleNamespace(state=state),
        token_to_kv_pool=SimpleNamespace(layer_router=Mock()),
        runner_ids=SimpleNamespace(state_ids=lambda sub_pool: state_ids),
    )


def _make_forward_batch(mode):
    return SimpleNamespace(
        forward_mode=mode,
        req_pool_indices=torch.tensor([0], dtype=torch.int64),
        mamba_clear_indices=torch.tensor([3], dtype=torch.int64),
        mamba_cow_src_indices=torch.tensor([4], dtype=torch.int64),
        mamba_cow_dst_indices=torch.tensor([5], dtype=torch.int64),
    )


@pytest.mark.parametrize(
    "mode", [ForwardMode.TARGET_VERIFY, ForwardMode.DRAFT_EXTEND_V2]
)
def test_spec_passes_do_not_replay_deferred_mamba_state_ops(mode):
    """TARGET_VERIFY counts as extend; replaying the prefix-match clear/COW there
    would wipe or overwrite the state the request has decoded since."""
    runner = _make_runner()
    forward_batch = _make_forward_batch(mode)

    ModelRunner._maybe_execute_deferred_mamba_cow_and_clear(runner, forward_batch)

    state = runner.token_to_kv_pool_allocator.state
    state.pool.clear_slots.assert_not_called()
    state.copy.assert_not_called()
    assert forward_batch.mamba_clear_indices is not None


def test_extend_executes_and_consumes_deferred_mamba_state_ops():
    runner = _make_runner()
    forward_batch = _make_forward_batch(ForwardMode.EXTEND)

    ModelRunner._maybe_execute_deferred_mamba_cow_and_clear(runner, forward_batch)

    state = runner.token_to_kv_pool_allocator.state
    (cleared,) = state.pool.clear_slots.call_args.args
    assert cleared.tolist() == [3 + _PHYSICAL_OFFSET]
    src, dst = state.copy.call_args.args
    assert (src.tolist(), dst.tolist()) == (
        [4 + _PHYSICAL_OFFSET],
        [5 + _PHYSICAL_OFFSET],
    )
    assert forward_batch.mamba_clear_indices is None
    assert forward_batch.mamba_cow_src_indices is None
    assert forward_batch.mamba_cow_dst_indices is None
