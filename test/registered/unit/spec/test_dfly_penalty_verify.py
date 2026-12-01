"""DFly verify applies each chain position's own penalties and commits the
accepted tokens to the penalty history."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.sampling.penalties import PenaltyStatusPool, StepPenalties
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.dfly_worker_v2 import DFlyWorkerV2
from sglang.srt.speculative.draft_worker_common import make_draft_input_v2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

VOCAB_SIZE = 16


def _step(num_reqs):
    reqs = [
        SimpleNamespace(
            penalty_index=None,
            output_ids=[],
            sampling_params=SamplingParams(frequency_penalty=1.0),
        )
        for _ in range(num_reqs)
    ]
    pool = PenaltyStatusPool(VOCAB_SIZE, "cpu")
    pool.alloc(reqs)
    pool.reset_history(reqs)
    return StepPenalties.build(reqs, pool)


def _sampling_info(bs, step):
    info = SamplingBatchInfo(
        temperatures=torch.ones(bs, 1),
        top_ps=torch.ones(bs),
        top_ks=torch.ones(bs, dtype=torch.int32),
        min_ps=torch.zeros(bs),
        is_all_greedy=True,
        is_any_greedy=True,
        need_top_p_sampling=False,
        need_top_k_sampling=False,
        need_min_p_sampling=False,
        vocab_size=VOCAB_SIZE,
        device="cpu",
    )
    info.step_penalties = step
    return info


def _history_counts(step, tokens):
    """The history's count of each of `tokens`, read back from a frequency penalty of 1."""
    logits = torch.zeros(1, VOCAB_SIZE)
    step.apply_verify(logits, torch.zeros(1, 1, dtype=torch.int64))
    return (-logits[0, tokens]).round().long().tolist()


def _worker(block_size, candidates=None):
    worker = DFlyWorkerV2.__new__(DFlyWorkerV2)
    worker.block_size = block_size
    worker.device = "cpu"
    worker._tp_sync = SimpleNamespace(sync=lambda site, tensor: None)
    if candidates is not None:
        worker.dfly = SimpleNamespace(candidates_out=candidates.reshape(-1))
    return worker


class TestDFlyPenaltyVerify(CustomTestCase):
    def test_each_chain_position_sees_the_drafts_before_it(self):
        # Column 0 is already in the history; drafts 5, 5 follow it.
        candidates = torch.tensor([[0, 5, 5]])
        logits = torch.zeros(3, VOCAB_SIZE)
        step = _step(1)
        batch = SimpleNamespace(sampling_info=_sampling_info(1, step))

        _worker(3)._accept(batch, SimpleNamespace(), candidates, logits, None)

        self.assertEqual((-logits[:, 5]).round().long().tolist(), [0, 1, 2])

    def test_decode_commits_the_accepted_tokens_to_the_history(self):
        candidates = torch.tensor([[0, 5, 5]])
        logits = torch.zeros(3, VOCAB_SIZE)
        logits[0, 5] = 3.0
        logits[1, 5] = 3.0  # still the top token after its penalty of 1
        logits[2, 7] = 3.0  # bonus
        logits_output = SimpleNamespace(
            next_token_logits=logits, hidden_states=torch.zeros(3, 1)
        )
        step = _step(1)
        batch = SimpleNamespace(
            spec_info=make_draft_input_v2(
                bonus_tokens=torch.tensor([0]), new_seq_lens=torch.tensor([4])
            ),
            seq_lens=torch.tensor([4]),
            has_grammar=False,
            return_logprob=False,
            sampling_info=_sampling_info(1, step),
            forward_mode=SimpleNamespace(is_idle=lambda: False),
        )
        worker = _worker(3, candidates)
        worker._prepare_verify = lambda batch, draft_input: None
        worker._commit_state = lambda batch, hidden_states, source_rows: None
        worker._target_worker = SimpleNamespace(
            forward_batch_generation=lambda **kwargs: SimpleNamespace(
                logits_output=logits_output,
                can_run_cuda_graph=False,
                routed_experts_output=None,
                indexer_topk_output=None,
                kv_weight_version_record=None,
            )
        )

        with patch.object(torch.Tensor, "record_stream", lambda self, stream: None):
            with patch("torch.cuda.current_stream", return_value=None):
                result = worker._forward_decode(
                    batch, on_publish=None, grammar_barrier=None
                )

        self.assertEqual(result.next_token_ids.tolist(), [5, 5, 7])
        self.assertEqual(result.accept_lens.tolist(), [3])
        self.assertEqual(_history_counts(step, [5, 7]), [2, 1])


if __name__ == "__main__":
    unittest.main()
