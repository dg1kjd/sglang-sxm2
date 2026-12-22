"""DFly verify: the penalty along the draft block, and the commit of the
accepted tokens to the penalty history.

DFly runs the shared verify stages (`SamplingPipeline.bind_verify`) over block
rows (`VerifyRows.block`); test_verify_penalty_paths covers tree rows.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.sampling.penalties import PenaltyStatePool
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.sampling.sampling_pipeline import VerifyStep
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.speculative.dfly_worker_v2 import DFlyWorkerV2
from sglang.srt.speculative.draft_worker_common import make_draft_input_v2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.sampling_test_utils import build_penalty_rows
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

VOCAB_SIZE = 16


def _penalties(num_reqs):
    reqs = [
        SimpleNamespace(
            penalty_index=None,
            output_ids=[],
            sampling_params=SamplingParams(frequency_penalty=1.0),
        )
        for _ in range(num_reqs)
    ]
    pool = PenaltyStatePool(VOCAB_SIZE, "cpu")
    pool.alloc(reqs)
    pool.reset_history(reqs)
    return build_penalty_rows(reqs, pool)


def _sampling_info(bs, penalties):
    info = SamplingBatchInfo(
        temperatures=torch.ones(bs, 1),
        top_ps=torch.ones(bs),
        top_ks=torch.ones(bs, dtype=torch.int32),
        min_ps=torch.zeros(bs),
        facts=SamplingFacts(all_greedy=True, any_greedy=True, penalties=True),
        vocab_size=VOCAB_SIZE,
        device="cpu",
    )
    info.penalties = penalties
    return info


def _history_counts(penalties, tokens):
    """The history's count of each of `tokens`, read back from a frequency penalty of 1."""
    logits = torch.zeros(1, VOCAB_SIZE)
    penalties.apply(logits)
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
        batch = SimpleNamespace(
            sampling_info=_sampling_info(1, _penalties(1)),
            forward_mode=SimpleNamespace(is_idle=lambda: False),
        )
        logits_output = LogitsProcessorOutput(
            next_token_logits=torch.zeros(3, VOCAB_SIZE)
        )

        logits, _ = VerifyStep(
            batch=batch, rows=VerifyRows.block(candidates), watermark=None
        ).adjust(logits_output, host_tree=None, barrier=None)

        self.assertEqual((-logits[:, 5]).round().long().tolist(), [0, 1, 2])

    def test_decode_commits_the_accepted_tokens_to_the_history(self):
        candidates = torch.tensor([[0, 5, 5]])
        logits = torch.zeros(3, VOCAB_SIZE)
        logits[0, 5] = 3.0
        logits[1, 5] = 3.0  # still the top token after its penalty of 1
        logits[2, 7] = 3.0  # bonus
        logits_output = LogitsProcessorOutput(
            next_token_logits=logits, hidden_states=torch.zeros(3, 1)
        )
        penalties = _penalties(1)
        batch = SimpleNamespace(
            spec_info=make_draft_input_v2(
                bonus_tokens=torch.tensor([0]), new_seq_lens=torch.tensor([4])
            ),
            seq_lens=torch.tensor([4]),
            return_logprob=False,
            sampling_info=_sampling_info(1, penalties),
            forward_mode=SimpleNamespace(is_idle=lambda: False),
        )
        worker = _worker(3, candidates)
        worker._prepare_verify = lambda batch, draft_input: None
        worker._commit_state = lambda batch, hidden_states, source_rows: None
        worker.model_runner = SimpleNamespace(
            sampling_pipeline=SimpleNamespace(
                bind_verify=lambda batch, rows: VerifyStep(
                    batch=batch, rows=rows, watermark=None
                )
            )
        )
        worker._target_worker = SimpleNamespace(
            forward_batch_generation=lambda **kwargs: SimpleNamespace(
                logits_output=logits_output,
                can_run_cuda_graph=False,
                routed_experts_output=None,
                indexer_topk_output=None,
                kv_weight_version_record=None,
            ),
            sampling_barrier=None,
        )

        with patch.object(torch.Tensor, "record_stream", lambda self, stream: None):
            with patch("torch.cuda.current_stream", return_value=None):
                result = worker._forward_decode(batch, on_publish=None)

        self.assertEqual(result.next_token_ids.tolist(), [5, 5, 7])
        self.assertEqual(result.accept_lens.tolist(), [3])
        self.assertEqual(_history_counts(penalties, [5, 7]), [2, 1])


if __name__ == "__main__":
    unittest.main()
