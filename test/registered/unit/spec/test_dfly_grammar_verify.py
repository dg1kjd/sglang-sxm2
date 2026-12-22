"""DFly verify accepts drafts on the grammar-masked logits.

The mask is applied by the shared verify stages (`VerifyStep.adjust`) before
`_accept`; these cases check the accept on masked logits and that the decode step
accepts on the logits `adjust` returns.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.constrained.base_grammar_backend import GrammarMask
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative.dfly_worker_v2 import DFlyWorkerV2
from sglang.srt.speculative.draft_worker_common import make_draft_input_v2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

VOCAB = 8


class _BoolMaskGrammar:
    def apply_vocab_mask(self, logits, vocab_mask):
        logits.masked_fill_(~vocab_mask, float("-inf"))


def _greedy():
    return SimpleNamespace(facts=SamplingFacts(all_greedy=True, any_greedy=True))


def _worker(block_size, candidates=None):
    worker = DFlyWorkerV2.__new__(DFlyWorkerV2)
    worker.block_size = block_size
    worker.device = "cpu"
    worker._tp_sync = SimpleNamespace(sync=lambda site, tensor: None)
    if candidates is not None:
        worker.dfly = SimpleNamespace(candidates_out=candidates.reshape(-1))
    return worker


def _chain_logits():
    # Chain: column 0 is the committed token, columns 1.. are drafts.
    logits = torch.full((3, VOCAB), -10.0)
    logits[0, 5] = 3.0  # target agrees with draft 5 ...
    logits[0, 3] = 1.0  # ... but only token 3 is allowed by the grammar
    logits[1, 6] = 3.0
    logits[2, 1] = 3.0
    return logits


def _first_row_mask():
    allowed = torch.zeros((3, VOCAB), dtype=torch.bool)
    allowed[0, 3] = True
    allowed[1:, :] = True
    return GrammarMask(_BoolMaskGrammar(), allowed)


class TestDFlyGrammarVerify(CustomTestCase):
    def test_masked_draft_is_rejected_and_bonus_is_allowed(self):
        candidates = torch.tensor([[0, 5, 6]])
        logits = _chain_logits()
        _first_row_mask().apply(logits)  # what VerifyStep.adjust does first

        num_correct, bonus, _ = _worker(3)._accept(
            candidates=candidates,
            next_token_logits=logits,
            sampling_info=_greedy(),
            draft_input=SimpleNamespace(),
        )

        self.assertEqual(num_correct.tolist(), [0])
        self.assertEqual(bonus.tolist(), [3])

    def test_no_mask_accepts_the_chain(self):
        candidates = torch.tensor([[0, 5, 6]])

        num_correct, bonus, _ = _worker(3)._accept(
            candidates=candidates,
            next_token_logits=_chain_logits(),
            sampling_info=_greedy(),
            draft_input=SimpleNamespace(),
        )

        self.assertEqual(num_correct.tolist(), [2])
        self.assertEqual(bonus.tolist(), [1])

    def test_decode_accepts_on_the_adjusted_logits(self):
        candidates = torch.tensor([[0, 5, 6]])
        logits_output = LogitsProcessorOutput(
            next_token_logits=_chain_logits(), hidden_states=torch.zeros(3, 1)
        )
        calls = []

        class _MaskingVerify:
            needs_host_tree = False

            def adjust(self, logits_output, *, host_tree, barrier):
                calls.append("adjust")
                logits = logits_output.next_token_logits.clone()
                _first_row_mask().apply(logits)
                return logits, _greedy()

            def commit(self, accept, *, logits_output):
                calls.append("commit")
                return accept

        batch = SimpleNamespace(
            spec_info=make_draft_input_v2(
                bonus_tokens=torch.tensor([0]), new_seq_lens=torch.tensor([4])
            ),
            seq_lens=torch.tensor([4]),
        )
        worker = _worker(3, candidates)
        worker._prepare_verify = lambda batch, draft_input: None
        worker._commit_state = lambda batch, hidden_states, source_rows: None
        worker.model_runner = SimpleNamespace(
            sampling_pipeline=SimpleNamespace(
                bind_verify=lambda batch, rows: _MaskingVerify()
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

        self.assertEqual(calls, ["adjust", "commit"])
        self.assertEqual(result.accept_lens.tolist(), [1])
        self.assertEqual(result.next_token_ids.tolist()[:1], [3])


if __name__ == "__main__":
    unittest.main()
