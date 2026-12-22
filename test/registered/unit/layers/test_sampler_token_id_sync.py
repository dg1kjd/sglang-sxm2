"""Sampler._sync_token_ids_across_tp: which batches sync, and a min-reduce across a two-rank TP group.

Min-p batches pick through the top-k renorm; on a flashinfer without a
deterministic top-k (before 0.7.x) its sums differ in the last bits between
ranks, so those batches must sync or the ranks can commit different tokens."""

import socket
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    run_in_child,
)

maybe_stub_sgl_kernel()

from sglang.srt.layers import sampler as sampler_module
from sglang.srt.layers.sampler import Sampler
from sglang.srt.sampling.sampling_batch_info import SamplingFacts  # noqa: E402

register_cpu_ci(est_time=32, suite="base-a-test-cpu")

_GRAMMAR_BATCH = SimpleNamespace(grammars=[object()], facts=SamplingFacts())
_PLAIN_BATCH = SimpleNamespace(grammars=None, facts=SamplingFacts())
_MIN_P_BATCH = SimpleNamespace(grammars=None, facts=SamplingFacts(need_min_p=True))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _sampler(group) -> Sampler:
    # Only the attribute _sync_token_ids_across_tp reads; the constructor needs a model.
    s = Sampler.__new__(Sampler)
    s.tp_sync_group = group
    return s


def _two_rank_worker(rank: int, port: int, results) -> None:
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2
    )
    try:
        ids = torch.tensor([5, 1, 7]) if rank == 0 else torch.tensor([3, 4, 7])
        _sampler(dist.group.WORLD)._sync_token_ids_across_tp(ids, _GRAMMAR_BATCH)
        results[rank] = ids.tolist()
    finally:
        dist.destroy_process_group()


class TestSamplerTokenIdSync(CustomTestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA sampler bindings")
    def test_cuda_build_binds_the_flashinfer_samplers(self):
        # The CUDA branch defines the samplers next to the min-p sync helper.
        for name in (
            "min_p_sampling_from_probs",
            "top_k_top_p_sampling_from_probs",
            "top_k_renorm_may_differ_across_ranks",
        ):
            self.assertTrue(hasattr(sampler_module, name), name)

    def _syncs(self, batch, top_k_may_differ):
        with (
            mock.patch.object(sampler_module, "SYNC_TOKEN_IDS_ACROSS_TP", False),
            mock.patch.object(
                sampler_module,
                "top_k_renorm_may_differ_across_ranks",
                return_value=top_k_may_differ,
            ),
        ):
            return Sampler._syncs_token_ids_across_tp(batch)

    def test_min_p_batches_sync_without_a_deterministic_top_k(self):
        self.assertTrue(self._syncs(_MIN_P_BATCH, top_k_may_differ=True))

    def test_min_p_batches_skip_the_sync_with_a_deterministic_top_k(self):
        self.assertFalse(self._syncs(_MIN_P_BATCH, top_k_may_differ=False))

    def test_plain_batches_skip_the_sync_without_a_deterministic_top_k(self):
        # Without min-p the token is picked by top_k_top_p_sampling_from_probs,
        # not through the top-k renorm.
        self.assertFalse(self._syncs(_PLAIN_BATCH, top_k_may_differ=True))

    def test_two_rank_group_still_reduces_with_min(self):
        ctx = mp.get_context("fork")
        with ctx.Manager() as manager:
            results = manager.dict()
            port = _free_port()
            procs = [
                ctx.Process(
                    target=run_in_child, args=(_two_rank_worker, rank, port, results)
                )
                for rank in range(2)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=60)
            self.assertEqual([p.exitcode for p in procs], [0, 0])
            self.assertEqual(dict(results), {0: [3, 1, 7], 1: [3, 1, 7]})


if __name__ == "__main__":
    unittest.main()
