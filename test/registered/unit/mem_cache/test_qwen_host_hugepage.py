"""Qwen host slabs prefer 1 GiB hugepages and fall back when the pool cannot serve them.

The node choice is the part that is easy to get wrong: a slab under one page
must not consume a page, the GPU node wins only when it actually has room,
and a short pool selects nothing so the caller stays on ordinary pinned memory.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.mem_cache import host_hugepage
from sglang.srt.mem_cache.dsv41_host_placement import GIB
from sglang.srt.mem_cache.host_hugepage import (
    select_1g_hugepage_node,
    set_qwen_host_hugepage_preference,
    try_alloc_pinned_1g_hugepage,
)
from sglang.srt.mem_cache.pool_host import base as pool_base
from sglang.srt.mem_cache.pool_host.common import (
    HostTensorAllocator,
    alloc_with_host_register,
)
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.vocab_parallel_embedding import (
    VocabParallelEmbeddingShardIndices,
)
from sglang.srt.models.qwen4_exp import Qwen4ExpPinnedHostEmbedding
from sglang.srt.layers.ple_host_table import allocate_ple_host_table
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class _NullPolicy:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestHugepageNodeChoice(CustomTestCase):
    def test_gpu_node_wins_only_when_it_has_enough_pages(self):
        # Node 0 has more free pages, but the GPU node fits, so it is used.
        self.assertEqual(
            select_1g_hugepage_node(8 * GIB, gpu_node=1, free_by_node={0: 40, 1: 8}),
            1,
        )
        # GPU node is short; the only node that can hold the slab is used.
        self.assertEqual(
            select_1g_hugepage_node(8 * GIB, gpu_node=0, free_by_node={0: 4, 1: 190}),
            1,
        )

    def test_short_pool_and_sub_page_slabs_select_nothing(self):
        self.assertIsNone(
            select_1g_hugepage_node(8 * GIB, gpu_node=1, free_by_node={0: 4, 1: 7})
        )
        self.assertIsNone(
            select_1g_hugepage_node(8 * GIB, gpu_node=None, free_by_node={})
        )
        self.assertIsNone(
            select_1g_hugepage_node(GIB - 1, gpu_node=1, free_by_node={1: 190})
        )

    def test_byte_past_a_page_requires_the_next_page(self):
        self.assertIsNone(
            select_1g_hugepage_node(GIB + 1, gpu_node=None, free_by_node={1: 1})
        )
        self.assertEqual(
            select_1g_hugepage_node(GIB + 1, gpu_node=None, free_by_node={1: 2}),
            1,
        )


class TestHostMemoryCheck(CustomTestCase):
    """The HiCache host-memory check charges hugepage mappings to the hugepages."""

    def tearDown(self):
        set_qwen_host_hugepage_preference(False)
        super().tearDown()

    def _check(self, lengths, *, free_pages, plain_gib, ranks=4):
        set_qwen_host_hugepage_preference(False)
        with (
            mock.patch.object(
                host_hugepage, "free_1g_pages_by_node", return_value=free_pages
            ),
            mock.patch.object(pool_base, "ranks_per_host", return_value=ranks),
            mock.patch.object(
                pool_base,
                "available_host_memory_bytes",
                return_value=plain_gib * ranks * GIB
                + pool_base.HICACHE_HOST_MEMORY_RESERVE_BYTES,
            ),
            mock.patch.object(envs.SGLANG_QWEN_HOST_HUGETLB, "get", return_value=True),
        ):
            set_qwen_host_hugepage_preference(True)
            need, have = pool_base.host_memory_preflight(
                iter(lengths), HostTensorAllocator(), "cpu"
            )
        return need, have

    def test_mapping_on_hugepages_needs_no_ordinary_memory(self):
        # 18 GiB per rank with 1 GiB of ordinary memory left per rank.
        need, have = self._check([18 * GIB], free_pages={0: 2, 1: 118}, plain_gib=1)
        self.assertEqual(need, 18 * GIB)
        self.assertLessEqual(need, have)

    def test_each_rank_counts_on_its_share_only(self):
        # 60 pages are 15 per rank: the 18 GiB mapping is charged to ordinary RAM.
        need, have = self._check([18 * GIB], free_pages={1: 60}, plain_gib=1)
        self.assertGreater(need, have)
        need, have = self._check([18 * GIB], free_pages={1: 60}, plain_gib=20)
        self.assertLessEqual(need, have)

    def test_sub_page_mapping_stays_on_ordinary_memory(self):
        need, have = self._check([4 * GIB, GIB // 2], free_pages={1: 190}, plain_gib=1)
        self.assertEqual((need, have), (4 * GIB + GIB // 2, 5 * GIB))
        need, have = self._check([4 * GIB, GIB // 2], free_pages={1: 190}, plain_gib=0)
        self.assertGreater(need, have)

    def test_pages_this_process_mapped_are_gone_from_its_share(self):
        set_qwen_host_hugepage_preference(False)
        with (
            mock.patch.object(
                host_hugepage, "free_1g_pages_by_node", return_value={1: 40}
            ),
            mock.patch.object(envs.SGLANG_QWEN_HOST_HUGETLB, "get", return_value=True),
        ):
            set_qwen_host_hugepage_preference(True)
            with mock.patch.object(host_hugepage, "_pages_mapped", 6):
                self.assertEqual(
                    host_hugepage.lengths_on_ordinary_pages([5 * GIB], ranks=4),
                    [5 * GIB],
                )
                self.assertEqual(
                    host_hugepage.lengths_on_ordinary_pages([4 * GIB], ranks=4), []
                )

    def test_other_models_are_checked_as_before(self):
        with mock.patch.object(
            host_hugepage, "free_1g_pages_by_node", return_value={1: 190}
        ):
            self.assertEqual(
                host_hugepage.lengths_on_ordinary_pages([18 * GIB], ranks=4),
                [18 * GIB],
            )


class TestHugepageFallback(CustomTestCase):
    def tearDown(self):
        set_qwen_host_hugepage_preference(False)
        super().tearDown()

    def test_short_pool_does_not_mmap(self):
        with (
            mock.patch.object(
                host_hugepage, "free_1g_pages_by_node", return_value={1: 1}
            ),
            mock.patch.object(host_hugepage, "_preferred_gpu_node", return_value=1),
            mock.patch.object(host_hugepage, "alloc_1g_hugepage") as alloc,
        ):
            got = try_alloc_pinned_1g_hugepage((2 * GIB,), torch.uint8, purpose="slab")
        self.assertIsNone(got)
        alloc.assert_not_called()

    def test_mmap_failure_returns_none(self):
        with (
            mock.patch.object(
                host_hugepage, "free_1g_pages_by_node", return_value={1: 4}
            ),
            mock.patch.object(host_hugepage, "_preferred_gpu_node", return_value=1),
            mock.patch.object(
                host_hugepage, "_bind_mempolicy", return_value=_NullPolicy()
            ),
            mock.patch.object(
                host_hugepage, "alloc_1g_hugepage", side_effect=OSError("ENOMEM")
            ),
        ):
            got = try_alloc_pinned_1g_hugepage((GIB,), torch.uint8, purpose="slab")
        self.assertIsNone(got)

    def test_disabled_env_does_not_mmap(self):
        with (
            envs.SGLANG_QWEN_HOST_HUGETLB.override(False),
            mock.patch.object(host_hugepage, "alloc_1g_hugepage") as alloc,
        ):
            got = try_alloc_pinned_1g_hugepage((GIB,), torch.uint8, purpose="slab")
        self.assertIsNone(got)
        alloc.assert_not_called()

    def test_successful_mapping_is_the_returned_tensor(self):
        mapped = torch.empty(4, dtype=torch.uint8)

        def _register(tensor, registration_granularity_bytes=None, **kwargs):
            tensor._sglang_cuda_host_registered_ranges = []

        with (
            mock.patch.object(
                host_hugepage, "free_1g_pages_by_node", return_value={1: 4}
            ),
            mock.patch.object(host_hugepage, "_preferred_gpu_node", return_value=1),
            mock.patch.object(
                host_hugepage, "_bind_mempolicy", return_value=_NullPolicy()
            ),
            mock.patch.object(host_hugepage, "alloc_1g_hugepage", return_value=mapped),
            mock.patch(
                "sglang.srt.mem_cache.pool_host.common._cuda_host_register",
                side_effect=_register,
            ),
        ):
            got = try_alloc_pinned_1g_hugepage((GIB,), torch.uint8, purpose="slab")
        self.assertIs(got, mapped)
        self.assertEqual(mapped._sglang_hugetlb_node, 1)

    def test_ple_pinned_uses_hugepage_or_ordinary_pin(self):
        huge = torch.empty(2, dtype=torch.uint8)
        ordinary = torch.empty(2, dtype=torch.uint8)
        with (
            mock.patch(
                "sglang.srt.layers.ple_host_table.try_alloc_pinned_1g_hugepage",
                return_value=huge,
            ),
            mock.patch.object(torch, "empty", return_value=ordinary) as empty,
        ):
            got = allocate_ple_host_table((8, 8), torch.bfloat16, "pinned")
        self.assertIs(got, huge)
        empty.assert_not_called()

        with (
            mock.patch(
                "sglang.srt.layers.ple_host_table.try_alloc_pinned_1g_hugepage",
                return_value=None,
            ),
            mock.patch.object(torch.version, "cuda", "12.8"),
            mock.patch(
                "sglang.srt.layers.ple_host_table._alloc_cuda_host_table",
                return_value=ordinary,
            ) as exact_pin,
        ):
            got = allocate_ple_host_table((8, 8), torch.bfloat16, "pinned")
        self.assertIs(got, ordinary)
        exact_pin.assert_called_once_with((8, 8), torch.bfloat16)

    def test_parameter_keeps_hugepage_tensor_registered(self):
        host = torch.empty((4, 4), dtype=torch.bfloat16)
        host._sglang_hugetlb_node = 1
        shard = VocabParallelEmbeddingShardIndices(
            padded_org_vocab_start_index=0,
            padded_org_vocab_end_index=4,
            padded_added_vocab_start_index=4,
            padded_added_vocab_end_index=4,
            org_vocab_start_index=0,
            org_vocab_end_index=4,
            added_vocab_start_index=4,
            added_vocab_end_index=4,
        )
        source = SimpleNamespace(
            weight=nn.Parameter(
                torch.empty((4, 4), dtype=torch.bfloat16), requires_grad=False
            ),
            quant_config=None,
            enable_tp=True,
            use_attn_tp_group=False,
            tp_size=1,
            num_embeddings=4,
            org_vocab_size=4,
            padding_size=1,
            num_added_embeddings=0,
            use_presharded_weights=False,
            org_vocab_size_padded=4,
            num_embeddings_padded=4,
            shard_indices=shard,
            embedding_dim=4,
            weight_scale=None,
            quant_method=UnquantizedEmbeddingMethod(),
            num_embeddings_per_partition=4,
            num_org_embeddings_per_partition=4,
            num_added_embeddings_per_partition=0,
        )
        with mock.patch(
            "sglang.srt.models.qwen4_exp.allocate_ple_host_table",
            return_value=host,
        ):
            offloaded = Qwen4ExpPinnedHostEmbedding(source)
        self.assertIs(offloaded.weight._sglang_hugepage_owner, host)

    def test_hicache_uses_hugepage_only_for_qwen_and_falls_back(self):
        ordinary = torch.empty(4, dtype=torch.uint8)
        huge = torch.empty(4, dtype=torch.uint8)
        allocator = HostTensorAllocator()
        set_qwen_host_hugepage_preference(False)
        with (
            mock.patch.object(allocator, "allocate", return_value=ordinary) as allocate,
            mock.patch(
                "sglang.srt.mem_cache.pool_host.common._cuda_host_register"
            ) as register,
            mock.patch(
                "sglang.srt.mem_cache.host_hugepage.try_alloc_pinned_1g_hugepage",
                return_value=huge,
            ) as try_huge,
        ):
            got = alloc_with_host_register(
                (4,), torch.uint8, "cpu", True, allocator
            )
            self.assertIs(got, ordinary)
            try_huge.assert_not_called()
            allocate.assert_called_once()
            register.assert_called_once()

            set_qwen_host_hugepage_preference(True)
            got = alloc_with_host_register(
                (4,), torch.uint8, "cpu", True, allocator
            )
            self.assertIs(got, huge)

            try_huge.return_value = None
            got = alloc_with_host_register(
                (4,), torch.uint8, "cpu", True, allocator
            )
            self.assertIs(got, ordinary)
            self.assertEqual(allocate.call_count, 2)


if __name__ == "__main__":
    unittest.main()
