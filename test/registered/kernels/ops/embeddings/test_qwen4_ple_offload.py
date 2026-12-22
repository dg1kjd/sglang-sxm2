import os
import tempfile
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.layers.vocab_parallel_embedding import (
    VocabParallelEmbeddingShardIndices,
)
from sglang.srt.models import qwen4_exp as qwen4_exp_module
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpPinnedHostEmbedding,
    Qwen4ExpPLELayer,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_xpu_ci,
)

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_xpu_ci(est_time=45, suite="extra-test-1-gpu-xpu")
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")

_accelerator = torch.accelerator.current_accelerator()
DEVICE = _accelerator.type if _accelerator is not None else None

pytestmark = pytest.mark.skipif(
    DEVICE not in ("cuda", "xpu"), reason="a CUDA or XPU device is required."
)


@pytest.fixture(autouse=True)
def _ple_model_compute_dtype():
    """The loader builds PLE under the model dtype; gathers emit that dtype."""

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _make_source_embedding(
    *,
    dtype=torch.bfloat16,
    embedding_dim=7,
    vocab_start=0,
    vocab_end=8,
    org_vocab_size=8,
    tp_size=1,
    num_added_embeddings=0,
):
    local_rows = vocab_end - vocab_start
    weight = nn.Parameter(
        torch.empty((local_rows, embedding_dim), dtype=dtype, device=DEVICE),
        requires_grad=False,
    )
    set_weight_attrs(
        weight,
        {
            "input_dim": 1,
            "output_dim": 0,
            "weight_loader": lambda *_args, **_kwargs: None,
        },
    )
    shard_indices = VocabParallelEmbeddingShardIndices(
        padded_org_vocab_start_index=vocab_start,
        padded_org_vocab_end_index=vocab_end,
        padded_added_vocab_start_index=org_vocab_size,
        padded_added_vocab_end_index=org_vocab_size,
        org_vocab_start_index=vocab_start,
        org_vocab_end_index=vocab_end,
        added_vocab_start_index=org_vocab_size,
        added_vocab_end_index=org_vocab_size,
    )
    return SimpleNamespace(
        weight=weight,
        quant_config=None,
        enable_tp=True,
        use_attn_tp_group=False,
        tp_size=tp_size,
        num_embeddings=org_vocab_size + num_added_embeddings,
        org_vocab_size=org_vocab_size,
        padding_size=1,
        num_added_embeddings=num_added_embeddings,
        use_presharded_weights=False,
        org_vocab_size_padded=org_vocab_size,
        num_embeddings_padded=org_vocab_size + num_added_embeddings,
        shard_indices=shard_indices,
        embedding_dim=embedding_dim,
        weight_scale=None,
        quant_method=UnquantizedEmbeddingMethod(),
        num_embeddings_per_partition=local_rows,
        num_org_embeddings_per_partition=local_rows,
        num_added_embeddings_per_partition=0,
    )


def _load_rows(offloaded, rows, *, pinned=True):
    pointer = offloaded.weight.data_ptr()
    offloaded.weight_loader(offloaded.weight, rows)
    assert offloaded.weight.data_ptr() == pointer
    assert offloaded.weight.is_pinned() == pinned
    assert offloaded.weight.weight_loader.__self__ is offloaded
    assert offloaded.quant_method is None


@pytest.mark.parametrize("input_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("embedding_dim", [7, 64, 257])
def test_qwen4_ple_pinned_gather_tp1(input_dtype, embedding_dim):
    source = _make_source_embedding(embedding_dim=embedding_dim)
    offloaded = Qwen4ExpPinnedHostEmbedding(source)
    rows = torch.arange(8 * embedding_dim, dtype=torch.bfloat16, device=DEVICE).reshape(
        8, embedding_dim
    )
    _load_rows(offloaded, rows)

    ids = torch.tensor([[0, 7, 3], [4, 1, 6]], dtype=input_dtype, device=DEVICE)
    expected = rows.index_select(0, ids.long().flatten()).reshape(
        *ids.shape, embedding_dim
    )
    actual = offloaded(ids)

    assert actual.shape == expected.shape
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_qwen4_ple_pinned_gather_shard_boundaries_and_out_buffer():
    embedding_dim = 13
    source = _make_source_embedding(
        embedding_dim=embedding_dim,
        vocab_start=4,
        vocab_end=8,
        org_vocab_size=8,
        tp_size=2,
    )
    offloaded = Qwen4ExpPinnedHostEmbedding(source)
    rows = torch.arange(8 * embedding_dim, dtype=torch.bfloat16, device=DEVICE).reshape(
        8, embedding_dim
    )
    _load_rows(offloaded, rows)

    ids = torch.tensor([[-1, 3, 4], [7, 8, 100]], device=DEVICE)
    output = torch.full(
        (*ids.shape, embedding_dim),
        torch.nan,
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    actual = offloaded.gather(ids, out=output)
    expected = torch.zeros_like(output)
    expected[0, 2] = rows[4]
    expected[1, 0] = rows[7]

    assert actual.data_ptr() == output.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_qwen4_ple_pinned_gather_empty_input():
    offloaded = Qwen4ExpPinnedHostEmbedding(_make_source_embedding())
    _load_rows(offloaded, torch.zeros((8, 7), dtype=torch.bfloat16, device=DEVICE))
    ids = torch.empty((0, 3), dtype=torch.int64, device=DEVICE)
    actual = offloaded.gather(ids)
    assert actual.shape == (0, 3, 7)
    assert actual.numel() == 0


@pytest.mark.skipif(
    torch.version.cuda is None, reason="exact-size pinning is CUDA-only"
)
def test_qwen4_ple_pinned_table_bypasses_rounding_host_allocator():
    from sglang.srt.layers.ple_host_table import allocate_ple_host_table

    def torch_pinned_bytes():
        return torch.cuda.host_memory_stats().get("allocated_bytes.current", 0)

    # Repeat so a freed table's address range is handed out again.
    for _ in range(3):
        before = torch_pinned_bytes()
        table = allocate_ple_host_table((20, 150), torch.float8_e4m3fn, "pinned")
        assert table.is_pinned()
        # torch's pinned allocator would hand back a power-of-two block.
        assert torch_pinned_bytes() == before
        rows = torch.randint(0, 255, (20, 150), dtype=torch.uint8)
        table.view(torch.uint8).copy_(rows)
        assert torch.equal(table.view(torch.uint8).to(DEVICE).cpu(), rows)
        del table


def test_qwen4_ple_pinned_embedding_rejects_unsupported_weights():
    with pytest.raises(NotImplementedError, match="added vocabulary"):
        Qwen4ExpPinnedHostEmbedding(_make_source_embedding(num_added_embeddings=1))


def test_qwen4_ple_prefetch_buffer_lifecycle(monkeypatch):
    layer = Qwen4ExpPLELayer.__new__(Qwen4ExpPLELayer)
    nn.Module.__init__(layer)
    layer.ple_embed_dim = 7
    layer.ple_embedding = SimpleNamespace(
        ngram_embedding=Qwen4ExpPinnedHostEmbedding(
            _make_source_embedding(embedding_dim=layer.ple_embed_dim)
        )
    )
    layer._graph_prefetch_buffers = {}
    layer._eager_prefetch_buffer = None
    lookup_ids = torch.empty((0,), dtype=torch.int64, device=DEVICE)

    monkeypatch.setattr(qwen4_exp_module, "get_is_capture_mode", lambda: False)
    eager_large = layer._get_prefetch_buffer(8, lookup_ids)
    eager_small = layer._get_prefetch_buffer(3, lookup_ids)
    assert eager_small.data_ptr() == eager_large.data_ptr()
    assert layer._eager_prefetch_buffer.shape == (8, layer.ple_embed_dim)

    eager_grown = layer._get_prefetch_buffer(12, lookup_ids)
    eager_grown_small = layer._get_prefetch_buffer(4, lookup_ids)
    assert eager_grown_small.data_ptr() == eager_grown.data_ptr()
    assert layer._eager_prefetch_buffer.shape == (12, layer.ple_embed_dim)

    monkeypatch.setattr(qwen4_exp_module, "get_is_capture_mode", lambda: True)
    graph_three = layer._get_prefetch_buffer(3, lookup_ids)
    graph_five = layer._get_prefetch_buffer(5, lookup_ids)
    graph_three_reused = layer._get_prefetch_buffer(3, lookup_ids)
    assert graph_three_reused.data_ptr() == graph_three.data_ptr()
    assert graph_five.data_ptr() != graph_three.data_ptr()
    assert set(layer._graph_prefetch_buffers) == {3, 5}


@pytest.fixture
def single_rank_runtime_context():
    """``Qwen4ExpPLELayer.__init__`` reads the TP topology through
    ``VocabParallelEmbedding``; pin it to one rank without a process group."""
    override = get_context().override_server_args(tp_size=1)
    override.install()
    try:
        with get_parallel().override(
            tp_rank=0, tp_size=1, attn_tp_rank=0, attn_tp_size=1
        ):
            yield
    finally:
        override.restore()


def test_qwen4_ple_offload_avoids_device_table(single_rank_runtime_context):
    # sgl-project/sglang#39841: the table was built on the device before the
    # host table existed, so the flag needed a full per-rank shard of free VRAM.
    # Small everywhere except the n-gram table (16 heads x ~20k rows x 4 dims),
    # which must dominate the layer's footprint for the peak check to bite.
    config = Qwen4ExpTextConfig(
        vocab_size=64,
        hidden_size=16,
        hc_count=2,
        ple_embed_dim=64,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=20_000,
        eos_token_id=1,
        ple_offload_embedding=True,
    )
    torch.accelerator.synchronize()
    torch.accelerator.reset_peak_memory_stats()
    base = torch.accelerator.memory_allocated()
    with torch.device(DEVICE):  # the model loader builds every layer this way
        layer = Qwen4ExpPLELayer(config, prefix="ple", layer_id=0, ple_layer_index=0)
    peak = torch.accelerator.max_memory_allocated() - base

    emb = layer.ple_embedding.ngram_embedding
    table_bytes = emb.weight.numel() * emb.weight.element_size()
    assert peak < table_bytes // 2, (peak, table_bytes)
    assert emb.weight.device.type == "cpu" and emb.weight.is_pinned()
    assert emb.weight_scale.device.type == DEVICE
    assert not any(t.is_meta for t in (*layer.parameters(), *layer.buffers()))


def _file_backend_supported() -> bool:
    from sglang.srt.layers.ple_host_table import device_reads_pageable_memory

    return (
        torch.cuda.is_available()
        and device_reads_pageable_memory(torch.cuda.current_device()) is True
    )


@pytest.mark.skipif(
    not _file_backend_supported(),
    reason="the file backend needs a device that reads pageable host memory",
)
@pytest.mark.parametrize("embedding_dim", [7, 160])
def test_qwen4_ple_file_backend_matches_pinned(embedding_dim):
    with tempfile.TemporaryDirectory() as table_dir:
        pinned = Qwen4ExpPinnedHostEmbedding(
            _make_source_embedding(embedding_dim=embedding_dim)
        )
        filed = Qwen4ExpPinnedHostEmbedding(
            _make_source_embedding(embedding_dim=embedding_dim),
            backend="file",
            table_dir=table_dir,
        )
        assert pinned._file_prefetcher is None and filed._file_prefetcher is not None
        (name,) = os.listdir(table_dir)
        assert "rows0-8" in name  # this rank's vocabulary shard
        rows = torch.arange(
            8 * embedding_dim, dtype=torch.bfloat16, device="cuda"
        ).reshape(8, embedding_dim)
        _load_rows(pinned, rows)
        _load_rows(filed, rows, pinned=False)
        ids = torch.tensor([[0, 7, 3], [4, 1, 6]], dtype=torch.int64, device="cuda")
        torch.testing.assert_close(filed(ids), pinned(ids), rtol=0, atol=0)
        # A prefill-sized gather goes through the page-cache hint path.
        big = torch.randint(0, 8, (4096,), device="cuda")
        torch.testing.assert_close(
            filed(big), rows.index_select(0, big), rtol=0, atol=0
        )


@pytest.mark.skipif(
    not _file_backend_supported(),
    reason="the file backend needs a device that reads pageable host memory",
)
def test_qwen4_ple_file_backend_fp8_table():
    embedding_dim = 160
    with tempfile.TemporaryDirectory() as table_dir:
        filed = Qwen4ExpPinnedHostEmbedding(
            _make_source_embedding(
                embedding_dim=embedding_dim, dtype=torch.float8_e4m3fn
            ),
            backend="file",
            table_dir=table_dir,
        )
        assert filed.weight.dtype == torch.float8_e4m3fn
        rows = (
            torch.arange(8 * embedding_dim, dtype=torch.float32, device="cuda").reshape(
                8, embedding_dim
            )
            / 64
        ).to(torch.float8_e4m3fn)
        _load_rows(filed, rows, pinned=False)
        ids = torch.tensor([[0, 7, 3]], dtype=torch.int64, device="cuda")
        expected = (
            rows.index_select(0, ids.flatten())
            .to(torch.bfloat16)
            .reshape(1, 3, embedding_dim)
        )
        torch.testing.assert_close(filed(ids), expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not _file_backend_supported(),
    reason="the file backend needs a device that reads pageable host memory",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_qwen4_ple_file_backend_gathers_prefill_rows_on_the_host(monkeypatch, dtype):
    """A prefill-sized gather (>= PLE_FILE_PREFETCH_MIN_ROWS ids) from the file-backed
    table reads its rows on the host and gives the kernel's bytes: repeated ids, both
    shard edges, ids outside the shard (zero rows) and a shard none of the ids fall in.
    Control: a decode-sized gather stays in the kernel (no host staging). The GPU is taken
    as one that faults pageable pages through the driver (HMM), whatever this one does.
    Every staged gather first advises its rows' pages (WILLNEED), and the kernel takes
    the advice."""
    monkeypatch.setattr(
        qwen4_exp_module, "device_faults_pageable_pages", lambda device_index=0: True
    )
    embedding_dim = 160
    staged = []
    stage = Qwen4ExpPinnedHostEmbedding._stage_rows
    monkeypatch.setattr(
        Qwen4ExpPinnedHostEmbedding,
        "_stage_rows",
        lambda self, *a: staged.append(a[0].numel()) or stage(self, *a),
    )
    advised = []
    advise = qwen4_exp_module.advise_rows_willneed
    monkeypatch.setattr(
        qwen4_exp_module,
        "advise_rows_willneed",
        lambda fd, rows, row_bytes: (
            advised.append((rows.tolist(), advise(fd, rows, row_bytes)))
            or advised[-1][1]
        ),
    )
    with tempfile.TemporaryDirectory() as table_dir:
        filed = Qwen4ExpPinnedHostEmbedding(
            _make_source_embedding(
                embedding_dim=embedding_dim,
                dtype=dtype,
                vocab_start=4,
                vocab_end=8,
                org_vocab_size=8,
                tp_size=2,
            ),
            backend="file",
            table_dir=table_dir,
        )
        full = torch.randn(8, embedding_dim, dtype=torch.float32, device="cuda").to(
            dtype
        )
        _load_rows(filed, full, pinned=False)  # the loader keeps this rank's rows 4-7
        expected_row = full.to(torch.bfloat16)

        def gather(ids):
            # A sharded table: the output is preallocated (as the model does), since
            # allocating one goes through the TP group, which this test has none of.
            out = torch.empty(
                (*ids.shape, embedding_dim), dtype=torch.bfloat16, device="cuda"
            )
            return filed.gather(ids, out=out)

        def expected(ids):
            inside = (ids >= 4) & (ids < 8)
            rows = expected_row.index_select(0, ids.clamp(0, 7).flatten())
            return (rows * inside.flatten()[:, None]).reshape(*ids.shape, -1)

        big = torch.randint(-2, 12, (4096,), device="cuda")
        big[:4] = torch.tensor([4, 7, 3, 8], device="cuda")
        torch.testing.assert_close(gather(big), expected(big), rtol=0, atol=0)
        assert staged == [4096]
        in_shard = big[(big >= 4) & (big < 8)].unique().cpu() - 4
        assert advised == [(in_shard.tolist(), 1)]  # rows 0-3 share page 0
        outside = torch.full((2048,), 2, device="cuda")
        torch.testing.assert_close(
            gather(outside),
            torch.zeros(2048, embedding_dim, dtype=torch.bfloat16, device="cuda"),
            rtol=0,
            atol=0,
        )
        assert staged == [4096, 2048]
        assert advised[1:] == [([0], 1)]  # the row the kernel reads before zeroing
        small = torch.tensor([[4, 7, 3]], device="cuda")
        torch.testing.assert_close(gather(small), expected(small), rtol=0, atol=0)
        assert staged == [4096, 2048]  # decode-sized: the kernel reads the table
        assert len(advised) == 2


@pytest.mark.skipif(
    not _file_backend_supported(),
    reason="the file backend needs a device that reads pageable host memory",
)
def test_qwen4_ple_file_backend_keeps_gathers_in_kernel_with_host_page_tables(
    monkeypatch,
):
    """Control for the host gather: a GPU that reads pageable memory through the host's
    page tables (GB10) does not fault page by page, so a prefill-sized gather stays in
    the kernel, with the same bytes."""
    monkeypatch.setattr(
        qwen4_exp_module, "device_faults_pageable_pages", lambda device_index=0: False
    )
    staged = []
    stage = Qwen4ExpPinnedHostEmbedding._stage_rows
    monkeypatch.setattr(
        Qwen4ExpPinnedHostEmbedding,
        "_stage_rows",
        lambda self, *a: staged.append(a[0].numel()) or stage(self, *a),
    )
    embedding_dim = 160
    with tempfile.TemporaryDirectory() as table_dir:
        filed = Qwen4ExpPinnedHostEmbedding(
            _make_source_embedding(embedding_dim=embedding_dim, dtype=torch.bfloat16),
            backend="file",
            table_dir=table_dir,
        )
        rows = filed.weight.shape[0]
        full = torch.randn(rows, embedding_dim, device="cuda").to(torch.bfloat16)
        _load_rows(filed, full, pinned=False)
        big = torch.randint(0, rows, (4096,), device="cuda")
        torch.testing.assert_close(
            filed.gather(big), full.index_select(0, big), rtol=0, atol=0
        )
        assert staged == []


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))


_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _expand_nvfp4_rows(table, embedding_dim, fold, dtype):
    """The loader's 16-bit expansion of packed NVFP4 rows (codes, then scales)."""
    half = embedding_dim // 2
    packed, scales = table[:, :half], table[:, half:].view(torch.float8_e4m3fn)
    codes = torch.stack([packed & 0x0F, packed >> 4], dim=-1).reshape(len(table), -1)
    values = _E2M1[(codes & 7).long()]
    values = torch.where((codes & 8) != 0, -values, values)
    values = values.view(len(table), scales.shape[1], 16) * scales.float().unsqueeze(-1)
    return (values.view(len(table), embedding_dim) / fold).to(dtype)


def _nvfp4_offloaded(rows, embedding_dim, scale_dtype, **kwargs):
    source = _make_source_embedding(embedding_dim=embedding_dim, **kwargs)
    source.weight_scale = torch.ones(1, dtype=scale_dtype, device=DEVICE)
    offloaded = Qwen4ExpPinnedHostEmbedding(source, nvfp4=True)
    assert offloaded.weight.dtype == torch.uint8
    assert offloaded.weight.shape == (
        source.num_embeddings_per_partition,
        embedding_dim // 2 + embedding_dim // 16,
    )
    assert offloaded.weight.is_pinned()
    offloaded.weight.data.copy_(rows)
    return offloaded


@pytest.mark.parametrize("emit_dtype", [torch.float16, torch.bfloat16])
def test_qwen4_ple_nvfp4_gather_matches_expansion_for_every_code_and_scale(emit_dtype):
    """Every E4M3 block scale except NaN, each with all 16 E2M1 codes, decodes to
    the loader's 16-bit expansion bit for bit (signed zeros included)."""
    torch.set_default_dtype(emit_dtype)
    embedding_dim = 160
    half, groups = embedding_dim // 2, embedding_dim // 16
    scale_bytes = torch.tensor(
        [b for b in range(256) if b & 0x7F != 0x7F], dtype=torch.uint8
    )
    n_rows = (len(scale_bytes) + groups - 1) // groups
    scales = scale_bytes.repeat(2)[: n_rows * groups].view(n_rows, groups)
    # Each group of 16 values holds the codes 0..15 in a row-dependent order.
    codes = torch.stack(
        [(torch.arange(embedding_dim) + 3 * r) % 16 for r in range(n_rows)]
    ).to(torch.uint8)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    table = torch.cat([packed, scales], dim=1)

    offloaded = _nvfp4_offloaded(
        table,
        embedding_dim,
        emit_dtype,
        vocab_end=n_rows,
        org_vocab_size=n_rows,
    )
    fold = 16.0 if emit_dtype == torch.float16 else 1.0
    assert offloaded.nvfp4_row_fold == fold
    expected = _expand_nvfp4_rows(table, embedding_dim, fold, emit_dtype)
    actual = offloaded(torch.arange(n_rows, device=DEVICE)).cpu()
    assert actual.dtype == emit_dtype
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_qwen4_ple_nvfp4_gather_shard_boundaries_and_out_buffer():
    torch.set_default_dtype(torch.float16)
    embedding_dim = 32
    generator = torch.Generator().manual_seed(0)
    table = torch.randint(0, 256, (4, 18), dtype=torch.uint8, generator=generator)
    # Keep the block scales finite (0x7F / 0xFF are NaN in E4M3FN).
    table[:, 16:] &= 0x77
    offloaded = _nvfp4_offloaded(
        table,
        embedding_dim,
        torch.float16,
        vocab_start=4,
        vocab_end=8,
        org_vocab_size=8,
        tp_size=2,
    )
    rows = _expand_nvfp4_rows(table, embedding_dim, 16.0, torch.float16).to(DEVICE)

    ids = torch.tensor([[-1, 3, 4], [7, 8, 100]], device=DEVICE)
    output = torch.full(
        (*ids.shape, embedding_dim), torch.nan, dtype=torch.float16, device=DEVICE
    )
    actual = offloaded.gather(ids, out=output)
    expected = torch.zeros_like(output)
    expected[0, 2] = rows[0]
    expected[1, 0] = rows[3]

    assert actual.data_ptr() == output.data_ptr()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_qwen4_ple_nvfp4_rejects_rows_without_whole_blocks():
    source = _make_source_embedding(embedding_dim=24)
    source.weight_scale = torch.ones(1, dtype=torch.float16, device=DEVICE)
    with pytest.raises(ValueError, match="multiple of 16"):
        Qwen4ExpPinnedHostEmbedding(source, nvfp4=True)
