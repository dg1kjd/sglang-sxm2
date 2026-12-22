"""SM70 csgmv LoRA shrink (sm70_csgmv_shrink) against fp32 torch and Triton.

Not registered for GPU CI (V100 worktree only).
"""

from __future__ import annotations

import math
import unittest
from unittest.mock import patch

import torch

import sglang.kernels.ops.lora.dense.sm70_csgmv_shrink as sm70_module
from sglang.kernels.ops.lora.dense.chunked_sgmv_shrink import (
    chunked_sgmv_lora_shrink_forward,
)
from sglang.kernels.ops.lora.dense.sm70_csgmv_shrink import sm70_csgmv_shrink
from sglang.srt.environ import envs
from sglang.srt.lora.backend.chunked_backend import ChunkedSgmvLoRABackend
from sglang.srt.lora.utils import LoRABatchInfo
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(
    est_time=120,
    stage="base-b-kernel-unit",
    runner_config="1-gpu-large",
    disabled="SM70 V100 worktree only; do not register GPU CI",
)

# Per TP-4 rank of the 27B hybrid: (K, num_slices) of qkv, o_proj / GDN
# out_proj, gate_up, down; K = 1000 is not a multiple of the K chunk; K = 64
# and 128 fit one chunk.
SHAPES = ((5120, 3), (1536, 1), (5120, 2), (4352, 1), (1000, 2), (64, 1), (128, 3))
# 200 rows at N >= 128 take the loop mode, fewer rows split-K.
ROWS = (1, 2, 3, 7, 8, 15, 16, 17, 33, 64, 128, 200)
CHUNKS = (16, 32, 64, 128)
SENTINEL = 7776.0  # exact in fp16
# fp16 output of an fp32 sum: half-ulp rounding (4.9e-4 relative) plus slack.
RTOL = 2e-3
ATOL = 2e-3


def _sm70() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 0)


def _leave_stale_nan() -> None:
    # Recycled allocator blocks and (on Volta) shared memory hold NaN, which a
    # read of an unwritten partial or tile element picks up.
    junk = torch.full((64 << 20,), float("nan"), device="cuda")
    junk.sum()
    del junk


def _batch(
    num_rows: int,
    ranks: list[int],
    *,
    chunk: int,
    gen: torch.Generator,
    live_rows: int | None = None,
    graph: bool = False,
    row_adapters: list[int] | None = None,
) -> tuple[LoRABatchInfo, list[int]]:
    """Segments as ChunkedSgmvLoRABackend builds them: rows grouped by adapter
    (stable), runs of at most ``chunk`` rows, logical -> physical permutation.
    ``graph`` pads the segment buffers like the decode CUDA-graph batch info.
    Returns the batch info and the adapter of every physical row (-1: none)."""
    live_rows = num_rows if live_rows is None else live_rows
    if row_adapters is None:
        adapters = torch.randint(len(ranks), (live_rows,), generator=gen)
    else:
        adapters = torch.tensor(row_adapters)
    order = torch.argsort(adapters, stable=True)
    physical = torch.randperm(num_rows, generator=gen)[:live_rows]
    permutation = physical[order]
    sorted_adapters = adapters[order].tolist()
    seg_lens, seg_adapters = [], []
    i = 0
    while i < live_rows:
        j = i
        while j < live_rows and sorted_adapters[j] == sorted_adapters[i] and j - i < chunk:
            j += 1
        seg_lens.append(j - i)
        seg_adapters.append(sorted_adapters[i])
        i = j
    indptr = [0]
    for n in seg_lens:
        indptr.append(indptr[-1] + n)
    if graph:
        # Static buffers: the tail segments are empty and point at adapter 0,
        # the permutation tail holds stale (but valid) rows.
        slots = num_rows // 16 + len(ranks) + 3
        indptr += [indptr[-1]] * (slots - len(seg_lens))
        seg_adapters += [0] * (slots - len(seg_adapters))
        permutation = torch.cat(
            [permutation, torch.randint(num_rows, (num_rows - live_rows,), generator=gen)]
        )
    row_adapter = [-1] * num_rows
    for p, a in zip(physical[order].tolist(), sorted_adapters):
        row_adapter[p] = a
    info = LoRABatchInfo(
        use_cuda_graph=graph,
        bs=num_rows,
        num_segments=len(seg_lens),
        seg_indptr=torch.tensor(indptr, dtype=torch.int32, device="cuda"),
        weight_indices=torch.tensor(seg_adapters, dtype=torch.int32, device="cuda"),
        lora_ranks=torch.tensor(ranks, dtype=torch.int32, device="cuda"),
        scalings=torch.ones(len(ranks), device="cuda"),
        max_len=chunk,
        seg_lens=None,
        permutation=permutation.to(torch.int32).cuda(),
    )
    return info, row_adapter


def _reference(x, w, ranks, row_adapter, num_slices):
    """fp32 result where the contract writes it, SENTINEL elsewhere."""
    out = torch.full((x.shape[0], w.shape[1]), SENTINEL, device="cuda")
    adapters = torch.tensor(row_adapter, device="cuda")
    for a, rank in enumerate(ranks):
        n = min(w.shape[1], rank * num_slices)
        rows = (adapters == a).nonzero().flatten()
        if n == 0 or rows.numel() == 0:
            continue
        out[rows, :n] = x[rows].float() @ w[a, :n].float().T
    return out


def _inputs(num_rows, k, n, slots, gen, x_scale=1.0):
    x = (torch.randn(num_rows, k, generator=gen) * x_scale).half().cuda()
    w = (torch.randn(slots, n, k, generator=gen) * (2.0 / math.sqrt(k))).half().cuda()
    return x, w


def _counters_clear() -> bool:
    """Every split-K arrival counter is back at zero."""
    torch.cuda.synchronize()
    return all(not buf.any() for buf in sm70_module._counters.values())


def _run(x, w, info, num_slices):
    out = torch.full((x.shape[0], w.shape[1]), SENTINEL, dtype=torch.float16, device="cuda")
    assert sm70_csgmv_shrink(x, w, info, num_slices, out=out) is out
    assert _counters_clear(), "a launch left a counter non-zero"
    return out


def _force_loop(loop: bool):
    return patch.object(sm70_module, "_use_loop", lambda *args: loop)


class _CountingExt:
    def __init__(self, ext):
        self.ext, self.calls = ext, 0

    def shrink(self, *args):
        self.calls += 1
        return self.ext.shrink(*args)


@unittest.skipUnless(_sm70(), "SM70 csgmv shrink requires an NVIDIA V100")
class TestSm70CsgmvShrink(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # As ChunkedSgmvLoRABackend does: build and allocate before any capture.
        sm70_module.prepare_sm70_csgmv_shrink(torch.device("cuda"))

    def _check(self, out, expected, msg):
        written = expected != SENTINEL
        self.assertTrue(
            torch.equal(out[~written].float(), expected[~written]),
            f"{msg}: wrote outside the contract",
        )
        torch.testing.assert_close(
            out[written].float(), expected[written], rtol=RTOL, atol=ATOL, msg=msg
        )

    def test_matches_fp32_reference(self):
        gen = torch.Generator().manual_seed(0)
        case = 0
        for k, num_slices in SHAPES:
            for max_rank in (16, 32, 64):
                n = num_slices * max_rank
                ranks = [0, 1, 8, 16, max_rank]
                for num_rows in ROWS:
                    for chunk in CHUNKS:
                        case += 1
                        graph = case % 2 == 0
                        live = num_rows - (case % 3 if graph and num_rows > 3 else 0)
                        info, row_adapter = _batch(
                            num_rows, ranks, chunk=chunk, gen=gen, live_rows=live, graph=graph
                        )
                        x, w = _inputs(num_rows, k, n, len(ranks), gen)
                        _leave_stale_nan()
                        out = _run(x, w, info, num_slices)
                        self._check(
                            out,
                            _reference(x, w, ranks, row_adapter, num_slices),
                            f"K={k} slices={num_slices} max_rank={max_rank} "
                            f"S={num_rows} live={live} chunk={chunk} graph={graph}",
                        )

    def test_deterministic_mode_matches_reference(self):
        # Deterministic mode fixes the K chunk; cover the small-S rows again.
        gen = torch.Generator().manual_seed(1)
        with envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(True):
            for k, num_slices in SHAPES:
                for num_rows in (1, 3, 16, 33):
                    ranks = [0, 8, 16, 32]
                    info, row_adapter = _batch(num_rows, ranks, chunk=16, gen=gen)
                    x, w = _inputs(num_rows, k, 32 * num_slices, len(ranks), gen)
                    self._check(
                        _run(x, w, info, num_slices),
                        _reference(x, w, ranks, row_adapter, num_slices),
                        f"deterministic K={k} S={num_rows}",
                    )

    def test_large_inputs(self):
        # Residual-stream activations reach ~1e3; sums stay in fp32 until the end.
        gen = torch.Generator().manual_seed(2)
        for k, num_slices in ((5120, 2), (4352, 1)):
            ranks = [16, 0]
            info, row_adapter = _batch(16, ranks, chunk=16, gen=gen)
            x, w = _inputs(16, k, 32 * num_slices, 2, gen, x_scale=300.0)
            self._check(
                _run(x, w, info, num_slices),
                _reference(x, w, ranks, row_adapter, num_slices),
                f"large inputs K={k}",
            )

    def test_matches_triton(self):
        gen = torch.Generator().manual_seed(3)
        for k, num_slices in SHAPES[:4]:
            for num_rows in (1, 8, 16, 64):
                ranks = [16, 0, 32]
                info, row_adapter = _batch(num_rows, ranks, chunk=16, gen=gen)
                x, w = _inputs(num_rows, k, 32 * num_slices, len(ranks), gen)
                written = _reference(x, w, ranks, row_adapter, num_slices) != SENTINEL
                ours = chunked_sgmv_lora_shrink_forward(x, w, info, num_slices)
                with envs.SGLANG_ENABLE_SM70_LORA_SHRINK.override(False):
                    triton = chunked_sgmv_lora_shrink_forward(x, w, info, num_slices)
                torch.testing.assert_close(
                    ours[written], triton[written], rtol=RTOL, atol=ATOL,
                    msg=f"K={k} S={num_rows}",
                )

    def test_repeated_calls_are_bitwise_identical(self):
        gen = torch.Generator().manual_seed(4)
        for k, num_slices, num_rows in ((5120, 3, 16), (5120, 2, 128), (1536, 1, 1)):
            ranks = [16, 0, 8]
            info, _ = _batch(num_rows, ranks, chunk=16, gen=gen)
            x, w = _inputs(num_rows, k, 32 * num_slices, len(ranks), gen)
            first = _run(x, w, info, num_slices)
            for _ in range(20):
                _leave_stale_nan()
                self.assertTrue(torch.equal(_run(x, w, info, num_slices), first))

    def test_deterministic_mode_is_batch_invariant(self):
        # A row alone (split-K) and in batches of 64 (split-K) and 2048 rows
        # (loop) gets the same bits.
        gen = torch.Generator().manual_seed(5)
        k, num_slices = 5120, 3
        x, w = _inputs(2048, k, 96, 2, gen)
        with envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(True):
            alone, _ = _batch(1, [16, 0], chunk=16, gen=gen, row_adapters=[0])
            alone.permutation.zero_()
            single = _run(x[:1].contiguous(), w, alone, num_slices)
            for num_rows, chunk in ((64, 32), (2048, 16)):
                batch, _ = _batch(num_rows, [16, 0], chunk=chunk, gen=gen,
                                  row_adapters=[0] * num_rows)
                full = _run(x[:num_rows].contiguous(), w, batch, num_slices)
                self.assertTrue(torch.equal(full[0, :48], single[0, :48]), f"S={num_rows}")

    def test_loop_and_split_k_agree_bitwise(self):
        # Same K chunk, same sum order: the two modes give the same bits.
        gen = torch.Generator().manual_seed(10)
        with envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(True):
            for k, num_slices in SHAPES:
                for num_rows, chunk in ((1, 16), (17, 32), (64, 64), (100, 128)):
                    ranks = [0, 8, 16, 32]
                    info, row_adapter = _batch(num_rows, ranks, chunk=chunk, gen=gen,
                                               graph=num_rows % 2 == 0)
                    x, w = _inputs(num_rows, k, 32 * num_slices, len(ranks), gen)
                    with _force_loop(False):
                        split = _run(x, w, info, num_slices)
                    with _force_loop(True):
                        loop = _run(x, w, info, num_slices)
                    msg = f"K={k} S={num_rows} chunk={chunk}"
                    self.assertTrue(torch.equal(split, loop), msg)
                    self._check(loop, _reference(x, w, ranks, row_adapter, num_slices), msg)

    def test_large_batches_use_no_workspace(self):
        # The loop mode takes any row count; past 65535 segment tiles the
        # split-K grid could not launch at all.
        gen = torch.Generator().manual_seed(11)
        for num_rows, k, chunk in ((4096, 5120, 16), (65536 * 16 + 40, 64, 16)):
            ranks = [16, 8]
            info, row_adapter = _batch(num_rows, ranks, chunk=chunk, gen=gen)
            x, w = _inputs(num_rows, k, 32, len(ranks), gen)
            with patch.object(torch, "empty", wraps=torch.empty) as empty:
                out = _run(x, w, info, 1)
            # Only the output: no fp32 split-K workspace.
            self.assertEqual(empty.call_count, 0)
            self._check(out, _reference(x, w, ranks, row_adapter, 1), f"S={num_rows}")

    def _graph_states(self, num_rows, gen):
        # Live rows, adapter mix and ranks all change between captures and replays.
        return [
            _batch(num_rows, [16, 0], chunk=16, gen=gen, graph=True)[0],
            _batch(num_rows, [0, 0], chunk=16, gen=gen, graph=True)[0],
            _batch(num_rows, [32, 8], chunk=16, gen=gen, live_rows=num_rows - 3, graph=True)[0],
            _batch(num_rows, [1, 16], chunk=16, gen=gen, live_rows=1, graph=True)[0],
        ]

    def test_graph_replay_follows_batch_info(self):
        gen = torch.Generator().manual_seed(6)
        for num_rows, (k, num_slices) in ((16, (5120, 3)), (64, (4352, 1))):
            states = self._graph_states(num_rows, gen)
            static = states[0]
            # The captured launch must cover chunk 32 at capture and chunk 16
            # (more segments) at replay, as the decode graph does.
            static.max_len = 32
            x, w = _inputs(num_rows, k, 32 * num_slices, 2, gen)
            out = torch.full((num_rows, w.shape[1]), SENTINEL, dtype=torch.float16, device="cuda")

            def load(info):
                for name in ("seg_indptr", "weight_indices", "lora_ranks", "permutation"):
                    getattr(static, name).copy_(getattr(info, name))

            def call():
                sm70_csgmv_shrink(x, w, static, num_slices, out=out)

            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                call()
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                call()
            for info in states[1:] + states[:1]:
                load(info)
                out.fill_(SENTINEL)
                graph.replay()
                torch.cuda.synchronize()
                replayed = out.clone()
                out.fill_(SENTINEL)
                call()
                self.assertTrue(torch.equal(replayed, out), f"S={num_rows}: replay != eager")
                self.assertTrue(_counters_clear())

    def test_graph_with_concurrent_streams(self):
        # Two shrinks on two streams run concurrently in one graph; their
        # arrival counters must not collide.
        gen = torch.Generator().manual_seed(7)
        info, row_adapter = _batch(16, [16, 0], chunk=16, gen=gen, graph=True)
        live = torch.tensor(row_adapter, device="cuda") == 0
        xa, wa = _inputs(16, 5120, 64, 2, gen)
        xb, wb = _inputs(16, 4352, 32, 2, gen)
        expected_a = sm70_csgmv_shrink(xa, wa, info, 2).clone()
        expected_b = sm70_csgmv_shrink(xb, wb, info, 1).clone()
        alt = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            main = torch.cuda.current_stream()
            alt.wait_stream(main)
            out_a = sm70_csgmv_shrink(xa, wa, info, 2)
            with torch.cuda.stream(alt):
                out_b = sm70_csgmv_shrink(xb, wb, info, 1)
            main.wait_stream(alt)
        for _ in range(10):
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out_a[live, :32], expected_a[live, :32]))
            self.assertTrue(torch.equal(out_b[live, :16], expected_b[live, :16]))
            self.assertTrue(_counters_clear())

    def test_graph_with_many_calls_per_stream(self):
        # Twice as many shrinks per stream as there are counter regions, in
        # lockstep on two streams: regions handed out per call would put the
        # i-th shrinks of both streams on one region at the same time.
        gen = torch.Generator().manual_seed(12)
        calls = 2 * sm70_module._COUNTER_STREAMS
        info, row_adapter = _batch(16, [16, 0], chunk=16, gen=gen, row_adapters=[0] * 16)
        w = _inputs(1, 5120, 64, 2, gen)[1]
        xs = [_inputs(16, 5120, 64, 2, gen)[0] for _ in range(2 * calls)]
        expected = [_reference(x, w, [16, 0], row_adapter, 2) for x in xs]
        outs = [None] * (2 * calls)
        alt = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            main = torch.cuda.current_stream()
            alt.wait_stream(main)
            with torch.cuda.stream(alt):
                for i in range(0, 2 * calls, 2):
                    outs[i] = sm70_csgmv_shrink(xs[i], w, info, 2)
            for i in range(1, 2 * calls, 2):
                outs[i] = sm70_csgmv_shrink(xs[i], w, info, 2)
            main.wait_stream(alt)
        for _ in range(20):
            graph.replay()
            self.assertTrue(_counters_clear())
            for i in range(2 * calls):
                # Rank 16 x 2 slices: columns 32.. are not part of the contract.
                torch.testing.assert_close(
                    outs[i][:, :32].float(), expected[i][:, :32], rtol=RTOL, atol=ATOL,
                    msg=f"call {i}",
                )

    def test_reset_repairs_broken_counters(self):
        gen = torch.Generator().manual_seed(15)
        info, row_adapter = _batch(16, [16, 0], chunk=16, gen=gen)
        x, w = _inputs(16, 5120, 64, 2, gen)
        expected = _reference(x, w, [16, 0], row_adapter, 2)
        _run(x, w, info, 2)  # takes this stream's region
        # What overlapping launches on one region leave behind, in every
        # region handed out so far.
        for index, buf in sm70_module._counters.items():
            used = sm70_module._regions_used.get(index, 0)
            self.assertGreater(used, 0)
            buf[: used * sm70_module._COUNTER_REGION_SIZE].fill_(1)
        sm70_module.reset_sm70_csgmv_shrink_counters(torch.device("cuda"))
        self._check(_run(x, w, info, 2), expected, "after reset")

    def test_streams_past_the_regions_take_the_loop(self):
        gen = torch.Generator().manual_seed(13)
        info, row_adapter = _batch(16, [16, 0], chunk=16, gen=gen)
        x, w = _inputs(16, 5120, 64, 2, gen)
        expected = _reference(x, w, [16, 0], row_adapter, 2)
        torch.cuda.synchronize()
        with patch.object(sm70_module, "_regions", {}), patch.object(
            sm70_module, "_regions_used", {}
        ), patch.object(sm70_module, "_COUNTER_STREAMS", 1):
            self._check(_run(x, w, info, 2), expected, "first stream")
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            ext = sm70_module._load()
            with self.assertLogs(sm70_module.logger, "WARNING"), torch.cuda.stream(side):
                with patch.object(ext, "shrink", wraps=ext.shrink) as k:
                    out = _run(x, w, info, 2)
            torch.cuda.current_stream().wait_stream(side)
            self.assertTrue(k.call_args.args[-1], "expected the loop mode")
            self._check(out, expected, "second stream")

    def test_env_off_uses_triton(self):
        gen = torch.Generator().manual_seed(8)
        info, row_adapter = _batch(8, [16, 0], chunk=16, gen=gen)
        x, w = _inputs(8, 1536, 32, 2, gen)
        expected = _reference(x, w, [16, 0], row_adapter, 1)
        written = expected != SENTINEL
        counting = _CountingExt(sm70_module._load())
        with patch.object(sm70_module, "_EXT", counting):
            chunked_sgmv_lora_shrink_forward(x, w, info, 1)
            self.assertEqual(counting.calls, 1)
            with envs.SGLANG_ENABLE_SM70_LORA_SHRINK.override(False):
                out = chunked_sgmv_lora_shrink_forward(x, w, info, 1)
            self.assertEqual(counting.calls, 1)
            # An explicit split-K request also keeps Triton.
            chunked_sgmv_lora_shrink_forward(x, w, info, 1, split_k=2)
            self.assertEqual(counting.calls, 1)
        torch.testing.assert_close(out[written].float(), expected[written], rtol=RTOL, atol=ATOL)

    def test_build_failure_falls_back_to_triton(self):
        gen = torch.Generator().manual_seed(14)
        info, row_adapter = _batch(8, [16, 0], chunk=16, gen=gen)
        x, w = _inputs(8, 1536, 32, 2, gen)
        expected = _reference(x, w, [16, 0], row_adapter, 1)
        written = expected != SENTINEL

        def broken(*args, **kwargs):
            raise RuntimeError("nvcc failed")

        with patch.object(sm70_module, "_EXT", None), patch.object(
            sm70_module, "_LOAD_ATTEMPTED", False
        ), patch.object(sm70_module, "sm70_load_inline", side_effect=broken) as build:
            with self.assertLogs(sm70_module.logger, "WARNING") as logs:
                sm70_module.prepare_sm70_csgmv_shrink(x.device)
                # The build happens at prepare time, before any forward or capture.
                self.assertEqual(build.call_count, 1)
                first = chunked_sgmv_lora_shrink_forward(x, w, info, 1)
                second = chunked_sgmv_lora_shrink_forward(x, w, info, 1)
            self.assertEqual(build.call_count, 1)
            self.assertEqual(len(logs.records), 1, logs.output)
        for out in (first, second):
            torch.testing.assert_close(
                out[written].float(), expected[written], rtol=RTOL, atol=ATOL
            )

    def test_backend_batch_setup_resets_counters_outside_capture_only(self):
        gen = torch.Generator().manual_seed(21)
        info, _ = _batch(4, [16, 0], chunk=16, gen=gen)
        x, w = _inputs(4, 5120, 48, 2, gen)
        _run(x, w, info, 3)  # claims this stream's counter region
        # The reset covers the regions streams have claimed; poison exactly those.
        buffers = [
            buf[: min(sm70_module._regions_used.get(index, 0), sm70_module._COUNTER_STREAMS) * sm70_module._COUNTER_REGION_SIZE]
            for index, buf in sm70_module._counters.items()
        ]
        self.assertTrue(all(buf.numel() > 0 for buf in buffers))

        class MockForwardBatch:
            batch_size = 2
            forward_mode = ForwardMode.DECODE

        with get_context().override_server_args(max_lora_chunk_size=16) as server_args:
            backend = ChunkedSgmvLoRABackend(
                max_device_loras=2, device=torch.device("cuda"), server_args=server_args
            )
            backend.init_decode_cuda_graph_batch_info(max_bs_in_cuda_graph=2, num_tokens_per_req=1)
            for buf in buffers:
                buf.fill_(7)
            backend.prepare_lora_batch(
                forward_batch=MockForwardBatch(),
                weight_indices=[0, 1],
                lora_ranks=[16, 16],
                scalings=[1.0, 1.0],
                use_cuda_graph=True,
            )
        self.assertTrue(_counters_clear(), "batch setup did not reset the counters")

        # Inside a capture the reset must not record a memset into the graph.
        for buf in buffers:
            buf.fill_(7)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            sm70_module.reset_sm70_csgmv_shrink_counters(torch.device("cuda"))
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(all(bool((buf == 7).any()) for buf in buffers))
        sm70_module.reset_sm70_csgmv_shrink_counters(torch.device("cuda"))
        self.assertTrue(_counters_clear())

    def test_unsupported_inputs_fall_back(self):
        gen = torch.Generator().manual_seed(9)
        info, row_adapter = _batch(4, [16, 0], chunk=16, gen=gen)
        x, w = _inputs(4, 1536, 32, 2, gen)
        self.assertIsNone(sm70_csgmv_shrink(x.float(), w.float(), info, 1))
        wide = torch.zeros(2, 256, 1536, dtype=torch.float16, device="cuda")
        self.assertIsNone(sm70_csgmv_shrink(x, wide, info, 2))  # N > 192
        odd_x, odd_w = _inputs(4, 1004, 32, 2, gen)
        self.assertIsNone(sm70_csgmv_shrink(odd_x, odd_w, info, 1))  # K % 8
        shifted = torch.empty(4 * 1536 + 4, dtype=torch.float16, device="cuda")[4:]
        self.assertIsNone(sm70_csgmv_shrink(shifted.view(4, 1536), w, info, 1))
        info64, _ = _batch(4, [16, 0], chunk=16, gen=gen)
        info64.lora_ranks = info64.lora_ranks.long()
        self.assertIsNone(sm70_csgmv_shrink(x, w, info64, 1))
        # The Triton fallback still honours the contract.
        out = chunked_sgmv_lora_shrink_forward(odd_x, odd_w, info, 1)
        expected = _reference(odd_x, odd_w, [16, 0], row_adapter, 1)
        written = expected != SENTINEL
        torch.testing.assert_close(out[written].float(), expected[written], rtol=RTOL, atol=ATOL)


if __name__ == "__main__":
    unittest.main()
