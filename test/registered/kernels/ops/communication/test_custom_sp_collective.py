"""Correctness of the SP reduce-scatter / all-gather over the custom all-reduce's pull plane.

The reduce-scatter must equal the matching slice of the custom all-reduce of
the same input bit for bit (every algorithm sums ranks 0..W-1 in fp32 and
rounds once), and the all-gather must equal NCCL's. The inputs span a wide
dynamic range, so a different summation order or an extra rounding shows up:
``test_reduce_scatter_data_exposes_rounding`` checks that NCCL's ring, which
rounds after every hop, does differ on them.

Usage::

    python test_custom_sp_collective.py              # 4 GPUs
    python test_custom_sp_collective.py --num-gpu 2,4,8
"""

from __future__ import annotations

import atexit
import itertools
import logging
import multiprocessing
import os
import random
from typing import List

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.communication.all_reduce import (
    AllReduceAlgo,
    get_all_reduce_module,
)
from sglang.kernels.ops.communication.custom_sp_collective import (
    get_custom_sp_collective_module,
)
from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=120, stage="extra-b", runner_config="4-gpu-b200")

HIDDEN = 2048
# None stands for the largest row count whose staging fits the pull workspace
ROWS = [1, 2, 3, 250, 1001, 1024, None]
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
PULL_BYTES = 16 * 1024 * 1024  # the default pull workspace
# the push algorithms take every size the pull ones do, for the comparison
PUSH_BYTES = PULL_BYTES
AR_ALGOS = list(AllReduceAlgo)
STRESS_BATCHES = 16
STRESS_BATCH_OPS = 25

# ---------------------------------------------------------------------------
# Parallel JIT precompile (outer process, before any torchrun child starts)
# ---------------------------------------------------------------------------


def _compile_one(dtype: torch.dtype, world_size: int) -> None:
    get_all_reduce_module(dtype, world_size)
    get_custom_sp_collective_module(dtype, world_size)


def _precompile_kernels(num_gpus: List[int]) -> None:
    ctx = multiprocessing.get_context("spawn")
    procs = []
    for dtype, world_size in itertools.product(DTYPES, num_gpus):
        p = ctx.Process(target=_compile_one, args=(dtype, world_size))
        p.start()
        procs.append((dtype, world_size, p))
    for dtype, world_size, p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"precompile failed for {dtype=} {world_size=}")


# ---------------------------------------------------------------------------
# Per-rank distributed setup
# ---------------------------------------------------------------------------


@cache_once
def _init_cpu_group_once() -> dist.ProcessGroup:
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(world_size)), local_rank=local_rank, backend="nccl"
    )
    get_parallel().override_permanently(world_group=coord)
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    torch.cuda.set_stream(torch.cuda.Stream())
    return coord.cpu_group


@cache_once
def _init_nccl_group_once() -> dist.ProcessGroup:
    _init_cpu_group_once()
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    return dist.new_group(backend="nccl", device_id=device)


@cache_once
def _init_comm_once() -> CustomAllReduceV2:
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    comm = CustomAllReduceV2(
        _init_cpu_group_once(),
        device,
        max_pull_size=PULL_BYTES,
        max_push_size=PUSH_BYTES,
    )
    if comm.disabled:
        raise RuntimeError("JIT CustomAllReduceV2 is disabled on this system")
    register_comm_cleanup(comm)
    return comm


def _device() -> torch.device:
    return torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")


def _wide(shape, dtype: torch.dtype, seed: int) -> torch.Tensor:
    """Normal values scaled by 2^[-12, 8]: sums whose rounding depends on order."""
    gen = torch.Generator(device=_device()).manual_seed(seed)
    x = torch.randn(shape, generator=gen, device=_device())
    e = torch.randint(-12, 9, shape, generator=gen, device=_device())
    return (x * torch.exp2(e.float())).to(dtype)


def _ordered_sum(xs: List[torch.Tensor]) -> torch.Tensor:
    """Ranks 0..W-1 in fp32, rounded once: the custom all-reduce's contract."""
    acc = xs[0].float()
    for x in xs[1:]:
        acc = acc + x.float()
    return acc.to(xs[0].dtype)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit equality: ``torch.equal`` takes -0.0 == +0.0."""
    as_int = {2: torch.int16, 4: torch.int32}[a.element_size()]
    return a.dtype == b.dtype and torch.equal(a.view(as_int), b.view(as_int))


def _check_all_ranks(failures: List[str]) -> None:
    """Fail on every rank if any rank failed.

    Asserting on one rank alone would send it to the next test's collectives
    while the others still wait in this one, and the plane's barriers would
    spin forever instead of reporting the failure.
    """
    total = torch.tensor([len(failures)])
    dist.all_reduce(total, group=_init_cpu_group_once())
    assert total.item() == 0, (
        f"rank {dist.get_rank()}: {failures[:8]}; {total.item()} failures on all ranks"
    )


def _max_rows(dtype: torch.dtype, ranks_staged: int) -> int:
    row_bytes = HIDDEN * torch.tensor([], dtype=dtype).element_size()
    return PULL_BYTES // (ranks_staged * row_bytes)


# ---------------------------------------------------------------------------
# Reduce-scatter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_reduce_scatter_matches_all_reduce(dtype: torch.dtype, rows) -> None:
    comm = _init_comm_once()
    rank, world = comm.rank, comm.world_size
    max_rows = _max_rows(dtype, world)
    if rows is not None and rows > max_rows:
        pytest.skip(f"{rows} rows of {dtype} do not fit the pull workspace")
    rows = rows or max_rows
    inp = _wide((world * rows, HIDDEN), dtype, seed=1000 + rank)
    inp_copy = inp.clone()
    out = torch.full((rows, HIDDEN), float("nan"), dtype=dtype, device=_device())
    handled = comm.reduce_scatter(out, inp)
    reduced = {}
    for algo in AR_ALGOS:
        comm.forced_algo = algo
        try:
            reduced[algo] = comm.custom_all_reduce(inp.clone())
        finally:
            comm.forced_algo = None
    torch.cuda.synchronize()
    failures = []
    if not handled:
        failures.append("not handled")
    if not torch.equal(inp, inp_copy):
        failures.append("input modified")
    mine = slice(rank * rows, (rank + 1) * rows)
    for algo, result in reduced.items():
        # the push algorithms write -0.0 for a +0.0 word (Lamport marker):
        # equal in value only
        same = torch.equal if algo.is_push() else _same_bits
        if not same(out, result[mine]):
            failures.append(f"differs from {algo.algo_name}")
    # and the contract itself, from every rank's input
    inputs = [_wide((world * rows, HIDDEN), dtype, seed=1000 + p) for p in range(world)]
    if not _same_bits(out, _ordered_sum([x[mine] for x in inputs])):
        failures.append("differs from the fp32 rank-order sum")
    _check_all_ranks(failures)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_reduce_scatter_data_exposes_rounding(dtype: torch.dtype) -> None:
    """The test data would catch an order or rounding change: NCCL's ring differs."""
    comm = _init_comm_once()
    rows = 1001
    inp = _wide((comm.world_size * rows, HIDDEN), dtype, seed=1000 + comm.rank)
    ours = torch.empty((rows, HIDDEN), dtype=dtype, device=_device())
    handled = comm.reduce_scatter(ours, inp)
    nccl = torch.empty_like(ours)
    dist.reduce_scatter_tensor(nccl, inp, group=_init_nccl_group_once())
    torch.cuda.synchronize()
    _check_all_ranks(
        [] if handled and not torch.equal(ours, nccl) else ["NCCL agrees bit for bit"]
    )


@pytest.mark.parametrize("rows", [1, 37])
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_odd_width(dtype: torch.dtype, rows: int) -> None:
    """A shard whose 16-byte vector count is not a multiple of the block size."""
    comm = _init_comm_once()
    rank, world, dev = comm.rank, comm.world_size, _device()
    hidden = 2880  # 2880 * 2 B = 360 vectors per fp16 row
    inp = _wide((world * rows, hidden), dtype, seed=5000 + rank)
    out = torch.full((rows, hidden), float("nan"), dtype=dtype, device=dev)
    handled = comm.reduce_scatter(out, inp)
    gathered = torch.full((world * rows, hidden), float("nan"), dtype=dtype, device=dev)
    handled_ag = comm.all_gather(gathered, out)
    torch.cuda.synchronize()
    mine = slice(rank * rows, (rank + 1) * rows)
    ref = _ordered_sum(
        [_wide((world * rows, hidden), dtype, seed=5000 + p)[mine] for p in range(world)]
    )
    failures = []
    if not (handled and handled_ag):
        failures.append("not handled")
    elif not _same_bits(out, ref):
        failures.append("reduce-scatter differs from the fp32 rank-order sum")
    else:
        every = torch.empty_like(gathered)
        dist.all_gather_into_tensor(every, out, group=_init_nccl_group_once())
        torch.cuda.synchronize()
        if not _same_bits(gathered, every):
            failures.append("all-gather differs from NCCL")
    _check_all_ranks(failures)


# ---------------------------------------------------------------------------
# All-gather
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_all_gather_matches_nccl(dtype: torch.dtype, rows) -> None:
    comm = _init_comm_once()
    world = comm.world_size
    rows = rows or _max_rows(dtype, 1)
    shard = _wide((rows, HIDDEN), dtype, seed=2000 + comm.rank)
    out = torch.full(
        (world * rows, HIDDEN), float("nan"), dtype=dtype, device=_device()
    )
    handled = comm.all_gather(out, shard)
    ref = torch.empty_like(out)
    dist.all_gather_into_tensor(ref, shard, group=_init_nccl_group_once())
    torch.cuda.synchronize()
    _check_all_ranks([] if handled and torch.equal(out, ref) else ["differs from NCCL"])


# ---------------------------------------------------------------------------
# Eligibility: not handled leaves everything untouched
# ---------------------------------------------------------------------------


@torch.inference_mode()
def test_not_eligible() -> None:
    comm = _init_comm_once()
    world, dev = comm.world_size, _device()

    def rs(out, inp):
        before = out.clone()
        assert not comm.reduce_scatter(out, inp)
        assert torch.equal(out, before)

    def ag(out, inp):
        before = out.clone()
        assert not comm.all_gather(out, inp)
        assert torch.equal(out, before)

    h = torch.float16
    # too large for the workspace: RS stages W shards, AG one
    rows = _max_rows(h, world) + 1
    rs(
        torch.zeros(rows, HIDDEN, dtype=h, device=dev),
        torch.zeros(world * rows, HIDDEN, dtype=h, device=dev),
    )
    rows = _max_rows(h, 1) + 1
    ag(
        torch.zeros(world * rows, HIDDEN, dtype=h, device=dev),
        torch.zeros(rows, HIDDEN, dtype=h, device=dev),
    )
    # shard not a multiple of 16 bytes
    rs(
        torch.zeros(1, 7, dtype=h, device=dev),
        torch.zeros(world, 7, dtype=h, device=dev),
    )
    ag(
        torch.zeros(world, 7, dtype=h, device=dev),
        torch.zeros(1, 7, dtype=h, device=dev),
    )
    # not contiguous
    wide = torch.zeros(world * 4, 2 * HIDDEN, dtype=h, device=dev)
    rs(torch.zeros(4, HIDDEN, dtype=h, device=dev), wide[:, :HIDDEN])
    ag(
        torch.zeros(world * 4, 2 * HIDDEN, dtype=h, device=dev)[:, :HIDDEN],
        torch.zeros(4, HIDDEN, dtype=h, device=dev),
    )
    # element counts that do not match the world size
    rs(
        torch.zeros(4, HIDDEN, dtype=h, device=dev),
        torch.zeros(world * 4 + 1, HIDDEN, dtype=h, device=dev),
    )
    # dtype the plane does not reduce, or mixed dtypes
    rs(
        torch.zeros(4, HIDDEN, dtype=torch.int32, device=dev),
        torch.zeros(world * 4, HIDDEN, dtype=torch.int32, device=dev),
    )
    ag(
        torch.zeros(world * 4, HIDDEN, dtype=torch.bfloat16, device=dev),
        torch.zeros(4, HIDDEN, dtype=h, device=dev),
    )
    # empty
    rs(
        torch.zeros(0, HIDDEN, dtype=h, device=dev),
        torch.zeros(0, HIDDEN, dtype=h, device=dev),
    )


# nothing is captured, which is the point
@pytest.mark.filterwarnings("ignore:The CUDA Graph is empty")
@torch.inference_mode()
def test_not_handled_in_graph_capture() -> None:
    comm = _init_comm_once()
    world, dev = comm.world_size, _device()
    inp = torch.ones(world * 8, HIDDEN, dtype=torch.float16, device=dev)
    out = torch.zeros(8, HIDDEN, dtype=torch.float16, device=dev)
    gathered = torch.zeros(world * 8, HIDDEN, dtype=torch.float16, device=dev)
    graph = torch.cuda.CUDAGraph()
    with comm.capture():
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            handled = (comm.reduce_scatter(out, inp), comm.all_gather(gathered, out))
    assert handled == (False, False)
    graph.replay()
    torch.cuda.synchronize()
    assert not out.any() and not gathered.any()


# ---------------------------------------------------------------------------
# Protocol stress: back-to-back mixed calls on one plane, ranks skewed
# ---------------------------------------------------------------------------

RS_ROWS = [1, 3, 64, 250, 1001, 1024]
AG_ROWS = [1, 7, 250, 1024, 2048, 4096]
AR_ELEMS = [2048, 64 * 2048, 512 * 2048, 2048 * 2048, 4096 * 2048]
STRESS_AR_ALGOS = [None, AllReduceAlgo.ONE_SHOT_PULL, AllReduceAlgo.TWO_SHOT_PULL]


@torch.inference_mode()
def test_mixed_back_to_back() -> None:
    """Hundreds of reduce-scatters, all-gathers and all-reduces with no sync in between.

    Before some calls one rank spins on the GPU for up to ~0.2 ms, so peers run
    ahead into the next call: a missing or misplaced barrier lets a rank
    overwrite a workspace another rank is still reading, or read one that is
    not yet filled.
    """
    comm = _init_comm_once()
    rank, world, dev = comm.rank, comm.world_size, _device()
    dtype = torch.float16
    schedule = random.Random(1234)  # the same on every rank
    mismatches: List[str] = []
    for batch in range(STRESS_BATCHES):
        ops = []
        for i in range(STRESS_BATCH_OPS):
            seed = 10_000 * (batch + 1) + 100 * i
            kind = schedule.choice(["rs", "ag", "ar"])
            late_rank = schedule.randrange(world) if schedule.random() < 0.5 else None
            spin = schedule.randrange(10_000, 300_000)
            if kind == "rs":
                rows = schedule.choice(RS_ROWS)
                ops.append((kind, seed, rows, late_rank, spin, None))
            elif kind == "ag":
                rows = schedule.choice(AG_ROWS)
                ops.append((kind, seed, rows, late_rank, spin, None))
            else:
                numel = schedule.choice(AR_ELEMS)
                ops.append(
                    (
                        kind,
                        seed,
                        numel,
                        late_rank,
                        spin,
                        schedule.choice(STRESS_AR_ALGOS),
                    )
                )

        def make(kind, seed, size, p):
            if kind == "rs":
                return _wide((world * size, HIDDEN), dtype, seed + p)
            if kind == "ag":
                return _wide((size, HIDDEN), dtype, seed + p)
            return _wide((size,), dtype, seed + p)

        inputs = [make(kind, seed, size, rank) for kind, seed, size, *_ in ops]
        outputs = []
        for (kind, seed, size, late_rank, spin, algo), x in zip(ops, inputs):
            if late_rank == rank:
                torch.cuda._sleep(spin)
            if kind == "rs":
                out = torch.empty((size, HIDDEN), dtype=dtype, device=dev)
                handled = comm.reduce_scatter(out, x)
            elif kind == "ag":
                out = torch.empty((world * size, HIDDEN), dtype=dtype, device=dev)
                handled = comm.all_gather(out, x)
            else:
                comm.forced_algo = algo
                try:
                    handled = comm.should_custom_ar(x)
                    out = comm.custom_all_reduce(x) if handled else None
                finally:
                    comm.forced_algo = None
            outputs.append(out if handled else None)

        for i, ((kind, seed, size, *_), out) in enumerate(zip(ops, outputs)):
            every = [make(kind, seed, size, p) for p in range(world)]
            if kind == "rs":
                mine = slice(rank * size, (rank + 1) * size)
                ref = _ordered_sum([x[mine] for x in every])
            elif kind == "ag":
                ref = torch.cat(every)
            else:
                ref = _ordered_sum(every)
            if out is None or not torch.equal(out, ref):
                mismatches.append(f"batch {batch} op {i} {kind} size {size}")
    _check_all_ranks(mismatches)


FLOOD_BYTES = 256 * 1024 * 1024


@torch.inference_mode()
def test_all_gather_slow_reader() -> None:
    """Back-to-back all-gathers while NCCL floods the link between rank 0 and the last rank.

    Those two ranks then read each other's staged shard slowly, and with it
    every shard, while the other ranks leave each all-gather early: without the
    exit barrier they stage their next shard over the one the slow ranks are
    still reading. Skewing launches, as above, does not show this, because all
    ranks leave the start barrier at about the same time and read at the same
    speed. Needs three or more ranks to show anything.
    """
    comm = _init_comm_once()
    rank, world, dev = comm.rank, comm.world_size, _device()
    nccl = _init_nccl_group_once()
    sender, reader = 0, world - 1
    dtype, rows, calls = torch.float16, 1024, 32
    flood = None
    if rank in (sender, reader):
        flood = torch.empty(FLOOD_BYTES, dtype=torch.uint8, device=dev)

    def start_flood(nbytes: int):
        if rank == sender:
            return dist.isend(flood[:nbytes], dst=reader, group=nccl)
        if rank == reader:
            return dist.irecv(flood[:nbytes], src=sender, group=nccl)
        return None

    def shard(call: int, p: int) -> torch.Tensor:
        return _wide((rows, HIDDEN), dtype, seed=3000 + 10 * call + p)

    shards = [shard(i, rank) for i in range(calls)]
    outs = [
        torch.empty((world * rows, HIDDEN), dtype=dtype, device=dev)
        for _ in range(calls)
    ]
    # run everything once first, so nothing loads or connects on first use
    # while the flood runs: it must still be running when the all-gathers start
    comm.all_gather(outs[0], shards[0])
    torch.cuda._sleep(1000)
    work = start_flood(FLOOD_BYTES)
    if work is not None:
        work.wait()
    torch.cuda.synchronize()
    dist.barrier(group=_init_cpu_group_once())
    work = start_flood(FLOOD_BYTES)
    torch.cuda._sleep(1_000_000)  # the flood's head start, ~0.7 ms
    handled = [comm.all_gather(out, x) for out, x in zip(outs, shards)]
    if work is not None:
        work.wait()
    torch.cuda.synchronize()
    failures = []
    for i, out in enumerate(outs):
        ref = torch.cat([shard(i, p) for p in range(world)])
        if not handled[i] or not torch.equal(out, ref):
            failures.append(f"call {i}")
    _check_all_ranks(failures)


HOG_BYTES = 512 * 1024 * 1024


@torch.inference_mode()
def test_reduce_scatter_slow_reducer() -> None:
    """Reduce-scatters and all-reduces back to back while copies keep the last rank's memory busy.

    The last rank then reads its own workspace slower than the others: it
    reduces its shard from its slots, and copies each pull all-reduce's result
    out after the kernel, while the others leave both early. Without the start
    barrier they would push their part of the next reduce-scatter into its
    workspace before it has read it.
    """
    comm = _init_comm_once()
    rank, world, dev = comm.rank, comm.world_size, _device()
    slow = world - 1
    dtype, calls = torch.float16, 32
    rows = _max_rows(dtype, world)
    side = torch.cuda.Stream()
    hog = None
    if rank == slow:
        hog = torch.empty((2, HOG_BYTES), dtype=torch.uint8, device=dev)

    def start_hog(copies: int) -> None:
        if hog is None:
            return
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(copies):
                hog[1].copy_(hog[0])

    def full(call: int, p: int) -> torch.Tensor:
        return _wide((world * rows, HIDDEN), dtype, seed=4000 + 10 * call + p)

    def run(out: torch.Tensor, x: torch.Tensor):
        handled = comm.reduce_scatter(out, x)
        comm.forced_algo = AllReduceAlgo.TWO_SHOT_PULL
        try:
            return handled, comm.custom_all_reduce(x)
        finally:
            comm.forced_algo = None

    inputs = [full(i, rank) for i in range(calls)]
    outs = [torch.empty((rows, HIDDEN), dtype=dtype, device=dev) for _ in range(calls)]
    # run everything once first, so nothing loads on first use while the copies run
    run(outs[0], inputs[0])
    torch.cuda._sleep(1000)
    start_hog(1)
    torch.cuda.synchronize()
    dist.barrier(group=_init_cpu_group_once())
    start_hog(8)
    torch.cuda._sleep(1_000_000)  # the copies' head start, ~0.7 ms
    results = [run(out, x) for out, x in zip(outs, inputs)]
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    failures = []
    mine = slice(rank * rows, (rank + 1) * rows)
    for i, (out, (handled, reduced)) in enumerate(zip(outs, results)):
        ref = _ordered_sum([full(i, p) for p in range(world)])
        if not handled or not torch.equal(out, ref[mine]):
            failures.append(f"reduce-scatter {i}")
        if not torch.equal(reduced, ref):
            failures.append(f"all-reduce {i}")
    _check_all_ranks(failures)


if __name__ == "__main__":
    multigpu_pytest_main(
        __name__,
        __file__,
        num_gpus=(4,),
        pre_launch_fn=_precompile_kernels,
    )
