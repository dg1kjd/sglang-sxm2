"""SP reduce-scatter / all-gather over the pull plane vs NCCL and the custom all-reduce.

Eager calls only (the collectives refuse graph capture), one call per sample
with L2 flushed and the ranks synchronised before it. ``full_MB`` is the
gathered / reduced tensor; each rank's shard is ``full_MB / world_size``.
``custom-ar`` all-reduces the full tensor (2shot_pull), the bit-identical way
to get the reduce-scatter's result without it.

Usage::

    python bench_custom_sp_collective.py --num-gpu 4
"""

from __future__ import annotations

import atexit
import os

import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import multigpu_bench_main
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.communication.all_reduce import AllReduceAlgo
from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=60,
    stage="base-b-kernel-benchmark",
    runner_config="1-gpu-large",
    disabled="requires multi-GPU, self-skips in CI",
)

DTYPE = torch.float16
HIDDEN = 2048
FULL_MB = [1, 4, 8, 16]
PROVIDERS = ["nccl", "custom", "custom-ar"]


@cache_once
def _init_cpu_group() -> dist.ProcessGroup:
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(world_size)), local_rank=local_rank, backend="nccl"
    )
    get_parallel().override_permanently(world_group=coord)
    atexit.register(dist.destroy_process_group)
    torch.cuda.set_stream(torch.cuda.Stream())
    return coord.cpu_group


@cache_once
def _init_nccl_group() -> dist.ProcessGroup:
    _init_cpu_group()
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    return dist.new_group(backend="nccl", device_id=device)


@cache_once
def _init_comm() -> CustomAllReduceV2:
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    comm = CustomAllReduceV2(_init_cpu_group(), device)
    if comm.disabled:
        raise RuntimeError("JIT CustomAllReduceV2 is disabled on this system")
    register_comm_cleanup(comm)
    return comm


@marker.parametrize("full_MB", FULL_MB)
@marker.parametrize("op", ["reduce_scatter", "all_gather"])
@marker.benchmark("provider", PROVIDERS, gate=["custom"])
def benchmark(op: str, full_MB: int, provider: str):
    nccl_group = _init_nccl_group()
    comm = _init_comm()
    world_size = comm.world_size
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    rows = full_MB * 1024 * 1024 // (HIDDEN * DTYPE.itemsize * world_size)
    full = torch.randn(world_size * rows, HIDDEN, dtype=DTYPE, device=device)
    shard = torch.randn(rows, HIDDEN, dtype=DTYPE, device=device)
    if provider == "custom-ar":
        comm.forced_algo = AllReduceAlgo.TWO_SHOT_PULL
        if not comm.should_custom_ar(full):
            marker.skip(f"{full_MB} MB exceeds the pull workspace")
        fn, args = comm.custom_all_reduce, (full,)
    elif op == "reduce_scatter":
        if provider == "nccl":
            fn = lambda o, i: dist.reduce_scatter_tensor(o, i, group=nccl_group)
        else:
            fn = lambda o, i: comm.reduce_scatter(o, i) or marker.skip("not eligible")
        args = (shard, full)
    else:
        if provider == "nccl":
            fn = lambda o, i: dist.all_gather_into_tensor(o, i, group=nccl_group)
        else:
            fn = lambda o, i: comm.all_gather(o, i) or marker.skip("not eligible")
        args = (full, shard)
    try:
        return marker.do_bench(
            fn,
            input_args=args,
            use_cuda_graph=False,
            # a fixed count: one derived from each rank's own first call can
            # differ between ranks and leave a collective without its peers
            estimated_time_ms=None,
            replay_iters=300,
            sync_multigpu_fn=lambda: dist.barrier(nccl_group),
            memory_args=None,
            memory_output=None,
            # what each rank receives over NVLink
            extra_memory_footprint=full.nbytes * (world_size - 1) // world_size,
        )
    finally:
        comm.forced_algo = None


if __name__ == "__main__":
    multigpu_bench_main(
        name=__name__,
        file=__file__,
        num_gpus=[4],
        main_fn=benchmark.run,
    )
