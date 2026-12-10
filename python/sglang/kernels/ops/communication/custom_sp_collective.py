"""Reduce-scatter and all-gather of sequence-parallel token rows over the pull plane.

The custom all-reduce's pull plane (``all_reduce.Communicator``) carries these
too, so they interleave with its all-reduces on one stream. The reduce-scatter
sums ranks 0..W-1 in fp32 and rounds once, exactly like the custom all-reduce:
its output is bit-identical to the matching slice of ``custom_all_reduce`` of
the same input, where NCCL's ring rounds after every hop. Kernels and their
protocol: ``csrc/distributed/custom_sp_collective.cuh``.

Coverage: fp16 / bf16 / fp32, contiguous, shard a positive multiple of 16 bytes,
the reduce-scatter's full input and the all-gather's shard within the pull
workspace. Eager only; CUDA only (tested on SM70).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi import Module

    from sglang.kernels.ops.communication.all_reduce import Communicator

_KB = 1024


def reduce_scatter_blocks(shard_bytes: int) -> int:
    """Grid of the reduce-scatter for a shard of ``shard_bytes``.

    Measured on 4x V100-SXM2 over NVLink (fp16): more blocks put more stores in
    flight than the NV1 links drain, and past 48 the time grows again (a 16 MB
    input over 4 ranks: 225 us at 48 blocks, 246 us at 80).
    """
    if shard_bytes <= 512 * _KB:
        return 16
    if shard_bytes <= 1024 * _KB:
        return 32
    return 48


# The all-gather's loads are flat from 32 to 80 blocks; 64 is best from 4 MB up.
ALL_GATHER_BLOCKS = 64


@cache_once
def get_custom_sp_collective_module(dtype: torch.dtype, world_size: int) -> Module:
    args = make_cpp_args(dtype, world_size, is_arch_support_pdl())
    cls = f"CustomSPCollective<{args}>"
    return load_jit(
        "custom_sp_collective",
        *args,
        cuda_files=["distributed/custom_sp_collective.cuh"],
        cuda_wrappers=[
            ("reduce_scatter", f"{cls}::reduce_scatter"),
            ("all_gather", f"{cls}::all_gather"),
        ],
    )


def custom_reduce_scatter(
    comm: Communicator,
    output: torch.Tensor,
    input: torch.Tensor,
    num_blocks: Optional[int] = None,
) -> None:
    """``output`` [rows, ...] = sum over ranks of ``input`` rows [rank * rows, (rank + 1) * rows).

    ``input`` is [W * rows, ...] on every rank. Every rank must pass the same
    shapes and ``num_blocks``.
    """
    if num_blocks is None:
        num_blocks = reduce_scatter_blocks(output.numel() * output.element_size())
    module = get_custom_sp_collective_module(input.dtype, comm.world_size)
    module.reduce_scatter(comm, output, input, num_blocks)


def custom_all_gather(
    comm: Communicator,
    output: torch.Tensor,
    input: torch.Tensor,
    num_blocks: Optional[int] = None,
) -> None:
    """``output`` [W * rows, ...] = every rank's ``input`` [rows, ...], in rank order."""
    if num_blocks is None:
        num_blocks = ALL_GATHER_BLOCKS
    module = get_custom_sp_collective_module(input.dtype, comm.world_size)
    module.all_gather(comm, output, input, num_blocks)
