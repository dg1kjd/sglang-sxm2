// Reduce-scatter and all-gather of sequence-parallel token rows over the
// custom all-reduce's pull plane (custom_all_reduce.cuh), for GPUs without
// multicast. The reduce-scatter sums ranks 0..W-1 in fp32 with the same
// `reduce_vec` the all-reduce uses and rounds once, so its output equals the
// matching slice of a custom all-reduce of the same input bit for bit.
//
// Both kernels exchange data through the plane's workspaces and barrier on its
// per-block semaphores, so they interleave with the all-reduce on one stream.
// A block's barrier orders only that block's accesses: every rank runs the
// same grid, and block k handles the same vectors on every rank, so what
// block k writes before a barrier is exactly what block k on the peers reads
// after it.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

namespace custom_sp_collective {

using device::distributed::PullWorkSpace;

inline constexpr uint32_t kBlockSize = 256;

template <uint32_t kWorldSize>
struct Params {
  const void* __restrict__ input;
  void* __restrict__ output;
  uint32_t shard_vecs;  // 16-byte vectors in one rank's shard
  uint32_t rank;
  PullWorkSpace<kWorldSize> ws;
};

template <typename T>
using vec_t = device::AlignedVector<packed_t<T>, 16 / (sizeof(T) * 2)>;

/**
 * Push reduce-scatter: output[rows] = sum over ranks p of p's input rows
 * [r * rows, (r + 1) * rows), where r is this rank.
 *
 * Each rank stores its partial of peer p's shard into slot r of p's workspace
 * ([W][shard] per rank), then reduces its own shard from its slots and its own
 * input. Pushing skips the staging copy a pull needs, and NVLink stores
 * outrun loads (~10% on V100).
 *
 * Barriers: the first (relaxed) lets no rank store into a workspace its owner
 * may still be reading for an earlier kernel or copy; the second publishes the
 * stores. No exit barrier: peers write my workspace only before the second and
 * never read it, so nothing of theirs is in flight once this grid completes.
 */
template <typename T, uint32_t kWorldSize, bool kUsePDL>
__global__
__launch_bounds__(kBlockSize, 1) void reduce_scatter_kernel(const __grid_constant__ Params<kWorldSize> params) {
  using namespace device;
  using V = vec_t<T>;
  const auto r = params.rank;
  const auto n = params.shard_vecs;
  const auto input = static_cast<const V*>(params.input);
  const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
  const auto step = gridDim.x * blockDim.x;
  // Uniform pointer tables: slot r of every peer to store into, and every
  // rank's contribution to my shard in rank order (mine stays in my input).
  V* dst[kWorldSize];
  const V* src[kWorldSize];
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    dst[i] = reinterpret_cast<V*>(params.ws.workspaces[i]) + r * n;
    src[i] = i == r ? input + r * n : reinterpret_cast<const V*>(params.ws.workspaces[r]) + i * n;
  }
  PDLWaitPrimary<kUsePDL>();
  const auto barrier = distributed::Barrier<kWorldSize>{params.ws.semaphores.data(), r};
  barrier.arrive_relaxed();
  __syncthreads();

  for (auto vid = tid; vid < n; vid += step) {
#pragma unroll
    for (uint32_t p = 0; p < kWorldSize; ++p) {
      if (p == r) continue;
      V v;
      v.load(input, p * n + vid);
      v.store(dst[p], vid);
    }
  }

  __syncthreads();
  // Must stay release/acquire (MEMBAR.SYS before the arrival, CCTL.IVALL after
  // the take on sm_70). No test on V100 fails when it is made relaxed.
  barrier.arrive_rel_acq();
  __syncthreads();

  for (auto vid = tid; vid < n; vid += step) {
    V v[kWorldSize];
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      v[i].load(src[i], vid);
    }
    reduce_vec(v).store(params.output, vid);
  }
  PDLTriggerSecondary<kUsePDL>();
}

/**
 * Pull all-gather: output[W * rows] = every rank's input rows, in rank order.
 *
 * Each rank stages its shard at the start of its workspace, then loads the
 * peers' shards from theirs. The workspace holds one shard, where a push
 * would need W.
 *
 * Barriers: the first (release/acquire) publishes the staged shards; the exit
 * barrier keeps every rank's workspace intact until all peers have read it.
 */
template <typename T, uint32_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(kBlockSize, 1) void all_gather_kernel(const __grid_constant__ Params<kWorldSize> params) {
  using namespace device;
  using V = vec_t<T>;
  const auto r = params.rank;
  const auto n = params.shard_vecs;
  const auto input = static_cast<const V*>(params.input);
  const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
  const auto step = gridDim.x * blockDim.x;
  const V* src[kWorldSize];
  V* dst[kWorldSize];
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    src[i] = i == r ? input : reinterpret_cast<const V*>(params.ws.workspaces[i]);
    dst[i] = static_cast<V*>(params.output) + i * n;
  }
  const auto local_ws = reinterpret_cast<V*>(params.ws.workspaces[r]);
  PDLWaitPrimary<kUsePDL>();
  const auto barrier = distributed::Barrier<kWorldSize>{params.ws.semaphores.data(), r};

  for (auto vid = tid; vid < n; vid += step) {
    V v;
    v.load(input, vid);
    v.store(local_ws, vid);
  }

  __syncthreads();
  // Must stay release/acquire, as in the reduce-scatter: no test on V100
  // fails when it is made relaxed.
  barrier.arrive_rel_acq();
  __syncthreads();

  for (auto vid = tid; vid < n; vid += step) {
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      V v;
      v.load(src[i], vid);
      v.store(dst[i], vid);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  barrier.arrive_relaxed();
}

}  // namespace custom_sp_collective

/**
 * \brief Host entry points of the SP collectives over a communicator's pull plane.
 *
 * Coverage: any dtype `reduce_vec` sums (fp16, bf16, fp32), any world size the
 * plane holds, contiguous tensors whose shard is a positive multiple of 16 bytes,
 * 16-byte aligned. The reduce-scatter stages W shards in the pull workspace, the
 * all-gather one. Eager only: the plane's staging workspace is not graph-safe.
 */
template <typename T, uint32_t kWorldSize, bool kUsePDL>
struct CustomSPCollective {
  using TensorView = tvm::ffi::TensorView;
  using CommunicatorRef = host::distributed::CommunicatorRef;
  using Params = custom_sp_collective::Params<kWorldSize>;

  /// output [rows, ...] = sum over ranks of input rows [rank * rows, (rank + 1) * rows).
  static void reduce_scatter(CommunicatorRef comm, TensorView output, TensorView input, int64_t num_blocks) {
    const auto shard_bytes = check(*comm.get(), output, input, "reduce_scatter");
    launch(
        *comm.get(),
        custom_sp_collective::reduce_scatter_kernel<T, kWorldSize, kUsePDL>,
        output,
        input,
        shard_bytes,
        kWorldSize * shard_bytes,
        num_blocks);
  }

  /// output [W * rows, ...] = every rank's input [rows, ...], in rank order.
  static void all_gather(CommunicatorRef comm, TensorView output, TensorView input, int64_t num_blocks) {
    const auto shard_bytes = check(*comm.get(), input, output, "all_gather");
    launch(
        *comm.get(),
        custom_sp_collective::all_gather_kernel<T, kWorldSize, kUsePDL>,
        output,
        input,
        shard_bytes,
        shard_bytes,
        num_blocks);
  }

 private:
  /// Checks a shard / full-tensor pair and returns the shard's bytes.
  static int64_t
  check(const host::distributed::CommunicatorObj& comm, TensorView shard, TensorView full, const char* name) {
    using namespace host;
    CHECK_HOST(comm.get_world_size() == kWorldSize) << name << ": world size " << comm.get_world_size();
    CHECK_HOST(shard.IsContiguous() && full.IsContiguous()) << name << ": tensors must be contiguous";
    CHECK_HOST(is_type<T>(shard.dtype()) && is_type<T>(full.dtype())) << name << ": dtype mismatch";
    CHECK_HOST(shard.device().device_type == kDLGPU && full.device().device_type == kDLGPU) << name;
    CHECK_HOST(shard.device().device_id == full.device().device_id) << name << ": tensors on different devices";
    CHECK_HOST(full.numel() == kWorldSize * shard.numel())
        << name << ": " << full.numel() << " elements is not " << kWorldSize << " x " << shard.numel();
    const auto shard_bytes = shard.numel() * static_cast<int64_t>(sizeof(T));
    CHECK_HOST(shard_bytes > 0 && shard_bytes % 16 == 0) << name << ": shard of " << shard_bytes << " bytes";
    CHECK_HOST(reinterpret_cast<uintptr_t>(shard.data_ptr()) % 16 == 0) << name << ": misaligned shard";
    CHECK_HOST(reinterpret_cast<uintptr_t>(full.data_ptr()) % 16 == 0) << name << ": misaligned full tensor";
    return shard_bytes;
  }

  template <typename Kernel>
  static void launch(
      const host::distributed::CommunicatorObj& comm,
      Kernel kernel,
      TensorView output,
      TensorView input,
      int64_t shard_bytes,
      int64_t ws_bytes,
      int64_t num_blocks) {
    using namespace host;
    const auto& pull = comm.get_pull_obj();
    const auto shard_vecs = static_cast<uint32_t>(shard_bytes / 16);
    const auto params = Params{
        .input = input.data_ptr(),
        .output = output.data_ptr(),
        .shard_vecs = shard_vecs,
        .rank = pull.rank,
        .ws = pull.get_workspace<kWorldSize>(ws_bytes),  // checks the capacity
    };
    // Every rank must launch the same grid (see the header comment); it is a
    // function of the shape and the plane only.
    const auto blocks = std::min<int64_t>(
        {num_blocks,
         static_cast<int64_t>(comm.get_pull_blocks()),
         static_cast<int64_t>(div_ceil(shard_vecs, custom_sp_collective::kBlockSize))});
    CHECK_HOST(blocks > 0) << "num_blocks " << num_blocks;
    LaunchKernel(static_cast<uint32_t>(blocks), custom_sp_collective::kBlockSize, input.device())
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
