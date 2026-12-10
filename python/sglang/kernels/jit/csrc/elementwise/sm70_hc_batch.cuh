// SPDX-License-Identifier: Apache-2.0
// FP16 hyper-connection projections on Volta for 1, 2 or 4 token rows, at the
// exact shapes of Qwen3.8 Flash Next and Qwen4-35B-A3B. The explicit FP16
// rounding at each projection output is part of the contract.
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_fp16.h>
namespace sglang::sm70_hc_batch {

constexpr int kDownThreads = 256;
constexpr int kUpThreads = 128;

/// \brief One supported projection shape with 4 branches.
template <int Hidden, int LowRank>
struct Shape {
  static constexpr int kHidden = Hidden;
  static constexpr int kWide = 4 * Hidden;
  static constexpr int kLowRank = LowRank;
  // A thread owns this many 8-half vectors of a kWide row (down) or of a
  // kLowRank row within its 8-lane group (up).
  static constexpr int kDownVecs = kWide / (kDownThreads * 8);
  static constexpr int kUpVecs = kLowRank / 64;
  static_assert(kWide == kDownThreads * kDownVecs * 8 && kLowRank == 8 * kUpVecs * 8);
};
using Qwen38 = Shape<2560, 320>;
using Qwen4 = Shape<2048, 256>;

__device__ __forceinline__ int4 load16(const half* p) {
  return *reinterpret_cast<const int4*>(p);
}

__device__ __forceinline__ void to_floats(const int4& raw, float* f) {
  const half* h = reinterpret_cast<const half*>(&raw);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    f[i] = __half2float(h[i]);
}

// acc[t][i] += x[t][j][i] * w[j][i] over j, in order. An FP16 x FP16 product is
// exact in FP32, so the fused multiply-add rounds exactly like multiply-then-add
// and the result does not depend on the compiler's contraction setting.
template <int T, int V>
__device__ __forceinline__ void dot_chains(const float (&xf)[T][V][8], const int4 (&raw)[V], float (&acc)[T][8]) {
#pragma unroll
  for (int j = 0; j < V; ++j) {
    float wf[8];
    to_floats(raw[j], wf);
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        acc[t][i] = fmaf(xf[t][j][i], wf[i], acc[t][i]);
  }
}

// Pulls share `part` of `parts` of the up projection's weight into L2 for the
// up kernel that follows; nothing waits on a prefetch.
template <typename S>
__device__ __forceinline__ void prefetch_up_weight(const half* w_up, int part, int parts) {
  constexpr int kLine = 128;
  const int bytes = S::kWide * S::kLowRank * 2 / parts;
  const char* p = reinterpret_cast<const char*>(w_up) + part * bytes;
  for (int off = threadIdx.x * kLine; off < bytes; off += blockDim.x * kLine)
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p + off));
}

// partials[m, w, c] for T token rows from m0: warp w's share of dot(x[m], inject[c]),
// in hc_combine's order. Needs kDownThreads threads.
template <typename S, int T>
__device__ __forceinline__ void inject_partials(
    const half* __restrict__ x, const half* __restrict__ inject, float* __restrict__ partials, int m0, int branch) {
  constexpr int kWide = S::kWide, kVecs = S::kDownVecs;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  float sum[T] = {};
#pragma unroll
  for (int j = 0; j < kVecs; ++j) {
    const int k = (threadIdx.x + j * kDownThreads) * 8;
    float wf[8];
    to_floats(load16(inject + branch * kWide + k), wf);
#pragma unroll
    for (int t = 0; t < T; ++t) {
      float xf[8];
      to_floats(load16(x + (m0 + t) * kWide + k), xf);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        sum[t] += fmaf(xf[2 * i], wf[2 * i], xf[2 * i + 1] * wf[2 * i + 1]);
    }
  }
#pragma unroll
  for (int t = 0; t < T; ++t) {
#pragma unroll
    for (int d = 16; d > 0; d /= 2)
      sum[t] += __shfl_xor_sync(0xffffffff, sum[t], d);
    if (lane == 0) partials[((m0 + t) * 8 + warp) * 4 + branch] = sum[t];
  }
}

/**
 * \brief Down projection with SiLU: o[m, r] = silu(fp16(dot(x[m], w[r])) / 4).
 *
 * A CTA computes R consecutive outputs for T of the G * T token rows. Thread t
 * owns vectors t, t + 256, ... of the S::kWide axis; it converts its slice of the
 * CTA's token rows to FP32 once and keeps it in registers. With G > 1 a weight
 * row is read by G CTAs, and all but the first read are served by L2: this
 * keeps the registers per thread low enough for two CTAs per SM, which
 * measures faster than one CTA holding all token rows.
 *
 * A dot product is summed as: 8 chains per thread over its vectors, the 8
 * chains in index order, a pairwise tree over the lanes of a warp, then the 8
 * warps in order. That order is fixed; T, G, R and the grid do not change any
 * result.
 *
 * With Inject the grid has 4 * G more CTAs, one per token row group and
 * branch c. Their warps w write the partial dot product of each token row with
 * inject[c] over the warp's slice to partials[m, w, c]; the combine kernel adds
 * the 8 warps in order.
 *
 * \tparam S      Projection shape.
 * \tparam T      Token rows per CTA.
 * \tparam G      Token row groups; the kernel handles G * T token rows.
 * \tparam R      Outputs per CTA; the grid is G * S::kLowRank / R, plus 4 * G with Inject.
 * \tparam Inject Also compute the injection-gate partials.
 * \tparam Prefetch Pull `prefetch`, the up weight, into L2; a separate
 *                  instantiation so shapes that never prefetch keep their code.
 */
template <typename S, int T, int G, int R, bool Inject = false, bool Prefetch = false>
__global__ __launch_bounds__(kDownThreads) void down(
    const half* __restrict__ x,
    const half* __restrict__ w,
    half* __restrict__ o,
    const half* __restrict__ inject = nullptr,
    float* __restrict__ partials = nullptr,
    const half* __restrict__ prefetch = nullptr) {
  constexpr int kWide = S::kWide, kLowRank = S::kLowRank, kVecs = S::kDownVecs;
  static_assert(kLowRank % R == 0);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int m0 = blockIdx.x % G * T, chunk = blockIdx.x / G, row0 = chunk * R;
  if constexpr (Inject) {
    if (chunk >= kLowRank / R) {
      inject_partials<S, T>(x, inject, partials, m0, chunk - kLowRank / R);
      return;
    }
  }
  const half* wp = w + row0 * kWide + threadIdx.x * 8;
  int4 raw[kVecs];
#pragma unroll
  for (int j = 0; j < kVecs; ++j)
    raw[j] = load16(wp + j * kDownThreads * 8);
  float xf[T][kVecs][8];
#pragma unroll
  for (int t = 0; t < T; ++t)
#pragma unroll
    for (int j = 0; j < kVecs; ++j)
      to_floats(load16(x + (m0 + t) * kWide + (threadIdx.x + j * kDownThreads) * 8), xf[t][j]);
  __shared__ float part[R][T][kDownThreads / 32];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float acc[T][8] = {};
    dot_chains<T>(xf, raw, acc);
    if (r + 1 < R) {
#pragma unroll
      for (int j = 0; j < kVecs; ++j)
        raw[j] = load16(wp + (r + 1) * kWide + j * kDownThreads * 8);
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
      float sum = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        sum += acc[t][i];
#pragma unroll
      for (int d = 16; d > 0; d /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, d);
      if (lane == 0) part[r][t][warp] = sum;
    }
  }
  if constexpr (Prefetch) prefetch_up_weight<S>(prefetch, blockIdx.x, G * kLowRank / R);
  __syncthreads();
  if (threadIdx.x < R * T) {
    const int r = threadIdx.x / T, t = threadIdx.x % T;
    float sum = 0;
#pragma unroll
    for (int i = 0; i < kDownThreads / 32; ++i)
      sum += part[r][t][i];
    sum = __half2float(__float2half_rn(sum)) * .25f;
    o[(m0 + t) * kLowRank + row0 + r] = __float2half_rn(sum / (1.f + __expf(-sum)));
  }
}

/**
 * \brief Up projection, gate and branch mean:
 *   o[m, h] = mean over 4 branches b of x[m, b * H + h] * sigmoid(fp16(dot(a[m], w[b * H + h]))), H = S::kHidden.
 *
 * A warp computes H consecutive hidden coordinates for T of the G * T token
 * rows; its four 8-lane groups are the four branches. Lane group member s owns
 * vectors s, s + 8, ... of the S::kLowRank axis and keeps its slice of the CTA's
 * activation rows in FP32 registers. A dot product is summed as: 8 chains per
 * lane over its vectors, the 8 chains in index order, then a pairwise tree
 * over the 8 lanes. The branches are added in index order.
 *
 * \tparam S Projection shape.
 * \tparam T Token rows per CTA.
 * \tparam G Token row groups; the kernel handles G * T token rows.
 * \tparam H Hidden coordinates per warp; the grid is G * S::kHidden / (4 * H).
 */
template <typename S, int T, int G, int H>
__global__ __launch_bounds__(kUpThreads) void up(
    const half* __restrict__ a, const half* __restrict__ x, const half* __restrict__ w, half* __restrict__ o) {
  constexpr int kWide = S::kWide, kLowRank = S::kLowRank, kHidden = S::kHidden, kVecs = S::kUpVecs;
  static_assert(kHidden % (kUpThreads / 32 * H) == 0);
  const int lane = threadIdx.x % 32, sub = lane % 8, branch = lane / 8;
  const int m0 = blockIdx.x % G * T;
  const int h0 = (blockIdx.x / G * (kUpThreads / 32) + threadIdx.x / 32) * H;
  const half* wrow = w + (branch * kHidden + h0) * kLowRank + sub * 8;
  int4 raw[kVecs];
#pragma unroll
  for (int j = 0; j < kVecs; ++j)
    raw[j] = load16(wrow + j * 64);
  float af[T][kVecs][8];
#pragma unroll
  for (int t = 0; t < T; ++t)
#pragma unroll
    for (int j = 0; j < kVecs; ++j)
      to_floats(load16(a + (m0 + t) * kLowRank + (sub + j * 8) * 8), af[t][j]);
#pragma unroll
  for (int q = 0; q < H; ++q) {
    const int h = h0 + q, row = branch * kHidden + h;
    half xh[T];
#pragma unroll
    for (int t = 0; t < T; ++t)
      xh[t] = x[(m0 + t) * kWide + row];
    float acc[T][8] = {};
    dot_chains<T>(af, raw, acc);
    if (q + 1 < H) {
#pragma unroll
      for (int j = 0; j < kVecs; ++j)
        raw[j] = load16(wrow + (q + 1) * kLowRank + j * 64);
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
      float v = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        v += acc[t][i];
#pragma unroll
      for (int d = 4; d > 0; d /= 2)
        v += __shfl_down_sync(0xffffffff, v, d, 8);
      v = __half2float(__float2half_rn(v));
      v = __half2float(xh[t]) / (1.f + __expf(-v));
      float b1 = __shfl_sync(0xffffffff, v, 8), b2 = __shfl_sync(0xffffffff, v, 16),
            b3 = __shfl_sync(0xffffffff, v, 24);
      if (lane == 0) o[(m0 + t) * kHidden + h] = __float2half_rn((((v + b1) + b2) + b3) * .25f);
    }
  }
}

// Launch shapes per projection shape and token row count M, measured on V100
// under CUDA-graph replay with different weights on every call; re-tune when
// the kernels change. The results do not depend on them. Tuned for Qwen3.8;
// Qwen4 at M = 1 measured within 0.3 us of its best, M = 2 and 4 not swept.
template <typename S, int M>
struct Launch {
  static constexpr int kTokensPerCta = M == 4 ? 2 : 1;
  static constexpr int kDownRows = M == 1 ? 2 : 4;
  static constexpr int kUpCoords = M == 1 ? 2 : 4;
};

template <typename S, int M, typename L = Launch<S, M>>
struct Grid {
  static constexpr int kGroups = M / L::kTokensPerCta;
  static constexpr int kDown = kGroups * (S::kLowRank / L::kDownRows);
  static constexpr int kUp = kGroups * (S::kHidden / (kUpThreads / 32 * L::kUpCoords));
};

template <typename S>
const half* up_weight_or_null(const tvm::ffi::Optional<tvm::ffi::TensorView>& w_up, host::SymbolicDevice& dev) {
  using namespace host;
  if (!w_up.has_value()) return nullptr;
  TensorMatcher({S::kWide, S::kLowRank}).with_dtype<half>().with_device(dev).verify(w_up.value());
  return static_cast<const half*>(w_up.value().data_ptr());
}

template <typename S, int M, typename L = Launch<S, M>>
void down_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView o,
    tvm::ffi::Optional<tvm::ffi::TensorView> prefetch) {
  static_assert(M == 1 || M == 2 || M == 4);
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  TensorMatcher({M, S::kWide}).with_dtype<half>().with_device(dev).verify(x);
  TensorMatcher({S::kLowRank, S::kWide}).with_dtype<half>().with_device(dev).verify(w);
  TensorMatcher({M, S::kLowRank}).with_dtype<half>().with_device(dev).verify(o);
  const half* prefetch_ptr = up_weight_or_null<S>(prefetch, dev);
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
      "Input and weight must be 16-byte aligned");
  constexpr int T = L::kTokensPerCta, G = Grid<S, M, L>::kGroups, R = L::kDownRows;
  LaunchKernel(Grid<S, M, L>::kDown, kDownThreads, dev.unwrap())(
      prefetch_ptr ? down<S, T, G, R, false, true> : down<S, T, G, R>,
      static_cast<const half*>(x.data_ptr()),
      static_cast<const half*>(w.data_ptr()),
      static_cast<half*>(o.data_ptr()),
      static_cast<const half*>(nullptr),
      static_cast<float*>(nullptr),
      prefetch_ptr);
}
template <typename S, int M, typename L = Launch<S, M>>
void up_run(tvm::ffi::TensorView a, tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView o) {
  static_assert(M == 1 || M == 2 || M == 4);
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  TensorMatcher({M, S::kLowRank}).with_dtype<half>().with_device(dev).verify(a);
  TensorMatcher({M, S::kWide}).with_dtype<half>().with_device(dev).verify(x);
  TensorMatcher({S::kWide, S::kLowRank}).with_dtype<half>().with_device(dev).verify(w);
  TensorMatcher({M, S::kHidden}).with_dtype<half>().with_device(dev).verify(o);
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
      "Activation and weight must be 16-byte aligned");
  LaunchKernel(Grid<S, M, L>::kUp, kUpThreads, dev.unwrap())(
      up<S, L::kTokensPerCta, Grid<S, M, L>::kGroups, L::kUpCoords>,
      static_cast<const half*>(a.data_ptr()),
      static_cast<const half*>(x.data_ptr()),
      static_cast<const half*>(w.data_ptr()),
      static_cast<half*>(o.data_ptr()));
}

// ---- Tensor-core projections for 8, 12 and 16 token rows ----
//
// Volta's mma.m8n8k4 runs one 8x8x4 product per quad pair (lanes 4q..4q+3 and
// 16+4q..16+4q+3). Lane `idx = (lane & 3) + 4 * (lane >> 4)` of a quad pair
// holds A row idx and B column idx, four halves each; accumulator element i is
// at row (lane & 1) + (i & 2) + 4 * (lane >> 4), column (i & 4) + (lane & 2) + (i & 1).
// Token rows are the M axis, in blocks of 8; rows past the count are zeros.
// The four quad pairs of a warp take interleaved 8-half chunks of K and are
// added as (q0 + q1) + (q2 + q3). Each output depends only on its own token
// row, and the summation order is fixed: no result depends on the other rows,
// the row count or the scheduling.

__device__ __forceinline__ void mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// d += a * b over the 8 halves of one chunk, as two k = 4 steps.
__device__ __forceinline__ void mma_chunk(float (&d)[8], const int4& a, const int4& b) {
  mma884(d, a.x, a.y, b.x, b.y);
  mma884(d, a.z, a.w, b.z, b.w);
}

__device__ __forceinline__ void sum_quad_pairs(float (&d)[8]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    d[i] += __shfl_xor_sync(0xffffffff, d[i], 4);
    d[i] += __shfl_xor_sync(0xffffffff, d[i], 8);
  }
}

template <int M>
struct MmaRows {
  static_assert(M == 8 || M == 12 || M == 16);
  static constexpr int kBlocks = (M + 7) / 8;
};

// Down: a CTA computes kOutputs outputs over one of kSlices K slices; its 8
// warps split the slice. A CTA's warp tiles are added in warp order, and the
// last CTA of an output group to finish adds the slices in slice order. The
// last CTA is found with a wrapping ticket per group, so a launch leaves the
// tickets as it found them. Launch shape measured on V100 under CUDA-graph
// replay with different weights on every call.
template <typename S>
struct DownMma {
  static constexpr int kSlices = 8;
  static constexpr int kOutputs = 16;
  static constexpr int kBlocksN = kOutputs / 8;
  static constexpr int kGroups = S::kLowRank / kOutputs;
  static constexpr int kSliceK = S::kWide / kSlices;
  static constexpr int kWarpK = kSliceK / (kDownThreads / 32);
  static constexpr int kChunks = kWarpK / 32;
  // Token rows per gate CTA.
  static constexpr int kInjectRows = 4;
  static_assert(S::kLowRank % kOutputs == 0 && kWarpK % 32 == 0 && kChunks > 0);
};

/**
 * \brief Down projection with SiLU on tensor cores, o[m, r] = silu(fp16(dot(x[m], w[r])) / 4),
 *        for M = 8, 12 or 16 token rows.
 *
 * With Inject the first M CTAs, one per branch and group of kInjectRows token
 * rows, compute the gate partials with `down`'s code, in hc_combine's order.
 *
 * \tparam S      Projection shape.
 * \tparam M      Token rows.
 * \tparam Inject Also compute the injection-gate partials.
 * \param slice_sums [kSlices, M, kLowRank] FP32 scratch.
 * \param tickets    kGroups counters, zero before the first launch.
 * \param prefetch   Null, or [kWide, kLowRank] FP16 to pull into L2: the up projection's
 *                   weight, read right after this kernel.
 */
template <typename S, int M, bool Inject>
__global__ __launch_bounds__(kDownThreads) void down_mma(
    const half* __restrict__ x,
    const half* __restrict__ w,
    half* __restrict__ o,
    float* __restrict__ slice_sums,
    unsigned* __restrict__ tickets,
    const half* __restrict__ inject,
    float* __restrict__ partials,
    const half* __restrict__ prefetch) {
  using D = DownMma<S>;
  constexpr int kWide = S::kWide, kLowRank = S::kLowRank, kBlocksM = MmaRows<M>::kBlocks;
  constexpr int kWarps = kDownThreads / 32;
  int cta = blockIdx.x;
  if constexpr (Inject) {
    constexpr int kInjectCtas = 4 * (M / D::kInjectRows);
    if (cta < kInjectCtas) {
      inject_partials<S, D::kInjectRows>(x, inject, partials, cta / 4 * D::kInjectRows, cta % 4);
      return;
    }
    cta -= kInjectCtas;
  }
  const int group = cta / D::kSlices, slice = cta % D::kSlices;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int quad = lane >> 2 & 3, idx = (lane & 3) + 4 * (lane >> 4);
  const int n0 = group * D::kOutputs;
  // Chunk c of this lane starts at k0 + 32 * c.
  const int k0 = slice * D::kSliceK + warp * D::kWarpK + quad * 8;

  int4 b[D::kBlocksN][D::kChunks];
#pragma unroll
  for (int nb = 0; nb < D::kBlocksN; ++nb)
#pragma unroll
    for (int c = 0; c < D::kChunks; ++c)
      b[nb][c] = load16(w + (n0 + nb * 8 + idx) * kWide + k0 + c * 32);
  int4 a[kBlocksM][D::kChunks];
#pragma unroll
  for (int mb = 0; mb < kBlocksM; ++mb)
#pragma unroll
    for (int c = 0; c < D::kChunks; ++c)
      a[mb][c] = mb * 8 + idx < M ? load16(x + (mb * 8 + idx) * kWide + k0 + c * 32) : make_int4(0, 0, 0, 0);

  float acc[kBlocksM][D::kBlocksN][8] = {};
#pragma unroll
  for (int c = 0; c < D::kChunks; ++c)
#pragma unroll
    for (int mb = 0; mb < kBlocksM; ++mb)
#pragma unroll
      for (int nb = 0; nb < D::kBlocksN; ++nb)
        mma_chunk(acc[mb][nb], a[mb][c], b[nb][c]);

  __shared__ float tile[kWarps][kBlocksM * 8][D::kOutputs];
#pragma unroll
  for (int mb = 0; mb < kBlocksM; ++mb)
#pragma unroll
    for (int nb = 0; nb < D::kBlocksN; ++nb) {
      sum_quad_pairs(acc[mb][nb]);
    // Every quad pair now holds the warp's tile; quad pair q stores elements 2q and 2q + 1.
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (i / 2 == quad)
          tile[warp][mb * 8 + (lane & 1) + (i & 2) + 4 * (lane >> 4)][nb * 8 + (i & 4) + (lane & 2) + (i & 1)] =
              acc[mb][nb][i];
    }
  __syncthreads();
  for (int t = threadIdx.x; t < M * D::kOutputs; t += kDownThreads) {
    const int m = t / D::kOutputs, n = t % D::kOutputs;
    float sum = tile[0][m][n];
#pragma unroll
    for (int i = 1; i < kWarps; ++i)
      sum += tile[i][m][n];
    slice_sums[(slice * M + m) * kLowRank + n0 + n] = sum;
  }
  // After this CTA's own loads have landed, so the weight stream keeps the
  // bandwidth. Measured best here on V100.
  if (prefetch != nullptr) prefetch_up_weight<S>(prefetch, cta, D::kGroups * D::kSlices);
  __threadfence();
  __syncthreads();
  __shared__ bool last;
  if (threadIdx.x == 0) last = atomicInc(tickets + group, D::kSlices - 1) == D::kSlices - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int t = threadIdx.x; t < M * D::kOutputs; t += kDownThreads) {
    const int m = t / D::kOutputs, n = t % D::kOutputs;
    float sum = __ldcg(slice_sums + m * kLowRank + n0 + n);
#pragma unroll
    for (int s = 1; s < D::kSlices; ++s)
      sum += __ldcg(slice_sums + (s * M + m) * kLowRank + n0 + n);
    sum = __half2float(__float2half_rn(sum)) * .25f;
    o[m * kLowRank + n0 + n] = __float2half_rn(sum / (1.f + __expf(-sum)));
  }
}

template <typename S>
struct UpMma {
  static constexpr int kThreads = 128;
  // Weight-row blocks per warp; a block is 2 hidden coordinates x 4 branches.
  static constexpr int kBlocksN = 2;
  // 8-half chunks per lane of a weight row.
  static constexpr int kChunks = S::kLowRank / 32;
  static constexpr int kCoords = kThreads / 32 * kBlocksN * 2;
  static constexpr int kCtas = S::kHidden / kCoords;
  static_assert(S::kLowRank % 32 == 0 && S::kHidden % kCoords == 0);
};

/**
 * \brief Up projection, gate and branch mean on tensor cores for M = 8, 12 or 16 token rows:
 *   o[m, h] = mean over 4 branches b of x[m, b * H + h] * sigmoid(fp16(dot(a[m], w[b * H + h]))), H = S::kHidden.
 *
 * Weight-row block j holds hidden coordinates 2j and 2j + 1; its B column n
 * is weight row (n % 4) * H + 2j + n / 4. The activation rows are staged in
 * shared memory once per CTA. The branches are added in index order.
 */
template <typename S, int M>
__global__ __launch_bounds__(UpMma<S>::kThreads) void up_mma(
    const half* __restrict__ a, const half* __restrict__ x, const half* __restrict__ w, half* __restrict__ o) {
  using U = UpMma<S>;
  constexpr int kWide = S::kWide, kLowRank = S::kLowRank, kHidden = S::kHidden;
  constexpr int kChunks = U::kChunks, kBlocksM = MmaRows<M>::kBlocks, kRowVecs = kLowRank / 8;
  const int lane = threadIdx.x % 32, quad = lane >> 2 & 3, idx = (lane & 3) + 4 * (lane >> 4);
  const int j0 = (blockIdx.x * (U::kThreads / 32) + threadIdx.x / 32) * U::kBlocksN;

  int4 b[U::kBlocksN][kChunks];
#pragma unroll
  for (int nb = 0; nb < U::kBlocksN; ++nb)
#pragma unroll
    for (int c = 0; c < kChunks; ++c)
      b[nb][c] = load16(w + ((idx & 3) * kHidden + 2 * (j0 + nb) + idx / 4) * kLowRank + quad * 8 + c * 32);

  // One vector of padding per row keeps a quad pair's eight rows in distinct banks.
  __shared__ int4 a_s[kBlocksM * 8][kRowVecs + 1];
  for (int v = threadIdx.x; v < kBlocksM * 8 * kRowVecs; v += U::kThreads) {
    const int m = v / kRowVecs, c = v % kRowVecs;
    a_s[m][c] = m < M ? load16(a + m * kLowRank + c * 8) : make_int4(0, 0, 0, 0);
  }

  // After the quad pair sum, quad pair q finishes elements 2q and 2q + 1: token
  // row `row` of each block, coordinate 2j + q / 2, branches (lane & 2) and (lane & 2) + 1.
  const int row = (lane & 1) + 2 * (quad & 1) + 4 * (lane >> 4), branch = lane & 2;
  half xh[kBlocksM][U::kBlocksN][2];
#pragma unroll
  for (int mb = 0; mb < kBlocksM; ++mb)
#pragma unroll
    for (int nb = 0; nb < U::kBlocksN; ++nb)
#pragma unroll
      for (int e = 0; e < 2; ++e)
        xh[mb][nb][e] = mb * 8 + row < M ? x[(mb * 8 + row) * kWide + (branch + e) * kHidden + 2 * (j0 + nb) + quad / 2]
                                         : __float2half_rn(0.f);
  __syncthreads();

  float acc[kBlocksM][U::kBlocksN][8] = {};
#pragma unroll
  for (int c = 0; c < kChunks; ++c)
#pragma unroll
    for (int mb = 0; mb < kBlocksM; ++mb) {
      const int4 av = a_s[mb * 8 + idx][quad + 4 * c];
#pragma unroll
      for (int nb = 0; nb < U::kBlocksN; ++nb)
        mma_chunk(acc[mb][nb], av, b[nb][c]);
    }

#pragma unroll
  for (int mb = 0; mb < kBlocksM; ++mb)
#pragma unroll
    for (int nb = 0; nb < U::kBlocksN; ++nb) {
      sum_quad_pairs(acc[mb][nb]);
      float g[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float v = acc[mb][nb][e];
#pragma unroll
        for (int q = 1; q < 4; ++q)
          v = quad == q ? acc[mb][nb][2 * q + e] : v;
        v = __half2float(__float2half_rn(v));
        g[e] = __half2float(xh[mb][nb][e]) / (1.f + __expf(-v));
      }
      // Lane ^ 2 holds branches 2 and 3 of the same row and coordinate.
      const float g2 = __shfl_xor_sync(0xffffffff, g[0], 2), g3 = __shfl_xor_sync(0xffffffff, g[1], 2);
      if (branch == 0 && mb * 8 + row < M)
        o[(mb * 8 + row) * kHidden + 2 * (j0 + nb) + quad / 2] = __float2half_rn((((g[0] + g[1]) + g2) + g3) * .25f);
    }
}

template <typename S, int M>
const half* check_down_mma_scratch(
    tvm::ffi::TensorView slice_sums,
    tvm::ffi::TensorView tickets,
    const tvm::ffi::Optional<tvm::ffi::TensorView>& prefetch,
    host::SymbolicDevice& dev) {
  using namespace host;
  TensorMatcher({DownMma<S>::kSlices, M, S::kLowRank}).with_dtype<float>().with_device(dev).verify(slice_sums);
  TensorMatcher({DownMma<S>::kGroups}).with_dtype<int32_t>().with_device(dev).verify(tickets);
  return up_weight_or_null<S>(prefetch, dev);
}

template <typename S, int M>
void down_mma_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView o,
    tvm::ffi::TensorView slice_sums,
    tvm::ffi::TensorView tickets,
    tvm::ffi::Optional<tvm::ffi::TensorView> prefetch) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  TensorMatcher({M, S::kWide}).with_dtype<half>().with_device(dev).verify(x);
  TensorMatcher({S::kLowRank, S::kWide}).with_dtype<half>().with_device(dev).verify(w);
  TensorMatcher({M, S::kLowRank}).with_dtype<half>().with_device(dev).verify(o);
  const half* prefetch_ptr = check_down_mma_scratch<S, M>(slice_sums, tickets, prefetch, dev);
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
      "Input and weight must be 16-byte aligned");
  LaunchKernel(DownMma<S>::kGroups * DownMma<S>::kSlices, kDownThreads, dev.unwrap())(
      down_mma<S, M, false>,
      static_cast<const half*>(x.data_ptr()),
      static_cast<const half*>(w.data_ptr()),
      static_cast<half*>(o.data_ptr()),
      static_cast<float*>(slice_sums.data_ptr()),
      static_cast<unsigned*>(tickets.data_ptr()),
      static_cast<const half*>(nullptr),
      static_cast<float*>(nullptr),
      prefetch_ptr);
}

template <typename S, int M>
void up_mma_run(tvm::ffi::TensorView a, tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView o) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  TensorMatcher({M, S::kLowRank}).with_dtype<half>().with_device(dev).verify(a);
  TensorMatcher({M, S::kWide}).with_dtype<half>().with_device(dev).verify(x);
  TensorMatcher({S::kWide, S::kLowRank}).with_dtype<half>().with_device(dev).verify(w);
  TensorMatcher({M, S::kHidden}).with_dtype<half>().with_device(dev).verify(o);
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
      "Activation and weight must be 16-byte aligned");
  LaunchKernel(UpMma<S>::kCtas, UpMma<S>::kThreads, dev.unwrap())(
      up_mma<S, M>,
      static_cast<const half*>(a.data_ptr()),
      static_cast<const half*>(x.data_ptr()),
      static_cast<const half*>(w.data_ptr()),
      static_cast<half*>(o.data_ptr()));
}
}  // namespace sglang::sm70_hc_batch
