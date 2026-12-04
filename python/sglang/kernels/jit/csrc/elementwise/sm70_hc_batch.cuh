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
 */
template <typename S, int T, int G, int R, bool Inject = false>
__global__ __launch_bounds__(kDownThreads) void down(
    const half* __restrict__ x,
    const half* __restrict__ w,
    half* __restrict__ o,
    const half* __restrict__ inject = nullptr,
    float* __restrict__ partials = nullptr) {
  constexpr int kWide = S::kWide, kLowRank = S::kLowRank, kVecs = S::kDownVecs;
  static_assert(kLowRank % R == 0);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int m0 = blockIdx.x % G * T, chunk = blockIdx.x / G, row0 = chunk * R;
  if constexpr (Inject) {
    if (chunk >= kLowRank / R) {
      const int branch = chunk - kLowRank / R;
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

template <typename S, int M, typename L = Launch<S, M>>
void down_run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView o) {
  static_assert(M == 1 || M == 2 || M == 4);
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  TensorMatcher({M, S::kWide}).with_dtype<half>().with_device(dev).verify(x);
  TensorMatcher({S::kLowRank, S::kWide}).with_dtype<half>().with_device(dev).verify(w);
  TensorMatcher({M, S::kLowRank}).with_dtype<half>().with_device(dev).verify(o);
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
      "Input and weight must be 16-byte aligned");
  LaunchKernel(Grid<S, M, L>::kDown, kDownThreads, dev.unwrap())(
      down<S, L::kTokensPerCta, Grid<S, M, L>::kGroups, L::kDownRows>,
      static_cast<const half*>(x.data_ptr()),
      static_cast<const half*>(w.data_ptr()),
      static_cast<half*>(o.data_ptr()),
      static_cast<const half*>(nullptr),
      static_cast<float*>(nullptr));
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
}  // namespace sglang::sm70_hc_batch
