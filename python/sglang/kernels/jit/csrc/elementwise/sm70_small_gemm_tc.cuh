// SPDX-License-Identifier: Apache-2.0
// FP16 projections for 5-16 token rows on Volta tensor cores (mma.sync m8n8k4,
// fp32 accumulation). A warp owns eight output features; its four quad pairs
// take interleaved 8-wide K chunks, so one warp load reads 64 contiguous bytes
// of each of its eight weight rows. Rows 8-15 reuse the weight fragment of rows
// 0-7. The summation order of an output depends only on (K, WK): never on the
// row count, the row position or the other rows.
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_fp16.h>

#include <cstdint>
namespace sglang::sm70_small_gemm_tc {

__device__ __forceinline__ uint4 load_stream(const half* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void mma(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// G: groups of eight rows; WN: warps along N; WK: warps along K (fixed-order
// shared-memory reduction); U: 64-wide K steps loaded before their MMAs.
template <int G, int WN, int WK, int U>
__global__ void __launch_bounds__(32 * WN * WK)
    kernel(const half* __restrict__ x, const half* __restrict__ w, half* __restrict__ o, int M, int N, int K) {
  __shared__ float partial[WK][G][8][WN][8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int wn = warp % WN, wk = warp / WN;
  const int quad = (lane >> 2) & 3;
  // The row of A and the column of B this lane feeds (PTX m8n8k4 .row/.col fragments).
  const int idx = (lane & 3) + ((lane >> 4) << 2);
  const int n = (blockIdx.x * WN + wn) * 8 + idx;
  const bool n_ok = n < N;
  const half* wp = w + static_cast<int64_t>(n_ok ? n : 0) * K + quad * 8;
  const half* xp[G];
  bool m_ok[G];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const int m = g * 8 + idx;
    m_ok[g] = m < M;
    xp[g] = x + static_cast<int64_t>(m_ok[g] ? m : 0) * K + quad * 8;
  }
  float acc[G][8] = {};
  const uint4 zero = make_uint4(0, 0, 0, 0);
  const int steps = K / 64;
  for (int s0 = wk; s0 < steps; s0 += WK * U) {
    uint4 wv[U][2], xv[U][G][2];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int s = s0 + u * WK;
      if (s < steps) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          wv[u][h] = n_ok ? load_stream(wp + s * 64 + h * 32) : zero;
#pragma unroll
          for (int g = 0; g < G; ++g)
            xv[u][g][h] = m_ok[g] ? __ldg(reinterpret_cast<const uint4*>(xp[g] + s * 64 + h * 32)) : zero;
        }
      }
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (s0 + u * WK < steps) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
          for (int g = 0; g < G; ++g) {
            mma(acc[g], xv[u][g][h].x, xv[u][g][h].y, wv[u][h].x, wv[u][h].y);
            mma(acc[g], xv[u][g][h].z, xv[u][g][h].w, wv[u][h].z, wv[u][h].w);
          }
        }
      }
    }
  }
  // Quad pairs hold partial sums of the same 8x8 tile over different K chunks.
#pragma unroll
  for (int g = 0; g < G; ++g) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[g][i] += __shfl_xor_sync(0xffffffff, acc[g][i], 4);
      acc[g][i] += __shfl_xor_sync(0xffffffff, acc[g][i], 8);
    }
  }
  if (quad == 0) {
    // PTX m8n8k4 f32 accumulator layout.
    const int r0 = (lane & 1) + ((lane >> 4) << 2), c0 = lane & 2;
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        partial[wk][g][r0 + (i & 2)][wn][c0 + (i & 4) + (i & 1)] = acc[g][i];
    }
  }
  __syncthreads();
  constexpr int kOutputs = G * 8 * WN * 8;
  for (int e = threadIdx.x; e < kOutputs; e += 32 * WN * WK) {
    const int c = e % 8, t = (e / 8) % WN, r = (e / (8 * WN)) % 8, g = e / (64 * WN);
    const int m = g * 8 + r, col = (blockIdx.x * WN + t) * 8 + c;
    if (m < M && col < N) {
      float sum = partial[0][g][r][t][c];
#pragma unroll
      for (int q = 1; q < WK; ++q)
        sum += partial[q][g][r][t][c];
      o[static_cast<int64_t>(m) * N + col] = __float2half_rn(sum);
    }
  }
}

template <int G, int WN, int WK, int U>
void run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView o) {
  static_assert(G == 1 || G == 2);
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto M = SymbolicSize{}, N = SymbolicSize{}, K = SymbolicSize{};
  TensorMatcher({M, K}).with_dtype<half>().with_device(dev).verify(x);
  TensorMatcher({N, K}).with_dtype<half>().with_device(dev).verify(w);
  TensorMatcher({M, N}).with_dtype<half>().with_device(dev).verify(o);
  RuntimeCheck(M.unwrap() > 8 * (G - 1) && M.unwrap() <= 8 * G, "row count does not match the row groups");
  RuntimeCheck(K.unwrap() % 64 == 0, "K must be divisible by 64");
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
      "Input and weight must be 16-byte aligned");
  LaunchKernel((N.unwrap() + 8 * WN - 1) / (8 * WN), 32 * WN * WK, dev.unwrap())(
      kernel<G, WN, WK, U>,
      static_cast<const half*>(x.data_ptr()),
      static_cast<const half*>(w.data_ptr()),
      static_cast<half*>(o.data_ptr()),
      int(M.unwrap()),
      int(N.unwrap()),
      int(K.unwrap()));
}
}  // namespace sglang::sm70_small_gemm_tc
