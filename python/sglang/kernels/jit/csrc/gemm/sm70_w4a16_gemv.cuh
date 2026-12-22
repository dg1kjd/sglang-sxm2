// SPDX-License-Identifier: Apache-2.0
// SM70 small-M W4A16 linear on TurboMind's packed uint4 weights (compressed-tensors int4,
// symmetric, group 128, converted at load time by `uint4_prepare`; see
// srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16_sm70.py):
//
//   y[M, N] = x[M, K] @ W^T,   W[n, k] = (q[n, k] - 8) * s[k / 128, n],   1 <= M <= 8 * kTiles.
//
// Weight words (int32) are laid out [N/32][K/8][32]: word (t, r, c) holds K = 8r..8r+7 of
// column 32t + c, K offset 2j in nibble j and 2j + 1 in nibble j + 4 (TurboMind's SM70 order,
// the one its awq_sm70_dequantize_kernel reads). Scales are int32 [K/128][N] = half2(s, -8s);
// only s is read.
//
// Volta mma.m8n8k4 (f16 in, f32 accumulate) with x as A and W as B. A CTA owns 8 * kCols
// adjacent columns and all of K; its warps take steps of 4 K8 rows round robin. In a step,
// quad pair q handles K8 row 4 * step + q and its lane b (0..7) loads kCols adjacent words
// (columns b * kCols + j), so a warp load is 4 row segments of 32 * kCols contiguous bytes.
// Each word gives 2 mma B operands (K offsets 0..3 and 4..7) per x tile. (q - 8) * s is exact
// in fp16 when s is a normal fp16 with at most 8 significant bits (bf16 checkpoint scales; a few
// bf16 scales below the fp16 normal range round when converted).
// Summation order: per lane in K order, quad pairs as (q0 + q1) + (q2 + q3), warps in index
// order, one rounding to fp16. It depends on (kCols, warps) only, never on M or kUnroll; the
// dispatcher's configs change warps between M buckets, so results are batch-invariant only
// within one bucket.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang::sm70_w4a16 {

inline constexpr int32_t kTileN = 32;  // TurboMind column tile
inline constexpr int32_t kRowK = 8;    // K values per word
inline constexpr int32_t kGroupK = 128;
inline constexpr int32_t kRowsPerGroup = kGroupK / kRowK;
inline constexpr int32_t kRowsPerStep = 4;  // one K8 row per quad pair
inline constexpr int32_t kMaxWarps = 16;
inline constexpr int32_t kMaxTiles = 4;

static_assert(kRowsPerGroup % kRowsPerStep == 0, "a step must not cross a scale group");

SGL_DEVICE void mma884(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Nibbles j and j + 4 of `word >> 4j` (K offsets 2j, 2j + 1) -> half2 (q - 8) * s, exact.
SGL_DEVICE uint32_t dequant_pair(uint32_t shifted, uint32_t s2) {
  uint32_t h;
  // (shifted & 0x000F000F) | 0x64006400: each half is 1024 + q.
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(shifted), "r"(0x000F000Fu), "r"(0x64006400u));
  uint32_t d;
  asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(h), "r"(0x64086408u));  // - 1032
  uint32_t out;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(d), "r"(s2));
  return out;
}

template <int kCols>
SGL_DEVICE void load_words(uint32_t (&v)[kCols], const int32_t* p) {
  if constexpr (kCols == 4) {
    const uint4 t = __ldcs(reinterpret_cast<const uint4*>(p));
    v[0] = t.x;
    v[1] = t.y;
    v[2] = t.z;
    v[3] = t.w;
  } else if constexpr (kCols == 2) {
    const uint2 t = __ldcs(reinterpret_cast<const uint2*>(p));
    v[0] = t.x;
    v[1] = t.y;
  } else {
    static_assert(kCols == 1);
    v[0] = __ldcs(reinterpret_cast<const unsigned int*>(p));
  }
}

template <int kCols>
SGL_DEVICE void load_scales(uint32_t (&v)[kCols], const int32_t* p) {
  if constexpr (kCols == 4) {
    const uint4 t = __ldg(reinterpret_cast<const uint4*>(p));
    v[0] = t.x;
    v[1] = t.y;
    v[2] = t.z;
    v[3] = t.w;
  } else if constexpr (kCols == 2) {
    const uint2 t = __ldg(reinterpret_cast<const uint2*>(p));
    v[0] = t.x;
    v[1] = t.y;
  } else {
    v[0] = __ldg(reinterpret_cast<const unsigned int*>(p));
  }
}

// Operands of one step for one lane.
template <int kCols, int kTiles>
struct StepLoad {
  uint32_t w[kCols];
  uint32_t s[kCols];
  uint4 x[kTiles];
};

/**
 * \brief One CTA per 8 * kCols columns. \tparam kCols words (columns) per lane load (1, 2, 4).
 * \tparam kTiles 8-row x tiles (M <= 8 * kTiles). \tparam kUnroll steps loaded before use.
 */
template <int kCols, int kTiles, int kUnroll>
__global__ __launch_bounds__(kMaxWarps * 32) void w4a16_kernel(
    fp16_t* __restrict__ y,
    const fp16_t* __restrict__ x,
    const int32_t* __restrict__ w,
    const int32_t* __restrict__ s,
    int32_t M,
    int32_t N,
    int32_t K) {
  constexpr int32_t kUnitN = 8 * kCols;
  extern __shared__ float s_part[];  // [warp][kTiles * 8][kUnitN]
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t num_warps = static_cast<int32_t>(blockDim.x) >> 5;
  const int32_t qp = (lane >> 2) & 3;
  // mma A row (x row in the tile) and B column (column slot of the unit) of this lane.
  const int32_t b = (lane & 3) | ((lane >> 4) << 2);
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * kUnitN;
  const int32_t rows = K / kRowK;
  const int32_t steps = rows / kRowsPerStep;

  // Word (t, r, c) is at (t * rows + r) * 32 + c.
  const int32_t* w_lane = w + static_cast<int64_t>(n0 / kTileN) * rows * kTileN + (n0 % kTileN) + b * kCols +
                          qp * kTileN;
  const int32_t* s_lane = s + n0 + b * kCols;
  const fp16_t* x_row[kTiles];
  bool x_live[kTiles];
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    x_live[t] = t * 8 + b < M;
    x_row[t] = x + static_cast<int64_t>(x_live[t] ? t * 8 + b : 0) * K + qp * kRowK;
  }

  float acc[kTiles][kCols][8];
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
#pragma unroll
    for (int j = 0; j < kCols; ++j) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        acc[t][j][e] = 0.f;
      }
    }
  }

  // mma.sync needs the whole warp, and `step` is warp uniform.
  for (int32_t base = warp; base < steps; base += kUnroll * num_warps) {
    StepLoad<kCols, kTiles> ld[kUnroll];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const int32_t step = base + u * num_warps;
      if (step < steps) {
        const int32_t r0 = step * kRowsPerStep;  // first K8 row of the step
        load_words<kCols>(ld[u].w, w_lane + static_cast<int64_t>(r0) * kTileN);
        load_scales<kCols>(ld[u].s, s_lane + static_cast<int64_t>(r0 / kRowsPerGroup) * N);
#pragma unroll
        for (int t = 0; t < kTiles; ++t) {
          ld[u].x[t] = x_live[t] ? __ldg(reinterpret_cast<const uint4*>(x_row[t] + r0 * kRowK)) : make_uint4(0, 0, 0, 0);
        }
      }
    }
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      if (base + u * num_warps < steps) {
#pragma unroll
        for (int j = 0; j < kCols; ++j) {
          const uint32_t s2 = __byte_perm(ld[u].s[j], 0u, 0x1010);  // (s, s)
          const uint32_t word = ld[u].w[j];
          const uint32_t b0 = dequant_pair(word, s2);
          const uint32_t b1 = dequant_pair(word >> 4, s2);
          const uint32_t b2 = dequant_pair(word >> 8, s2);
          const uint32_t b3 = dequant_pair(word >> 12, s2);
#pragma unroll
          for (int t = 0; t < kTiles; ++t) {
            mma884(acc[t][j], ld[u].x[t].x, ld[u].x[t].y, b0, b1);
            mma884(acc[t][j], ld[u].x[t].z, ld[u].x[t].w, b2, b3);
          }
        }
      }
    }
  }

  // Quad pairs differ in lane bits 2 and 3 and hold the same (row, column) slots.
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
#pragma unroll
    for (int j = 0; j < kCols; ++j) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float v = acc[t][j][e];
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
        acc[t][j][e] = v;
      }
    }
  }
  constexpr int32_t kPart = kTiles * 8 * kUnitN;
  if ((lane & 12) == 0) {
    float* dst = s_part + warp * kPart;
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        // Accumulator e of this lane: x row (e & 2) | (lane & 1) | 4 * (lane >> 4) of the tile,
        // mma column (e & 1) | (lane & 2) | (e & 4).
        const int32_t m = t * 8 + ((e & 2) | (lane & 1) | ((lane >> 4) << 2));
        const int32_t col = ((e & 1) | (lane & 2) | (e & 4)) * kCols;
#pragma unroll
        for (int j = 0; j < kCols; ++j) {
          dst[m * kUnitN + col + j] = acc[t][j][e];
        }
      }
    }
  }
  __syncthreads();
  const int32_t live = (M < kTiles * 8 ? M : kTiles * 8) * kUnitN;
  for (int32_t o = static_cast<int32_t>(threadIdx.x); o < live; o += static_cast<int32_t>(blockDim.x)) {
    float sum = s_part[o];
    for (int32_t i = 1; i < num_warps; ++i) {
      sum = __fadd_rn(sum, s_part[i * kPart + o]);
    }
    y[static_cast<int64_t>(o / kUnitN) * N + n0 + o % kUnitN] = __float2half_rn(sum);
  }
}

/**
 * \brief y[M, N] fp16 = x[M, K] fp16 @ dequant(w, s)^T for 1 <= M <= 8 * kTiles.
 * \param w TurboMind packed uint4 words, int32 [K, N/8] (laid out [N/32][K/8][32]).
 * \param s TurboMind fused scales, int32 [K/128, N] (half2 s, -8s).
 * \param num_warps warps per CTA (1..16); part of the summation order (fixed per (N, K, M bucket)).
 */
template <int kCols, int kTiles, int kUnroll>
void linear(
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView s,
    int64_t num_warps) {
  using namespace host;
  static_assert(kCols == 1 || kCols == 2 || kCols == 4);
  static_assert(kTiles >= 1 && kTiles <= kMaxTiles);
  static_assert(kUnroll >= 1 && kUnroll <= 8);
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto M = SymbolicSize{"M"};
  auto N = SymbolicSize{"N"};
  auto K = SymbolicSize{"K"};
  TensorMatcher({M, K})  //
      .with_dtype<fp16_t>()
      .with_device(dev)
      .ensure_alignment(16)
      .verify(x);
  TensorMatcher({K, -1})  //
      .with_dtype<int32_t>()
      .with_device(dev)
      .ensure_alignment(16)
      .verify(w);
  TensorMatcher({-1, N})  //
      .with_dtype<int32_t>()
      .with_device(dev)
      .ensure_alignment(16)
      .verify(s);
  TensorMatcher({M, N})  //
      .with_dtype<fp16_t>()
      .with_device(dev)
      .verify(y);
  const int64_t m = M.unwrap();
  const int64_t n = N.unwrap();
  const int64_t k = K.unwrap();
  CHECK_HOST(m >= 1 && m <= kTiles * 8) << "W4A16 small-M linear: M must be in 1.." << kTiles * 8 << ", got " << m;
  CHECK_HOST(k % kGroupK == 0) << "W4A16 small-M linear: K must be a multiple of 128, got " << k;
  CHECK_HOST(n % kTileN == 0 && n % (8 * kCols) == 0) << "W4A16 small-M linear: N must be a multiple of 32, got " << n;
  CHECK_HOST(w.size(1) * 8 == n) << "W4A16 small-M linear: weight must be int32 [K, N/8]";
  CHECK_HOST(s.size(0) * kGroupK == k) << "W4A16 small-M linear: scales must be int32 [K/128, N]";
  CHECK_HOST(num_warps >= 1 && num_warps <= kMaxWarps) << "num_warps must be in 1.." << kMaxWarps;
  CHECK_HOST(n / (8 * kCols) <= 2147483647 && k < (int64_t{1} << 30) && n * k / 8 < (int64_t{1} << 31))
      << "W4A16 small-M linear: shape too large";
  const std::size_t smem = static_cast<std::size_t>(num_warps) * kTiles * 8 * 8 * kCols * sizeof(float);
  CHECK_HOST(smem <= 48 * 1024) << "W4A16 small-M linear: " << num_warps << " warps x " << kTiles
                                << " tiles x " << kCols << " cols need " << smem << " B of shared memory";
  LaunchKernel(static_cast<uint32_t>(n / (8 * kCols)), static_cast<uint32_t>(num_warps * 32), dev.unwrap(), smem)(
      w4a16_kernel<kCols, kTiles, kUnroll>,
      static_cast<fp16_t*>(y.data_ptr()),
      static_cast<const fp16_t*>(x.data_ptr()),
      static_cast<const int32_t*>(w.data_ptr()),
      static_cast<const int32_t*>(s.data_ptr()),
      static_cast<int32_t>(m),
      static_cast<int32_t>(n),
      static_cast<int32_t>(k));
}

}  // namespace sglang::sm70_w4a16
