// SPDX-License-Identifier: Apache-2.0
// SM70 small-M linear for dense MXFP8: y[M, N] = x[M, K] @ (e4m3[N, K] * 2^(UE8M0[N, K/32] - 127))^T,
// M <= 32, on Volta tensor cores (mma.m8n8k4, fp16 in, fp32 accumulation).
//
// Every output element follows the same sequence of operations whatever M is:
//   * A CTA owns 8 weight rows and all of K; its 4 * W quad pairs (slots) take the
//     32-wide K groups round robin: slot s sums groups s, s + 4W, ... in increasing order.
//   * A group is 8 mma k-steps from 0.0f (e4m3 widened to fp16 as value * 2^-8, exact),
//     folded as total = fma(chain, 2^(scale - 127), total).
//   * The 4 slots of a warp are added as (s0 + s1) + (s2 + s3), the warps in index
//     order, then * 256 and one rounding to fp16.
// W comes from (N, K) only (sm70_dsv41_mxfp8_linear.py), so a row of y depends only
// on its row of x; rows past M are zero in the mma and never stored.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang::sm70_dsv41_mxfp8 {

inline constexpr int32_t kGroupSize = 32;
inline constexpr int32_t kRows = 8;
inline constexpr int32_t kMaxWarps = 16;
inline constexpr int32_t kMaxTiles = 4;

SGL_DEVICE void mma884(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Two e4m3 bytes in the high byte of each half -> fp16 value * 2^-8 (subnormals included).
// The NaN bytes 0x7F/0xFF decode to +-480 here, not NaN; MXFP8 checkpoints do not contain them.
SGL_DEVICE uint32_t e4m3_hi_bytes_to_f16x2(uint32_t t) {
  return (t & 0x80008000u) | ((t >> 1) & 0x3F803F80u);
}

SGL_DEVICE float ue8m0_to_float(uint32_t b) {
  return __uint_as_float(b == 0u ? 0x00400000u : (b == 255u ? 0x7FC00000u : b << 23));
}

SGL_DEVICE uint4 ld_weight(const uint8_t* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

// 32 fp16 of x row `row` for K group g, or zeros.
SGL_DEVICE void load_x(uint4 (&xv)[4], const fp16_t* row, int32_t g, bool live) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    xv[i] = make_uint4(0, 0, 0, 0);
  }
  if (live) {
    const uint4* p = reinterpret_cast<const uint4*>(row + g * kGroupSize);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      xv[i] = __ldg(p + i);
    }
  }
}

// One lane's operands for one K group: 32 weight bytes, its two scale bytes, tile-0 x.
struct GroupLoad {
  uint4 w[2];
  uint32_t s0, s1;
  uint4 x[4];
};

SGL_DEVICE GroupLoad load_group(
    const uint8_t* w_row,
    const uint8_t* s_row0,
    const uint8_t* s_row1,
    const fp16_t* x_row0,
    int32_t g,
    bool live,
    bool w_live,
    bool s_live0,
    bool s_live1,
    bool x_live0) {
  GroupLoad r;
  r.w[0] = make_uint4(0, 0, 0, 0);
  r.w[1] = make_uint4(0, 0, 0, 0);
  if (live && w_live) {
    r.w[0] = ld_weight(w_row + g * kGroupSize);
    r.w[1] = ld_weight(w_row + g * kGroupSize + 16);
  }
  // Rows past N and idle slots read as byte 0; their chain is zero or not folded in.
  r.s0 = live && s_live0 ? __ldg(s_row0 + g) : 0u;
  r.s1 = live && s_live1 ? __ldg(s_row1 + g) : 0u;
  load_x(r.x, x_row0, g, live && x_live0);
  return r;
}

/**
 * \brief One CTA per 8 weight rows. Lane l of quad pair q holds weight row and x row
 * (l & 3) + 4 * (l >> 4) of the mma and loads 32 contiguous bytes of its weight row
 * per group. \tparam kTiles number of 8-row x tiles (M <= 8 * kTiles).
 */
template <int kTiles>
__global__ __launch_bounds__(kMaxWarps * 32, 1) void mxfp8_linear_kernel(
    fp16_t* __restrict__ y,
    const fp16_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    int32_t M,
    int32_t N,
    int32_t K) {
  extern __shared__ float s_part[];  // [warp][m][row]
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t num_warps = static_cast<int32_t>(blockDim.x) >> 5;
  const int32_t qp = (lane >> 2) & 3;
  const int32_t r = (lane & 3) | ((lane >> 4) << 2);
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * kRows;
  const int32_t groups = K / kGroupSize;
  const int32_t slots = num_warps * 4;

  const bool w_live = n0 + r < N;
  const uint8_t* w_row = w + static_cast<int64_t>(w_live ? n0 + r : 0) * K;
  // Accumulator rows of this lane: c_row and c_row | 2.
  const int32_t c_row = (lane & 1) | ((lane >> 4) << 2);
  const bool s_live0 = n0 + c_row < N;
  const bool s_live1 = n0 + (c_row | 2) < N;
  const uint8_t* s_row0 = scales + static_cast<int64_t>(s_live0 ? n0 + c_row : 0) * groups;
  const uint8_t* s_row1 = scales + static_cast<int64_t>(s_live1 ? n0 + (c_row | 2) : 0) * groups;
  const fp16_t* x_row[kTiles];
  bool x_live[kTiles];
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    x_live[t] = t * kRows + r < M;
    x_row[t] = x + static_cast<int64_t>(x_live[t] ? t * kRows + r : 0) * K;
  }

  float total[kTiles][8];
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      total[t][e] = 0.f;
    }
  }

  // mma.sync needs the whole warp: iterate over warp-uniform group bases, idle QPs load zeros.
  // The weights, scale bytes and tile-0 x of the next group are loaded while this one runs.
  int32_t g = warp * 4 + qp;
  GroupLoad cur = load_group(w_row, s_row0, s_row1, x_row[0], g, g < groups, w_live, s_live0, s_live1, x_live[0]);
  for (int32_t base = warp * 4; base < groups; base += slots, g += slots) {
    const bool live = g < groups;
    const int32_t g_next = g + slots;
    const GroupLoad next =
        load_group(w_row, s_row0, s_row1, x_row[0], g_next, g_next < groups, w_live, s_live0, s_live1, x_live[0]);
    const float s0 = ue8m0_to_float(cur.s0);
    const float s1 = ue8m0_to_float(cur.s1);
    uint32_t a[16];
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(cur.w);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      a[2 * j] = e4m3_hi_bytes_to_f16x2(__byte_perm(wr[j], 0u, 0x1404));
      a[2 * j + 1] = e4m3_hi_bytes_to_f16x2(__byte_perm(wr[j], 0u, 0x3424));
    }
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
      uint4 xv[4];
      if (t == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          xv[i] = cur.x[i];
        }
      } else {
        load_x(xv, x_row[t], g, live && x_live[t]);
      }
      const uint32_t* xr = reinterpret_cast<const uint32_t*>(xv);
      float chain[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        mma884(chain, a[2 * j], a[2 * j + 1], xr[2 * j], xr[2 * j + 1]);
      }
      if (live) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          total[t][e] = __fmaf_rn(chain[e], (e & 2) ? s1 : s0, total[t][e]);
        }
      }
    }
    cur = next;
  }

  // Quad pairs differ in lane bits 2 and 3: (s0 + s1) + (s2 + s3), same bits in every QP.
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float v = total[t][e];
      v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
      v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
      total[t][e] = v;
    }
  }
  constexpr int32_t kPart = kTiles * kRows * kRows;
  if ((lane & 12) == 0) {
    float* dst = s_part + warp * kPart;
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int32_t row = c_row | (e & 2);
        const int32_t m = t * kRows + ((lane & 2) | (e & 4) | (e & 1));
        dst[m * kRows + row] = total[t][e];
      }
    }
  }
  __syncthreads();
  const int32_t live_m = M < kTiles * kRows ? M : kTiles * kRows;
  for (int32_t o = static_cast<int32_t>(threadIdx.x); o < live_m * kRows; o += static_cast<int32_t>(blockDim.x)) {
    const int32_t n = n0 + (o & (kRows - 1));
    if (n < N) {
      float sum = s_part[o];
      for (int32_t i = 1; i < num_warps; ++i) {
        sum = __fadd_rn(sum, s_part[i * kPart + o]);
      }
      y[static_cast<int64_t>(o >> 3) * N + n] = __float2half_rn(__fmul_rn(sum, 256.0f));
    }
  }
}

/**
 * \brief y[M, N] = x[M, K] @ dequant(w[N, K] e4m3, scales[N, K/32] UE8M0)^T for 1 <= M <= 8 * kTiles.
 * \param num_warps warps per CTA (1..16); part of the summation order, so callers fix it per (N, K).
 */
template <int kTiles>
void linear(
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView scales,
    int64_t num_warps) {
  using namespace host;
  static_assert(kTiles >= 1 && kTiles <= kMaxTiles);
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto M = SymbolicSize{"M"};
  auto N = SymbolicSize{"N"};
  auto K = SymbolicSize{"K"};
  auto G = SymbolicSize{"G"};
  TensorMatcher({M, K}).with_dtype<fp16_t>().with_device(dev).ensure_alignment(16).verify(x);
  TensorMatcher({N, K}).with_dtype<uint8_t, fp8_e4m3_t>().with_device(dev).ensure_alignment(16).verify(w);
  TensorMatcher({N, G}).with_dtype<uint8_t>().with_device(dev).verify(scales);
  TensorMatcher({M, N}).with_dtype<fp16_t>().with_device(dev).verify(y);
  const int64_t m = M.unwrap();
  const int64_t n = N.unwrap();
  const int64_t k = K.unwrap();
  CHECK_HOST(m >= 1 && m <= kTiles * kRows) << "MXFP8 linear M must be in 1.." << kTiles * kRows << "; got " << m;
  CHECK_HOST(k % kGroupSize == 0) << "MXFP8 K must be a multiple of 32; got " << k;
  CHECK_HOST(G.unwrap() == k / kGroupSize) << "MXFP8 scales must be [N, K/32]; got G=" << G.unwrap();
  CHECK_HOST(num_warps >= 1 && num_warps <= kMaxWarps) << "num_warps must be in 1.." << kMaxWarps;
  CHECK_HOST(n <= int64_t{65535} * kRows && k < (int64_t{1} << 30)) << "MXFP8 linear shape too large";
  if (n == 0 || k == 0) {
    return;
  }
  const std::size_t smem = static_cast<std::size_t>(num_warps) * kTiles * kRows * kRows * sizeof(float);
  const auto blocks = static_cast<uint32_t>((n + kRows - 1) / kRows);
  LaunchKernel(blocks, static_cast<uint32_t>(num_warps * 32), dev.unwrap(), smem)(
      mxfp8_linear_kernel<kTiles>,
      static_cast<fp16_t*>(y.data_ptr()),
      static_cast<const fp16_t*>(x.data_ptr()),
      static_cast<const uint8_t*>(w.data_ptr()),
      static_cast<const uint8_t*>(scales.data_ptr()),
      static_cast<int32_t>(m),
      static_cast<int32_t>(n),
      static_cast<int32_t>(k));
}

/// \brief out[N, K] fp16 = e4m3 * 2^(scale - 127), one fp32 product rounded once (the
/// bits of dequant_mxfp8_ue8m0_to_fp16). One thread per 16 weight bytes.
__global__ void mxfp8_dequant_kernel(
    fp16_t* __restrict__ out,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    int64_t chunks,
    int32_t chunks_per_row,
    int32_t groups) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < chunks; i += stride) {
    const int64_t row = i / chunks_per_row;
    const int32_t c = static_cast<int32_t>(i - row * chunks_per_row);
    const float s = ue8m0_to_float(__ldg(scales + row * groups + c / 2));
    const uint4 v = ld_weight(w + i * 16);
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
    uint4 o[2];
    uint32_t* op = reinterpret_cast<uint32_t*>(o);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t pair = e4m3_hi_bytes_to_f16x2(__byte_perm(words[j], 0u, h ? 0x3424 : 0x1404));
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&pair));
        const __half2 r = __floats2half2_rn(__fmul_rn(__fmul_rn(f.x, 256.0f), s), __fmul_rn(__fmul_rn(f.y, 256.0f), s));
        op[2 * j + h] = *reinterpret_cast<const uint32_t*>(&r);
      }
    }
    uint4* dst = reinterpret_cast<uint4*>(out + i * 16);
    dst[0] = o[0];
    dst[1] = o[1];
  }
}

/// \brief out[N, K] fp16 = dequant(w[N, K] e4m3, scales[N, K/32] UE8M0), for the M > 32 path.
inline void dequant(tvm::ffi::TensorView out, tvm::ffi::TensorView w, tvm::ffi::TensorView scales) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto N = SymbolicSize{"N"};
  auto K = SymbolicSize{"K"};
  auto G = SymbolicSize{"G"};
  TensorMatcher({N, K}).with_dtype<uint8_t, fp8_e4m3_t>().with_device(dev).ensure_alignment(16).verify(w);
  TensorMatcher({N, G}).with_dtype<uint8_t>().with_device(dev).verify(scales);
  TensorMatcher({N, K}).with_dtype<fp16_t>().with_device(dev).ensure_alignment(16).verify(out);
  const int64_t n = N.unwrap();
  const int64_t k = K.unwrap();
  CHECK_HOST(k % kGroupSize == 0) << "MXFP8 K must be a multiple of 32; got " << k;
  CHECK_HOST(G.unwrap() == k / kGroupSize) << "MXFP8 scales must be [N, K/32]; got G=" << G.unwrap();
  CHECK_HOST(k < (int64_t{1} << 30)) << "MXFP8 dequant K too large";
  const int64_t chunks = n * k / 16;
  if (chunks == 0) {
    return;
  }
  constexpr int64_t kThreads = 256;
  const int64_t blocks = std::min<int64_t>((chunks + kThreads - 1) / kThreads, int64_t{1} << 16);
  LaunchKernel(static_cast<uint32_t>(blocks), static_cast<uint32_t>(kThreads), dev.unwrap())(
      mxfp8_dequant_kernel,
      static_cast<fp16_t*>(out.data_ptr()),
      static_cast<const uint8_t*>(w.data_ptr()),
      static_cast<const uint8_t*>(scales.data_ptr()),
      chunks,
      static_cast<int32_t>(k / 16),
      static_cast<int32_t>(k / kGroupSize));
}

}  // namespace sglang::sm70_dsv41_mxfp8
