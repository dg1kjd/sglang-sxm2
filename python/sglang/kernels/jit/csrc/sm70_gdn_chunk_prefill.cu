// SPDX-License-Identifier: Apache-2.0
// Kernel structure (three kernels, m8n8k4 fragment layouts, register-resident state pass) ported
// from haohervchb/sglang-V100 (sm70_gdn_decode.cu, "hmma" chunked prefill), with changed numerics.
//
// GDN (gated delta rule) chunked prefill on Volta tensor cores (mma.sync.m8n8k4).
// K = V = 128, 64-token chunks, fp16 q/k/v, fp32 gates, fp16 or fp32 state pool.
//
//   kernel 1 (per chunk and value head, parallel): A = (I + strict_lower(beta K K^T))^-1,
//     decayed and beta-scaled: A_b[r, c] = fp16(A[r, c] exp(g_r - g_c) beta_c).
//   kernel 2 (per 16 state rows, value head and sequence, sequential over chunks): stores the
//     fp16 state at each chunk start (the prefix-cache checkpoints), delta = fp16(V - exp(g)
//     K H^T), v_new = fp16(A_b delta), H' = exp(g_last) H + fp16(v_new exp(g_last - g))^T K;
//     final state to the pool.
//   kernel 3 (per chunk and value head, parallel): O = (Q H_start^T) scale exp(g) + S v_new,
//     S = fp16(causal(Q K^T) exp(g_r - g_c) scale). Sequences with slot < 0 get zero output.
//
// Numerics: the order of the TileLang kernels in gdn_chunked_tilelang.py (_kkt_inverse_kernel,
// _chunk_forward_kernel): the same fp16 operands, roundings, MMA k-order (one ascending chain
// of m8n8k4 steps per output) and exp2f forms, fp32 accumulation. Build with --fmad=false: the
// only fused multiply-adds are the explicit __fmaf_rn, where nvcc fuses TileLang's code.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cstdint>

namespace sm70_gdn_chunk_prefill {

constexpr int kBT = 64;    // chunk size
constexpr int kDim = 128;  // key and value head size
constexpr float kLog2e = 1.4426950408889634f;

// d (8 fp32) += A (8x4 fp16, 2 regs) * B (4x8 fp16, 2 regs) on each quad pair of the warp.
#define GDN_MMA_RC(d, a0, a1, b0, b1)                                                \
  asm volatile(                                                                      \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                             \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n" \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),      \
        "+f"(d[6]), "+f"(d[7])                                                       \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

#define GDN_MMA_RR(d, a0, a1, b0, b1)                                                \
  asm volatile(                                                                      \
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "                             \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n" \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),      \
        "+f"(d[6]), "+f"(d[7])                                                       \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

#define GDN_MMA_CR(d, a0, a1, b0, b1)                                                \
  asm volatile(                                                                      \
      "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 "                             \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n" \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),      \
        "+f"(d[6]), "+f"(d[7])                                                       \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

// Per-lane positions inside one m8n8k4 (each quad pair owns one 8x8 tile of a 16x16 warp tile).
struct Frag {
  int qp_m, qp_n;  // quad pair's 8x8 tile row / column inside the warp's 16x16 tile
  int hi16, t4;
  int a_row;     // row-major A row / col-major B column held by this lane
  int acc_row0;  // fp32 accumulator rows (acc[0,1,4,5] and acc[2,3,6,7])
  int acc_row1;
  int acc_col0;  // fp32 accumulator columns (acc[0,1,2,3] and acc[4,5,6,7])
  int acc_col4;
  __device__ __forceinline__ explicit Frag(int lane) {
    const int qp = (lane >> 2) & 3;
    qp_m = qp >> 1;
    qp_n = qp & 1;
    hi16 = (lane >> 4) & 1;
    t4 = lane & 3;
    a_row = (hi16 << 2) | t4;
    acc_row0 = (hi16 << 2) | (lane & 1);
    acc_row1 = acc_row0 + 2;
    acc_col0 = lane & 2;
    acc_col4 = acc_col0 + 4;
  }
};

__device__ __forceinline__ uint4 scale_half8(uint4 raw, float factor) {
  __half2* h = reinterpret_cast<__half2*>(&raw);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const float2 f = __half22float2(h[p]);
    h[p] = __floats2half2_rn(f.x * factor, f.y * factor);
  }
  return raw;
}

// ---------------------------------------------------------------------------------------------
// Kernel 1: intra-chunk inverse. grid (chunks, Hv), 256 threads.
//   kMode 0: the decayed, beta-scaled A_b into A_out [T, Hv, 64].
//   kMode 2: the raw fp16 inverse (no decay, no beta), the tensor `_kkt_inverse_kernel`
//   writes; for bit-identity tests.
// ---------------------------------------------------------------------------------------------
template <int kMode>
__global__ void __launch_bounds__(256, 2) chunk_a_kernel(
    const __half* __restrict__ K_in,
    const float* __restrict__ g_cumsum,
    const float* __restrict__ beta,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_indices,
    const int32_t* __restrict__ state_indices,
    __half* __restrict__ A_out,  // [T, Hv, 64]
    int Hq,
    int Hv) {
  const int cid = blockIdx.x;
  const int hv = blockIdx.y;
  const int hq = hv / (Hv / Hq);
  const int seq = chunk_indices[cid * 2];
  if (kMode == 0 && state_indices[seq] < 0) return;
  const int loc_c = chunk_indices[cid * 2 + 1];
  const int bos = cu_seqlens[seq];
  const int eos = cu_seqlens[seq + 1];
  const int t0 = bos + loc_c * kBT;
  const int valid_t = min(kBT, eos - t0);
  if (valid_t <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 16-row block of the 64-row chunk
  const int wn = warp & 1;
  const Frag f(lane);

  __shared__ __align__(16) __half s_kv[kBT * 144];  // K
  __shared__ __align__(16) union {
    float f[kBT * 64];  // strict_lower(beta K K^T), merge scratch
  } s_low;
  __shared__ __align__(16) __half s_inv[kBT * 72];  // inverse
  __shared__ float s_g[kBT];
  __shared__ float s_b[kBT];

  if (tid < kBT) {
    const bool ok = tid < valid_t;
    const int64_t gi = (static_cast<int64_t>(t0) + tid) * Hv + hv;
    s_g[tid] = ok ? __ldg(g_cumsum + gi) : 0.0f;
    s_b[tid] = ok ? __ldg(beta + gi) : 0.0f;
  }
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int idx = tid + step * 256;
    const int r = idx >> 4;
    const int c8 = idx & 15;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r < valid_t) {
      v = __ldg(reinterpret_cast<const uint4*>(
                    K_in + ((static_cast<int64_t>(t0) + r) * Hq + hq) * kDim) +
                c8);
    }
    *reinterpret_cast<uint4*>(s_kv + r * 144 + c8 * 8) = v;
  }
  __syncthreads();

  // Phase 1: L[r, c] = beta_r (K K^T)[r, c] for c < r, fp32 (the k-order of TileLang's gemm).
  {
    const int r0 = wm * 16 + f.qp_m * 8 + f.acc_row0;
    const int r1 = r0 + 2;
    const float b0 = s_b[r0];
    const float b1 = s_b[r1];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int bc = wn * 32 + nt * 16;
      const int br = wm * 16;
      const int c0 = bc + f.qp_n * 8 + f.acc_col0;
      const int c4 = c0 + 4;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      if (br + 15 > bc) {
        const __half* a_ptr = s_kv + (br + f.qp_m * 8 + f.a_row) * 144;
        const __half* b_ptr = s_kv + (bc + f.qp_n * 8 + f.a_row) * 144;
#pragma unroll
        for (int kk = 0; kk < kDim; kk += 8) {
          const uint4 a = *reinterpret_cast<const uint4*>(a_ptr + kk);
          const uint4 b = *reinterpret_cast<const uint4*>(b_ptr + kk);
          GDN_MMA_RC(acc, a.x, a.y, b.x, b.y);
          GDN_MMA_RC(acc, a.z, a.w, b.z, b.w);
        }
      }
      s_low.f[r0 * 64 + c0] = (c0 < r0) ? b0 * acc[0] : 0.0f;
      s_low.f[r0 * 64 + c0 + 1] = (c0 + 1 < r0) ? b0 * acc[1] : 0.0f;
      s_low.f[r1 * 64 + c0] = (c0 < r1) ? b1 * acc[2] : 0.0f;
      s_low.f[r1 * 64 + c0 + 1] = (c0 + 1 < r1) ? b1 * acc[3] : 0.0f;
      s_low.f[r0 * 64 + c4] = (c4 < r0) ? b0 * acc[4] : 0.0f;
      s_low.f[r0 * 64 + c4 + 1] = (c4 + 1 < r0) ? b0 * acc[5] : 0.0f;
      s_low.f[r1 * 64 + c4] = (c4 < r1) ? b1 * acc[6] : 0.0f;
      s_low.f[r1 * 64 + c4 + 1] = (c4 + 1 < r1) ? b1 * acc[7] : 0.0f;
      const __half2 z2 = __float2half2_rn(0.0f);
      *reinterpret_cast<__half2*>(s_inv + r0 * 72 + c0) = z2;
      *reinterpret_cast<__half2*>(s_inv + r1 * 72 + c0) = z2;
      *reinterpret_cast<__half2*>(s_inv + r0 * 72 + c4) = z2;
      *reinterpret_cast<__half2*>(s_inv + r1 * 72 + c4) = z2;
    }
  }
  __syncthreads();

  // Phase 2: four 16x16 diagonal inverses by fp32 forward substitution (warps 0-3, one column
  // per lane, the fused order of TileLang's loop), stored fp16. Warps 4-7 copy the off-diagonal
  // 16x16 blocks of the two 32x32 halves to fp16 scratch (upper triangle, rows 0-15).
  if (warp < 4) {
    const int base = warp * 16;
    if (lane < 16) {
      const int c = lane;
      float col[16];
#pragma unroll
      for (int r = 0; r < 16; ++r) col[r] = 0.0f;
      col[c] = 1.0f;
      for (int r = c + 1; r < 16; ++r) {
        const float* lrow = s_low.f + (base + r) * 64 + base;
        // 0 - l as TileLang computes it (-l would give -0.0 for l == +0.0).
        float acc = 0.0f - lrow[c];
        for (int k = c + 1; k < r; ++k) acc = __fmaf_rn(-lrow[k], col[k], acc);
        col[r] = acc;
      }
#pragma unroll
      for (int r = 0; r < 16; ++r) s_inv[(base + r) * 72 + base + c] = __float2half_rn(col[r]);
    }
  } else {
    const int ltid = tid - 128;
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int idx = ltid + step * 128;
      const int r = idx >> 4;
      const int c = idx & 15;
      s_inv[r * 72 + 32 + c] = __float2half_rn(s_low.f[(16 + r) * 64 + c]);
      s_inv[r * 72 + 48 + c] = __float2half_rn(s_low.f[(48 + r) * 64 + 32 + c]);
    }
  }
  __syncthreads();

  // Phase 3: merge 16 -> 32 for both halves (warp 0: rows 0-31, warp 1: rows 32-63):
  // inv_lower_left = -fp16(R^-1 L_rl) L^-1, fp16 operands, fp32 accumulation.
  if (warp < 2) {
    const int base = warp * 32;
    const int scr_c = 32 + warp * 16;
    const int rr0 = f.qp_m * 8 + f.acc_row0;
    const int rr1 = rr0 + 2;
    const int cc0 = f.qp_n * 8 + f.acc_col0;
    const int cc4 = cc0 + 4;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 16; kk += 4) {
      const uint2 a = *reinterpret_cast<const uint2*>(
          s_inv + (base + 16 + f.qp_m * 8 + f.a_row) * 72 + base + 16 + kk);
      const uint2 b = *reinterpret_cast<const uint2*>(
          s_inv + (kk + f.t4) * 72 + scr_c + f.qp_n * 8 + f.hi16 * 4);
      GDN_MMA_RR(acc, a.x, a.y, b.x, b.y);
    }
    *reinterpret_cast<__half2*>(s_inv + (16 + rr0) * 72 + scr_c + cc0) =
        __floats2half2_rn(acc[0], acc[1]);
    *reinterpret_cast<__half2*>(s_inv + (16 + rr1) * 72 + scr_c + cc0) =
        __floats2half2_rn(acc[2], acc[3]);
    *reinterpret_cast<__half2*>(s_inv + (16 + rr0) * 72 + scr_c + cc4) =
        __floats2half2_rn(acc[4], acc[5]);
    *reinterpret_cast<__half2*>(s_inv + (16 + rr1) * 72 + scr_c + cc4) =
        __floats2half2_rn(acc[6], acc[7]);
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 16; kk += 4) {
      const uint2 a = *reinterpret_cast<const uint2*>(
          s_inv + (16 + f.qp_m * 8 + f.a_row) * 72 + scr_c + kk);
      const uint2 b = *reinterpret_cast<const uint2*>(
          s_inv + (base + kk + f.t4) * 72 + base + f.qp_n * 8 + f.hi16 * 4);
      GDN_MMA_RR(acc, a.x, a.y, b.x, b.y);
    }
    *reinterpret_cast<__half2*>(s_inv + (base + 16 + rr0) * 72 + base + cc0) =
        __floats2half2_rn(-acc[0], -acc[1]);
    *reinterpret_cast<__half2*>(s_inv + (base + 16 + rr1) * 72 + base + cc0) =
        __floats2half2_rn(-acc[2], -acc[3]);
    *reinterpret_cast<__half2*>(s_inv + (base + 16 + rr0) * 72 + base + cc4) =
        __floats2half2_rn(-acc[4], -acc[5]);
    *reinterpret_cast<__half2*>(s_inv + (base + 16 + rr1) * 72 + base + cc4) =
        __floats2half2_rn(-acc[6], -acc[7]);
  }
  __syncthreads();

  // Phase 4: merge 32 -> 64. middle = fp16(R^-1 L_rl), lower_left = -fp16(middle L^-1).
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int idx = tid + step * 256;
    const int r = idx >> 5;
    const int c = idx & 31;
    s_inv[r * 72 + 32 + c] = __float2half_rn(s_low.f[(32 + r) * 64 + c]);
  }
  __syncthreads();
  if (warp < 4) {
    const int qm = warp >> 1;
    const int qn = warp & 1;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 32; kk += 4) {
      const uint2 a = *reinterpret_cast<const uint2*>(
          s_inv + (32 + qm * 16 + f.qp_m * 8 + f.a_row) * 72 + 32 + kk);
      const uint2 b = *reinterpret_cast<const uint2*>(
          s_inv + (kk + f.t4) * 72 + 32 + qn * 16 + f.qp_n * 8 + f.hi16 * 4);
      GDN_MMA_RR(acc, a.x, a.y, b.x, b.y);
    }
    const int rr0 = qm * 16 + f.qp_m * 8 + f.acc_row0;
    const int rr1 = rr0 + 2;
    const int cc0 = 32 + qn * 16 + f.qp_n * 8 + f.acc_col0;
    const int cc4 = cc0 + 4;
    s_low.f[rr0 * 64 + cc0] = acc[0];
    s_low.f[rr0 * 64 + cc0 + 1] = acc[1];
    s_low.f[rr1 * 64 + cc0] = acc[2];
    s_low.f[rr1 * 64 + cc0 + 1] = acc[3];
    s_low.f[rr0 * 64 + cc4] = acc[4];
    s_low.f[rr0 * 64 + cc4 + 1] = acc[5];
    s_low.f[rr1 * 64 + cc4] = acc[6];
    s_low.f[rr1 * 64 + cc4 + 1] = acc[7];
  }
  __syncthreads();
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int idx = tid + step * 256;
    const int r = idx >> 5;
    const int c = idx & 31;
    s_inv[r * 72 + 32 + c] = __float2half_rn(s_low.f[r * 64 + 32 + c]);
  }
  __syncthreads();
  if (warp < 4) {
    const int qm = warp >> 1;
    const int qn = warp & 1;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 32; kk += 4) {
      const uint2 a = *reinterpret_cast<const uint2*>(
          s_inv + (qm * 16 + f.qp_m * 8 + f.a_row) * 72 + 32 + kk);
      const uint2 b = *reinterpret_cast<const uint2*>(
          s_inv + (kk + f.t4) * 72 + qn * 16 + f.qp_n * 8 + f.hi16 * 4);
      GDN_MMA_RR(acc, a.x, a.y, b.x, b.y);
    }
    // Rows 32-63, columns 0-31 of s_inv are not read in this phase.
    const int rr0 = 32 + qm * 16 + f.qp_m * 8 + f.acc_row0;
    const int rr1 = rr0 + 2;
    const int cc0 = qn * 16 + f.qp_n * 8 + f.acc_col0;
    const int cc4 = cc0 + 4;
    *reinterpret_cast<__half2*>(s_inv + rr0 * 72 + cc0) = __floats2half2_rn(-acc[0], -acc[1]);
    *reinterpret_cast<__half2*>(s_inv + rr1 * 72 + cc0) = __floats2half2_rn(-acc[2], -acc[3]);
    *reinterpret_cast<__half2*>(s_inv + rr0 * 72 + cc4) = __floats2half2_rn(-acc[4], -acc[5]);
    *reinterpret_cast<__half2*>(s_inv + rr1 * 72 + cc4) = __floats2half2_rn(-acc[6], -acc[7]);
  }
  __syncthreads();

  if (kMode == 2) {
    for (int idx = tid; idx < valid_t * kBT; idx += 256) {
      const int r = idx >> 6;
      const int c = idx & 63;
      A_out[((static_cast<int64_t>(t0) + r) * Hv + hv) * kBT + c] =
          (c <= r) ? s_inv[r * 72 + c] : __float2half_rn(0.0f);
    }
    return;
  }

  // A_b[r, c] = fp16((inv[r, c] exp2((g_r - g_c) log2e)) beta_c) for c <= r < valid_t, else 0
  // (the form TileLang's chunk-forward loop uses). Each thread forms 8 entries of one row.
#pragma unroll
  for (int step = 0; step < 2; ++step) {
    const int idx = tid + step * 256;
    const int r = idx >> 3;
    const int c8 = idx & 7;
    if (r < valid_t) {
      const float gr = s_g[r];
      float a[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int c = c8 * 8 + j;
        a[j] = 0.0f;
        if (c <= r) a[j] = __half2float(s_inv[r * 72 + c]) * exp2f((gr - s_g[c]) * kLog2e) * s_b[c];
      }
      uint4 packed;
      __half2* p2 = reinterpret_cast<__half2*>(&packed);
#pragma unroll
      for (int j = 0; j < 4; ++j) p2[j] = __floats2half2_rn(a[2 * j], a[2 * j + 1]);
      *reinterpret_cast<uint4*>(A_out + ((static_cast<int64_t>(t0) + r) * Hv + hv) * kBT + c8 * 8) = packed;
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Kernel 2: the sequential state pass. grid (8, Hv, sequences), 256 threads. Each CTA keeps
// 16 rows of one head's [V, K] state in fp32 registers (warp w holds columns w*16..w*16+15).
// Per chunk, TileLang's order: delta = fp16(V - exp(g) K H^T), v_new = fp16(A_b delta),
// H' = exp(g_last) H + fp16(v_new exp(g_last - g))^T K. The two chunk-row products run on
// warps 0-3 (16 rows each, k in one ascending chain like TileLang's gemm); all 8 warps update H.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ bool chunk_row_valid(int r, int valid_t) {
  return r < valid_t;
}

template <bool kStateFp32>
__global__ void __launch_bounds__(256, 2) chunk_state_kernel(
    const __half* __restrict__ K_in,
    const __half* __restrict__ V_in,
    const __half* __restrict__ A_in,  // [T, Hv, 64], kernel 1's A_b
    const float* __restrict__ g_cumsum,
    void* __restrict__ state_raw,
    int64_t state_slot_stride,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_offsets,
    __half* __restrict__ ckpt_out,  // [chunks, Hv, V, K]
    __half* __restrict__ vnew_out,  // [T, Hv, V]
    int Hq,
    int Hv,
    int64_t v_row_stride,
    int64_t v_head_offset) {
  const int vb = blockIdx.x;
  const int hv = blockIdx.y;
  const int seq = blockIdx.z;
  const int hq = hv / (Hv / Hq);
  const int slot = state_indices[seq];
  if (slot < 0) return;
  const int bos = cu_seqlens[seq];
  const int eos = cu_seqlens[seq + 1];
  const int seq_len = eos - bos;
  if (seq_len <= 0) return;
  const int num_c = (seq_len + kBT - 1) / kBT;
  const int c_base = chunk_offsets[seq];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const Frag f(lane);

  __shared__ __align__(16) __half s_k[kBT * 144];
  __shared__ __align__(16) __half s_a[kBT * 72];
  __shared__ __align__(16) __half s_h[16 * 136];
  __shared__ __align__(16) __half s_v[kBT * 16];     // V block, then delta (in place)
  __shared__ __align__(16) __half s_vnew[kBT * 16];  // fp16 v_new
  __shared__ __align__(16) __half s_vsc[kBT * 16];   // fp16(v_new exp(g_last - g))
  __shared__ float s_g[kBT];

  const int h_r0 = f.qp_m * 8 + f.acc_row0;  // state rows (of this CTA's 16)
  const int h_r1 = h_r0 + 2;
  const int h_c0 = warp * 16 + f.qp_n * 8 + f.acc_col0;  // state columns (K)
  const int h_c4 = h_c0 + 4;

  float h[8];
  const int64_t st_off =
      static_cast<int64_t>(slot) * state_slot_stride + (static_cast<int64_t>(hv) * kDim + vb * 16) * kDim;
  if constexpr (kStateFp32) {
    const float* sp = reinterpret_cast<const float*>(state_raw) + st_off;
    const float2 a0 = *reinterpret_cast<const float2*>(sp + h_r0 * kDim + h_c0);
    const float2 a1 = *reinterpret_cast<const float2*>(sp + h_r1 * kDim + h_c0);
    const float2 a2 = *reinterpret_cast<const float2*>(sp + h_r0 * kDim + h_c4);
    const float2 a3 = *reinterpret_cast<const float2*>(sp + h_r1 * kDim + h_c4);
    h[0] = a0.x; h[1] = a0.y; h[2] = a1.x; h[3] = a1.y;
    h[4] = a2.x; h[5] = a2.y; h[6] = a3.x; h[7] = a3.y;
  } else {
    const __half* sp = reinterpret_cast<const __half*>(state_raw) + st_off;
    const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(sp + h_r0 * kDim + h_c0));
    const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(sp + h_r1 * kDim + h_c0));
    const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(sp + h_r0 * kDim + h_c4));
    const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(sp + h_r1 * kDim + h_c4));
    h[0] = a0.x; h[1] = a0.y; h[2] = a1.x; h[3] = a1.y;
    h[4] = a2.x; h[5] = a2.y; h[6] = a3.x; h[7] = a3.y;
  }

  // One chunk's K (4 x 16 B per thread), A_b (2 x 16 B), V block (16 B, threads < 128) and g.
  uint4 rk[4], ra[2], rv;
  float rg;
  const auto load_chunk = [&](int ct0, int cvalid) {
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int idx = tid + step * 256;
      const int r = idx >> 4;
      const int c8 = idx & 15;
      rk[step] = make_uint4(0, 0, 0, 0);
      if (chunk_row_valid(r, cvalid)) {
        rk[step] = __ldg(reinterpret_cast<const uint4*>(
                             K_in + ((static_cast<int64_t>(ct0) + r) * Hq + hq) * kDim) +
                         c8);
      }
    }
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int idx = tid + step * 256;
      const int r = idx >> 3;
      const int c8 = idx & 7;
      ra[step] = make_uint4(0, 0, 0, 0);
      if (chunk_row_valid(r, cvalid)) {
        ra[step] = __ldg(reinterpret_cast<const uint4*>(
                             A_in + ((static_cast<int64_t>(ct0) + r) * Hv + hv) * kBT) +
                         c8);
      }
    }
    rv = make_uint4(0, 0, 0, 0);
    if (tid < 128 && chunk_row_valid(tid >> 1, cvalid)) {
      rv = __ldg(reinterpret_cast<const uint4*>(V_in + (static_cast<int64_t>(ct0) + (tid >> 1)) * v_row_stride +
                                                v_head_offset + hv * kDim + vb * 16) +
                 (tid & 1));
    }
    rg = 0.0f;
    if (tid < kBT && chunk_row_valid(tid, cvalid)) {
      rg = __ldg(g_cumsum + (static_cast<int64_t>(ct0) + tid) * Hv + hv);
    }
  };
  const auto store_chunk = [&]() {
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int idx = tid + step * 256;
      *reinterpret_cast<uint4*>(s_k + (idx >> 4) * 144 + (idx & 15) * 8) = rk[step];
    }
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int idx = tid + step * 256;
      *reinterpret_cast<uint4*>(s_a + (idx >> 3) * 72 + (idx & 7) * 8) = ra[step];
    }
    if (tid < 128) *reinterpret_cast<uint4*>(s_v + (tid >> 1) * 16 + (tid & 1) * 8) = rv;
    if (tid < kBT) s_g[tid] = rg;
  };

  load_chunk(bos, min(kBT, seq_len));
  store_chunk();

  // Fragment positions of the chunk-row products (warps 0-3: chunk rows warp*16..+15, 16 cols).
  const int cr0 = warp * 16 + f.qp_m * 8 + f.acc_row0;
  const int cr1 = cr0 + 2;
  const int cc0 = f.qp_n * 8 + f.acc_col0;
  const int cc4 = cc0 + 4;

  for (int lc = 0; lc < num_c; ++lc) {
    const int t0 = bos + lc * kBT;
    const int valid_t = min(kBT, eos - t0);
    const int64_t ckpt_row = static_cast<int64_t>(c_base) + lc;

    *reinterpret_cast<__half2*>(s_h + h_r0 * 136 + h_c0) = __floats2half2_rn(h[0], h[1]);
    *reinterpret_cast<__half2*>(s_h + h_r1 * 136 + h_c0) = __floats2half2_rn(h[2], h[3]);
    *reinterpret_cast<__half2*>(s_h + h_r0 * 136 + h_c4) = __floats2half2_rn(h[4], h[5]);
    *reinterpret_cast<__half2*>(s_h + h_r1 * 136 + h_c4) = __floats2half2_rn(h[6], h[7]);
    __syncthreads();  // B1: s_h, s_k, s_a, s_v, s_g of this chunk are ready

    const float g_last = s_g[valid_t - 1];
    {
      // The fp16 state at the chunk start: prefix-cache checkpoint and kernel 3's input.
      __half* dst = ckpt_out + ((ckpt_row * Hv + hv) * kDim + vb * 16) * kDim;
      const int r = tid >> 4;
      const int c8 = tid & 15;
      *reinterpret_cast<uint4*>(dst + r * kDim + c8 * 8) =
          *reinterpret_cast<const uint4*>(s_h + r * 136 + c8 * 8);
    }
    // Prefetch the next chunk into registers; it lands during this chunk's work.
    const bool has_next = lc + 1 < num_c;
    if (has_next) load_chunk(t0 + kBT, min(kBT, eos - t0 - kBT));

    // delta = fp16(V - exp(g) (K H^T)) [64, 16], written over V.
    if (warp < 4) {
      float pr[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      const __half* k_ptr = s_k + (warp * 16 + f.qp_m * 8 + f.a_row) * 144;
      const __half* h_ptr = s_h + (f.qp_n * 8 + f.a_row) * 136;
#pragma unroll
      for (int kk = 0; kk < kDim; kk += 8) {
        const uint4 a = *reinterpret_cast<const uint4*>(k_ptr + kk);
        const uint4 b = *reinterpret_cast<const uint4*>(h_ptr + kk);
        GDN_MMA_RC(pr, a.x, a.y, b.x, b.y);
        GDN_MMA_RC(pr, a.z, a.w, b.z, b.w);
      }
#pragma unroll
      for (int half_row = 0; half_row < 2; ++half_row) {
        const int r = half_row ? cr1 : cr0;
        const float* p = pr + 2 * half_row;  // {p[0], p[1]} at cc0, {p[4], p[5]} at cc4
        const float e = exp2f(s_g[r] * kLog2e);
        __half2* v0p = reinterpret_cast<__half2*>(s_v + r * 16 + cc0);
        __half2* v4p = reinterpret_cast<__half2*>(s_v + r * 16 + cc4);
        const float2 v0 = __half22float2(*v0p);
        const float2 v4 = __half22float2(*v4p);
        *v0p = __floats2half2_rn(__fmaf_rn(-e, p[0], v0.x), __fmaf_rn(-e, p[1], v0.y));
        *v4p = __floats2half2_rn(__fmaf_rn(-e, p[4], v4.x), __fmaf_rn(-e, p[5], v4.y));
      }
    }
    __syncthreads();  // B2: delta ready

    // v_new = fp16(A_b delta) [64, 16]; the update operand fp16(v_new exp(g_last - g)).
    if (warp < 4) {
      float nv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      const __half* a_ptr = s_a + (warp * 16 + f.qp_m * 8 + f.a_row) * 72;
      const int b_col = f.qp_n * 8 + f.hi16 * 4;
      const int k_lim = (warp + 1) * 16;  // A_b is lower triangular
      for (int kk = 0; kk < k_lim; kk += 8) {
        const uint4 a = *reinterpret_cast<const uint4*>(a_ptr + kk);
        const uint2 b0 = *reinterpret_cast<const uint2*>(s_v + (kk + f.t4) * 16 + b_col);
        const uint2 b1 = *reinterpret_cast<const uint2*>(s_v + (kk + 4 + f.t4) * 16 + b_col);
        GDN_MMA_RR(nv, a.x, a.y, b0.x, b0.y);
        GDN_MMA_RR(nv, a.z, a.w, b1.x, b1.y);
      }
#pragma unroll
      for (int half_row = 0; half_row < 2; ++half_row) {
        const int r = half_row ? cr1 : cr0;
        const float* p = nv + 2 * half_row;
        const __half2 n0 = __floats2half2_rn(p[0], p[1]);
        const __half2 n4 = __floats2half2_rn(p[4], p[5]);
        __half2 s0 = __float2half2_rn(0.0f), s4 = s0;
        if (chunk_row_valid(r, valid_t)) {
          const float e = exp2f((g_last - s_g[r]) * kLog2e);
          const float2 f0 = __half22float2(n0);
          const float2 f4 = __half22float2(n4);
          s0 = __floats2half2_rn(f0.x * e, f0.y * e);
          s4 = __floats2half2_rn(f4.x * e, f4.y * e);
        }
        *reinterpret_cast<__half2*>(s_vnew + r * 16 + cc0) = n0;
        *reinterpret_cast<__half2*>(s_vnew + r * 16 + cc4) = n4;
        *reinterpret_cast<__half2*>(s_vsc + r * 16 + cc0) = s0;
        *reinterpret_cast<__half2*>(s_vsc + r * 16 + cc4) = s4;
      }
    }
    __syncthreads();  // B3: s_vnew, s_vsc ready; s_a, s_v, s_h are free

    if (tid < 128) {
      const int r = tid >> 1;
      const int c8 = tid & 1;
      if (chunk_row_valid(r, valid_t)) {
        *reinterpret_cast<uint4*>(vnew_out + ((static_cast<int64_t>(t0) + r) * Hv + hv) * kDim +
                                  vb * 16 + c8 * 8) =
            *reinterpret_cast<const uint4*>(s_vnew + r * 16 + c8 * 8);
      }
    }

    // H' = exp(g_last) H + fp16(v_new exp(g_last - g))^T K (TileLang's order: decay, then MMA).
    const float decay = exp2f(g_last * kLog2e);
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = h[i] * decay;
    {
      const int v_col = f.qp_m * 8 + f.hi16 * 4;
      const int k_col = warp * 16 + f.qp_n * 8 + f.hi16 * 4;
#pragma unroll
      for (int tt = 0; tt < kBT; tt += 4) {
        const uint2 a = *reinterpret_cast<const uint2*>(s_vsc + (tt + f.t4) * 16 + v_col);
        const uint2 b = *reinterpret_cast<const uint2*>(s_k + (tt + f.t4) * 144 + k_col);
        GDN_MMA_CR(h, a.x, a.y, b.x, b.y);
      }
    }

    if (has_next) {
      __syncthreads();  // B4: every warp is done with s_k, s_vsc and g_last
      store_chunk();
    }
  }

  if constexpr (kStateFp32) {
    float* sp = reinterpret_cast<float*>(state_raw) + st_off;
    *reinterpret_cast<float2*>(sp + h_r0 * kDim + h_c0) = make_float2(h[0], h[1]);
    *reinterpret_cast<float2*>(sp + h_r1 * kDim + h_c0) = make_float2(h[2], h[3]);
    *reinterpret_cast<float2*>(sp + h_r0 * kDim + h_c4) = make_float2(h[4], h[5]);
    *reinterpret_cast<float2*>(sp + h_r1 * kDim + h_c4) = make_float2(h[6], h[7]);
  } else {
    // s_h was last read before B2 of the final chunk, so every thread is past its readers.
    *reinterpret_cast<__half2*>(s_h + h_r0 * 136 + h_c0) = __floats2half2_rn(h[0], h[1]);
    *reinterpret_cast<__half2*>(s_h + h_r1 * 136 + h_c0) = __floats2half2_rn(h[2], h[3]);
    *reinterpret_cast<__half2*>(s_h + h_r0 * 136 + h_c4) = __floats2half2_rn(h[4], h[5]);
    *reinterpret_cast<__half2*>(s_h + h_r1 * 136 + h_c4) = __floats2half2_rn(h[6], h[7]);
    __syncthreads();
    __half* sp = reinterpret_cast<__half*>(state_raw) + st_off;
    const int r = tid >> 4;
    const int c8 = tid & 15;
    *reinterpret_cast<uint4*>(sp + r * kDim + c8 * 8) = *reinterpret_cast<const uint4*>(s_h + r * 136 + c8 * 8);
  }
}

// ---------------------------------------------------------------------------------------------
// Kernel 3: output per chunk and value head. grid (chunks, Hv), 256 threads.
// ---------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2) chunk_output_kernel(
    const __half* __restrict__ Q_in,
    const __half* __restrict__ K_in,
    const __half* __restrict__ vnew_in,
    const __half* __restrict__ ckpt_in,  // [chunks, Hv, V, K]
    const float* __restrict__ g_cumsum,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_indices,
    const int32_t* __restrict__ chunk_offsets,
    const int32_t* __restrict__ state_indices,
    __half* __restrict__ O_out,
    float scale,
    int Hq,
    int Hv) {
  const int cid = blockIdx.x;
  const int hv = blockIdx.y;
  const int hq = hv / (Hv / Hq);
  const int seq = chunk_indices[cid * 2];
  const int loc_c = chunk_indices[cid * 2 + 1];
  const int bos = cu_seqlens[seq];
  const int eos = cu_seqlens[seq + 1];
  const int t0 = bos + loc_c * kBT;
  const int valid_t = min(kBT, eos - t0);
  if (valid_t <= 0) return;
  const int tid = threadIdx.x;
  if (state_indices[seq] < 0) {
    for (int idx = tid; idx < valid_t * 16; idx += 256) {
      *reinterpret_cast<uint4*>(O_out + ((static_cast<int64_t>(t0) + (idx >> 4)) * Hv + hv) * kDim +
                                (idx & 15) * 8) = make_uint4(0, 0, 0, 0);
    }
    return;
  }
  const int64_t ckpt_row = static_cast<int64_t>(chunk_offsets[seq]) + loc_c;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const Frag f(lane);

  __shared__ __align__(16) __half s_q[kBT * 136];
  __shared__ __align__(16) union {
    __half k[kBT * 136];
    __half h[64 * 136];
    __half v[kBT * 80];
    __half o[kBT * 64];
  } s_buf;
  __shared__ __align__(16) __half s_a[kBT * 72];
  __shared__ float s_g[kBT];
  __shared__ float s_qs[kBT];

  if (tid < kBT) {
    s_g[tid] = (tid < valid_t) ? __ldg(g_cumsum + (static_cast<int64_t>(t0) + tid) * Hv + hv) : 0.0f;
  }
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int idx = tid + step * 256;
    const int r = idx >> 4;
    const int c8 = idx & 15;
    uint4 qv = make_uint4(0, 0, 0, 0), kv = make_uint4(0, 0, 0, 0);
    if (r < valid_t) {
      const int64_t off = ((static_cast<int64_t>(t0) + r) * Hq + hq) * kDim;
      qv = __ldg(reinterpret_cast<const uint4*>(Q_in + off) + c8);
      kv = __ldg(reinterpret_cast<const uint4*>(K_in + off) + c8);
    }
    *reinterpret_cast<uint4*>(s_q + r * 136 + c8 * 8) = qv;
    *reinterpret_cast<uint4*>(s_buf.k + r * 136 + c8 * 8) = kv;
  }
  __syncthreads();

  // S[r, c] = fp16((Q K^T)[r, c] exp2((g_r - g_c) log2e) scale), causal, rows < valid_t.
  const int rr0 = wm * 16 + f.qp_m * 8 + f.acc_row0;
  const int rr1 = rr0 + 2;
  {
    const float gr0 = s_g[rr0];
    const float gr1 = s_g[rr1];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int bc = wn * 32 + nt * 16;
      const int c0 = bc + f.qp_n * 8 + f.acc_col0;
      const int c4 = c0 + 4;
      float sc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      if (wm * 16 + 15 >= bc) {
        const __half* a_ptr = s_q + (wm * 16 + f.qp_m * 8 + f.a_row) * 136;
        const __half* b_ptr = s_buf.k + (bc + f.qp_n * 8 + f.a_row) * 136;
#pragma unroll
        for (int kk = 0; kk < kDim; kk += 8) {
          const uint4 a = *reinterpret_cast<const uint4*>(a_ptr + kk);
          const uint4 b = *reinterpret_cast<const uint4*>(b_ptr + kk);
          GDN_MMA_RC(sc, a.x, a.y, b.x, b.y);
          GDN_MMA_RC(sc, a.z, a.w, b.z, b.w);
        }
      }
      const int cols[4] = {c0, c0 + 1, c4, c4 + 1};
      float s0[4], s1[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = cols[j];
        const int i0 = (j & 1) + (j >> 1) * 4;  // acc index of (rr0, c)
        s0[j] = (rr0 < valid_t && c <= rr0) ? sc[i0] * exp2f((gr0 - s_g[c]) * kLog2e) * scale : 0.f;
        s1[j] = (rr1 < valid_t && c <= rr1) ? sc[i0 + 2] * exp2f((gr1 - s_g[c]) * kLog2e) * scale : 0.f;
      }
      *reinterpret_cast<__half2*>(s_a + rr0 * 72 + c0) = __floats2half2_rn(s0[0], s0[1]);
      *reinterpret_cast<__half2*>(s_a + rr1 * 72 + c0) = __floats2half2_rn(s1[0], s1[1]);
      *reinterpret_cast<__half2*>(s_a + rr0 * 72 + c4) = __floats2half2_rn(s0[2], s0[3]);
      *reinterpret_cast<__half2*>(s_a + rr1 * 72 + c4) = __floats2half2_rn(s1[2], s1[3]);
    }
  }
  if (tid < kBT) s_qs[tid] = scale * exp2f(s_g[tid] * kLog2e);
  __syncthreads();

  const int k_lim = (wm + 1) * 16;  // S is lower triangular
  const __half* h_base = ckpt_in + (ckpt_row * Hv + hv) * kDim * kDim;
  const float qs0 = s_qs[rr0];
  const float qs1 = s_qs[rr1];
#pragma unroll 1
  for (int vh = 0; vh < 2; ++vh) {
    const __half* h_src = h_base + vh * 64 * kDim;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int idx = tid + step * 256;
      const int vr = idx >> 4;
      const int c8 = idx & 15;
      *reinterpret_cast<uint4*>(s_buf.h + vr * 136 + c8 * 8) =
          __ldg(reinterpret_cast<const uint4*>(h_src + vr * kDim) + c8);
    }
    __syncthreads();

    uint4 v_regs[2];
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int idx = tid + step * 256;
      const int r = idx >> 3;
      const int c8 = idx & 7;
      v_regs[step] = make_uint4(0, 0, 0, 0);
      if (r < valid_t) {
        v_regs[step] = __ldg(reinterpret_cast<const uint4*>(
                                 vnew_in + ((static_cast<int64_t>(t0) + r) * Hv + hv) * kDim + vh * 64) +
                             c8);
      }
    }

    // O = (Q H^T) * (scale exp(g)), then O += S v_new.
    float o[2][8];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int i = 0; i < 8; ++i) o[j][i] = 0.f;
    {
      const __half* q_ptr = s_q + (wm * 16 + f.qp_m * 8 + f.a_row) * 136;
      const __half* h_ptr0 = s_buf.h + (wn * 32 + f.qp_n * 8 + f.a_row) * 136;
      const __half* h_ptr1 = h_ptr0 + 16 * 136;
#pragma unroll
      for (int kk = 0; kk < kDim; kk += 8) {
        const uint4 a = *reinterpret_cast<const uint4*>(q_ptr + kk);
        const uint4 b0 = *reinterpret_cast<const uint4*>(h_ptr0 + kk);
        const uint4 b1 = *reinterpret_cast<const uint4*>(h_ptr1 + kk);
        GDN_MMA_RC(o[0], a.x, a.y, b0.x, b0.y);
        GDN_MMA_RC(o[1], a.x, a.y, b1.x, b1.y);
        GDN_MMA_RC(o[0], a.z, a.w, b0.z, b0.w);
        GDN_MMA_RC(o[1], a.z, a.w, b1.z, b1.w);
      }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      o[j][0] = o[j][0] * qs0; o[j][1] = o[j][1] * qs0;
      o[j][4] = o[j][4] * qs0; o[j][5] = o[j][5] * qs0;
      o[j][2] = o[j][2] * qs1; o[j][3] = o[j][3] * qs1;
      o[j][6] = o[j][6] * qs1; o[j][7] = o[j][7] * qs1;
    }
    __syncthreads();  // every warp is done with s_buf.h
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int idx = tid + step * 256;
      *reinterpret_cast<uint4*>(s_buf.v + (idx >> 3) * 80 + (idx & 7) * 8) = v_regs[step];
    }
    __syncthreads();
    {
      const __half* a_ptr = s_a + (wm * 16 + f.qp_m * 8 + f.a_row) * 72;
      const int v_col0 = wn * 32 + f.qp_n * 8 + f.hi16 * 4;
      const int v_col1 = v_col0 + 16;
      for (int kk = 0; kk < k_lim; kk += 8) {
        const uint4 a = *reinterpret_cast<const uint4*>(a_ptr + kk);
        const uint2 v00 = *reinterpret_cast<const uint2*>(s_buf.v + (kk + f.t4) * 80 + v_col0);
        const uint2 v01 = *reinterpret_cast<const uint2*>(s_buf.v + (kk + f.t4) * 80 + v_col1);
        const uint2 v10 = *reinterpret_cast<const uint2*>(s_buf.v + (kk + 4 + f.t4) * 80 + v_col0);
        const uint2 v11 = *reinterpret_cast<const uint2*>(s_buf.v + (kk + 4 + f.t4) * 80 + v_col1);
        GDN_MMA_RR(o[0], a.x, a.y, v00.x, v00.y);
        GDN_MMA_RR(o[1], a.x, a.y, v01.x, v01.y);
        GDN_MMA_RR(o[0], a.z, a.w, v10.x, v10.y);
        GDN_MMA_RR(o[1], a.z, a.w, v11.x, v11.y);
      }
    }
    __syncthreads();  // every warp is done with s_buf.v
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c0 = wn * 32 + j * 16 + f.qp_n * 8 + f.acc_col0;
      const int c4 = c0 + 4;
      *reinterpret_cast<__half2*>(s_buf.o + rr0 * 64 + c0) = __floats2half2_rn(o[j][0], o[j][1]);
      *reinterpret_cast<__half2*>(s_buf.o + rr1 * 64 + c0) = __floats2half2_rn(o[j][2], o[j][3]);
      *reinterpret_cast<__half2*>(s_buf.o + rr0 * 64 + c4) = __floats2half2_rn(o[j][4], o[j][5]);
      *reinterpret_cast<__half2*>(s_buf.o + rr1 * 64 + c4) = __floats2half2_rn(o[j][6], o[j][7]);
    }
    __syncwarp();
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int idx = lane + step * 32;
      const int r = wm * 16 + (idx >> 2);
      const int c8 = wn * 4 + (idx & 3);
      if (r < valid_t) {
        *reinterpret_cast<uint4*>(O_out + ((static_cast<int64_t>(t0) + r) * Hv + hv) * kDim + vh * 64 +
                                  c8 * 8) = *reinterpret_cast<const uint4*>(s_buf.o + r * 64 + c8 * 8);
      }
    }
    if (vh == 0) __syncthreads();  // s_buf.o is read before the next s_buf.h load
  }
}

// ---------------------------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------------------------
// Tensors read or written with 16-byte vector accesses need a 16-byte aligned base; the gates
// and index tables are read one element at a time (align 4).
void check_cuda_tensor(const torch::Tensor& t, const char* name, at::ScalarType dtype, const at::Device& dev,
                       int64_t align = 16) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.device() == dev, name, " must be on ", dev);
  TORCH_CHECK(t.scalar_type() == dtype, name, " must be ", dtype, ", got ", t.scalar_type());
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0, name, " must be ", align, "-byte aligned");
}

void check_shape(const torch::Tensor& t, const char* name, std::initializer_list<int64_t> shape) {
  TORCH_CHECK(t.dim() == static_cast<int64_t>(shape.size()), name, " must have ", shape.size(), " dims, got ",
              t.sizes());
  int i = 0;
  for (int64_t s : shape) {
    TORCH_CHECK(t.size(i) == s, name, " has shape ", t.sizes(), ", dim ", i, " must be ", s);
    ++i;
  }
}

// Validates everything that does not need the device values of the index tables. The tables
// must come from one cu_seqlens: prepare_chunk_indices / prepare_chunk_offsets with chunk 64.
void check_common(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& g_cumsum,
                  const torch::Tensor& beta, const torch::Tensor& cu_seqlens,
                  const torch::Tensor& chunk_indices, int64_t* T_out, int64_t* Hq_out, int64_t* Hv_out) {
  const at::Device dev = q.device();
  check_cuda_tensor(q, "q", at::kHalf, dev);
  check_cuda_tensor(k, "k", at::kHalf, dev);
  TORCH_CHECK(q.dim() == 4 && q.size(0) == 1 && q.size(3) == kDim, "q must be [1, T, Hq, 128], got ", q.sizes());
  const int64_t T = q.size(1);
  const int64_t Hq = q.size(2);
  check_shape(k, "k", {1, T, Hq, kDim});
  check_cuda_tensor(g_cumsum, "g_cumsum", at::kFloat, dev, 4);
  TORCH_CHECK(g_cumsum.dim() == 3 && g_cumsum.size(0) == 1 && g_cumsum.size(1) == T,
              "g_cumsum must be [1, T, Hv], got ", g_cumsum.sizes());
  const int64_t Hv = g_cumsum.size(2);
  check_shape(beta, "beta", {1, T, Hv});
  check_cuda_tensor(beta, "beta", at::kFloat, dev, 4);
  TORCH_CHECK(Hq > 0 && Hv > 0 && Hv % Hq == 0, "value heads (", Hv, ") must be a multiple of key heads (", Hq, ")");
  check_cuda_tensor(cu_seqlens, "cu_seqlens", at::kInt, dev, 4);
  TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.numel() >= 2, "cu_seqlens must be [sequences + 1]");
  check_cuda_tensor(chunk_indices, "chunk_indices", at::kInt, dev, 4);
  TORCH_CHECK(chunk_indices.dim() == 2 && chunk_indices.size(1) == 2, "chunk_indices must be [chunks, 2]");
  TORCH_CHECK(T < (int64_t{1} << 31) && chunk_indices.size(0) < (int64_t{1} << 31), "too many tokens");
  *T_out = T;
  *Hq_out = Hq;
  *Hv_out = Hv;
}

// stage_mask bit 0: kernel 1, bit 1: kernel 2, bit 2: kernel 3 (bench and tests run them alone).
void run(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g_cumsum, torch::Tensor beta,
         torch::Tensor state, torch::Tensor state_indices, torch::Tensor cu_seqlens, torch::Tensor chunk_indices,
         torch::Tensor chunk_offsets, torch::Tensor a_buf, torch::Tensor vnew_buf,
         torch::Tensor checkpoints, torch::Tensor out, double scale, bool packed_v, int64_t stage_mask) {
  int64_t T, Hq, Hv;
  check_common(q, k, g_cumsum, beta, cu_seqlens, chunk_indices, &T, &Hq, &Hv);
  const at::Device dev = q.device();
  const int64_t N = cu_seqlens.numel() - 1;
  const int64_t C = chunk_indices.size(0);

  int64_t v_row_stride, v_head_offset;
  check_cuda_tensor(v, "v", at::kHalf, dev);
  if (packed_v) {
    check_shape(v, "packed v", {T, 2 * Hq * kDim + Hv * kDim});
    v_row_stride = v.size(1);
    v_head_offset = 2 * Hq * kDim;
  } else {
    check_shape(v, "v", {1, T, Hv, kDim});
    v_row_stride = Hv * kDim;
    v_head_offset = 0;
  }

  TORCH_CHECK(state.is_cuda() && state.device() == dev, "state must be on ", dev);
  TORCH_CHECK(state.scalar_type() == at::kHalf || state.scalar_type() == at::kFloat,
              "state must be fp16 or fp32, got ", state.scalar_type());
  TORCH_CHECK(state.dim() == 4 && state.size(1) == Hv && state.size(2) == kDim && state.size(3) == kDim,
              "state must be [slots, Hv, 128, 128], got ", state.sizes());
  TORCH_CHECK(state.stride(3) == 1 && state.stride(2) == kDim && state.stride(1) == kDim * kDim,
              "state rows of one slot must be contiguous [Hv, 128, 128]");
  TORCH_CHECK(state.size(0) == 1 || state.stride(0) >= Hv * kDim * kDim, "state slots overlap");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(state.data_ptr()) % 16 == 0 &&
                  (state.stride(0) * state.element_size()) % 16 == 0,
              "state base and slot stride must be 16-byte aligned");

  check_cuda_tensor(state_indices, "state_indices", at::kInt, dev, 4);
  check_shape(state_indices, "state_indices", {N});
  check_cuda_tensor(chunk_offsets, "chunk_offsets", at::kInt, dev, 4);
  check_shape(chunk_offsets, "chunk_offsets", {N + 1});
  TORCH_CHECK(N <= 65535, "at most 65535 sequences per call");
  check_cuda_tensor(a_buf, "a_buf", at::kHalf, dev);
  check_shape(a_buf, "a_buf", {1, T, Hv, kBT});
  check_cuda_tensor(vnew_buf, "vnew_buf", at::kHalf, dev);
  check_shape(vnew_buf, "vnew_buf", {1, T, Hv, kDim});
  check_cuda_tensor(checkpoints, "checkpoints", at::kHalf, dev);
  check_shape(checkpoints, "checkpoints", {1, C, Hv, kDim, kDim});
  check_cuda_tensor(out, "out", at::kHalf, dev);
  check_shape(out, "out", {1, T, Hv, kDim});
  TORCH_CHECK(stage_mask >= 1 && stage_mask <= 7, "stage_mask must be 1..7");

  if (C == 0 || N == 0) return;
  const c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto half_ptr = [](torch::Tensor& t) { return reinterpret_cast<__half*>(t.data_ptr()); };
  const auto chalf_ptr = [](const torch::Tensor& t) { return reinterpret_cast<const __half*>(t.data_ptr()); };

  if (stage_mask & 1) {
    chunk_a_kernel<0><<<dim3(C, Hv), 256, 0, stream>>>(
        chalf_ptr(k), g_cumsum.data_ptr<float>(), beta.data_ptr<float>(), cu_seqlens.data_ptr<int32_t>(),
        chunk_indices.data_ptr<int32_t>(), state_indices.data_ptr<int32_t>(), half_ptr(a_buf), static_cast<int>(Hq),
        static_cast<int>(Hv));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (stage_mask & 2) {
    const dim3 grid(kDim / 16, Hv, N);
    if (state.scalar_type() == at::kFloat) {
      chunk_state_kernel<true><<<grid, 256, 0, stream>>>(
          chalf_ptr(k), chalf_ptr(v), chalf_ptr(a_buf), g_cumsum.data_ptr<float>(), state.data_ptr(),
          state.stride(0), state_indices.data_ptr<int32_t>(), cu_seqlens.data_ptr<int32_t>(),
          chunk_offsets.data_ptr<int32_t>(), half_ptr(checkpoints), half_ptr(vnew_buf), static_cast<int>(Hq),
          static_cast<int>(Hv), v_row_stride, v_head_offset);
    } else {
      chunk_state_kernel<false><<<grid, 256, 0, stream>>>(
          chalf_ptr(k), chalf_ptr(v), chalf_ptr(a_buf), g_cumsum.data_ptr<float>(), state.data_ptr(),
          state.stride(0), state_indices.data_ptr<int32_t>(), cu_seqlens.data_ptr<int32_t>(),
          chunk_offsets.data_ptr<int32_t>(), half_ptr(checkpoints), half_ptr(vnew_buf), static_cast<int>(Hq),
          static_cast<int>(Hv), v_row_stride, v_head_offset);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (stage_mask & 4) {
    chunk_output_kernel<<<dim3(C, Hv), 256, 0, stream>>>(
        chalf_ptr(q), chalf_ptr(k), chalf_ptr(vnew_buf), chalf_ptr(checkpoints), g_cumsum.data_ptr<float>(),
        cu_seqlens.data_ptr<int32_t>(), chunk_indices.data_ptr<int32_t>(), chunk_offsets.data_ptr<int32_t>(),
        state_indices.data_ptr<int32_t>(), half_ptr(out), static_cast<float>(scale), static_cast<int>(Hq),
        static_cast<int>(Hv));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

// Kernel 1's fp16 inverse without decay or beta, laid out as TileLang's `_kkt_inverse_kernel`
// output [1, T, Hv, 64] (rows past each sequence's end are not written). Test entry point.
void kkt_inverse(torch::Tensor k, torch::Tensor beta, torch::Tensor cu_seqlens, torch::Tensor chunk_indices,
                 torch::Tensor inverse) {
  int64_t T, Hq, Hv;
  check_common(k, k, beta, beta, cu_seqlens, chunk_indices, &T, &Hq, &Hv);
  check_cuda_tensor(inverse, "inverse", at::kHalf, k.device());
  check_shape(inverse, "inverse", {1, T, Hv, kBT});
  const int64_t C = chunk_indices.size(0);
  if (C == 0) return;
  const c10::cuda::CUDAGuard guard(k.device());
  chunk_a_kernel<2><<<dim3(C, Hv), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(k.data_ptr()), beta.data_ptr<float>(), beta.data_ptr<float>(),
      cu_seqlens.data_ptr<int32_t>(), chunk_indices.data_ptr<int32_t>(), nullptr,
      reinterpret_cast<__half*>(inverse.data_ptr()), static_cast<int>(Hq), static_cast<int>(Hv));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace sm70_gdn_chunk_prefill

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &sm70_gdn_chunk_prefill::run, "SM70 GDN chunked prefill (kernels 1-3)");
  m.def("kkt_inverse", &sm70_gdn_chunk_prefill::kkt_inverse, "kernel 1's raw fp16 inverse (tests)");
}
