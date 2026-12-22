// SPDX-License-Identifier: Apache-2.0
// Grouped NVFP4 MoE GEMMs for prefill on Volta (SM70), reading the SM70 Marlin
// NVFP4 packs and scale bytes in place.
// Design after haohervchb/sglang-V100's sm70_nvfp4_moe_prefill.cu (Apache-2.0); rewritten here.
//
// Rows are the padded expert-sorted order of moe_align_block_size (blocks of
// kBM rows, one expert per block; a row holds the route index "slot" = token *
// top_k + k, or a padding sentinel >= num_valid).
//
//   gate_up: C[pos][n] = fp16(chain_k(x[slot / top_k][k] * W13[e][k][n]) * g13[e])
//            for every valid row pos of the sorted order (padding rows untouched)
//   down:    D[slot][n] = fp16((chain_k(act[pos][k] * W2[e][k][n]) * w[slot]) * g2[e])
//            with act in the sorted order, D indexed by route
//
// chain_k: for each stage of 32 k (k = 32s .. 32s + 31) one mma.m8n8k4
// (f16 x f16 -> f32) accumulator chain from +0 over its 8 k-steps in ascending
// order (each step takes k .. k + 3); the stage results are added in fp32,
// rounding to nearest, from +0 in ascending s. Volta's mma truncates when it
// accumulates, so one chain over all of K builds up an error biased toward
// zero; restarting it every 32 k and adding the stages with ordinary fp32 adds
// keeps the result closer to the exact sum than marlin_v100's at the measured
// M. The weight element is (fp4 code * 2^-14) * (scale * 2^7) in fp16, exact.
// The sequence of operations for one output element depends only on K, never
// on the tile height, the block a row lands in or the other rows of the
// launch: the output is batch invariant and deterministic. The rounding
// points are Marlin's (fused_marlin_moe).
//
// Blocks whose expert id is outside [0, E) do no GEMM. In down they write zero
// rows for the routes whose id is >= 0 there: moe_align_block_size with
// map_invalid_experts_to_sentinel puts ids >= E into the -1 bucket, and the
// masked route sum skips only negative ids.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_fp16.h>

namespace sglang {

namespace device::sm70_nvfp4_moe_prefill::ptx {

// D = A * B + D, A 8x4 row-major, B 4x8 row-major, f32 accumulators. Per quad
// pair q = (lane / 4) % 4, j = lane % 4, h = lane / 16: the lane holds
// A[j + 4h][0..3] and B[j][4h..4h + 3] of its quad pair's 8x4 and 4x8 blocks;
// d[i] = D[(lane & 1) + (i & 2) + 4h][(i & 4) + (lane & 2) + (i & 1)].
SGL_DEVICE void
mma_sync_m8n8k4_row_row_f32_f16_f16_f32(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// D = A * B (C = +0): the first k-step of a stage chain.
SGL_DEVICE void
mma_sync_m8n8k4_row_row_f32_f16_f16_zero(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  const float z = 0.0f;
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%12,%12,%12,%12,%12,%12,%12,%12};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "f"(z));
}

}  // namespace device::sm70_nvfp4_moe_prefill::ptx

namespace sm70_nvfp4_moe_prefill {

inline constexpr int kWarp = 32;
inline constexpr int kGroupK = 16;            // NVFP4 scale group = Marlin k-tile
inline constexpr int kStageK = 2 * kGroupK;   // k per pipeline stage
inline constexpr int kTileCols = 64;          // one warp's columns
inline constexpr int kTileWords = kGroupK * kTileCols / 8;  // words of one 64-column tile per group
inline constexpr int kAStride = kStageK + 8;  // halves: 80-byte rows, conflict-free fragment loads
inline constexpr int kOutStride = kTileCols + 8;  // halves: epilogue staging row

template <int kBM, int kWM, int kWN>
struct alignas(16) Smem {
  static constexpr int kEpiRows = 8;  // epilogue rows per warp and pass
  struct Stage {
    alignas(16) __half a[kBM * kAStride];
    alignas(16) uint32_t b[2][kWN][kTileWords];  // [group][tile][k row * 8 + qword]
    alignas(16) uint8_t s[2][kWN * kTileCols];   // [group][column], Marlin byte order
  };
  Stage buf[2];
  alignas(16) __half out[kWM * kWN][kEpiRows * kOutStride];  // per-warp epilogue staging
  int32_t slot[kBM];  // route index of each row, -1 for padding
  float weight[kBM];  // down: router weight of each row
};

struct Params {
  const __half* a;              // gate_up: x [M, K]; down: act [P, K], sorted order
  const uint32_t* bq;           // Marlin NVFP4 pack [E, K / 16, 2N]
  const uint8_t* bs;            // SM70 Marlin scale bytes [E, K / 16, N]
  const float* gscale;          // [E]
  const int32_t* sorted_ids;    // [P]
  const int32_t* expert_ids;    // [P / kBM]
  const int32_t* num_post_pad;  // [1]
  const float* topk_weights;    // down: [S]
  const int32_t* topk_ids;      // down: [S]
  __half* c;                    // gate_up: [P, N] sorted order; down: [S, N]
  int32_t num_valid;            // S = M * top_k
  int32_t num_experts;
  int32_t n;
  int32_t k;
  int32_t top_k;
};

// Same bit operations as dequant_fp4x8 in sm70_nvfp4_moe_decode.cu: v[p]
// holds columns (2p, 2p + 1) of the word as fp16 code * 2^-14, exact.
SGL_DEVICE void dequant_fp4x8(uint32_t packed, uint32_t (&v)[4]) {
  const uint32_t even = ((packed << 1) & 0x0e0e0e0eu) | ((packed << 4) & 0x80808080u);
  packed >>= 4;
  const uint32_t odd = ((packed << 1) & 0x0e0e0e0eu) | ((packed << 4) & 0x80808080u);
  v[0] = __byte_perm(even, 0, 0x2404);
  v[1] = __byte_perm(odd, 0, 0x2404);
  v[2] = __byte_perm(even, 0, 0x3414);
  v[3] = __byte_perm(odd, 0, 0x3414);
}

// Scale bytes of 8 columns, stored [0, 2, 1, 3] per 4; byte << 7 is the fp16
// of scale * 2^7. Pair p matches dequant_fp4x8's v[p] (expand_scales8 in
// sm70_nvfp4_moe_decode.cu).
SGL_DEVICE void expand_scales8(uint2 raw, uint32_t (&out)[4]) {
  out[0] = __byte_perm(raw.x, 0, 0x4240) << 7;
  out[1] = __byte_perm(raw.x, 0, 0x4341) << 7;
  out[2] = __byte_perm(raw.y, 0, 0x4240) << 7;
  out[3] = __byte_perm(raw.y, 0, 0x4341) << 7;
}

// fp4 value (2 significant bits) times scale (4 significant bits): exact in fp16.
SGL_DEVICE uint32_t hmul2_bits(uint32_t a, uint32_t b) {
  const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}

// Shared-memory index (tile, k row, qword) of word w of one k-group of the
// CTA's columns, which Marlin stores as macro tiles of 64 * kSub columns: per
// k row 8 * kSub words, word = qword * kSub + tile % kSub.
template <int kSub>
SGL_DEVICE int smem_word(int w) {
  constexpr int kMacroWords = kTileWords * kSub;
  const int macro = w / kMacroWords;
  const int rem = w % kMacroWords;
  const int r = rem / (8 * kSub);
  const int qword = (rem % (8 * kSub)) / kSub;
  const int tile = macro * kSub + rem % kSub;
  return tile * kTileWords + r * 8 + qword;
}

/// One CTA: kBM sorted rows of one expert x kNC chunks of 64 * kWN columns.
/// Warp (wm, wn) computes rows wm * kBM / kWM .. + kBM / kWM of 64-column
/// tile wn of the current chunk. Lane (q, j, h) dequantizes, per 4-k step,
/// the word of k row j and qword 2q + h; its low 4 columns feed the first
/// 8x32 mma column block, its high 4 the second. So output column
/// (2q + h') * 8 + 4 * nt + c of the tile comes from lane half h' of quad pair
/// q. The pipeline runs over (chunk, k-stage) pairs, so a chunk's first stage
/// loads while the previous chunk finishes. kOcc: resident CTAs per SM the
/// register allocation must allow.
template <int kBM, int kWM, int kWN, int kSub, int kNC, int kOcc, bool kDown>
__global__ void __launch_bounds__(kWM* kWN* kWarp, kOcc) grouped_gemm_kernel(const Params p) {
  static_assert(kBM % (8 * kWM) == 0 && kBM >= 8 && kBM <= 64);
  static_assert(kWN % kSub == 0, "a chunk covers whole Marlin macro tiles");
  constexpr int kThreads = kWM * kWN * kWarp;
  constexpr int kRW = kBM / kWM;  // rows per warp
  constexpr int kMB = kRW / 8;
  constexpr int kChunkCols = kWN * kTileCols;
  constexpr int kAChunks = kBM * (kStageK / 8);  // 16-byte A loads per stage
  constexpr int kALoads = (kAChunks + kThreads - 1) / kThreads;
  constexpr int kBHalf = kWN * kTileWords / 4;  // 16-byte B loads per group and stage
  static_assert((2 * kBHalf) % kThreads == 0);
  constexpr int kBLoads = 2 * kBHalf / kThreads;
  constexpr int kSChunks = 2 * kChunkCols / 16;  // 16-byte scale loads per stage
  static_assert(kSChunks <= kThreads);
  using S = Smem<kBM, kWM, kWN>;
  constexpr int kEpiRows = S::kEpiRows;

  __shared__ S sm;

  const int blk = blockIdx.y;
  const int n0 = blockIdx.x * (kNC * kChunkCols);
  if (blk * kBM >= __ldg(p.num_post_pad)) return;
  const int expert = __ldg(p.expert_ids + blk);
  const int tid = threadIdx.x;
  const int warp = tid / kWarp;
  const int lane = tid % kWarp;
  const int wm = warp / kWN;
  const int wn = warp % kWN;

  if (expert < 0 || expert >= p.num_experts) {
    if constexpr (kDown) {
      for (int r = warp; r < kBM; r += kWM * kWN) {
        const int slot = __ldg(p.sorted_ids + blk * kBM + r);
        if (slot >= 0 && slot < p.num_valid && __ldg(p.topk_ids + slot) >= 0) {
          uint4* dst = reinterpret_cast<uint4*>(p.c + static_cast<int64_t>(slot) * p.n + n0);
          for (int i = lane; i < kNC * kChunkCols / 8; i += kWarp)
            dst[i] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    return;
  }

  for (int r = tid; r < kBM; r += kThreads) {
    const int slot = __ldg(p.sorted_ids + blk * kBM + r);
    const bool valid = slot >= 0 && slot < p.num_valid;
    sm.slot[r] = valid ? slot : -1;
    if constexpr (kDown) sm.weight[r] = valid ? __ldg(p.topk_weights + slot) : 0.0f;
  }
  __syncthreads();

  // Per-thread load assignments, fixed over the loop. Offsets are in elements
  // (the host checks they fit in int32); an A offset of -1 loads zeros.
  int a_off[kALoads];
#pragma unroll
  for (int i = 0; i < kALoads; ++i) {
    const int u = tid + i * kThreads;
    const int row = u / (kStageK / 8);
    a_off[i] = -1;
    if (u < kAChunks) {
      const int slot = sm.slot[row];
      if (slot >= 0) a_off[i] = (kDown ? blk * kBM + row : slot / p.top_k) * p.k + (u % (kStageK / 8)) * 8;
    }
  }
  const int groups = p.k / kGroupK;
  const uint32_t* b_base = p.bq + static_cast<int64_t>(expert) * groups * (2 * p.n) + 2 * n0;
  const uint8_t* s_base = p.bs + static_cast<int64_t>(expert) * groups * p.n + n0;
  int b_off[kBLoads];
#pragma unroll
  for (int i = 0; i < kBLoads; ++i) {
    const int u = tid + i * kThreads;
    b_off[i] = (u / kBHalf) * (2 * p.n) + 4 * (u % kBHalf);
  }
  const int s_group = tid / (kSChunks / 2);
  const int s_col = (tid % (kSChunks / 2)) * 16;
  const int s_off = s_group * p.n + s_col;

  uint4 ra[kALoads];
  uint4 rb[kBLoads];
  uint4 rs = make_uint4(0u, 0u, 0u, 0u);
  // Load k-stage ks (k-groups 2ks, 2ks + 1) of column chunk c into registers.
  auto load_stage = [&](int c, int ks) {
    const int k0 = ks * kStageK;
#pragma unroll
    for (int i = 0; i < kALoads; ++i)
      ra[i] = a_off[i] >= 0 ? __ldg(reinterpret_cast<const uint4*>(p.a + a_off[i] + k0)) : make_uint4(0u, 0u, 0u, 0u);
    const int bstage = ks * (4 * p.n) + c * (2 * kChunkCols);
#pragma unroll
    for (int i = 0; i < kBLoads; ++i)
      rb[i] = __ldg(reinterpret_cast<const uint4*>(b_base + bstage + b_off[i]));
    if (tid < kSChunks)
      rs = __ldg(reinterpret_cast<const uint4*>(s_base + ks * (2 * p.n) + c * kChunkCols + s_off));
  };
  auto store_stage = [&](int b) {
    typename S::Stage& st = sm.buf[b];
#pragma unroll
    for (int i = 0; i < kALoads; ++i) {
      const int u = tid + i * kThreads;
      if (u < kAChunks)
        *reinterpret_cast<uint4*>(st.a + (u / (kStageK / 8)) * kAStride + (u % (kStageK / 8)) * 8) = ra[i];
    }
#pragma unroll
    for (int i = 0; i < kBLoads; ++i) {
      const int u = tid + i * kThreads;
      const int w = 4 * (u % kBHalf);
      uint32_t* dst = &st.b[u / kBHalf][0][0];
      dst[smem_word<kSub>(w + 0)] = rb[i].x;
      dst[smem_word<kSub>(w + 1)] = rb[i].y;
      dst[smem_word<kSub>(w + 2)] = rb[i].z;
      dst[smem_word<kSub>(w + 3)] = rb[i].w;
    }
    if (tid < kSChunks) *reinterpret_cast<uint4*>(&st.s[s_group][s_col]) = rs;
  };

  const int q = (lane >> 2) & 3;
  const int j = lane & 3;
  const int h = lane >> 4;
  const int qword = 2 * q + h;
  const int kstages = p.k / kStageK;

  int next_c = 0, next_ks = 0;  // next stage to load
  load_stage(0, 0);
  store_stage(0);
  if (++next_ks == kstages) next_ks = 0, ++next_c;
  __syncthreads();
  int b = 0;
  for (int c = 0; c < kNC; ++c) {
    float acc[kMB][2][8];  // this stage's mma chain
    float tot[kMB][2][8];  // round-to-nearest fp32 sum of the stage chains
#pragma unroll
    for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        tot[mb][0][i] = 0.0f, tot[mb][1][i] = 0.0f;

    for (int ks = 0; ks < kstages; ++ks) {
      const bool more = next_c < kNC;
      if (more) load_stage(next_c, next_ks);
      const typename S::Stage& st = sm.buf[b];
      const __half* a_lane = st.a + (wm * kRW + j + 4 * h) * kAStride;
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        uint32_t sc[4];
        expand_scales8(*reinterpret_cast<const uint2*>(&st.s[g][wn * kTileCols + qword * 8]), sc);
        const uint32_t* bw = &st.b[g][wn][0];
#pragma unroll
        for (int kk = 0; kk < kGroupK; kk += 4) {
          uint32_t v[4];
          dequant_fp4x8(bw[(kk + j) * 8 + qword], v);
#pragma unroll
          for (int pp = 0; pp < 4; ++pp)
            v[pp] = hmul2_bits(v[pp], sc[pp]);
#pragma unroll
          for (int mb = 0; mb < kMB; ++mb) {
            const uint2 av = *reinterpret_cast<const uint2*>(a_lane + mb * 8 * kAStride + g * kGroupK + kk);
            if (g == 0 && kk == 0) {
              device::sm70_nvfp4_moe_prefill::ptx::mma_sync_m8n8k4_row_row_f32_f16_f16_zero(
                  acc[mb][0], av.x, av.y, v[0], v[1]);
              device::sm70_nvfp4_moe_prefill::ptx::mma_sync_m8n8k4_row_row_f32_f16_f16_zero(
                  acc[mb][1], av.x, av.y, v[2], v[3]);
            } else {
              device::sm70_nvfp4_moe_prefill::ptx::mma_sync_m8n8k4_row_row_f32_f16_f16_f32(
                  acc[mb][0], av.x, av.y, v[0], v[1]);
              device::sm70_nvfp4_moe_prefill::ptx::mma_sync_m8n8k4_row_row_f32_f16_f16_f32(
                  acc[mb][1], av.x, av.y, v[2], v[3]);
            }
          }
        }
      }
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          tot[mb][0][i] = __fadd_rn(tot[mb][0][i], acc[mb][0][i]);
          tot[mb][1][i] = __fadd_rn(tot[mb][1][i], acc[mb][1][i]);
        }
      if (more) {
        store_stage(b ^ 1);
        if (++next_ks == kstages) next_ks = 0, ++next_c;
      }
      __syncthreads();
      b ^= 1;
    }

    // Round, stage 8 rows x 64 columns per warp in its own shared region,
    // write 16-byte chunks.
    const float gs = __ldg(p.gscale + expert);
    const int col0 = n0 + c * kChunkCols + wn * kTileCols;
    __half* out_stage = sm.out[warp];
#pragma unroll
    for (int mb = 0; mb < kMB; ++mb) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
          const int row_l = (lane & 1) + (i & 2) + 4 * h;
          const int col = (2 * q + (i >> 2)) * 8 + 4 * nt + (lane & 2);
          float v0 = tot[mb][nt][i];
          float v1 = tot[mb][nt][i + 1];
          if constexpr (kDown) {
            const float w = sm.weight[wm * kRW + mb * 8 + row_l];
            v0 = __fmul_rn(__fmul_rn(v0, w), gs);
            v1 = __fmul_rn(__fmul_rn(v1, w), gs);
          } else {
            v0 = __fmul_rn(v0, gs);
            v1 = __fmul_rn(v1, gs);
          }
          *reinterpret_cast<__half2*>(out_stage + row_l * kOutStride + col) =
              __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
        }
      }
      __syncwarp();
#pragma unroll
      for (int u = lane; u < kEpiRows * (kTileCols / 8); u += kWarp) {
        const int row_l = u / (kTileCols / 8);
        const int c8 = u % (kTileCols / 8);
        const int row = wm * kRW + mb * 8 + row_l;
        const int slot = sm.slot[row];
        if (slot >= 0) {
          const int64_t dst_row = kDown ? int64_t{slot} : int64_t{blk} * kBM + row;
          *reinterpret_cast<uint4*>(p.c + dst_row * p.n + col0 + c8 * 8) =
              *reinterpret_cast<const uint4*>(out_stage + row_l * kOutStride + c8 * 8);
        }
      }
      __syncwarp();
    }
  }
}

inline int marlin_macro_cols(int64_t n) {
  return n % 256 == 0 ? 256 : (n % 128 == 0 ? 128 : 64);
}

struct Checked {
  int64_t n, k, experts, rows_alloc, blocks;
  DLDevice device;
};

// Shapes, dtypes and alignment shared by both GEMMs.
template <int kBM, int kWN, int kSub, int kNC>
Checked verify_weights(
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView s,
    tvm::ffi::TensorView g,
    tvm::ffi::TensorView sorted_ids,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_post_pad,
    host::SymbolicDevice& device) {
  using namespace host;
  SymbolicSize e{"num_experts"};
  SymbolicSize groups{"k_groups"};
  SymbolicSize n2{"two_n"};
  SymbolicSize n{"n"};
  device.set_options<kDLCUDA>();
  TensorMatcher({e, groups, n2})  //
      .with_dtype<int32_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(w);
  TensorMatcher({e, groups, n})  //
      .with_dtype<uint8_t, fp8_e4m3_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(s);
  TensorMatcher({e})  //
      .with_dtype<fp32_t>()
      .with_device(device)
      .verify(g);
  TensorMatcher({-1})  //
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(sorted_ids);
  TensorMatcher({-1})  //
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(expert_ids);
  TensorMatcher({1})  //
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(num_post_pad);
  Checked c{};
  c.n = n.unwrap();
  c.k = groups.unwrap() * kGroupK;
  c.experts = e.unwrap();
  c.rows_alloc = sorted_ids.size(0);
  c.blocks = expert_ids.size(0);
  c.device = device.unwrap();
  CHECK_HOST(n2.unwrap() == 2 * c.n) << "pack must hold 2N words per k-group, got " << n2.unwrap() << " for N " << c.n;
  CHECK_HOST(c.k % kStageK == 0 && c.k >= kStageK) << "K must be a positive multiple of 32, got " << c.k;
  CHECK_HOST(c.n % (kNC * kWN * kTileCols) == 0) << "N " << c.n << " is not a multiple of " << kNC * kWN * kTileCols;
  CHECK_HOST(marlin_macro_cols(c.n) == kSub * kTileCols)
      << "Marlin macro tile of N " << c.n << " is " << marlin_macro_cols(c.n) << " columns, kernel built for "
      << kSub * kTileCols;
  CHECK_HOST(c.experts >= 1 && c.experts < (int64_t{1} << 30)) << "bad expert count " << c.experts;
  CHECK_HOST(c.blocks * kBM >= c.rows_alloc && (c.blocks - 1) * kBM < c.rows_alloc)
      << "expert_ids must hold one entry per " << kBM << " sorted rows";
  CHECK_HOST(c.blocks <= 65535) << "too many row blocks: " << c.blocks;
  CHECK_HOST(c.experts * c.k / kGroupK * 2 * c.n < (int64_t{1} << 40)) << "pack too large";
  return c;
}

template <int kBM, int kWM, int kWN, int kSub, int kNC, int kOcc, bool kDown>
void launch(const Checked& c, const Params& p) {
  using namespace host;
  LaunchKernel(
      dim3(static_cast<uint32_t>(c.n / (kNC * kWN * kTileCols)), static_cast<uint32_t>(c.blocks)),
      kWM * kWN * kWarp,
      c.device)(grouped_gemm_kernel<kBM, kWM, kWN, kSub, kNC, kOcc, kDown>, p);
}

/// \brief gate_up GEMM of the routed experts in the sorted order.
/// \tparam kBM rows per CTA (= moe_align block size), kWM warps along the
///         rows, kWN warps along the columns (64 each), kSub Marlin macro
///         tile / 64 of N, kNC column chunks of 64 * kWN per CTA, kOcc
///         resident CTAs per SM the register allocation must allow
/// \param out fp16 [P, N]: valid sorted rows written, padding rows untouched
/// \param x fp16 [M, K], 16-byte aligned rows
/// \param w int32 Marlin NVFP4 pack [E, K / 16, 2N]; s scale bytes [E, K / 16, N];
///        g fp32 global scales [E]
/// \param sorted_ids, expert_ids, num_post_pad moe_align_block_size outputs
///        for block size kBM over M * top_k routes (P = sorted_ids.size(0))
template <int kBM, int kWM, int kWN, int kSub, int kNC, int kOcc>
void gate_up(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView s,
    tvm::ffi::TensorView g,
    tvm::ffi::TensorView sorted_ids,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_post_pad,
    int64_t top_k) {
  using namespace host;
  SymbolicDevice device;
  const Checked c = verify_weights<kBM, kWN, kSub, kNC>(w, s, g, sorted_ids, expert_ids, num_post_pad, device);
  SymbolicSize m{"num_tokens"};
  TensorMatcher({m, c.k})  //
      .with_dtype<fp16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(x);
  TensorMatcher({-1, c.n})  //
      .with_dtype<fp16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(out);
  const int64_t routes = m.unwrap() * top_k;
  CHECK_HOST(top_k >= 1 && routes >= 1 && routes < (int64_t{1} << 30)) << "bad route count " << routes;
  CHECK_HOST(out.size(0) >= c.rows_alloc) << "out must hold every sorted row";
  CHECK_HOST(m.unwrap() * c.k < (int64_t{1} << 31)) << "x too large for int32 offsets";
  Params p{};
  p.a = static_cast<const __half*>(x.data_ptr());
  p.bq = static_cast<const uint32_t*>(w.data_ptr());
  p.bs = static_cast<const uint8_t*>(s.data_ptr());
  p.gscale = static_cast<const float*>(g.data_ptr());
  p.sorted_ids = static_cast<const int32_t*>(sorted_ids.data_ptr());
  p.expert_ids = static_cast<const int32_t*>(expert_ids.data_ptr());
  p.num_post_pad = static_cast<const int32_t*>(num_post_pad.data_ptr());
  p.c = static_cast<__half*>(out.data_ptr());
  p.num_valid = static_cast<int32_t>(routes);
  p.num_experts = static_cast<int32_t>(c.experts);
  p.n = static_cast<int32_t>(c.n);
  p.k = static_cast<int32_t>(c.k);
  p.top_k = static_cast<int32_t>(top_k);
  launch<kBM, kWM, kWN, kSub, kNC, kOcc, false>(c, p);
}

/// \brief down GEMM: per-route rows fp16((acc * w) * g2), indexed by route.
/// \param out fp16 [S, N], S = M * top_k: rows of routes with an expert id in
///        [0, E) and of ids >= E (zero) written; id < 0 rows untouched
/// \param act fp16 [P, K] in the sorted order (the gate_up rows after silu_and_mul)
/// \param topk_weights fp32 [S]; topk_ids int32 [S]
/// Other parameters as gate_up.
template <int kBM, int kWM, int kWN, int kSub, int kNC, int kOcc>
void down(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView act,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView s,
    tvm::ffi::TensorView g,
    tvm::ffi::TensorView sorted_ids,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_post_pad,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView topk_ids) {
  using namespace host;
  SymbolicDevice device;
  const Checked c = verify_weights<kBM, kWN, kSub, kNC>(w, s, g, sorted_ids, expert_ids, num_post_pad, device);
  SymbolicSize routes{"num_routes"};
  TensorMatcher({-1, c.k})  //
      .with_dtype<fp16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(act);
  TensorMatcher({routes, c.n})  //
      .with_dtype<fp16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(out);
  TensorMatcher({routes})  //
      .with_dtype<fp32_t>()
      .with_device(device)
      .verify(topk_weights);
  TensorMatcher({routes})  //
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(topk_ids);
  const int64_t s_routes = routes.unwrap();
  CHECK_HOST(s_routes >= 1 && s_routes < (int64_t{1} << 30)) << "bad route count " << s_routes;
  CHECK_HOST(act.size(0) >= c.rows_alloc) << "act must hold every sorted row";
  CHECK_HOST(c.rows_alloc * c.k < (int64_t{1} << 31)) << "act too large for int32 offsets";
  Params p{};
  p.a = static_cast<const __half*>(act.data_ptr());
  p.bq = static_cast<const uint32_t*>(w.data_ptr());
  p.bs = static_cast<const uint8_t*>(s.data_ptr());
  p.gscale = static_cast<const float*>(g.data_ptr());
  p.sorted_ids = static_cast<const int32_t*>(sorted_ids.data_ptr());
  p.expert_ids = static_cast<const int32_t*>(expert_ids.data_ptr());
  p.num_post_pad = static_cast<const int32_t*>(num_post_pad.data_ptr());
  p.topk_weights = static_cast<const float*>(topk_weights.data_ptr());
  p.topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr());
  p.c = static_cast<__half*>(out.data_ptr());
  p.num_valid = static_cast<int32_t>(s_routes);
  p.num_experts = static_cast<int32_t>(c.experts);
  p.n = static_cast<int32_t>(c.n);
  p.k = static_cast<int32_t>(c.k);
  p.top_k = 1;
  launch<kBM, kWM, kWN, kSub, kNC, kOcc, true>(c, p);
}

}  // namespace sm70_nvfp4_moe_prefill

}  // namespace sglang
