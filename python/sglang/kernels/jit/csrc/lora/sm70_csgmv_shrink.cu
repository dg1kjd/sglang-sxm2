// SPDX-License-Identifier: Apache-2.0
// Chunked-SGMV LoRA shrink (the A side) for SM70 (V100), fp16 in and out with
// fp32 accumulation on Volta tensor cores (WMMA 16x16x16):
//
//   out[perm[r], n] = sum_k x[perm[r], k] * w[adapter(r), n, k]   for n < cur_n
//
// for every logical row r of a live segment whose adapter has rank > 0, with
// cur_n = min(N, rank * num_slices). Nothing else of `out` is written.
//
// A CTA owns 16 logical rows of one segment and 16 output columns. Per K chunk
// of KC values its four warps take interleaved 16-wide k-steps and their
// accumulators are added in warp order through shared memory: the chunk
// partial P_c. The output is the fp32 sum -0 + P_0 + P_1 + ... in chunk order,
// rounded to fp16, computed one of two ways:
//
// - Split-K, grid (k_splits, n_tiles, segment_slots * m_tiles): one CTA per
//   chunk. With one chunk the CTA stores the output. Otherwise every CTA
//   stores P_c in the workspace ([n_tile][chunk][logical row][16]), and the CTA
//   of the tile that arrives last (integer atomic counter) adds the partials in
//   chunk order and stores the output. It also resets the counter, so every
//   launch finds its counters at zero; launches that may overlap need
//   separate counters.
// - Loop, grid (segment_slots * m_tiles, n_tiles): one CTA walks the chunks and
//   keeps the sum in registers; no workspace and no counters. For large grids.
//
// Both produce the same bits: an element's sum order depends only on K and
// KC, never on the CTA arrival order, the mode or the other rows. A launch is
// deterministic and, at a fixed KC, a row's bits do not depend on the batch.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <torch/extension.h>

#include <cstdint>

namespace sm70_csgmv_shrink {

using namespace nvcuda;

constexpr int kRows = 16;  // logical rows per CTA (the WMMA M)
constexpr int kCols = 16;  // output columns per CTA (the WMMA N)
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
// Shared-memory row padding in halves: rows stay 16 B aligned for uint4 stores
// and 32 B aligned for WMMA loads, and consecutive rows shift by 4 banks.
constexpr int kPad = 8;
// float4 loads in flight per thread while the last CTA gathers partials.
constexpr int kStageLoads = 8;
constexpr int kStageBytes = kThreads * kStageLoads * 16;

struct Args {
  const __half* x;
  const __half* w;
  __half* out;
  float* partials;
  int* counters;
  const int* seg_indptr;
  const int* weight_indices;
  const int* lora_ranks;
  const int* permutation;
  int S;
  int N;
  int K;
  int num_slices;
  int m_tiles;
  int k_splits;
};

template <int KC>
struct Tile {
  static constexpr int NT = kCols;
  static constexpr int LD = KC + kPad;
  static constexpr int KV = KC / 8;  // uint4 vectors per tile row
  static constexpr int XV = kRows * KV / kThreads;
  static constexpr int WV = NT * KV / kThreads;
  static constexpr int STEPS = KC / 16 / kWarps;  // k-steps per warp
  static constexpr int OUT = kRows * NT / kThreads;  // outputs per thread
  static constexpr int TILE_BYTES = (kRows + NT) * LD * 2;
  static constexpr int RED_BYTES = kWarps * kRows * NT * 4;
  // Split-K: the warp sums and the gather stage reuse the operand tiles.
  static constexpr int SPLIT_SMEM = TILE_BYTES > RED_BYTES
                                        ? (TILE_BYTES > kStageBytes ? TILE_BYTES : kStageBytes)
                                        : (RED_BYTES > kStageBytes ? RED_BYTES : kStageBytes);
  // Loop: the warp sums follow the tiles, so the next chunk's tiles can be
  // stored while the last warps still read the sums.
  static constexpr int LOOP_SMEM = TILE_BYTES + RED_BYTES;
  static_assert(KC % (16 * kWarps) == 0, "every warp takes whole k-steps");
  static_assert((kRows * KV) % kThreads == 0 && (NT * KV) % kThreads == 0,
                "tile loads split evenly over the CTA");
  static_assert((kRows * NT) % kThreads == 0, "outputs split evenly over the CTA");
  static_assert(TILE_BYTES % 32 == 0, "WMMA stores need 32-byte alignment");
  static_assert(SPLIT_SMEM <= 48 * 1024 && LOOP_SMEM <= 48 * 1024,
                "static launch without the smem opt-in");
};

namespace ptx {

// The loads are volatile asm with a memory clobber so the compiler issues all
// of a phase's loads before its shared-memory stores and before the branches
// that depend on them; nvcc otherwise pairs each load with its store and sinks
// loads below branches, which serializes the round trips.
__device__ __forceinline__ int ld_nc_s32(const int* p) {
  int v;
  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ int ld_nc_s32_pred(const int* p, bool pred) {
  int v;
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %2, 0;\n\tmov.b32 %0, -1;\n\t"
      "@p ld.global.nc.s32 %0, [%1];\n\t}"
      : "=r"(v)
      : "l"(p), "r"(static_cast<int>(pred))
      : "memory");
  return v;
}

// 16 bytes, or zeros when !pred (no access).
__device__ __forceinline__ uint4 ld_nc_v4_pred(const void* p, bool pred) {
  uint4 v;
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %5, 0;\n\t"
      "mov.b32 %0, 0;\n\tmov.b32 %1, 0;\n\tmov.b32 %2, 0;\n\tmov.b32 %3, 0;\n\t"
      "@p ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p), "r"(static_cast<int>(pred))
      : "memory");
  return v;
}

// L2 load (other CTAs' partials; L1 is not coherent).
__device__ __forceinline__ float4 ld_cg_v4_pred(const float* p, bool pred) {
  float4 v;
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %5, 0;\n\t"
      "mov.b32 %0, 0f00000000;\n\tmov.b32 %1, 0f00000000;\n\t"
      "mov.b32 %2, 0f00000000;\n\tmov.b32 %3, 0f00000000;\n\t"
      "@p ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n\t}"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(p), "r"(static_cast<int>(pred))
      : "memory");
  return v;
}

// Release publishes the partials the CTA stored before the barrier that
// precedes it (PTX release is cumulative); acquire orders the last CTA's reads
// after the other CTAs' partials.
__device__ __forceinline__ int atom_add_acq_rel_gpu(int* p, int v) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(p), "r"(v)
               : "memory");
  return old;
}

}  // namespace ptx

// Round trip 3 of a chunk: the A rows and the x rows of K values k0..k0+KC.
// A rows past cur_n, x rows past the segment and K past the end load as zeros.
template <int KC>
__device__ __forceinline__ void load_chunk(const Args& a,
                                           const __half* wa,
                                           const int (&prow)[Tile<KC>::XV],
                                           int n0,
                                           int cur_n,
                                           int k0,
                                           uint4 (&wr)[Tile<KC>::WV],
                                           uint4 (&xr)[Tile<KC>::XV]) {
  using T = Tile<KC>;
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < T::WV; ++i) {
    const int v = tid + i * kThreads;
    const int r = v / T::KV;
    const int k = k0 + (v - r * T::KV) * 8;
    wr[i] = ptx::ld_nc_v4_pred(wa + static_cast<int64_t>(n0 + r) * a.K + k,
                               n0 + r < cur_n && k < a.K);
  }
#pragma unroll
  for (int i = 0; i < T::XV; ++i) {
    const int v = tid + i * kThreads;
    const int r = v / T::KV;
    const int k = k0 + (v - r * T::KV) * 8;
    xr[i] = ptx::ld_nc_v4_pred(a.x + static_cast<int64_t>(prow[i]) * a.K + k,
                               prow[i] >= 0 && k < a.K);
  }
}

template <int KC>
__device__ __forceinline__ void store_chunk(__half* xs,
                                            __half* ws,
                                            const uint4 (&wr)[Tile<KC>::WV],
                                            const uint4 (&xr)[Tile<KC>::XV]) {
  using T = Tile<KC>;
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < T::WV; ++i) {
    const int v = tid + i * kThreads;
    const int r = v / T::KV;
    *reinterpret_cast<uint4*>(ws + r * T::LD + (v - r * T::KV) * 8) = wr[i];
  }
#pragma unroll
  for (int i = 0; i < T::XV; ++i) {
    const int v = tid + i * kThreads;
    const int r = v / T::KV;
    *reinterpret_cast<uint4*>(xs + r * T::LD + (v - r * T::KV) * 8) = xr[i];
  }
}

// This warp's k-steps of the chunk in the shared tiles: steps warp, warp + 4, ...
template <int KC>
__device__ __forceinline__ void mma_chunk(
    const __half* xs, const __half* ws, wmma::fragment<wmma::accumulator, 16, 16, 16, float>& acc) {
  using T = Tile<KC>;
  const int warp = threadIdx.x >> 5;
  wmma::fill_fragment(acc, 0.0f);
#pragma unroll
  for (int s = 0; s < T::STEPS; ++s) {
    const int kk = (s * kWarps + warp) * 16;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
    wmma::load_matrix_sync(fa, xs + kk, T::LD);
    wmma::load_matrix_sync(fb, ws + kk, T::LD);
    wmma::mma_sync(acc, fa, fb, acc);
  }
}

// The chunk partial of element e = tid + j * kThreads: the warps' sums in warp order.
template <int KC>
__device__ __forceinline__ float warp_sum(const float* red, int j) {
  using T = Tile<KC>;
  const int e = threadIdx.x + j * kThreads;
  float s = red[e];
#pragma unroll
  for (int q = 1; q < kWarps; ++q) s += red[q * kRows * T::NT + e];
  return s;
}

template <int KC, bool LOOP>
__global__ void __launch_bounds__(kThreads) shrink_kernel(const Args a) {
  using T = Tile<KC>;
  extern __shared__ __align__(128) unsigned char smem[];
  __half* xs = reinterpret_cast<__half*>(smem);
  __half* ws = xs + kRows * T::LD;
  float* red = reinterpret_cast<float*>(smem + (LOOP ? T::TILE_BYTES : 0));
  __shared__ int s_last;

  const int tid = threadIdx.x;
  const int slot = LOOP ? blockIdx.x : blockIdx.z;  // segment tile
  const int seg = slot / a.m_tiles;
  const int m_tile = slot - seg * a.m_tiles;
  // Round trip 1: the segment bounds and its adapter.
  const int start = ptx::ld_nc_s32(a.seg_indptr + seg);
  const int end = ptx::ld_nc_s32(a.seg_indptr + seg + 1);
  const int adapter = ptx::ld_nc_s32(a.weight_indices + seg);
  const int row0 = start + m_tile * kRows;
  if (row0 >= end) return;

  // Round trip 2: the physical rows of the x tile and of this thread's
  // outputs (e = tid + j * kThreads, e = row * NT + column), and the rank.
  int prow[T::XV];
#pragma unroll
  for (int i = 0; i < T::XV; ++i) {
    const int r = (tid + i * kThreads) / T::KV;
    prow[i] = ptx::ld_nc_s32_pred(a.permutation + row0 + r, row0 + r < end);
  }
  int out_row[T::OUT];
#pragma unroll
  for (int j = 0; j < T::OUT; ++j) {
    const int r = (tid + j * kThreads) / T::NT;
    out_row[j] = ptx::ld_nc_s32_pred(a.permutation + row0 + r, row0 + r < end);
  }
  const int rank = ptx::ld_nc_s32(a.lora_ranks + adapter);
  if (rank <= 0) return;
  const int cur_n = min(a.N, rank * a.num_slices);
  const int n0 = blockIdx.y * T::NT;
  if (n0 >= cur_n) return;

  const __half* wa = a.w + static_cast<int64_t>(adapter) * a.N * a.K;
  const int rows = min(kRows, end - row0);
  const int span = rows * T::NT;  // live elements of the tile
  uint4 wr[T::WV];
  uint4 xr[T::XV];
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  float* red_warp = red + (tid >> 5) * kRows * T::NT;
  // -0 is the identity of fp32 addition, so every path's first add is exact.
  float sum[T::OUT];
#pragma unroll
  for (int j = 0; j < T::OUT; ++j) sum[j] = -0.0f;

  if constexpr (LOOP) {
    load_chunk<KC>(a, wa, prow, n0, cur_n, 0, wr, xr);
    for (int c = 0; c < a.k_splits; ++c) {
      // The previous chunk's barrier follows every warp's MMA on the tiles.
      store_chunk<KC>(xs, ws, wr, xr);
      // The next chunk's loads fly during this chunk's MMA and sum.
      if (c + 1 < a.k_splits) load_chunk<KC>(a, wa, prow, n0, cur_n, (c + 1) * KC, wr, xr);
      __syncthreads();  // also: every thread has read the previous chunk's sums
      mma_chunk<KC>(xs, ws, acc);
      wmma::store_matrix_sync(red_warp, acc, T::NT, wmma::mem_row_major);
      __syncthreads();
#pragma unroll
      for (int j = 0; j < T::OUT; ++j) sum[j] += warp_sum<KC>(red, j);
    }
  } else {
    load_chunk<KC>(a, wa, prow, n0, cur_n, blockIdx.x * KC, wr, xr);
    store_chunk<KC>(xs, ws, wr, xr);
    __syncthreads();
    mma_chunk<KC>(xs, ws, acc);
    __syncthreads();  // `red` overwrites the operand tiles
    wmma::store_matrix_sync(red_warp, acc, T::NT, wmma::mem_row_major);
    __syncthreads();
    float part[T::OUT];
#pragma unroll
    for (int j = 0; j < T::OUT; ++j) part[j] = warp_sum<KC>(red, j);

    if (a.k_splits == 1) {
#pragma unroll
      for (int j = 0; j < T::OUT; ++j) sum[j] += part[j];
    } else {
      // This tile's rows of chunk q start at tile_part + q * split_stride.
      const int64_t split_stride = static_cast<int64_t>(a.S) * T::NT;
      float* tile_part = a.partials +
                         static_cast<int64_t>(blockIdx.y) * a.k_splits * split_stride +
                         static_cast<int64_t>(row0) * T::NT;
      float* mine = tile_part + blockIdx.x * split_stride;
#pragma unroll
      for (int j = 0; j < T::OUT; ++j) {
        const int e = tid + j * kThreads;
        if (e < span) mine[e] = part[j];
      }
      __syncthreads();
      if (tid == 0) {
        int* counter = a.counters + blockIdx.z * gridDim.y + blockIdx.y;
        const int arrived = ptx::atom_add_acq_rel_gpu(counter, 1);
        s_last = arrived == a.k_splits - 1;
        if (s_last) *counter = 0;
      }
      __syncthreads();
      if (!s_last) return;

      // Gather the partials through shared memory, kStageLoads float4 per
      // thread per round trip, and add them in chunk order.
      float4* stage = reinterpret_cast<float4*>(smem);
      const float* stage_f = reinterpret_cast<const float*>(smem);
      const int per_round = max(1, kStageBytes / 4 / span);
      const int span4 = span / 4;
      for (int q0 = 0; q0 < a.k_splits; q0 += per_round) {
        const int nq = min(per_round, a.k_splits - q0);
        const int n4 = nq * span4;
        float4 v[kStageLoads];
#pragma unroll
        for (int u = 0; u < kStageLoads; ++u) {
          const int i = tid + u * kThreads;
          const int q = i / span4;
          v[u] = ptx::ld_cg_v4_pred(tile_part + (q0 + q) * split_stride + 4 * (i - q * span4),
                                    i < n4);
        }
#pragma unroll
        for (int u = 0; u < kStageLoads; ++u) {
          const int i = tid + u * kThreads;
          if (i < n4) stage[i] = v[u];
        }
        __syncthreads();
        // Shared-memory loads in batches ahead of their (ordered) adds.
#pragma unroll
        for (int j = 0; j < T::OUT; ++j) {
          const int e = tid + j * kThreads;
          if (e < span) {
            float s = sum[j];
            int q = 0;
            for (; q + 8 <= nq; q += 8) {
              float v8[8];
#pragma unroll
              for (int u = 0; u < 8; ++u) v8[u] = stage_f[(q + u) * span + e];
#pragma unroll
              for (int u = 0; u < 8; ++u) s += v8[u];
            }
            for (; q < nq; ++q) s += stage_f[q * span + e];
            sum[j] = s;
          }
        }
        __syncthreads();
      }
    }
  }

#pragma unroll
  for (int j = 0; j < T::OUT; ++j) {
    const int e = tid + j * kThreads;
    const int r = e / T::NT;
    const int n = n0 + e - r * T::NT;
    if (e < span && n < cur_n) {
      a.out[static_cast<int64_t>(out_row[j]) * a.N + n] = __float2half_rn(sum[j]);
    }
  }
}

template <int KC, bool LOOP>
void launch(const Args& a, dim3 grid, cudaStream_t stream) {
  constexpr int smem = LOOP ? Tile<KC>::LOOP_SMEM : Tile<KC>::SPLIT_SMEM;
  shrink_kernel<KC, LOOP><<<grid, kThreads, smem, stream>>>(a);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void shrink(torch::Tensor x,
            torch::Tensor w,
            torch::Tensor out,
            torch::Tensor partials,
            torch::Tensor counters,
            torch::Tensor seg_indptr,
            torch::Tensor weight_indices,
            torch::Tensor lora_ranks,
            torch::Tensor permutation,
            int64_t num_slices,
            int64_t seg_slots,
            int64_t m_tiles,
            int64_t kc,
            bool loop) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.is_contiguous() && x.dim() == 2);
  TORCH_CHECK(w.scalar_type() == at::kHalf && w.is_contiguous() && w.dim() == 3);
  const int64_t S = x.size(0), K = x.size(1), N = w.size(1);
  TORCH_CHECK(w.size(2) == K && K % 8 == 0, "w must be [L, N, K] with K % 8 == 0");
  TORCH_CHECK(out.scalar_type() == at::kHalf && out.is_contiguous() && out.size(0) == S &&
              out.size(1) == N);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "x and w must be 16-byte aligned");
  for (const auto* t : {&seg_indptr, &weight_indices, &lora_ranks, &permutation}) {
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kInt && t->is_contiguous(),
                "batch_info tensors must be contiguous int32");
  }
  TORCH_CHECK(seg_slots >= 0 && seg_indptr.numel() >= seg_slots + 1 &&
              weight_indices.numel() >= seg_slots);
  TORCH_CHECK(m_tiles >= 1 && num_slices >= 1);
  const int64_t nt = kCols;
  const int64_t k_splits = (K + kc - 1) / kc;
  const int64_t n_tiles = (N + nt - 1) / nt;
  const int64_t z = seg_slots * m_tiles;
  TORCH_CHECK(S < (int64_t{1} << 31) && z < (int64_t{1} << 31), "too many rows");
  TORCH_CHECK(loop || z <= 65535, "too many segment tiles for split-K");
  TORCH_CHECK(!loop || kc == 256, "the loop mode takes kc 256");
  if (S == 0 || z == 0 || N == 0) return;
  const bool split = !loop && k_splits > 1;
  if (split) {
    TORCH_CHECK(partials.scalar_type() == at::kFloat &&
                    partials.numel() >= n_tiles * k_splits * S * nt,
                "partials too small");
    TORCH_CHECK(counters.scalar_type() == at::kInt && counters.numel() >= n_tiles * z,
                "counter region too small");
  }
  TORCH_CHECK(w.device() == x.device() && out.device() == x.device() &&
              seg_indptr.device() == x.device() && permutation.device() == x.device());
  Args a;
  a.x = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  a.w = reinterpret_cast<const __half*>(w.data_ptr<at::Half>());
  a.out = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  a.partials = split ? partials.data_ptr<float>() : nullptr;
  a.counters = split ? counters.data_ptr<int>() : nullptr;
  a.seg_indptr = seg_indptr.data_ptr<int>();
  a.weight_indices = weight_indices.data_ptr<int>();
  a.lora_ranks = lora_ranks.data_ptr<int>();
  a.permutation = permutation.data_ptr<int>();
  a.S = static_cast<int>(S);
  a.N = static_cast<int>(N);
  a.K = static_cast<int>(K);
  a.num_slices = static_cast<int>(num_slices);
  a.m_tiles = static_cast<int>(m_tiles);
  a.k_splits = static_cast<int>(k_splits);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (loop) {
    return launch<256, true>(
        a, dim3(static_cast<unsigned>(z), static_cast<unsigned>(n_tiles)), stream);
  }
  const dim3 grid(static_cast<unsigned>(k_splits), static_cast<unsigned>(n_tiles),
                  static_cast<unsigned>(z));
  switch (kc) {
    case 128: return launch<128, false>(a, grid, stream);
    case 256: return launch<256, false>(a, grid, stream);
    case 512: return launch<512, false>(a, grid, stream);
    default: TORCH_CHECK(false, "unsupported kc ", kc);
  }
}

}  // namespace sm70_csgmv_shrink

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("shrink", &sm70_csgmv_shrink::shrink, "SM70 chunked-SGMV LoRA shrink");
}
