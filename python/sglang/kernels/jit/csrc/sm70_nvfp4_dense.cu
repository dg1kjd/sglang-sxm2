// SPDX-License-Identifier: Apache-2.0
// Dense NVFP4 linears for SM70 (V100) from one resident weight copy
// ("packed2", layout below): an HMMA GEMV for 1..16 rows per launch and an
// exact dequant to fp16 + cuBLAS (fp32 accumulation) for larger batches.
//
// Coverage: fp16 activations [M, K] with K % 16 == 0, ModelOpt NVFP4 weights
// (e2m1 codes, e4m3 block scales per 16 K, one fp32 global scale), any N (the
// last 32-column tile is zero padded), no bias. A separate module from GLM's
// batch-1..4 GEMV (sm70_glm_nvfp4_gemv.cu) so that one keeps its build and
// does not link cuBLAS; the helpers below are copies of its.

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <cuda_fp16.h>

namespace sm70_nvfp4_dense {

// fp16x2 with both halves = scale byte << 7 (S0E5M3 -> fp16 bits).
__device__ __forceinline__ uint32_t scale2_from_byte(uint32_t byte) {
  return (byte << 7) | (byte << 23);
}

__device__ __forceinline__ uint32_t nibbles_to_half2(uint32_t pair) {
  return ((pair & 0x00080008u) << 12) | ((pair & 0x00070007u) << 9);
}

__device__ __forceinline__ void unpack8(uint32_t x, uint32_t& h0, uint32_t& h1, uint32_t& h2, uint32_t& h3) {
  const uint32_t ev = x & 0x0F0F0F0Fu;
  const uint32_t od = (x >> 4) & 0x0F0F0F0Fu;
  // Byte i of ev into byte 0, byte i of od into byte 2; nibbles_to_half2 reads
  // only the low nibble of those two bytes, so bytes 1 and 3 are don't-care.
  h0 = nibbles_to_half2(__byte_perm(ev, od, 0x0400));
  h1 = nibbles_to_half2(__byte_perm(ev, od, 0x0501));
  h2 = nibbles_to_half2(__byte_perm(ev, od, 0x0602));
  h3 = nibbles_to_half2(__byte_perm(ev, od, 0x0703));
}

__device__ __forceinline__ uint32_t scale_half2(uint32_t h, uint32_t scale2) {
  uint32_t out;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(h), "r"(scale2));
  return out;
}

// Column (0..31) inside the tile and output row of accumulator i.
__device__ __forceinline__ int hmma_acc_col(int lane, int i) {
  return ((lane >> 2) & 3) * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
}
__device__ __forceinline__ int hmma_acc_row(int lane, int i) {
  return (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
}

// ---------------------------------------------------------------------------
// Dense NVFP4 linears from one resident weight copy ("packed2"), for SM70:
// a GEMV for 1..16 rows (decode, speculative verify) and, above that, an exact
// dequant to fp16 followed by cuBLAS (prefill).
//
// packed2 layout: int64 [N/32][K/16][36], one 288-byte record per 32-column
// tile and K group. Words 0..31: word L holds the 16 e2m1 codes of column
// 32 * tile + lane_col(L), code r (k = 16 * group + r) at bits 4r..4r+3 -- the
// checkpoint's bytes, low nibble first. Words 32..35: 32 scale bytes, byte L
// for word L's column, S0E5M3 (fp16 bits = byte << 7, value e4m3 * 2^7). The
// global scale passed with it is the checkpoint's times 2^7 (as Marlin's).
// One record is one contiguous read, so a block streams its tile in order.
// ---------------------------------------------------------------------------

constexpr int kPacked2Words = 36;

// Lane of a tile that holds column c (0..31): inverse of
// lane_col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0).
__device__ __forceinline__ int packed_lane_of_col(int c) {
  return (c & 3) | ((c >> 3) << 2) | (((c >> 2) & 1) << 4);
}

void check_packed2(const torch::Tensor& packed, const torch::Tensor& global_scale, int groups) {
  TORCH_CHECK(
      packed.is_cuda() && packed.scalar_type() == at::kLong && packed.dim() == 3 && packed.is_contiguous() &&
          packed.size(1) == groups && packed.size(2) == kPacked2Words,
      "packed must be contiguous int64 [N/32, K/16, 36]");
  TORCH_CHECK(
      global_scale.is_cuda() && global_scale.scalar_type() == at::kFloat && global_scale.numel() >= 1,
      "global_scale must be a CUDA fp32 scalar");
}

// ---- prefill: exact dequant to an fp16 scratch, then cuBLAS ----------------
//
// e2m1 * e4m3 is exact in fp16: unpack8 gives v * 2^-14, the scale byte s * 2^7,
// their product v * s * 2^-7 has at most six significant bits with the lowest
// at or above 2^-17 (fp16 subnormal step 2^-24), and * 2^7 then gives v * s, a
// normal fp16 (2^-10 .. 2688) or zero. The global scale is the GEMM's alpha, in
// fp32, so the output is rounded once, as Marlin's is.
//
// One block dequantizes a 32-column tile over 32 K groups: the records are
// staged in shared memory, then each warp writes whole row segments (512
// contiguous bytes per store). A lane-per-row store pattern ran at ~60 GB/s.

constexpr int kDequantThreads = 256;
constexpr int kDequantGroups = 32;
// Two fp32 slots in front of the scratch rows: alpha, beta. cuBLAS reads them in
// device pointer mode, so the call needs no host value and can be captured.
constexpr int64_t kScratchHeaderBytes = 256;

__global__ void __launch_bounds__(kDequantThreads) dequant_packed2_kernel(
    const int64_t* __restrict__ packed,
    const float* __restrict__ global_scale,
    int groups,
    int tile_begin,
    float* __restrict__ alpha_beta,
    __half* __restrict__ out) {
  static_assert(kDequantGroups == 32 && kDequantThreads % 32 == 0, "one lane per K-group half");
  constexpr int kWarps = kDequantThreads / 32;
  constexpr int kRowsPerWarp = 32 / kWarps;
  // +1 word / 36-byte rows: a warp reads 16 groups of one lane, which would
  // otherwise hit one bank.
  __shared__ uint2 words[kDequantGroups][33];
  __shared__ __align__(4) uint8_t scale_bytes[kDequantGroups][36];
  const int local_tile = static_cast<int>(blockIdx.y);
  const int tile = tile_begin + local_tile;
  const int g0 = static_cast<int>(blockIdx.x) * kDequantGroups;
  const int ng = min(kDequantGroups, groups - g0);
  if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
    alpha_beta[0] = global_scale[0] * (1.0f / 128.0f);
    alpha_beta[1] = 0.0f;
  }
  const uint2* src =
      reinterpret_cast<const uint2*>(packed + (static_cast<int64_t>(tile) * groups + g0) * kPacked2Words);
  for (int i = threadIdx.x; i < ng * kPacked2Words; i += kDequantThreads) {
    const int gl = i / kPacked2Words;
    const int e = i - gl * kPacked2Words;
    const uint2 v = __ldcs(src + i);
    if (e < 32) {
      words[gl][e] = v;
    } else {
      uint32_t* dst = reinterpret_cast<uint32_t*>(&scale_bytes[gl][(e - 32) * 8]);
      dst[0] = v.x;
      dst[1] = v.y;
    }
  }
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t K = static_cast<int64_t>(groups) * 16;
  constexpr uint32_t kTwoPow7 = 0x58005800u;  // half2(128, 128)
#pragma unroll
  for (int rr = 0; rr < kRowsPerWarp; ++rr) {
    const int c = warp * kRowsPerWarp + rr;
    const int plane = packed_lane_of_col(c);
    __half* row = out + static_cast<int64_t>(local_tile * 32 + c) * K + static_cast<int64_t>(g0) * 16;
    // Chunk q = 8 k values: group q >> 1, half q & 1. Lane j stores chunks j and j + 32.
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      const int q = lane + part * 32;
      const int gl = q >> 1;
      if (gl < ng) {
        const uint2 w = words[gl][plane];
        const uint32_t s2 = scale2_from_byte(scale_bytes[gl][plane]);
        uint32_t b0, b1, b2, b3;
        unpack8((q & 1) ? w.y : w.x, b0, b1, b2, b3);
        b0 = scale_half2(scale_half2(b0, s2), kTwoPow7);
        b1 = scale_half2(scale_half2(b1, s2), kTwoPow7);
        b2 = scale_half2(scale_half2(b2, s2), kTwoPow7);
        b3 = scale_half2(scale_half2(b3, s2), kTwoPow7);
        *reinterpret_cast<uint4*>(row + q * 8) = make_uint4(b0, b1, b2, b3);
      }
    }
  }
}

void launch_dequant2(
    const torch::Tensor& packed,
    const torch::Tensor& global_scale,
    int groups,
    int tile_begin,
    int tiles,
    float* alpha_beta,
    __half* out,
    cudaStream_t stream) {
  const dim3 grid((groups + kDequantGroups - 1) / kDequantGroups, tiles);
  dequant_packed2_kernel<<<grid, kDequantThreads, 0, stream>>>(
      packed.data_ptr<int64_t>(), global_scale.data_ptr<float>(), groups, tile_begin, alpha_beta, out);
}

// scratch = [alpha, beta | fp16 W rows]: the 32 * tiles columns from
// 32 * tile_begin, dequantized exactly (for tests; packed_linear calls the kernel).
void dequant_packed2(
    torch::Tensor packed, torch::Tensor global_scale, torch::Tensor scratch, int64_t tile_begin, int64_t tiles) {
  TORCH_CHECK(packed.dim() == 3, "packed must be [N/32, K/16, 36]");
  const int groups = static_cast<int>(packed.size(1));
  check_packed2(packed, global_scale, groups);
  TORCH_CHECK(tile_begin >= 0 && tiles >= 1 && tile_begin + tiles <= packed.size(0), "tiles out of range");
  TORCH_CHECK(
      scratch.is_cuda() && scratch.is_contiguous() &&
          scratch.nbytes() >= kScratchHeaderBytes + tiles * 32 * groups * 16 * 2,
      "scratch too small");
  const c10::cuda::CUDAGuard guard(packed.device());
  auto* base = reinterpret_cast<uint8_t*>(scratch.data_ptr());
  launch_dequant2(
      packed,
      global_scale,
      groups,
      static_cast<int>(tile_begin),
      static_cast<int>(tiles),
      reinterpret_cast<float*>(base),
      reinterpret_cast<__half*>(base + kScratchHeaderBytes),
      at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// output[M, ldo] columns [col_begin, col_begin + n) = x[M, K] @ W^T * global_scale.
// W's columns are cut into runs of run_tiles tiles that fit the scratch; each
// run is dequantized and multiplied by cuBLAS (fp32 accumulation, reduced-
// precision split-K reduction disallowed, alpha and beta from the scratch
// header). n may be below 32 * tiles (padded tail columns are not written).
void packed2_linear(
    torch::Tensor input,
    torch::Tensor packed,
    torch::Tensor global_scale,
    torch::Tensor output,
    int64_t col_begin,
    int64_t n,
    torch::Tensor scratch,
    int64_t run_tiles) {
  TORCH_CHECK(
      input.is_cuda() && input.scalar_type() == at::kHalf && input.dim() == 2 && input.is_contiguous(),
      "input must be contiguous CUDA FP16 [M, K]");
  const int M = static_cast<int>(input.size(0));
  const int K = static_cast<int>(input.size(1));
  const int groups = K >> 4;
  TORCH_CHECK(K % 16 == 0 && K > 0 && M >= 1, "K%16 is required");
  check_packed2(packed, global_scale, groups);
  const int64_t tiles = packed.size(0);
  TORCH_CHECK(n >= 1 && n <= tiles * 32 && n > (tiles - 1) * 32, "n must fill the last tile");
  TORCH_CHECK(
      output.is_cuda() && output.scalar_type() == at::kHalf && output.dim() == 2 && output.size(0) == M &&
          output.stride(1) == 1 && col_begin >= 0 && col_begin + n <= output.size(1),
      "output must be FP16 [M, >= col_begin + n] with unit column stride");
  TORCH_CHECK(run_tiles >= 1, "run_tiles must be >= 1");
  const int64_t run = std::min<int64_t>(run_tiles, tiles);
  TORCH_CHECK(
      scratch.is_cuda() && scratch.is_contiguous() && scratch.nbytes() >= kScratchHeaderBytes + run * 32 * K * 2,
      "scratch too small for run_tiles");
  const c10::cuda::CUDAGuard guard(input.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto* base = reinterpret_cast<uint8_t*>(scratch.data_ptr());
  float* alpha_beta = reinterpret_cast<float*>(base);
  __half* w = reinterpret_cast<__half*>(base + kScratchHeaderBytes);
  __half* y = reinterpret_cast<__half*>(output.data_ptr()) + col_begin;
  const int ldo = static_cast<int>(output.stride(0));
  // Sets the stream and, under graph capture, the workspace.
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  cublasPointerMode_t old_pointer_mode;
  cublasMath_t old_math_mode;
  TORCH_CUDABLAS_CHECK(cublasGetPointerMode(handle, &old_pointer_mode));
  TORCH_CUDABLAS_CHECK(cublasGetMathMode(handle, &old_math_mode));
  TORCH_CUDABLAS_CHECK(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE));
  TORCH_CUDABLAS_CHECK(cublasSetMathMode(
      handle, static_cast<cublasMath_t>(CUBLAS_DEFAULT_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)));
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  for (int64_t t0 = 0; t0 < tiles && status == CUBLAS_STATUS_SUCCESS; t0 += run) {
    const int64_t t_count = std::min<int64_t>(run, tiles - t0);
    const int rows = static_cast<int>(std::min<int64_t>(t_count * 32, n - t0 * 32));
    launch_dequant2(
        packed, global_scale, groups, static_cast<int>(t0), static_cast<int>(t_count), alpha_beta, w, stream);
    status = cublasGemmEx(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        rows,
        M,
        K,
        alpha_beta,
        w,
        CUDA_R_16F,
        K,
        input.data_ptr(),
        CUDA_R_16F,
        K,
        alpha_beta + 1,
        y + t0 * 32,
        CUDA_R_16F,
        ldo,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  }
  cublasSetPointerMode(handle, old_pointer_mode);
  cublasSetMathMode(handle, old_math_mode);
  TORCH_CUDABLAS_CHECK(status);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---- decode / verify: dense GEMV, 1..16 rows ------------------------------
//
// Block = kWarps warps on one 32-column tile; kblocks blocks per tile take
// contiguous runs of K groups, and inside a run warp w takes groups w,
// w + kWarps, ..., so a block reads its records in order. A warp keeps
// kPrefetch records' words, scale bytes and A pieces in flight. Partials are
// summed in warp order in shared memory, then, for kblocks > 1, in block order
// by the last block of the tile to arrive (fp32 workspace, per-tile counter that
// block resets, so graph replays start from zero). The split depends on K,
// kWarps and kblocks only; the caller picks them from the shape, never from M,
// so a row's output does not depend on the rows beside it.

constexpr int kDenseWorkspaceRows = 16;

#define HMMA_M8N8K4(C, A0, A1, B0, B1)                                                                 \
  asm volatile(                                                                                        \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                                               \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                                                \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                                                   \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), "+f"(C[5]), "+f"(C[6]), "+f"(C[7]) \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

template <int kWarps, int kRowSets, int kPrefetch>
__global__ void __launch_bounds__(32 * kWarps) dense_gemv_kernel(
    const __half* __restrict__ input,
    int M,
    int groups,
    const int64_t* __restrict__ packed,
    const float* __restrict__ global_scale,
    int n_valid,
    int ldo,
    int kblocks,
    float* __restrict__ workspace,
    unsigned* __restrict__ counters,
    __half* __restrict__ output) {
  static_assert(kRowSets >= 1 && 8 * kRowSets <= kDenseWorkspaceRows, "1..16 rows");
  static_assert(kPrefetch % 2 == 0, "the A slot alternates between two buffers");
  __shared__ float red[kWarps][8][33];
  // Two A slots per warp, used by alternate steps: a lane writes step j's
  // pieces while others may still read step j - 1's, so one syncwarp per step
  // (between the write and the reads) is enough.
  __shared__ __align__(16) uint2 a_slot[kWarps][2][kRowSets][32];
  __shared__ bool is_last;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = static_cast<int>(blockIdx.x);
  const int kblock = static_cast<int>(blockIdx.y);
  const int per_block = (groups + kblocks - 1) / kblocks;
  const int b_begin = min(groups, kblock * per_block);
  const int b_count = min(groups, b_begin + per_block) - b_begin;
  const int steps = b_count > warp ? (b_count - warp + kWarps - 1) / kWarps : 0;
  const int g_first = b_begin + warp;
  const int arow = (lane & 3) + ((lane & 16) ? 4 : 0);
  constexpr int kStep = kWarps * kPacked2Words;  // int64 per step
  const int64_t* rec = packed + (static_cast<int64_t>(tile) * groups + g_first) * kPacked2Words;
  const uint2* wp = reinterpret_cast<const uint2*>(rec) + lane;
  const uint8_t* sp = reinterpret_cast<const uint8_t*>(rec + 32) + lane;
  const int64_t K = static_cast<int64_t>(groups) * 16;
  // The A rows ride in the same ring: lane L loads 8 bytes (k piece L & 3 of
  // row L >> 2 of each row set), coalesced; the warp's slot in shared memory
  // turns the pieces into HMMA fragments. Loading the fragments directly puts
  // an L2 round trip in front of every group's HMMAs.
  const uint2* ap[kRowSets];
  bool a_on[kRowSets];
#pragma unroll
  for (int r = 0; r < kRowSets; ++r) {
    const int row = r * 8 + (lane >> 2);
    a_on[r] = row < M;
    ap[r] = reinterpret_cast<const uint2*>(input + (a_on[r] ? row : 0) * K + static_cast<int64_t>(g_first) * 16) +
            (lane & 3);
  }
  constexpr int kAStep = kWarps * 4;  // uint2 per step along a row

  uint2 wbuf[kPrefetch];
  uint32_t sbuf[kPrefetch];
  uint2 abuf[kPrefetch][kRowSets];
  auto load = [&](int i, int j) {
    wbuf[i] = __ldcs(wp + j * kStep);
    sbuf[i] = __ldcs(sp + j * kStep * 8);
#pragma unroll
    for (int r = 0; r < kRowSets; ++r)
      abuf[i][r] = a_on[r] ? ap[r][j * kAStep] : make_uint2(0, 0);
  };
  float c[kRowSets][8];
#pragma unroll
  for (int r = 0; r < kRowSets; ++r)
#pragma unroll
    for (int i = 0; i < 8; ++i)
      c[r][i] = 0.f;
  // One group: slot i of the ring; the next load into slot i (step j + kPrefetch)
  // is issued before the math when `next` is set.
  auto consume = [&](int i, int j, bool next) {
    const uint2 w = wbuf[i];
    const uint32_t s2 = scale2_from_byte(sbuf[i]);
#pragma unroll
    for (int r = 0; r < kRowSets; ++r)
      a_slot[warp][i & 1][r][lane] = abuf[i][r];
    if (next) load(i, j + kPrefetch);
    uint32_t b[8];
    unpack8(w.x, b[0], b[1], b[2], b[3]);
    unpack8(w.y, b[4], b[5], b[6], b[7]);
#pragma unroll
    for (int q = 0; q < 8; ++q)
      b[q] = scale_half2(b[q], s2);
    __syncwarp();
#pragma unroll
    for (int r = 0; r < kRowSets; ++r) {
      // Row arow of the set: pieces 0..3 of lanes 4 * arow .. 4 * arow + 3.
      const uint4 a0 = reinterpret_cast<const uint4*>(&a_slot[warp][i & 1][r][arow * 4])[0];
      const uint4 a1 = reinterpret_cast<const uint4*>(&a_slot[warp][i & 1][r][arow * 4])[1];
      HMMA_M8N8K4(c[r], a0.x, a0.y, b[0], b[1]);
      HMMA_M8N8K4(c[r], a0.z, a0.w, b[2], b[3]);
      HMMA_M8N8K4(c[r], a1.x, a1.y, b[4], b[5]);
      HMMA_M8N8K4(c[r], a1.z, a1.w, b[6], b[7]);
    }
  };

  if (steps >= kPrefetch) {
#pragma unroll
    for (int i = 0; i < kPrefetch; ++i)
      load(i, i);
  } else {
#pragma unroll
    for (int i = 0; i < kPrefetch; ++i)
      if (i < steps) load(i, i);
  }
  // Main loop without guards (every slot consumed and refilled), then the
  // last 1..2 * kPrefetch steps with them.
  int j0 = 0;
  for (; j0 + 2 * kPrefetch <= steps; j0 += kPrefetch) {
#pragma unroll
    for (int i = 0; i < kPrefetch; ++i)
      consume(i, j0 + i, true);
  }
  for (; j0 < steps; j0 += kPrefetch) {
#pragma unroll
    for (int i = 0; i < kPrefetch; ++i)
      if (j0 + i < steps) consume(i, j0 + i, j0 + i + kPrefetch < steps);
  }

  const float gscale = global_scale[0];
  const int n_left = n_valid - tile * 32;  // valid columns in this tile (the last may be padding)
  __half* out = output + tile * 32;
  float* ws = workspace + (static_cast<int64_t>(tile) * kblocks + kblock) * kDenseWorkspaceRows * 32;
#pragma unroll
  for (int r = 0; r < kRowSets; ++r) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      red[warp][hmma_acc_row(lane, i)][hmma_acc_col(lane, i)] = c[r][i];
    __syncthreads();
    for (int idx = threadIdx.x; idx < 8 * 32; idx += 32 * kWarps) {
      const int rr = idx >> 5;
      const int col = idx & 31;
      const int row = r * 8 + rr;
      if (row < M) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w)
          sum += red[w][rr][col];
        if (kblocks == 1) {
          if (col < n_left) out[static_cast<int64_t>(row) * ldo + col] = __float2half_rn(sum * gscale);
        } else {
          ws[row * 32 + col] = sum;
        }
      }
    }
    __syncthreads();
  }
  if (kblocks == 1) return;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    is_last = atomicAdd(counters + tile, 1u) == static_cast<unsigned>(kblocks - 1);
  }
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  const float* tile_ws = workspace + static_cast<int64_t>(tile) * kblocks * kDenseWorkspaceRows * 32;
  for (int idx = threadIdx.x; idx < M * 32; idx += 32 * kWarps) {
    const int row = idx >> 5;
    const int col = idx & 31;
    float sum = 0.f;
    for (int b = 0; b < kblocks; ++b)
      sum += __ldcg(tile_ws + (static_cast<int64_t>(b) * kDenseWorkspaceRows + row) * 32 + col);
    if (col < n_left) out[static_cast<int64_t>(row) * ldo + col] = __float2half_rn(sum * gscale);
  }
  if (threadIdx.x == 0) counters[tile] = 0u;
}

#undef HMMA_M8N8K4

// output[M, :n] (row stride ldo) = x[M, K] @ W^T * global_scale, W packed2.
// warps: 4 or 8 per block; prefetch: 4 or 8 records per warp.
void dense_gemv(
    torch::Tensor input,
    torch::Tensor packed,
    torch::Tensor global_scale,
    torch::Tensor output,
    int64_t n,
    torch::Tensor workspace,
    torch::Tensor counters,
    int64_t kblocks,
    int64_t warps,
    int64_t prefetch) {
  TORCH_CHECK(
      input.is_cuda() && input.scalar_type() == at::kHalf && input.dim() == 2 && input.is_contiguous(),
      "input must be contiguous CUDA FP16 [M, K]");
  const int M = static_cast<int>(input.size(0));
  const int K = static_cast<int>(input.size(1));
  const int groups = K >> 4;
  TORCH_CHECK(M >= 1 && M <= 16, "dense GEMV takes 1..16 rows");
  TORCH_CHECK(K % 16 == 0 && K > 0, "K%16 is required");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(input.data_ptr()) % 16) == 0, "input must be 16-byte aligned");
  check_packed2(packed, global_scale, groups);
  TORCH_CHECK(
      packed.device() == input.device() && global_scale.device() == input.device(),
      "weights must be on the input's device");
  const int64_t tiles = packed.size(0);
  TORCH_CHECK(n > (tiles - 1) * 32 && n <= tiles * 32, "n must fill the last tile");
  TORCH_CHECK(
      output.is_cuda() && output.scalar_type() == at::kHalf && output.dim() == 2 && output.size(0) == M &&
          output.size(1) >= n && output.stride(1) == 1,
      "output must be FP16 [M, >= n] with unit column stride");
  TORCH_CHECK(warps == 4 || warps == 8, "warps must be 4 or 8");
  TORCH_CHECK(prefetch == 4 || prefetch == 8, "prefetch must be 4 or 8");
  // Every block needs at least one K group (its partials are summed by the
  // last one to arrive); warps without a group add zeros, so K = 16 works.
  TORCH_CHECK(
      kblocks >= 1 && kblocks <= groups && (kblocks - 1) * ((groups + kblocks - 1) / kblocks) < groups,
      "every one of the kblocks blocks needs a K group");
  if (kblocks > 1) {
    TORCH_CHECK(
        workspace.is_cuda() && workspace.scalar_type() == at::kFloat &&
            workspace.numel() >= tiles * kblocks * kDenseWorkspaceRows * 32,
        "workspace too small");
    TORCH_CHECK(
        counters.is_cuda() && counters.scalar_type() == at::kInt && counters.numel() >= tiles,
        "counters too small (one zeroed int per tile)");
  }
  const c10::cuda::CUDAGuard guard(input.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned>(tiles), static_cast<unsigned>(kblocks));
  float* ws = kblocks > 1 ? workspace.data_ptr<float>() : nullptr;
  unsigned* ctr = kblocks > 1 ? reinterpret_cast<unsigned*>(counters.data_ptr<int>()) : nullptr;
  auto launch = [&](auto kernel, int threads) {
    kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const __half*>(input.data_ptr<at::Half>()),
        M,
        groups,
        packed.data_ptr<int64_t>(),
        global_scale.data_ptr<float>(),
        static_cast<int>(n),
        static_cast<int>(output.stride(0)),
        static_cast<int>(kblocks),
        ws,
        ctr,
        reinterpret_cast<__half*>(output.data_ptr<at::Half>()));
  };
  const bool two = M > 8;
#define DENSE_LAUNCH(W, P) \
  (two ? launch(dense_gemv_kernel<W, 2, P>, 32 * W) : launch(dense_gemv_kernel<W, 1, P>, 32 * W))
  if (warps == 4) {
    prefetch == 4 ? DENSE_LAUNCH(4, 4) : DENSE_LAUNCH(4, 8);
  } else {
    prefetch == 4 ? DENSE_LAUNCH(8, 4) : DENSE_LAUNCH(8, 8);
  }
#undef DENSE_LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Resident blocks per SM of the 1..8-row GEMV kernel, for the caller's
// shape-only choice of kblocks (whole waves).
int64_t dense_blocks_per_sm(int64_t warps, int64_t prefetch) {
  TORCH_CHECK(warps == 4 || warps == 8, "warps must be 4 or 8");
  TORCH_CHECK(prefetch == 4 || prefetch == 8, "prefetch must be 4 or 8");
  int blocks = 0;
  auto query = [&](auto kernel, int threads) {
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, 0));
  };
  if (warps == 4) {
    prefetch == 4 ? query(dense_gemv_kernel<4, 1, 4>, 128) : query(dense_gemv_kernel<4, 1, 8>, 128);
  } else {
    prefetch == 4 ? query(dense_gemv_kernel<8, 1, 4>, 256) : query(dense_gemv_kernel<8, 1, 8>, 256);
  }
  return blocks;
}

}  // namespace sm70_nvfp4_dense

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "dequant_packed2",
      &sm70_nvfp4_dense::dequant_packed2,
      "Exact fp16 dequant of packed2 NVFP4 tiles into a scratch (alpha header first)");
  m.def(
      "packed2_linear",
      &sm70_nvfp4_dense::packed2_linear,
      "packed2 NVFP4 linear: dequant runs of tiles to fp16, cuBLAS fp32-accumulate GEMM");
  m.def("dense_gemv", &sm70_nvfp4_dense::dense_gemv, "packed2 NVFP4 GEMV, 1..16 rows, row-exact");
  m.def(
      "dense_blocks_per_sm",
      &sm70_nvfp4_dense::dense_blocks_per_sm,
      "resident blocks per SM of the 1..8-row dense GEMV");
}
