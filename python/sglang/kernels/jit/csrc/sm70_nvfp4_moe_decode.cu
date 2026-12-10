// SPDX-License-Identifier: Apache-2.0
// Small-batch NVFP4 MoE decode for Qwen3.8 Flash Next and Qwen4-35B-A3B on
// Volta (SM70).
//
// Marlin is an excellent general grouped-GEMM kernel, but these models' TP4
// decode shapes are unusually skinny: ten (eight) independently routed rows,
// K=2560 (2048), and a local expert width of only 160 (128).  Padding every
// selected expert to an
// 8-row MMA tile leaves most tensor-core work empty.  These kernels instead
// stream the already-repacked Marlin weights as logical groups of eight output
// columns.  Split-K exposes enough parallelism for gate/up; down runs one
// independent work item per (route, 8 output columns).  The dot products use
// native half2 FMA; FP32 reductions fuse SwiGLU and route-weighted summation.
//
// decode() at 1-4 rows runs two launches (see the vec:: kernels): gate/up with
// the split partials folded in shared memory, then down with SwiGLU, the
// route x split partials folded in shared memory, and FP16 output. At 5-16
// rows (speculative verify) it runs three expert-major launches that read each
// expert's weights once for up to four of its routes (gate_up_items_kernel,
// down_items_kernel, down_fold_kernel). Every path is bit-identical to the
// original four launches, which remain as decode_legacy() and as the fallback
// for operands that are not 16-byte aligned.
//
// Sharing one weight load between routes of the same expert in verify
// batches comes from the paired-route path adapted from 1Cat-vLLM
// (https://github.com/1CatAI/1Cat-vLLM, Apache-2.0, PRs #1544 and #1570),
// ported here by Maxwell Lyu.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cfloat>
#include <climits>
#include <cstdint>
#include <type_traits>
#include <cub/block/block_radix_sort.cuh>

namespace sm70_nvfp4_moe {

// Router shape (topk10 kernels); the MoE kernels take theirs from Shape<>.
constexpr int kExperts = 512;
constexpr int kTopK = 10;
constexpr int kGroupSize = 16;
// At batch one, 256 threads give gate/up only 63 CTAs for 80 Volta SMs.
// Two warps per CTA expose 250 CTAs without changing the reduction order.
constexpr int kThreads = 64;
constexpr float kMarlinScaleCompensation = 1.0f;

__device__ __forceinline__ void warp_argmax(float& value, int& index) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other_value = __shfl_down_sync(0xffffffffu, value, offset);
    const int other_index = __shfl_down_sync(0xffffffffu, index, offset);
    if (other_value > value ||
        (other_value == value && other_index < index)) {
      value = other_value;
      index = other_index;
    }
  }
}

template <typename T>
__device__ __forceinline__ float load_logit(const T* logits, int index) {
  return static_cast<float>(logits[index]);
}

template <>
__device__ __forceinline__ float load_logit<__half>(const __half* logits,
                                                     int index) {
  return __half2float(logits[index]);
}

template <typename T>
__global__ __launch_bounds__(256, 1)
void topk10_softmax_kernel(const T* __restrict__ logits,
                           float* __restrict__ topk_weights,
                           int* __restrict__ topk_ids) {
  // Eight warps independently retain the best ten of 64 logits. Warp zero
  // then retains the best ten of those 80 candidates. Softmax over the final
  // ten is exactly softmax(all logits) followed by top-k renormalization.
  __shared__ float candidate_values[80];
  __shared__ int candidate_ids[80];
  __shared__ float selected_values[kTopK];
  const int row = static_cast<int>(blockIdx.x);
  logits += row * kExperts;
  topk_weights += row * kTopK;
  topk_ids += row * kTopK;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int first_id = warp * 64 + lane;
  const int second_id = first_id + 32;
  float first = load_logit(logits, first_id);
  float second = load_logit(logits, second_id);

#pragma unroll
  for (int pick = 0; pick < kTopK; ++pick) {
    float best = first;
    int best_id = first_id;
    if (second > best || (second == best && second_id < best_id)) {
      best = second;
      best_id = second_id;
    }
    warp_argmax(best, best_id);
    const int winner = __shfl_sync(0xffffffffu, best_id, 0);
    if (lane == 0) {
      candidate_values[warp * kTopK + pick] = best;
      candidate_ids[warp * kTopK + pick] = best_id;
    }
    if (first_id == winner) {
      first = -FLT_MAX;
    }
    if (second_id == winner) {
      second = -FLT_MAX;
    }
  }
  __syncthreads();

  if (warp != 0) {
    return;
  }
  float values[3];
  int ids[3];
#pragma unroll
  for (int item = 0; item < 3; ++item) {
    const int candidate = lane + item * 32;
    values[item] =
        candidate < 80 ? candidate_values[candidate] : -FLT_MAX;
    ids[item] = candidate < 80 ? candidate_ids[candidate] : INT_MAX;
  }
#pragma unroll
  for (int pick = 0; pick < kTopK; ++pick) {
    float best = values[0];
    int best_id = ids[0];
#pragma unroll
    for (int item = 1; item < 3; ++item) {
      if (values[item] > best ||
          (values[item] == best && ids[item] < best_id)) {
        best = values[item];
        best_id = ids[item];
      }
    }
    warp_argmax(best, best_id);
    const int winner = __shfl_sync(0xffffffffu, best_id, 0);
    if (lane == 0) {
      selected_values[pick] = best;
      topk_ids[pick] = best_id;
    }
#pragma unroll
    for (int item = 0; item < 3; ++item) {
      if (ids[item] == winner) {
        values[item] = -FLT_MAX;
      }
    }
  }
  __syncwarp();
  float weight = lane < kTopK
                     ? __expf(selected_values[lane] - selected_values[0])
                     : 0.0f;
  float sum = weight;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  }
  sum = __shfl_sync(0xffffffffu, sum, 0);
  if (lane < kTopK) {
    topk_weights[lane] = weight / sum;
  }
}

__global__ void topk10_radix_half(const half* __restrict__ logits,
                                  float* __restrict__ weights,
                                  int* __restrict__ ids) {
  // CUB's stable sort preserves lower-ID ties when the initial blocked order
  // is expert-ID order. Carry the ID as a 16-bit value instead of adding nine
  // sort-key bits: three six-bit passes suffice for all FP16 logits.
  using Sort = cub::BlockRadixSort<uint16_t, 128, 512 / 128, uint16_t, 6>;
  __shared__ typename Sort::TempStorage temp;
  logits += blockIdx.x * 512;
  weights += blockIdx.x * 10;
  ids += blockIdx.x * 10;
  uint16_t keys[512 / 128], values[512 / 128];
#pragma unroll
  for (int j = 0; j < 512 / 128; ++j) {
    int id = threadIdx.x * (512 / 128) + j;
    uint32_t b = __half_as_ushort(logits[id]);
    if ((b & 0x7fff) == 0) b = 0;
    uint32_t ordered = (b & 0x8000) ? (~b & 0xffff) : (b ^ 0x8000);
    keys[j] = ordered;
    values[j] = id;
  }
  Sort(temp).SortDescendingBlockedToStriped(keys, values, 0, 16);
  if (threadIdx.x < 32) {
    int id = values[0];
    float v = __half2float(logits[id]);
    float mx = __shfl_sync(0xffffffff, v, 0);
    float w = threadIdx.x < 10 ? __expf(v - mx) : 0.f;
    float sum = w;
#pragma unroll
    for (int s = 16; s > 0; s /= 2) sum += __shfl_down_sync(0xffffffff, sum, s);
    sum = __shfl_sync(0xffffffff, sum, 0);
    if (threadIdx.x < 10) {
      ids[threadIdx.x] = id;
      weights[threadIdx.x] = w / sum;
    }
  }
}

__device__ __constant__ int kScaleLogicalToStored[8] = {0, 2, 1, 3,
                                                        4, 6, 5, 7};

// One instantiation per served TP4 shape. The dispatch guard in
// srt/layers/moe/moe_runner/marlin.py and the scratch sizes in
// kernels/ops/moe/sm70_nvfp4_moe_decode.py admit exactly these.
struct Qwen38Tp4 {
  static constexpr int kExperts = 512;
  static constexpr int kTopK = 10;
  static constexpr int kHidden = 2560;
  static constexpr int kIntermediate = 160;
  static constexpr int kSplitK = 40;
  static constexpr int kDownSplitK = 5;
  static constexpr int kGateMinBlocks = 3;
  static constexpr int kGateMinBlocksItems = 2;
};

// Split counts measured on V100 at 1-16 rows; see decode() for the down tiles.
struct Qwen4Tp4 {
  static constexpr int kExperts = 256;
  static constexpr int kTopK = 8;
  static constexpr int kHidden = 2048;
  static constexpr int kIntermediate = 128;
  static constexpr int kSplitK = 32;
  static constexpr int kDownSplitK = 4;
  static constexpr int kGateMinBlocks = 3;
  static constexpr int kGateMinBlocksItems = 2;
};

// Packed tile width that marlin_v100's repack picks for an N-column weight
// (sm70_marlin_auto_packed_macro_n); the word order inside a group follows it.
constexpr int marlin_macro_n(int n) {
  return n % 256 == 0 ? 256 : (n % 128 == 0 ? 128 : 64);
}

template <class M>
struct Shape : M {
  static constexpr int kGateUp = 2 * M::kIntermediate;
  static constexpr int kGateUpMacro = marlin_macro_n(kGateUp);
  static constexpr int kGateUpSubtiles = kGateUpMacro / 64;
  static constexpr int kGateUpRowWords = kGateUpMacro / 8;
  static constexpr int kRouteSplits = M::kTopK * M::kDownSplitK;
  static_assert(M::kHidden % 256 == 0 && marlin_macro_n(M::kHidden) == 256,
                "down kernels read the 256-column Marlin tile layout");
  static_assert(kGateUp % 64 == 0, "gate/up works on 64-column tiles");
  static_assert((M::kHidden / kGroupSize) % M::kSplitK == 0, "gate/up splits");
  static_assert((M::kIntermediate / kGroupSize) == 2 * M::kDownSplitK,
                "each down split covers two 16-row groups (32 activations)");
};

using Qwen38 = Shape<Qwen38Tp4>;
using Qwen4 = Shape<Qwen4Tp4>;

// Word offset of (64-column tile, qword in that tile, row r) inside one
// 16-row group of a Marlin pack with N columns.
template <int N>
__device__ __forceinline__ int packed_word(int n_tile, int qword, int r) {
  constexpr int kMacro = marlin_macro_n(N);
  constexpr int kSub = kMacro / 64;
  return (n_tile / kSub) * (kMacro * 2) + r * (kMacro / 8) + qword * kSub +
         n_tile % kSub;
}

__device__ __forceinline__ void dequant_fp4x8(uint32_t packed,
                                              __half2* values) {
  // Expand even/odd nibbles once, then interleave zero bytes into four half2
  // values with native PRMT instructions. This preserves the original packed
  // column order and Marlin's scaled FP4 representation bit for bit.
  const uint32_t even =
      ((packed << 1) & 0x0e0e0e0eu) | ((packed << 4) & 0x80808080u);
  packed >>= 4;
  const uint32_t odd =
      ((packed << 1) & 0x0e0e0e0eu) | ((packed << 4) & 0x80808080u);
  uint32_t result[4] = {
      __byte_perm(even, 0, 0x2404), __byte_perm(odd, 0, 0x2404),
      __byte_perm(even, 0, 0x3414), __byte_perm(odd, 0, 0x3414)};
#pragma unroll
  for (int p = 0; p < 4; ++p)
    values[p] = *reinterpret_cast<__half2*>(&result[p]);
}

// SGLang's SM70 Marlin preprocessing encodes a non-negative scale s as a
// byte whose bits become the FP16 representation of s*128 after << 7.
__device__ __forceinline__ __half2 load_scale_pair(
    const uint8_t* encoded, int logical0, int logical1) {
  return __halves2half2(
      __ushort_as_half(static_cast<uint16_t>(encoded[logical0]) << 7),
      __ushort_as_half(static_cast<uint16_t>(encoded[logical1]) << 7));
}

// Packed scales have eight adjacent bytes per qword. Load the whole group
// once and interleave bytes directly into the original FP16 scale pairs.
// The scalar specialization retains support for unaligned metadata views.
template <bool VectorScales>
__device__ __forceinline__ void load_scales8(const uint8_t* encoded, half2* out) {
  if constexpr (VectorScales) {
    const uint2 raw = *reinterpret_cast<const uint2*>(encoded);
    const uint32_t bits[4] = {
        __byte_perm(raw.x, 0, 0x4240) << 7,
        __byte_perm(raw.x, 0, 0x4341) << 7,
        __byte_perm(raw.y, 0, 0x4240) << 7,
        __byte_perm(raw.y, 0, 0x4341) << 7};
#pragma unroll
    for (int p = 0; p < 4; ++p)
      out[p] = *reinterpret_cast<const half2*>(&bits[p]);
  } else {
#pragma unroll
    for (int p = 0; p < 4; ++p)
      out[p] = load_scale_pair(encoded, kScaleLogicalToStored[2 * p],
                              kScaleLogicalToStored[2 * p + 1]);
  }
}

template <class S, bool VectorScales>
__global__ void __launch_bounds__(kThreads, 2)
gate_up_partial_kernel(const __half* __restrict__ input,
                       const uint32_t* __restrict__ weight,
                       const uint8_t* __restrict__ scales,
                       const int* __restrict__ topk_ids,
                       int num_routes,
                       float* __restrict__ partials) {
  constexpr int kGateUp = S::kGateUp;
  constexpr int kHidden = S::kHidden;
  constexpr int kSplitK = S::kSplitK;
  constexpr int kQwords = kGateUp / 8;
  constexpr int kGroups = kHidden / kGroupSize;
  constexpr int kGroupsPerSplit = kGroups / kSplitK;
  constexpr int kExpertWords = (kHidden / 16) * (kGateUp * 2);

  const int work = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
  const int kTotal = num_routes * kSplitK * kQwords;
  if (work >= kTotal) {
    return;
  }
  const int qword = work % kQwords;
  const int split_route = work / kQwords;
  const int split = split_route % kSplitK;
  const int route = split_route / kSplitK;
  const int token = route / S::kTopK;
  const int expert = topk_ids[route];
  if (expert < 0 || expert >= S::kExperts) {
    return;
  }
  const int n_base = qword * 8;
  const uint32_t* expert_weight = weight + expert * kExpertWords;
  const uint8_t* expert_scales =
      scales + static_cast<int64_t>(expert) * kGroups * kGateUp;

  __half2 accum[4] = {
      __float2half2_rn(0.0f), __float2half2_rn(0.0f),
      __float2half2_rn(0.0f), __float2half2_rn(0.0f)};
  const int group_begin = split * kGroupsPerSplit;
#pragma unroll
  for (int group_it = 0; group_it < kGroupsPerSplit; ++group_it) {
    const int group = group_begin + group_it;
    __half2 scale[4];
    load_scales8<VectorScales>(expert_scales + group * kGateUp + n_base, scale);
#pragma unroll
    for (int r = 0; r < kGroupSize; ++r) {
      const int k = group * kGroupSize + r;
      const __half2 x = __halves2half2(
          input[token * kHidden + k], input[token * kHidden + k]);
      const int qword_in_tile = qword & 7;
      const int n_tile = qword >> 3;
      const int offset = group * (kGateUp * 2) +
                         packed_word<kGateUp>(n_tile, qword_in_tile, r);
      const uint32_t packed = expert_weight[offset];
      __half2 value[4];
      dequant_fp4x8(packed, value);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        accum[p] = __hfma2(x, __hmul2(scale[p], value[p]), accum[p]);
      }
    }
  }
  float* out = partials +
               ((split * num_routes + route) * kGateUp + n_base);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    out[2 * p] = __half2float(accum[p].x);
    out[2 * p + 1] = __half2float(accum[p].y);
  }
}

template <class S>
__global__ void __launch_bounds__(kThreads, 2)
gate_up_reduce_silu_kernel(const float* __restrict__ partials,
                           const float* __restrict__ global_scales,
                           const int* __restrict__ topk_ids,
                           int num_routes,
                           __half* __restrict__ activated) {
  constexpr int kIntermediate = S::kIntermediate;
  constexpr int kGateUp = S::kGateUp;
  const int work = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
  const int kTotal = num_routes * kIntermediate;
  if (work >= kTotal) {
    return;
  }
  const int route = work / kIntermediate;
  const int n = work - route * kIntermediate;
  const int expert = topk_ids[route];
  if (expert < 0 || expert >= S::kExperts) {
    activated[work] = __float2half(0.0f);
    return;
  }
  float gate = 0.0f;
  float up = 0.0f;
#pragma unroll
  for (int split = 0; split < S::kSplitK; ++split) {
    const float* part = partials + (split * num_routes + route) * kGateUp;
    gate += part[n];
    up += part[n + kIntermediate];
  }
  const float global =
      global_scales[expert] * kMarlinScaleCompensation;
  gate *= global;
  up *= global;
  activated[work] = __float2half_rn((gate / (1.0f + __expf(-gate))) * up);
}

template <class S, bool VectorScales>
__global__ void __launch_bounds__(kThreads, 2)
down_partial_kernel(const __half* __restrict__ activated,
                    const uint32_t* __restrict__ weight,
                    const uint8_t* __restrict__ scales,
                    const float* __restrict__ global_scales,
                    const int* __restrict__ topk_ids,
                    const float* __restrict__ topk_weights,
                    int num_routes,
                    float* __restrict__ partials) {
  constexpr int kHidden = S::kHidden;
  constexpr int kIntermediate = S::kIntermediate;
  constexpr int kDownSplitK = S::kDownSplitK;
  constexpr int kQwords = kHidden / 8;
  constexpr int kGroups = kIntermediate / kGroupSize;
  constexpr int kGroupsPerSplit = kGroups / kDownSplitK;
  constexpr int kExpertWords = (kIntermediate / 16) * (kHidden * 2);

  const int work = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
  const int kTotal = num_routes * kDownSplitK * kQwords;
  if (work >= kTotal) {
    return;
  }
  const int qword = work % kQwords;
  const int split_route = work / kQwords;
  const int split = split_route % kDownSplitK;
  const int route = split_route / kDownSplitK;
  const int expert = topk_ids[route];
  const int n_base = qword * 8;
  float* out = partials +
               (route * kDownSplitK + split) * kHidden + n_base;
  if (expert < 0 || expert >= S::kExperts) {
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      out[p] = 0.0f;
    }
    return;
  }
  const uint32_t* expert_weight = weight + expert * kExpertWords;
  const uint8_t* expert_scales =
      scales + static_cast<int64_t>(expert) * kGroups * kHidden;
  const __half* route_input = activated + route * kIntermediate;
  __half2 accum[4] = {
      __float2half2_rn(0.0f), __float2half2_rn(0.0f),
      __float2half2_rn(0.0f), __float2half2_rn(0.0f)};
  const int group_begin = split * kGroupsPerSplit;
#pragma unroll
  for (int group_it = 0; group_it < kGroupsPerSplit; ++group_it) {
    const int group = group_begin + group_it;
    __half2 scale[4];
    load_scales8<VectorScales>(expert_scales + group * kHidden + n_base, scale);
#pragma unroll
    for (int r = 0; r < kGroupSize; ++r) {
      const int k = group * kGroupSize + r;
      const __half2 x = __halves2half2(route_input[k], route_input[k]);
      const int group_n_tile = qword >> 5;
      const int subtile = (qword >> 3) & 3;
      const int qword_in_tile = qword & 7;
      const int offset = group * (kHidden * 2) + group_n_tile * 512 +
                         qword_in_tile * 4 + subtile + r * 32;
      const uint32_t packed = expert_weight[offset];
      __half2 value[4];
      dequant_fp4x8(packed, value);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        accum[p] = __hfma2(x, __hmul2(scale[p], value[p]), accum[p]);
      }
    }
  }
  const float multiplier = global_scales[expert] *
                           kMarlinScaleCompensation * topk_weights[route];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    out[2 * p] = __half2float(accum[p].x) * multiplier;
    out[2 * p + 1] = __half2float(accum[p].y) * multiplier;
  }
}

template <class S>
__global__ void __launch_bounds__(kThreads, 2)
down_reduce_kernel(const float* __restrict__ partials,
                   int batch_size,
                   __half* __restrict__ output) {
  constexpr int kHidden = S::kHidden;
  const int work = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
  if (work >= batch_size * kHidden) {
    return;
  }
  const int token = work / kHidden;
  const int n = work - token * kHidden;
  float sum = 0.0f;
#pragma unroll
  for (int token_route = 0; token_route < S::kTopK; ++token_route) {
    const int route = token * S::kTopK + token_route;
#pragma unroll
    for (int split = 0; split < S::kDownSplitK; ++split) {
      sum += partials[(route * S::kDownSplitK + split) * kHidden + n];
    }
  }
  output[work] = __float2half_rn(sum);
}

// ---------------------------------------------------------------------------
// Two-launch decode path (bit-identical to the four-launch legacy path).
//
// gate_up_fused_kernel: one CTA per (route, 64-column n_tile) owns all
// kSplitK 64-k splits of those columns: kSplitK x 8 threads. Each
// thread keeps the legacy per-column FP16 HFMA2 chain of its split in
// registers (same products, same k order), loads the 16 x values of a group
// with two 128-bit loads and the 8 scale bytes with one 64-bit load, and parks
// the FP32 split partial in shared memory. Sixty-four threads then fold the
// partials in split order (0.0f + p0 + p1 + ...), multiply by the
// expert global scale, and store the FP32 pre-activations gate|up of the
// route into gate_up_partials[route][2 * I]. One 4-byte weight word per thread
// per k is deliberate: eight lanes cover each 32-byte (n_tile, r) row, which
// measured faster on V100 DRAM than 8- or 16-byte per-thread loads of the
// same layout (fewer distinct rows in flight per warp). With a 256-column
// Marlin tile (Qwen4's N = 256) a CTA takes eight adjacent words of a row,
// which span all four 64-column subtiles.
//
// down_fused_kernel: one CTA per (token, C-column output tile) owns all
// top-k routes x kDownSplitK 32-k splits of those columns. Each thread
// evaluates SwiGLU exactly as gate_up_reduce_silu did (FP32 -> FP16), runs
// the FP16 HFMA2 chain over QWD packed words per k (uint2/uint4 loads),
// applies global*topk_weight, and parks the FP32 product in shared memory.
// C threads fold the route x split partials in route-major/split-minor order
// and write FP16 output. Products are formed with __fmul_rn so they can never
// contract into the fold's adds. No global partials, no reduce launches, no
// counters.
// ---------------------------------------------------------------------------

namespace vec {

constexpr int kMaxRows = 16;
constexpr int kSmemPad = 4;

template <int N>
__device__ __forceinline__ void load_words(const uint32_t* p, uint32_t (&w)[N]) {
  if constexpr (N == 4) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
    w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
  } else if constexpr (N == 2) {
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(p));
    w[0] = v.x; w[1] = v.y;
  } else {
    w[0] = __ldg(p);
  }
}

// Same byte interleave as load_scales8<true>, from an already-loaded qword.
__device__ __forceinline__ void expand_scales8(uint32_t lo, uint32_t hi,
                                               half2* out) {
  const uint32_t bits[4] = {
      __byte_perm(lo, 0, 0x4240) << 7, __byte_perm(lo, 0, 0x4341) << 7,
      __byte_perm(hi, 0, 0x4240) << 7, __byte_perm(hi, 0, 0x4341) << 7};
#pragma unroll
  for (int p = 0; p < 4; ++p)
    out[p] = *reinterpret_cast<const half2*>(&bits[p]);
}

// Broadcast half k of packed halves into both lanes of a half2: bit-identical
// to __halves2half2(x[k], x[k]).
template <int N>
__device__ __forceinline__ half2 broadcast_half(const uint32_t (&x)[N], int k) {
  const uint32_t b = __byte_perm(x[k >> 1], 0, (k & 1) ? 0x3232 : 0x1010);
  return *reinterpret_cast<const half2*>(&b);
}

template <class S, int MINB>
__global__ void __launch_bounds__(S::kSplitK * 8, MINB)
gate_up_fused_kernel(const __half* __restrict__ input,
                     const uint32_t* __restrict__ weight,
                     const uint8_t* __restrict__ scales,
                     const float* __restrict__ global_scales,
                     const int* __restrict__ topk_ids, int num_routes,
                     float* __restrict__ pre_act) {
  constexpr int kGateUp = S::kGateUp;
  constexpr int kHidden = S::kHidden;
  constexpr int kNTiles = kGateUp / 64;
  constexpr int kSub = S::kGateUpSubtiles;
  constexpr int kGroupsPerSplit1 = (kHidden / kGroupSize) / S::kSplitK;
  constexpr int kW13ExpertWords = (kHidden / 16) * (kGateUp * 2);
  constexpr int kStride = 64 + kSmemPad;
  __shared__ __align__(16) float part_s[S::kSplitK * kStride];
  const int bid = static_cast<int>(blockIdx.x);
  const int route = bid / kNTiles;
  const int n_tile = bid % kNTiles;
  const int expert = topk_ids[route];
  if (expert < 0 || expert >= S::kExperts) return;
  const int qword = threadIdx.x & 7;  // word among the CTA's eight in a row
  const int split = threadIdx.x >> 3;
  const int group0 = split * kGroupsPerSplit1;
  // The CTA's eight words: row words [8 * (n_tile % kSub), +8) of Marlin
  // tile n_tile / kSub. Word w holds 64-column subtile w % kSub, qword w / kSub.
  const int macro = n_tile / kSub;
  const int word = (n_tile % kSub) * 8 + qword;
  const uint32_t* wp = weight + expert * kW13ExpertWords +
                       group0 * (kGateUp * 2) +
                       macro * (S::kGateUpMacro * 2) + word;
  const uint8_t* sp =
      scales + static_cast<int64_t>(expert) * (kHidden / kGroupSize) * kGateUp +
      group0 * kGateUp +
      (macro * S::kGateUpRowWords + (word % kSub) * 8 + word / kSub) * 8;
  const __half* xp =
      input + (route / S::kTopK) * kHidden + group0 * kGroupSize;

  half2 acc[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) acc[p] = __float2half2_rn(0.0f);
#pragma unroll
  for (int g = 0; g < kGroupsPerSplit1; ++g) {
    half2 sc[4];
    const uint2 raw = *reinterpret_cast<const uint2*>(sp + g * kGateUp);
    expand_scales8(raw.x, raw.y, sc);
    uint32_t xr[8];
    load_words<4>(reinterpret_cast<const uint32_t*>(xp + g * kGroupSize),
                  *reinterpret_cast<uint32_t (*)[4]>(xr));
    load_words<4>(reinterpret_cast<const uint32_t*>(xp + g * kGroupSize + 8),
                  *reinterpret_cast<uint32_t (*)[4]>(xr + 4));
#pragma unroll
    for (int r = 0; r < kGroupSize; ++r) {
      const uint32_t w =
          __ldg(wp + g * (kGateUp * 2) + r * S::kGateUpRowWords);
      const half2 x = broadcast_half(xr, r);
      half2 v[4];
      dequant_fp4x8(w, v);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const half2 w_scaled = __hmul2(sc[p], v[p]);
        acc[p] = __hfma2(x, w_scaled, acc[p]);
      }
    }
  }

  const float global = global_scales[expert] * kMarlinScaleCompensation;
  // Fold thread t sums shared column t: word t >> 3, column t & 7 of it.
  const int fold_word = (n_tile % kSub) * 8 + (threadIdx.x >> 3);
  const int column = macro * S::kGateUpMacro + (fold_word % kSub) * 64 +
                     (fold_word / kSub) * 8 + (threadIdx.x & 7);
  float* row = part_s + split * kStride + qword * 8;
#pragma unroll
  for (int p = 0; p < 4; p += 2) {
    *reinterpret_cast<float4*>(row + 2 * p) = make_float4(
        __low2float(acc[p]), __high2float(acc[p]), __low2float(acc[p + 1]),
        __high2float(acc[p + 1]));
  }
  __syncthreads();
  if (threadIdx.x < 64) {
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < S::kSplitK; ++k) sum += part_s[k * kStride + threadIdx.x];
    pre_act[route * kGateUp + column] = sum * global;
  }
}

// C = output columns per CTA (64, 128, or 256 = one Marlin 256-column group
// tile), QWD = packed words per thread per k (1, 2 or 4), NSTAGE = shared
// fold stages (kRouteSplits/NSTAGE partials parked at a time). CTA order is tile-major (all tokens of one tile
// adjacent) so tokens that share experts stream those weights through L2
// together.
template <class S, int C, int QWD, int NSTAGE, int MINB>
__global__ void __launch_bounds__(S::kRouteSplits * (C / 8) / QWD, MINB)
down_fused_kernel(const float* __restrict__ pre_act,
                  const uint32_t* __restrict__ weight,
                  const uint8_t* __restrict__ scales,
                  const float* __restrict__ global_scales,
                  const int* __restrict__ topk_ids,
                  const float* __restrict__ topk_weights, int batch_size,
                  __half* __restrict__ output) {
  constexpr int kHidden = S::kHidden;
  constexpr int kIntermediate = S::kIntermediate;
  constexpr int kGateUp = S::kGateUp;
  constexpr int kTopK = S::kTopK;
  constexpr int kDownSplitK = S::kDownSplitK;
  constexpr int kRouteSplits = S::kRouteSplits;
  constexpr int kGroupsPerSplit2 = 2;
  constexpr int kW2ExpertWords = (kIntermediate / 16) * (kHidden * 2);
  constexpr int kThreadsK2 = kRouteSplits * (C / 8) / QWD;
  constexpr int kTilesPerGnt = 256 / C;
  constexpr int kRowWords = C / 8;          // words of this tile per 32-word row
  constexpr int kParts = kRowWords / QWD;   // threads per (route, split)
  constexpr int kStageRs = kRouteSplits / NSTAGE;
  static_assert(kRouteSplits % NSTAGE == 0, "stages must divide route x split");
  static_assert(kThreadsK2 >= C, "need C fold threads");
  constexpr int kStride = C + kSmemPad;
  __shared__ __align__(16) float part_s[kStageRs * kStride];
  const int bid = static_cast<int>(blockIdx.x);
  const int token = bid % batch_size;
  const int tile = bid / batch_size;
  const int gnt = tile / kTilesPerGnt;  // 256-column Marlin group tile
  const int sub = tile - gnt * kTilesPerGnt;
  const int part = threadIdx.x % kParts;
  const int rs = threadIdx.x / kParts;  // route-major / split-minor index
  const int token_route = rs / kDownSplitK;
  const int split = rs - token_route * kDownSplitK;
  const int route = token * kTopK + token_route;
  // Words of one (group, gnt, r) row are ordered qword_in_tile*4 + subtile;
  // this thread owns words word0 .. word0+QWD-1 (one qword_in_tile).
  const int word0 = sub * kRowWords + part * QWD;
  const int qit = word0 >> 2;
  const int st0 = word0 & 3;
  const int expert = topk_ids[route];
  const bool valid = expert >= 0 && expert < S::kExperts;
  const int group0 = split * kGroupsPerSplit2;

  uint32_t act[16];  // this split's 32 FP16 activations, packed in pairs
  float vals[QWD * 8];
  if (valid) {
    {
      const float* gate_p = pre_act + route * kGateUp + split * 32;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float4 gt = *reinterpret_cast<const float4*>(gate_p + 4 * i);
        const float4 up =
            *reinterpret_cast<const float4*>(gate_p + kIntermediate + 4 * i);
        const __half a0 =
            __float2half_rn((gt.x / (1.0f + __expf(-gt.x))) * up.x);
        const __half a1 =
            __float2half_rn((gt.y / (1.0f + __expf(-gt.y))) * up.y);
        const __half a2 =
            __float2half_rn((gt.z / (1.0f + __expf(-gt.z))) * up.z);
        const __half a3 =
            __float2half_rn((gt.w / (1.0f + __expf(-gt.w))) * up.w);
        act[2 * i] = static_cast<uint32_t>(__half_as_ushort(a0)) |
                     (static_cast<uint32_t>(__half_as_ushort(a1)) << 16);
        act[2 * i + 1] = static_cast<uint32_t>(__half_as_ushort(a2)) |
                         (static_cast<uint32_t>(__half_as_ushort(a3)) << 16);
      }
    }
    const uint32_t* wp = weight + expert * kW2ExpertWords +
                         group0 * (kHidden * 2) + gnt * 512 + word0;
    const uint8_t* sp = scales + static_cast<int64_t>(expert) *
                                     (kIntermediate / kGroupSize) * kHidden +
                        group0 * kHidden + (gnt * 32 + st0 * 8 + qit) * 8;
    half2 acc[QWD][4];
#pragma unroll
    for (int j = 0; j < QWD; ++j)
#pragma unroll
      for (int p = 0; p < 4; ++p) acc[j][p] = __float2half2_rn(0.0f);
#pragma unroll
    for (int g = 0; g < kGroupsPerSplit2; ++g) {
      half2 sc[QWD][4];
#pragma unroll
      for (int j = 0; j < QWD; ++j) {
        // word (qit, st0 + j) is qword gnt*32 + (st0+j)*8 + qit: +64 bytes.
        const uint2 raw =
            *reinterpret_cast<const uint2*>(sp + g * kHidden + j * 64);
        expand_scales8(raw.x, raw.y, sc[j]);
      }
#pragma unroll
      for (int r = 0; r < kGroupSize; ++r) {
        uint32_t w[QWD];
        load_words<QWD>(wp + g * (kHidden * 2) + r * 32, w);
        const half2 x = broadcast_half(act, g * kGroupSize + r);
#pragma unroll
        for (int j = 0; j < QWD; ++j) {
          half2 v[4];
          dequant_fp4x8(w[j], v);
#pragma unroll
          for (int p = 0; p < 4; ++p)
            acc[j][p] = __hfma2(x, __hmul2(sc[j][p], v[p]), acc[j][p]);
        }
      }
    }
    const float multiplier = global_scales[expert] * kMarlinScaleCompensation *
                             topk_weights[route];
#pragma unroll
    for (int j = 0; j < QWD; ++j)
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        vals[j * 8 + 2 * p] = __fmul_rn(__low2float(acc[j][p]), multiplier);
        vals[j * 8 + 2 * p + 1] =
            __fmul_rn(__high2float(acc[j][p]), multiplier);
      }
  } else {
#pragma unroll
    for (int i = 0; i < QWD * 8; ++i) vals[i] = 0.0f;  // legacy wrote zeros
  }
  // Shared layout per (route, split): (word - sub*kRowWords)*8 + column.
  const int t = threadIdx.x;
  float sum = 0.0f;
#pragma unroll
  for (int stage = 0; stage < NSTAGE; ++stage) {
    if (rs >= stage * kStageRs && rs < (stage + 1) * kStageRs) {
      float* row = part_s + (rs - stage * kStageRs) * kStride + part * QWD * 8;
#pragma unroll
      for (int i = 0; i < QWD * 8; i += 4)
        *reinterpret_cast<float4*>(row + i) =
            make_float4(vals[i], vals[i + 1], vals[i + 2], vals[i + 3]);
    }
    __syncthreads();
    if (t < C) {
#pragma unroll
      for (int i = 0; i < kStageRs; ++i) sum += part_s[i * kStride + t];
    }
    if (stage + 1 < NSTAGE) __syncthreads();
  }
  if (t < C) {
    const int w = sub * kRowWords + (t >> 3);
    const int col = gnt * 256 + (w & 3) * 64 + (w >> 2) * 8 + (t & 7);
    output[token * kHidden + col] = __float2half_rn(sum);
  }
}

// ---------------------------------------------------------------------------
// Expert-major verify path (5-16 rows). A work item is one expert and up to
// kItemRoutes of its routes; items are numbered in expert-ID order, an expert
// with more routes taking consecutive items. Every CTA plans its own item from
// topk_ids, so the grid is fixed (num_routes items, the most there can be)
// and surplus CTAs return after the plan. Each route runs exactly the
// per-route arithmetic of the kernels above, so outputs are bit-identical to
// them and to the four-launch path at every row count.
// ---------------------------------------------------------------------------

constexpr int kItemRoutes = 4;

// Also the global item table row written by gate_up and read by down.
struct __align__(16) ItemPlan {
  int count;  // routes in this item; 0 = no such item
  int expert;
  int routes[kItemRoutes];  // original route indices, ascending
  int pad[2];
};
static_assert(sizeof(ItemPlan) == 8 * sizeof(int), "item table rows are 8 int32");

// Plans work item `item` into `plan` (shared). All threads must call it and
// return together when plan.count == 0.
template <class S>
__device__ __forceinline__ void plan_item(const int* __restrict__ topk_ids,
                                          int num_routes, int item,
                                          ItemPlan& plan) {
  constexpr int kExpertsPerLane = S::kExperts / 32;
  static_assert(S::kExperts % 32 == 0, "one warp scans the expert counts");
  __shared__ int count_s[S::kExperts];
  __shared__ int ids_s[kMaxRows * S::kTopK];
  for (int e = threadIdx.x; e < S::kExperts; e += blockDim.x) count_s[e] = 0;
  for (int i = threadIdx.x; i < num_routes; i += blockDim.x) {
    const int e = topk_ids[i];
    ids_s[i] = e >= 0 && e < S::kExperts ? e : -1;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < num_routes; i += blockDim.x) {
    if (ids_s[i] >= 0) atomicAdd(&count_s[ids_s[i]], 1);
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    int items = 0;
#pragma unroll
    for (int j = 0; j < kExpertsPerLane; ++j)
      items += (count_s[lane * kExpertsPerLane + j] + kItemRoutes - 1) / kItemRoutes;
    int inclusive = items;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int other = __shfl_up_sync(0xffffffffu, inclusive, d);
      if (lane >= d) inclusive += other;
    }
    const int begin = inclusive - items;
    const bool mine = item >= begin && item < inclusive;
    int expert = -1, first_rank = 0;
    if (mine) {
      int at = begin;
      for (int j = 0; j < kExpertsPerLane; ++j) {
        const int e = lane * kExpertsPerLane + j;
        const int n = (count_s[e] + kItemRoutes - 1) / kItemRoutes;
        if (item < at + n) {
          expert = e;
          first_rank = (item - at) * kItemRoutes;
          break;
        }
        at += n;
      }
    }
    const unsigned owner = __ballot_sync(0xffffffffu, mine);
    if (owner == 0) {
      if (lane == 0) plan.count = 0;
    } else {
      const int src = __ffs(owner) - 1;
      expert = __shfl_sync(0xffffffffu, expert, src);
      first_rank = __shfl_sync(0xffffffffu, first_rank, src);
      // Ranks of this expert's routes in route order; keep ranks
      // first_rank .. first_rank + kItemRoutes - 1.
      int base = 0;
      for (int c = 0; c < num_routes; c += 32) {
        const int i = c + lane;
        const bool hit = i < num_routes && ids_s[i] == expert;
        const unsigned m = __ballot_sync(0xffffffffu, hit);
        const int rank = base + __popc(m & ((1u << lane) - 1u));
        if (hit && rank >= first_rank && rank < first_rank + kItemRoutes)
          plan.routes[rank - first_rank] = i;
        base += __popc(m);
      }
      if (lane == 0) {
        plan.expert = expert;
        plan.count = min(kItemRoutes, count_s[expert] - first_rank);
      }
    }
  }
  __syncthreads();
}

// gate_up_fused_kernel's CTA (all kSplitK splits of one 64-column tile) for
// the NR routes of an item: each loaded weight word feeds NR chains.
template <class S, int NR>
__device__ __forceinline__ void gate_up_item_body(
    const __half* __restrict__ input, const uint32_t* __restrict__ weight,
    const uint8_t* __restrict__ scales, const float* __restrict__ global_scales,
    float* __restrict__ pre_act, const ItemPlan& plan, int n_tile,
    float* __restrict__ part_s) {
  constexpr int kGateUp = S::kGateUp;
  constexpr int kHidden = S::kHidden;
  constexpr int kSub = S::kGateUpSubtiles;
  constexpr int kGroupsPerSplit1 = (kHidden / kGroupSize) / S::kSplitK;
  constexpr int kW13ExpertWords = (kHidden / 16) * (kGateUp * 2);
  constexpr int kStride = 64 + kSmemPad;
  const int expert = plan.expert;
  int route[NR];
#pragma unroll
  for (int j = 0; j < NR; ++j) route[j] = plan.routes[j];
  const int qword = threadIdx.x & 7;
  const int split = threadIdx.x >> 3;
  const int group0 = split * kGroupsPerSplit1;
  const int macro = n_tile / kSub;
  const int word = (n_tile % kSub) * 8 + qword;
  const uint32_t* wp = weight + expert * kW13ExpertWords +
                       group0 * (kGateUp * 2) +
                       macro * (S::kGateUpMacro * 2) + word;
  const uint8_t* sp =
      scales + static_cast<int64_t>(expert) * (kHidden / kGroupSize) * kGateUp +
      group0 * kGateUp +
      (macro * S::kGateUpRowWords + (word % kSub) * 8 + word / kSub) * 8;
  const __half* xp[NR];
#pragma unroll
  for (int j = 0; j < NR; ++j)
    xp[j] = input + (route[j] / S::kTopK) * kHidden + group0 * kGroupSize;

  half2 acc[NR][4];
#pragma unroll
  for (int j = 0; j < NR; ++j)
#pragma unroll
    for (int p = 0; p < 4; ++p) acc[j][p] = __float2half2_rn(0.0f);
  // Rolled: unrolled, the four route-count bodies overflow the instruction cache.
#pragma unroll 1
  for (int g = 0; g < kGroupsPerSplit1; ++g) {
    half2 sc[4];
    const uint2 raw = *reinterpret_cast<const uint2*>(sp + g * kGateUp);
    expand_scales8(raw.x, raw.y, sc);
    uint32_t xr[NR][8];
#pragma unroll
    for (int j = 0; j < NR; ++j) {
      load_words<4>(reinterpret_cast<const uint32_t*>(xp[j] + g * kGroupSize),
                    *reinterpret_cast<uint32_t (*)[4]>(xr[j]));
      load_words<4>(reinterpret_cast<const uint32_t*>(xp[j] + g * kGroupSize + 8),
                    *reinterpret_cast<uint32_t (*)[4]>(xr[j] + 4));
    }
#pragma unroll
    for (int r = 0; r < kGroupSize; ++r) {
      const uint32_t w =
          __ldg(wp + g * (kGateUp * 2) + r * S::kGateUpRowWords);
      half2 v[4];
      dequant_fp4x8(w, v);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const half2 w_scaled = __hmul2(sc[p], v[p]);
#pragma unroll
        for (int j = 0; j < NR; ++j)
          acc[j][p] = __hfma2(broadcast_half(xr[j], r), w_scaled, acc[j][p]);
      }
    }
  }

  const float global = global_scales[expert] * kMarlinScaleCompensation;
  const int fold_word = (n_tile % kSub) * 8 + (threadIdx.x >> 3);
  const int column = macro * S::kGateUpMacro + (fold_word % kSub) * 64 +
                     (fold_word / kSub) * 8 + (threadIdx.x & 7);
#pragma unroll
  for (int j = 0; j < NR; ++j) {
    if (j != 0) __syncthreads();
    float* row = part_s + split * kStride + qword * 8;
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      *reinterpret_cast<float4*>(row + 2 * p) =
          make_float4(__low2float(acc[j][p]), __high2float(acc[j][p]),
                      __low2float(acc[j][p + 1]), __high2float(acc[j][p + 1]));
    }
    __syncthreads();
    if (threadIdx.x < 64) {
      float sum = 0.0f;
#pragma unroll
      for (int k = 0; k < S::kSplitK; ++k) sum += part_s[k * kStride + threadIdx.x];
      pre_act[route[j] * kGateUp + column] = sum * global;
    }
  }
}

template <class S, int MINB>
__global__ void __launch_bounds__(S::kSplitK * 8, MINB)
gate_up_items_kernel(const __half* __restrict__ input,
                     const uint32_t* __restrict__ weight,
                     const uint8_t* __restrict__ scales,
                     const float* __restrict__ global_scales,
                     const int* __restrict__ topk_ids, int num_routes,
                     float* __restrict__ pre_act,
                     ItemPlan* __restrict__ item_table) {
  constexpr int kNTiles = S::kGateUp / 64;
  __shared__ __align__(16) float part_s[S::kSplitK * (64 + kSmemPad)];
  __shared__ ItemPlan plan;
  const int bid = static_cast<int>(blockIdx.x);
  plan_item<S>(topk_ids, num_routes, bid / kNTiles, plan);
  const int n_tile = bid % kNTiles;
  if (n_tile == 0 && threadIdx.x == 0) item_table[bid / kNTiles] = plan;
#define MOE_ITEM_GATE_UP(NR)                                                   \
  gate_up_item_body<S, NR>(input, weight, scales, global_scales, pre_act, plan, \
                           n_tile, part_s)
  switch (plan.count) {
    case 1: MOE_ITEM_GATE_UP(1); break;
    case 2: MOE_ITEM_GATE_UP(2); break;
    case 3: MOE_ITEM_GATE_UP(3); break;
    case 4: MOE_ITEM_GATE_UP(4); break;
    default: break;
  }
#undef MOE_ITEM_GATE_UP
}

// One CTA per (item, 256-column Marlin group tile) of gate_up's item table:
// kDownSplitK warps, warp = one 32-k split, lane = one packed word (8 columns)
// of each 128-byte row. Writes each route's down_fused_kernel products (FP32,
// global x topk weight applied) to partials[route][split][kHidden];
// down_fold_kernel sums them.
template <class S, int NR>
__device__ __forceinline__ void down_item_body(
    const float* __restrict__ pre_act, const uint32_t* __restrict__ weight,
    const uint8_t* __restrict__ scales, const float* __restrict__ global_scales,
    const float* __restrict__ topk_weights, float* __restrict__ partials,
    const ItemPlan& plan, int gnt, __half (*act_s)[S::kIntermediate]) {
  constexpr int kHidden = S::kHidden;
  constexpr int kIntermediate = S::kIntermediate;
  constexpr int kGateUp = S::kGateUp;
  constexpr int kDownSplitK = S::kDownSplitK;
  constexpr int kGroupsPerSplit2 = 2;
  constexpr int kW2ExpertWords = (kIntermediate / 16) * (kHidden * 2);
  constexpr int kThreadsK2 = kDownSplitK * 32;
  const int expert = plan.expert;
  int route[NR];
#pragma unroll
  for (int j = 0; j < NR; ++j) route[j] = plan.routes[j];
  const int split = threadIdx.x >> 5;
  const int word = threadIdx.x & 31;  // qword_in_tile * 4 + subtile
  const int qit = word >> 2;
  const int st = word & 3;
  const int group0 = split * kGroupsPerSplit2;
  const uint32_t* wp = weight + expert * kW2ExpertWords +
                       group0 * (kHidden * 2) + gnt * 512 + word;
  const uint8_t* sp = scales + static_cast<int64_t>(expert) *
                                   (kIntermediate / kGroupSize) * kHidden +
                      group0 * kHidden + (gnt * 32 + st * 8 + qit) * 8;
  // Issue the weight stream before the SwiGLU prologue's loads and barrier.
  uint32_t wv[kGroupSize];
  uint2 sraw = *reinterpret_cast<const uint2*>(sp);
#pragma unroll
  for (int r = 0; r < kGroupSize; ++r) wv[r] = __ldg(wp + r * 32);
  // SwiGLU exactly as down_fused_kernel evaluates it.
  for (int i = threadIdx.x; i < NR * (kIntermediate / 2); i += kThreadsK2) {
    const int j = i / (kIntermediate / 2);
    const int k = (i - j * (kIntermediate / 2)) * 2;
    const int rt = plan.routes[j];
    const float2 gt = *reinterpret_cast<const float2*>(pre_act + rt * kGateUp + k);
    const float2 up = *reinterpret_cast<const float2*>(
        pre_act + rt * kGateUp + kIntermediate + k);
    const __half a0 = __float2half_rn((gt.x / (1.0f + __expf(-gt.x))) * up.x);
    const __half a1 = __float2half_rn((gt.y / (1.0f + __expf(-gt.y))) * up.y);
    *reinterpret_cast<__half2*>(&act_s[j][k]) = __halves2half2(a0, a1);
  }
  __syncthreads();

  half2 acc[NR][4];
#pragma unroll
  for (int j = 0; j < NR; ++j)
#pragma unroll
    for (int p = 0; p < 4; ++p) acc[j][p] = __float2half2_rn(0.0f);
#pragma unroll 1
  for (int g = 0; g < kGroupsPerSplit2; ++g) {
    uint32_t next[kGroupSize];
    uint2 next_s = sraw;
    if (g + 1 < kGroupsPerSplit2) {
      next_s = *reinterpret_cast<const uint2*>(sp + (g + 1) * kHidden);
#pragma unroll
      for (int r = 0; r < kGroupSize; ++r)
        next[r] = __ldg(wp + (g + 1) * (kHidden * 2) + r * 32);
    }
    half2 sc[4];
    expand_scales8(sraw.x, sraw.y, sc);
    uint32_t xr[NR][8];
#pragma unroll
    for (int j = 0; j < NR; ++j) {
      const uint4* ap =
          reinterpret_cast<const uint4*>(&act_s[j][split * 32 + g * kGroupSize]);
      const uint4 lo = ap[0], hi = ap[1];
      xr[j][0] = lo.x; xr[j][1] = lo.y; xr[j][2] = lo.z; xr[j][3] = lo.w;
      xr[j][4] = hi.x; xr[j][5] = hi.y; xr[j][6] = hi.z; xr[j][7] = hi.w;
    }
#pragma unroll
    for (int r = 0; r < kGroupSize; ++r) {
      half2 v[4];
      dequant_fp4x8(wv[r], v);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const half2 w_scaled = __hmul2(sc[p], v[p]);
#pragma unroll
        for (int j = 0; j < NR; ++j)
          acc[j][p] = __hfma2(broadcast_half(xr[j], r), w_scaled, acc[j][p]);
      }
    }
#pragma unroll
    for (int r = 0; r < kGroupSize; ++r) wv[r] = next[r];
    sraw = next_s;
  }
  const int col = gnt * 256 + st * 64 + qit * 8;
#pragma unroll
  for (int j = 0; j < NR; ++j) {
    const float multiplier = global_scales[expert] * kMarlinScaleCompensation *
                             topk_weights[route[j]];
    float vals[8];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      vals[2 * p] = __fmul_rn(__low2float(acc[j][p]), multiplier);
      vals[2 * p + 1] = __fmul_rn(__high2float(acc[j][p]), multiplier);
    }
    float* out = partials + (route[j] * kDownSplitK + split) * kHidden + col;
    *reinterpret_cast<float4*>(out) = make_float4(vals[0], vals[1], vals[2], vals[3]);
    *reinterpret_cast<float4*>(out + 4) =
        make_float4(vals[4], vals[5], vals[6], vals[7]);
  }
}

template <class S, int MINB>
__global__ void __launch_bounds__(S::kDownSplitK * 32, MINB)
down_items_kernel(const float* __restrict__ pre_act,
                  const uint32_t* __restrict__ weight,
                  const uint8_t* __restrict__ scales,
                  const float* __restrict__ global_scales,
                  const ItemPlan* __restrict__ item_table,
                  const float* __restrict__ topk_weights,
                  float* __restrict__ partials) {
  constexpr int kGnts = S::kHidden / 256;
  __shared__ __align__(16) __half act_s[kItemRoutes][S::kIntermediate];
  const int bid = static_cast<int>(blockIdx.x);
  const ItemPlan plan = item_table[bid / kGnts];
  const int gnt = bid % kGnts;
#define MOE_ITEM_DOWN(NR)                                                     \
  down_item_body<S, NR>(pre_act, weight, scales, global_scales, topk_weights, \
                        partials, plan, gnt, act_s)
  switch (plan.count) {
    case 1: MOE_ITEM_DOWN(1); break;
    case 2: MOE_ITEM_DOWN(2); break;
    case 3: MOE_ITEM_DOWN(3); break;
    case 4: MOE_ITEM_DOWN(4); break;
    default: break;
  }
#undef MOE_ITEM_DOWN
}

// Sums a token's route x split products in down_fused_kernel's order
// (route-major, split-minor, from 0.0f); an invalid route adds 0.0f.
template <class S>
__global__ void __launch_bounds__(256)
down_fold_kernel(const float* __restrict__ partials,
                 const int* __restrict__ topk_ids, int batch_size,
                 __half* __restrict__ output) {
  constexpr int kHidden = S::kHidden;
  const int work = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  if (work >= batch_size * kHidden) return;
  const int token = work / kHidden;
  const int col = work - token * kHidden;
  float sum = 0.0f;
#pragma unroll
  for (int tr = 0; tr < S::kTopK; ++tr) {
    const int route = token * S::kTopK + tr;
    const int e = topk_ids[route];
    const bool valid = e >= 0 && e < S::kExperts;
#pragma unroll
    for (int s = 0; s < S::kDownSplitK; ++s)
      sum += valid ? partials[(route * S::kDownSplitK + s) * kHidden + col] : 0.0f;
  }
  output[work] = __float2half_rn(sum);
}

}  // namespace vec

static bool aligned_to(const void* p, uintptr_t a) {
  return (reinterpret_cast<uintptr_t>(p) % a) == 0;
}

template <class S>
void check_weight_shapes(const torch::Tensor& w13, const torch::Tensor& w2,
                         const torch::Tensor& w13_scales,
                         const torch::Tensor& w2_scales) {
  TORCH_CHECK(w13.is_cuda() && w13.scalar_type() == at::kInt && w13.dim() == 3 &&
                  w13.size(1) == S::kHidden / 16 && w13.size(2) == S::kGateUp * 2,
              "w13 must be CUDA int32 Marlin weights [E, ", S::kHidden / 16, ", ",
              S::kGateUp * 2, "]");
  TORCH_CHECK(w2.is_cuda() && w2.scalar_type() == at::kInt && w2.dim() == 3 &&
                  w2.size(0) == w13.size(0) &&
                  w2.size(1) == S::kIntermediate / 16 && w2.size(2) == S::kHidden * 2,
              "w2 must be CUDA int32 Marlin weights [E, ", S::kIntermediate / 16,
              ", ", S::kHidden * 2, "]");
  TORCH_CHECK(w13_scales.is_cuda() && w13_scales.element_size() == 1 &&
                  w13_scales.numel() ==
                      w13.size(0) * (S::kHidden / kGroupSize) * S::kGateUp,
              "w13_scales must be byte-sized CUDA metadata [E, K/16, N]");
  TORCH_CHECK(w2_scales.is_cuda() && w2_scales.element_size() == 1 &&
                  w2_scales.numel() ==
                      w13.size(0) * (S::kIntermediate / kGroupSize) * S::kHidden,
              "w2_scales must be byte-sized CUDA metadata [E, K/16, N]");
}

template <class S>
void decode_legacy_impl(torch::Tensor input, torch::Tensor w13, torch::Tensor w2,
            torch::Tensor w13_scales, torch::Tensor w2_scales,
            torch::Tensor w13_global, torch::Tensor w2_global,
            torch::Tensor topk_ids, torch::Tensor topk_weights,
            torch::Tensor gate_up_partials, torch::Tensor activated,
            torch::Tensor down_partials, torch::Tensor output) {
  constexpr int kHidden = S::kHidden;
  constexpr int kIntermediate = S::kIntermediate;
  constexpr int kGateUp = S::kGateUp;
  const int batch_size = static_cast<int>(input.size(0));
  const int num_routes = batch_size * S::kTopK;
  check_weight_shapes<S>(w13, w2, w13_scales, w2_scales);
  TORCH_CHECK(w13_global.scalar_type() == at::kFloat &&
                  w2_global.scalar_type() == at::kFloat,
              "global scales must be FP32");
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt &&
                  topk_ids.numel() == num_routes,
              "topk_ids must be int32 [M, ", S::kTopK, "]");
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat &&
                  topk_weights.numel() == num_routes,
              "topk_weights must be FP32 [M, ", S::kTopK, "]");
  TORCH_CHECK(gate_up_partials.scalar_type() == at::kFloat &&
                  gate_up_partials.numel() == S::kSplitK * num_routes * kGateUp,
              "gate_up_partials has the wrong shape");
  TORCH_CHECK(activated.scalar_type() == at::kHalf &&
                  activated.numel() == num_routes * kIntermediate,
              "activated has the wrong shape");
  TORCH_CHECK(down_partials.scalar_type() == at::kFloat &&
                  down_partials.numel() ==
                      num_routes * S::kDownSplitK * kHidden,
              "down_partials has the wrong shape");
  TORCH_CHECK(output.scalar_type() == at::kHalf &&
                  output.numel() == batch_size * kHidden,
              "output has the wrong shape");

  const at::cuda::OptionalCUDAGuard guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(input.get_device());
  const int gate_up_work = num_routes * S::kSplitK * (kGateUp / 8);
  const auto gate_kernel = (reinterpret_cast<uintptr_t>(w13_scales.data_ptr()) % 8 == 0)
                               ? gate_up_partial_kernel<S, true>
                               : gate_up_partial_kernel<S, false>;
  gate_kernel<<<(gate_up_work + kThreads - 1) / kThreads, kThreads,
                           0, stream>>>(
      reinterpret_cast<const __half*>(input.data_ptr<at::Half>()),
      reinterpret_cast<const uint32_t*>(w13.data_ptr<int>()),
      reinterpret_cast<const uint8_t*>(w13_scales.data_ptr()),
      topk_ids.data_ptr<int>(), num_routes, gate_up_partials.data_ptr<float>());
  const int activated_work = num_routes * kIntermediate;
  gate_up_reduce_silu_kernel<S><<<
      (activated_work + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      gate_up_partials.data_ptr<float>(), w13_global.data_ptr<float>(),
      topk_ids.data_ptr<int>(), num_routes,
      reinterpret_cast<__half*>(activated.data_ptr<at::Half>()));
  const int down_work = num_routes * S::kDownSplitK * (kHidden / 8);
  const auto down_kernel = (reinterpret_cast<uintptr_t>(w2_scales.data_ptr()) % 8 == 0)
                               ? down_partial_kernel<S, true>
                               : down_partial_kernel<S, false>;
  down_kernel<<<(down_work + kThreads - 1) / kThreads, kThreads, 0,
                        stream>>>(
      reinterpret_cast<const __half*>(activated.data_ptr<at::Half>()),
      reinterpret_cast<const uint32_t*>(w2.data_ptr<int>()),
      reinterpret_cast<const uint8_t*>(w2_scales.data_ptr()),
      w2_global.data_ptr<float>(), topk_ids.data_ptr<int>(),
      topk_weights.data_ptr<float>(), num_routes, down_partials.data_ptr<float>());
  const int output_work = batch_size * kHidden;
  down_reduce_kernel<S><<<(output_work + kThreads - 1) / kThreads, kThreads, 0,
                       stream>>>(down_partials.data_ptr<float>(), batch_size,
                                reinterpret_cast<__half*>(
                                    output.data_ptr<at::Half>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <class S>
void decode_impl(torch::Tensor input, torch::Tensor w13, torch::Tensor w2,
            torch::Tensor w13_scales, torch::Tensor w2_scales,
            torch::Tensor w13_global, torch::Tensor w2_global,
            torch::Tensor topk_ids, torch::Tensor topk_weights,
            torch::Tensor gate_up_partials, torch::Tensor activated,
            torch::Tensor down_partials, torch::Tensor output,
            torch::Tensor item_table) {
  constexpr int kHidden = S::kHidden;
  constexpr int kGateUp = S::kGateUp;
  constexpr int kNTiles = kGateUp / 64;
  constexpr int kGateThreads = S::kSplitK * 8;
  const int batch_size = static_cast<int>(input.size(0));
  const int num_routes = batch_size * S::kTopK;
  const bool legacy_scratch =
      gate_up_partials.numel() == S::kSplitK * num_routes * kGateUp &&
      activated.numel() == num_routes * S::kIntermediate &&
      down_partials.numel() == num_routes * S::kDownSplitK * kHidden;
  const bool vector_ok =
      aligned_to(input.data_ptr(), 16) && aligned_to(w13.data_ptr(), 16) &&
      aligned_to(w2.data_ptr(), 16) && aligned_to(w13_scales.data_ptr(), 16) &&
      aligned_to(w2_scales.data_ptr(), 8) &&
      aligned_to(gate_up_partials.data_ptr(), 16);
  if (!vector_ok) {
    TORCH_CHECK(legacy_scratch,
                "unaligned operands need the legacy scratch buffers");
    decode_legacy_impl<S>(input, w13, w2, w13_scales, w2_scales, w13_global,
                          w2_global, topk_ids, topk_weights, gate_up_partials,
                          activated, down_partials, output);
    return;
  }
  check_weight_shapes<S>(w13, w2, w13_scales, w2_scales);
  TORCH_CHECK(w13_global.scalar_type() == at::kFloat &&
                  w2_global.scalar_type() == at::kFloat,
              "global scales must be FP32");
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt &&
                  topk_ids.numel() == num_routes,
              "topk_ids must be int32 [M, ", S::kTopK, "]");
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat &&
                  topk_weights.numel() == num_routes,
              "topk_weights must be FP32 [M, ", S::kTopK, "]");
  TORCH_CHECK(gate_up_partials.is_cuda() &&
                  gate_up_partials.scalar_type() == at::kFloat &&
                  gate_up_partials.numel() >= num_routes * kGateUp,
              "gate_up_partials needs at least M*top_k*2I FP32 elements");
  TORCH_CHECK(output.scalar_type() == at::kHalf &&
                  output.numel() == batch_size * kHidden,
              "output has the wrong shape");

  const at::cuda::OptionalCUDAGuard guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(input.get_device());
  const auto* x = reinterpret_cast<const __half*>(input.data_ptr<at::Half>());
  const auto* w13p = reinterpret_cast<const uint32_t*>(w13.data_ptr<int>());
  const auto* s13p = reinterpret_cast<const uint8_t*>(w13_scales.data_ptr());
  const auto* w2p = reinterpret_cast<const uint32_t*>(w2.data_ptr<int>());
  const auto* s2p = reinterpret_cast<const uint8_t*>(w2_scales.data_ptr());
  const int* ids = topk_ids.data_ptr<int>();
  float* pre = gate_up_partials.data_ptr<float>();
  auto* out = reinterpret_cast<__half*>(output.data_ptr<at::Half>());

  const float* g2 = w2_global.data_ptr<float>();
  const float* tw = topk_weights.data_ptr<float>();
  if (batch_size > 4) {
    TORCH_CHECK(down_partials.is_cuda() && down_partials.scalar_type() == at::kFloat &&
                    down_partials.numel() >= num_routes * S::kDownSplitK * kHidden &&
                    aligned_to(down_partials.data_ptr(), 16),
                "down_partials needs M*top_k*down_splits*H aligned FP32 elements");
    TORCH_CHECK(item_table.is_cuda() && item_table.scalar_type() == at::kInt &&
                    item_table.numel() == 8 * num_routes &&
                    aligned_to(item_table.data_ptr(), 16),
                "item_table must hold 8 int32 per route");
    float* dp = down_partials.data_ptr<float>();
    auto* items = reinterpret_cast<vec::ItemPlan*>(item_table.data_ptr<int>());
    vec::gate_up_items_kernel<S, S::kGateMinBlocksItems>
        <<<num_routes * kNTiles, kGateThreads, 0, stream>>>(
            x, w13p, s13p, w13_global.data_ptr<float>(), ids, num_routes, pre,
            items);
    vec::down_items_kernel<S, 4>
        <<<num_routes * (kHidden / 256), S::kDownSplitK * 32, 0, stream>>>(
            pre, w2p, s2p, g2, items, tw, dp);
    vec::down_fold_kernel<S><<<(batch_size * kHidden + 255) / 256, 256, 0, stream>>>(
        dp, ids, batch_size, out);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  vec::gate_up_fused_kernel<S, S::kGateMinBlocks>
      <<<num_routes * kNTiles, kGateThreads, 0, stream>>>(
          x, w13p, s13p, w13_global.data_ptr<float>(), ids, num_routes, pre);
  // Down: CTA = (token, column tile) x all top-k routes x splits. Tile-major
  // order keeps every token's CTA for one tile resident together.
#define MOE_VEC_LAUNCH_DOWN(C, QWD, NS, MB)                                  \
  vec::down_fused_kernel<S, C, QWD, NS, MB>                                  \
      <<<batch_size * (kHidden / C), S::kRouteSplits * (C / 8) / QWD, 0,     \
         stream>>>(pre, w2p, s2p, g2, ids, tw, batch_size, out)
  // Tile shapes per row count were picked by measurement on V100 (cold
  // weights): wider tiles keep each warp's loads inside fewer DRAM rows;
  // narrow tiles keep small batches spread over all 80 SMs.
  if constexpr (std::is_same_v<S, Qwen38>) {
    if (batch_size <= 2 || batch_size == 4) {
      MOE_VEC_LAUNCH_DOWN(64, 1, 1, 2);   // 40*M CTAs x 400 threads
    } else {
      MOE_VEC_LAUNCH_DOWN(128, 2, 2, 2);  // 60 CTAs x 400 threads
    }
  } else {
    MOE_VEC_LAUNCH_DOWN(64, 1, 1, 2);   // 32*M CTAs x 256 threads
  }
#undef MOE_VEC_LAUNCH_DOWN
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// The hidden size selects the shape set; the weight checks then require the
// matching Marlin packs.
#define MOE_DISPATCH_SHAPE(FN, ...)                                            \
  do {                                                                         \
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kHalf &&         \
                    input.dim() == 2 && input.size(0) >= 1 &&                  \
                    input.size(0) <= vec::kMaxRows,                            \
                "input must be CUDA FP16 [M, H], 1 <= M <= 16");               \
    if (input.size(1) == Qwen38::kHidden) {                                    \
      FN<Qwen38>(__VA_ARGS__);                                                 \
    } else if (input.size(1) == Qwen4::kHidden) {                              \
      FN<Qwen4>(__VA_ARGS__);                                                  \
    } else {                                                                   \
      TORCH_CHECK(false, "hidden size must be 2560 (Qwen3.8) or 2048 (Qwen4)"); \
    }                                                                          \
  } while (0)

void decode_legacy(torch::Tensor input, torch::Tensor w13, torch::Tensor w2,
            torch::Tensor w13_scales, torch::Tensor w2_scales,
            torch::Tensor w13_global, torch::Tensor w2_global,
            torch::Tensor topk_ids, torch::Tensor topk_weights,
            torch::Tensor gate_up_partials, torch::Tensor activated,
            torch::Tensor down_partials, torch::Tensor output) {
  MOE_DISPATCH_SHAPE(decode_legacy_impl, input, w13, w2, w13_scales, w2_scales,
                     w13_global, w2_global, topk_ids, topk_weights,
                     gate_up_partials, activated, down_partials, output);
}

void decode(torch::Tensor input, torch::Tensor w13, torch::Tensor w2,
            torch::Tensor w13_scales, torch::Tensor w2_scales,
            torch::Tensor w13_global, torch::Tensor w2_global,
            torch::Tensor topk_ids, torch::Tensor topk_weights,
            torch::Tensor gate_up_partials, torch::Tensor activated,
            torch::Tensor down_partials, torch::Tensor output,
            torch::Tensor item_table) {
  MOE_DISPATCH_SHAPE(decode_impl, input, w13, w2, w13_scales, w2_scales,
                     w13_global, w2_global, topk_ids, topk_weights,
                     gate_up_partials, activated, down_partials, output,
                     item_table);
}
#undef MOE_DISPATCH_SHAPE

void topk10_softmax(torch::Tensor logits, torch::Tensor topk_weights,
                    torch::Tensor topk_ids) {
  TORCH_CHECK(logits.is_cuda() && logits.is_contiguous() && logits.dim() == 2 &&
                  logits.size(0) >= 1 && logits.size(0) <= 4 &&
                  logits.size(1) == kExperts,
              "logits must be contiguous CUDA [M, 512], 1 <= M <= 4");
  const int batch_size = static_cast<int>(logits.size(0));
  TORCH_CHECK(logits.scalar_type() == at::kHalf ||
                  logits.scalar_type() == at::kFloat,
              "logits must be FP16 or FP32");
  TORCH_CHECK(topk_weights.is_cuda() &&
                  topk_weights.scalar_type() == at::kFloat &&
                  topk_weights.numel() == batch_size * kTopK,
              "topk_weights must be CUDA FP32 [M, 10]");
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.scalar_type() == at::kInt &&
                  topk_ids.numel() == batch_size * kTopK,
              "topk_ids must be CUDA int32 [M, 10]");
  const at::cuda::OptionalCUDAGuard guard(device_of(logits));
  const cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(logits.get_device());
  if (logits.scalar_type() == at::kHalf) {
    topk10_radix_half<<<batch_size, 128, 0, stream>>>(
        reinterpret_cast<const __half*>(logits.data_ptr<at::Half>()),
        topk_weights.data_ptr<float>(), topk_ids.data_ptr<int>());
  } else {
    topk10_softmax_kernel<<<batch_size, 256, 0, stream>>>(
        logits.data_ptr<float>(), topk_weights.data_ptr<float>(),
        topk_ids.data_ptr<int>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace sm70_nvfp4_moe

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("decode", &sm70_nvfp4_moe::decode,
        "Qwen3.8 small-batch SM70 NVFP4 MoE decode");
  m.def("decode_legacy", &sm70_nvfp4_moe::decode_legacy,
        "Legacy four-launch decode");
  m.def("topk10_softmax", &sm70_nvfp4_moe::topk10_softmax,
        "Qwen3.8 small-batch SM70 top-k softmax");
}
