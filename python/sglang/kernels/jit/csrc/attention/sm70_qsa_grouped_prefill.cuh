// SPDX-License-Identifier: Apache-2.0
// QSA sparse chunk-prefill on Volta (SM70) for 4 query heads per KV head, head dim 256
// and an fp16 KV pool [slots, 1, 256] (Qwen4-35B-A3B at TP 4). One request per call.
//
// Contract (same as qsa_prefill_kernel in sm70_longctx_decode.cu): query row i sits
// at position pos = seq_len - rows + i and sees visible = min(seq_len, pos + 1)
// tokens. It attends to entries [0, row_topk) of its index row, row_topk =
// min(topk, max(0, visible)); an entry e counts when 0 <= e < visible and
// req_to_token[req, e] >= 0. A row with no counted entry outputs zeros.
//
// Work split: one CTA per group of up to 16 query rows with the same position / 16.
// A group never crosses a request, and its result does not depend on where the
// chunk starts as long as the chunk boundary is a multiple of 16 positions; a
// boundary inside a group splits it between two calls, each with a smaller union,
// so those rows can differ in the last bits.
// The group runs one flash-attention pass over the union of its counted entries,
// in ascending position order, 32 keys per tile. Its 64 MMA rows are the 16 queries
// x 4 heads; a 16-bit mask per key says which queries selected it. Scores, the
// online softmax and the output are fp32; P is rounded to fp16 once and that same
// value feeds the row sum and the P*V product.
//
// The union is built window by window (kWindow positions, aligned to absolute
// positions) with a bitmask per position, so its size has no limit and its order
// does not depend on scheduling. It needs each index row's counted entries in
// strictly ascending order (what ordered top-k plus expansion produces). A group
// with a row out of order or a repeated entry instead runs every query's own entries
// in row order, one query after another (the per-query semantics, repeats included),
// 1.5-1.7x slower than the per-query kernel.
//
// Differences from the per-query kernel besides the summation order: it sums the
// row's P in fp32 before rounding and multiplies V by the rounded value
// (sm70_longctx_decode.cu, probs / loc_sum in qsa_prefill_kernel); here both use
// the rounded P. It skips V rows whose P is 0; here a key enters the P*V product of
// all 16 rows with P = 0 for the rows that did not select it, where an infinite V
// would turn 0 * Inf into NaN. So each launch is two passes: the first flags every
// group with a non-finite output, the second runs only the flagged groups again
// with +-Inf in V read as +-65504. Finite V keeps its bits, the rows that did not
// select an infinite V come out as without it, and a row that did gets a large
// finite value where the per-query kernel gives Inf. A NaN in a selected V row still
// reaches the other rows of its group. Clamping V in the first pass instead costs
// 2-3% on every input; the second pass costs one launch of CTAs that exit at once.
//
// Two warp teams share each tile loop step. Warps 0-7 (score team) hold the scores
// of tile t: each computes 16 rows x 16 keys over all 256 dims from Q and K in
// shared memory, then runs the online softmax for its rows in registers (the two
// warps of a row block swap row maxima and sums through shared memory) and writes
// P(t). Warps 8-15 (output team) hold O, 64 rows x 32 dims each, and add P(t-1) V(t-1)
// in the same step, so score and P*V tensor work overlap. One block barrier per step
// hands P, the rescale factors and K over, and a second barrier (arrive / wait) V.
//
// Tensor cores: mma.m8n8k4 (fp16 in, fp32 accumulate). Each quad pair (QP) of a
// warp computes one 8x8 block. Lane l holds A row / B column
// (l & 3) | ((l >> 4) << 2) of its QP with 4 consecutive k (B row-major instead:
// row l & 3, columns 4 * (l >> 4) + 0..3), and accumulator element e at row
// ((l & 1) | ((l >> 4) << 2)) | (e & 2), column (l & 2) | (e & 4) | (e & 1)
// (same layout as gemm/sm70_fixed_order_gemm.cuh).

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cfloat>
#include <cstdint>
#include <cuda_fp16.h>

namespace sglang {

namespace sm70_qsa_grouped_prefill {

constexpr int kDim = 256;
constexpr int kHeads = 4;          // query heads per KV head
constexpr int kGroupQueries = 16;  // query rows per group, by absolute position
constexpr int kRows = kGroupQueries * kHeads;
constexpr int kTileKeys = 32;
constexpr int kWarps = 16;
constexpr int kThreads = kWarps * 32;
constexpr int kTeamWarps = kWarps / 2;
constexpr int kTeamThreads = kTeamWarps * 32;
constexpr int kOutDims = kDim / kTeamWarps;  // output dims per output-team warp
constexpr int kWindow = 1024;                // positions per union window
constexpr int kRing = 2048;                  // pending keys (slot + query mask)
constexpr int kNone = 0x7fffffff;
constexpr float kMaskedScore = -1.0e30f;  // finite, as in the per-query kernel

// Named barriers: 0 is the whole block. 1 is the score team's own; on 2 the score
// team signals (arrive, no wait) that V of the previous tile is stored and the output
// team waits for it.
constexpr int kScoreBarrier = 1;
constexpr int kVReadyBarrier = 2;

// Shared-memory row strides in halves. Q and K rows: 130 words, so the 16 rows a
// fragment load touches at one k offset hit distinct bank pairs (8-byte accesses).
constexpr int kQStride = kDim + 4;
constexpr int kKStride = kDim + 4;
// V rows (key-major, read as the row-major B operand): 136 words, so the 4 keys of
// one k-step land on distinct 8-bank groups; 16-byte aligned for the stores.
constexpr int kVStride = kDim + 16;
// P rows: 18 words, conflict-free for the A operand reads.
constexpr int kPStride = kTileKeys + 4;

static_assert(kRows == 64 && kThreads == 512, "the warp roles below assume 16 warps x 64 rows");
static_assert(kTeamWarps == (kRows / 16) * (kTileKeys / 16), "score team: one warp per 16 rows x 16 keys");
static_assert(kOutDims == 32, "output team: 64 rows x 32 dims per warp");
static_assert(kTileKeys % kTeamWarps == 0 && kDim == 8 * 32, "staging: 4 key rows per warp");
static_assert(kWindow / 2 == kThreads, "one window mask word per thread");
static_assert(kRing >= kWindow + 3 * kTileKeys, "a window must fit beside the live tiles");
static_assert((kRing & (kRing - 1)) == 0, "ring index wraps with a mask");

struct Smem {
  half qs[kRows * kQStride];
  half ks[kTileKeys * kKStride];
  half vs[kTileKeys * kVStride];
  half ps[2][kRows * kPStride];  // P of tiles t (written) and t - 1 (read)
  float alpha[2][kRows];         // rescale factor of each row for those tiles
  float xmax[2][kRows];          // per key half: row maxima of the tile
  float xsum[2][kRows];          // per key half: row sums of the rounded P
  float lsum[kRows];
  int32_t ring_slot[kRing];
  alignas(16) uint16_t ring_mask[kRing];
  uint32_t wmask[kWindow / 2];  // two 16-bit query masks per word
  int32_t scan[kWarps];
  int32_t cursor[kGroupQueries];
  int32_t next[kGroupQueries];  // next counted entry of the row, kNone when done
  int32_t produced;
  int32_t exhausted;
  int32_t direct;
  int32_t direct_query;
  int32_t direct_cursor;
};

struct Params {
  const half* q;  // [rows, 4, 256]
  const half* k_cache;
  const half* v_cache;
  int64_t kv_stride;  // elements between slots
  const int32_t* req_to_token;
  int64_t req_stride;
  const int32_t* req_indices;
  const int32_t* indices;  // [rows, topk]
  const int32_t* seq_lens;
  half* out;       // [rows, 4, 256]
  int32_t* flags;  // [groups]: the first pass writes 1 for a non-finite output
  int32_t rows;
  int32_t topk;
  float scale_log2;
};

// Whole-block barrier. The two teams reach it from different code, so it is the
// non-aligned form (bar.sync, the aligned form, requires every thread of the block
// to execute the same instruction).
SGL_DEVICE void cta_sync() {
  asm volatile("barrier.sync 0;\n" ::: "memory");
}

SGL_DEVICE void team_sync(int id) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "n"(kTeamThreads) : "memory");
}

// The hand-over barrier between the teams, non-aligned for the same reason.
SGL_DEVICE void handoff_arrive(int id) {
  asm volatile("barrier.arrive %0, %1;\n" ::"r"(id), "n"(kThreads) : "memory");
}

SGL_DEVICE void handoff_wait(int id) {
  asm volatile("barrier.sync %0, %1;\n" ::"r"(id), "n"(kThreads) : "memory");
}

SGL_DEVICE void mma884(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Same with B row-major: lane l holds B row (l & 3), columns 4 * (l >> 4) + 0..3.
SGL_DEVICE void mma884_rr(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Read-only global loads kept as asm statements so they stay where they are written
// (issued early, consumed a phase later).
SGL_DEVICE uint4 ldg_nc_v4(const void* ptr) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
  return r;
}

SGL_DEVICE uint2 ldg_nc_v2(const void* ptr) {
  uint2 r;
  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(ptr));
  return r;
}

// Two fp16 values with +-Inf replaced by +-65504 (the largest finite magnitude);
// finite values and NaN keep their bits. Integer lane arithmetic: a lane is
// infinite when its bits without the sign are 0x7c00, and subtracting 1 from
// 0x7c00 / 0xfc00 gives 0x7bff / 0xfbff without a borrow into the other lane.
SGL_DEVICE uint32_t clamp_inf_half2(uint32_t w) {
  const uint32_t z = (w & 0x7fff7fffu) ^ 0x7c007c00u;              // lane 0 iff infinite
  const uint32_t nonzero = ((z + 0x7fff7fffu) | z) & 0x80008000u;  // lane top bit iff z != 0
  return w - ((~nonzero & 0x80008000u) >> 15);
}

SGL_DEVICE int floor_div16(int x) {
  return x >= 0 ? x / kGroupQueries : -((-x + kGroupQueries - 1) / kGroupQueries);
}

struct Group {
  int base;       // position of query slot 0 (16 * group id)
  int pos_begin;  // first position of this call in the group
  int pos_end;
  int first_pos;  // position of q row 0
  int seq_len;
  int req;
};

SGL_DEVICE bool present(const Group& g, int qi) {
  const int pos = g.base + qi;
  return pos >= g.pos_begin && pos < g.pos_end;
}

SGL_DEVICE int visible_of(const Group& g, int qi) {
  return min(g.seq_len, g.base + qi + 1);
}

SGL_DEVICE int row_topk_of(const Params& p, const Group& g, int qi) {
  return min(p.topk, max(0, visible_of(g, qi)));
}

SGL_DEVICE const int32_t* index_row(const Params& p, const Group& g, int qi) {
  return p.indices + static_cast<int64_t>(g.base + qi - g.first_pos) * p.topk;
}

SGL_DEVICE int32_t slot_of(const Params& p, const Group& g, int pos) {
  return p.req_to_token[static_cast<int64_t>(g.req) * p.req_stride + pos];
}

// Warp q checks that the counted entries of row q are strictly ascending and finds
// the first one. Returns false (warp-uniform) on a repeat or a descent.
SGL_DEVICE bool scan_row(const Params& p, const Group& g, int qi, int lane, int& first_idx, int& first_val) {
  const int32_t* row = index_row(p, g, qi);
  const int vis = visible_of(g, qi);
  const int rtk = row_topk_of(p, g, qi);
  constexpr int kBatch = 8;
  int run_max = -1;
  bool ok = true;
  first_idx = rtk;
  first_val = kNone;
  for (int base = 0; base < rtk; base += kBatch * 32) {
    int vals[kBatch];
#pragma unroll
    for (int i = 0; i < kBatch; ++i) {
      const int idx = base + i * 32 + lane;
      vals[i] = idx < rtk ? __ldg(row + idx) : -1;
    }
#pragma unroll
    for (int i = 0; i < kBatch; ++i) {
      const int idx = base + i * 32 + lane;
      const bool valid = idx < rtk && vals[i] >= 0 && vals[i] < vis;
      int incl = valid ? vals[i] : -1;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, off);
        if (lane >= off) incl = max(incl, t);
      }
      int excl = __shfl_up_sync(0xffffffffu, incl, 1);
      excl = max(lane == 0 ? -1 : excl, run_max);
      if (valid && vals[i] <= excl) ok = false;
      run_max = max(run_max, __shfl_sync(0xffffffffu, incl, 31));
      const uint32_t found = __ballot_sync(0xffffffffu, valid);
      if (first_val == kNone && found != 0) {
        const int f = __ffs(found) - 1;
        first_val = __shfl_sync(0xffffffffu, vals[i], f);
        first_idx = base + i * 32 + f;
      }
    }
  }
  return __all_sync(0xffffffffu, ok);
}

// Block-wide exclusive scan of one count per thread; all threads get the total.
SGL_DEVICE int block_exclusive_scan(Smem& s, int value, int lane, int warp, int& total) {
  int incl = value;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, incl, off);
    if (lane >= off) incl += t;
  }
  if (lane == 31) s.scan[warp] = incl;
  cta_sync();
  int before = 0;
  total = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    const int c = s.scan[w];
    before += w < warp ? c : 0;
    total += c;
  }
  return before + incl - value;
}

// Union mode: append the counted entries of the next non-empty window, ascending.
__device__ __noinline__ void produce_window(Smem& s, const Params& p, const Group& g, int tid, int lane, int warp) {
  int ws_min = kNone;
#pragma unroll
  for (int q = 0; q < kGroupQueries; ++q)
    ws_min = min(ws_min, s.next[q]);
  if (ws_min == kNone) {
    cta_sync();
    if (tid == 0) s.exhausted = 1;
    cta_sync();
    return;
  }
  const int ws = ws_min - ws_min % kWindow;
  const int we = ws + kWindow;
  s.wmask[tid] = 0u;
  cta_sync();
  {
    const int qi = warp;  // one warp per query slot
    const int nxt0 = s.next[qi];
    if (nxt0 < we) {
      const int32_t* row = index_row(p, g, qi);
      const int vis = visible_of(g, qi);
      const int rtk = row_topk_of(p, g, qi);
      const uint32_t bit = 1u << qi;
      int cur = s.cursor[qi];
      int nxt = kNone;
      bool done = false;
      // Entries are read 8 x 32 at a time (independent loads), then walked in order up
      // to the first counted entry at or past the window end.
      constexpr int kBatch = 8;
      while (!done && cur < rtk) {
        int vals[kBatch];
#pragma unroll
        for (int i = 0; i < kBatch; ++i) {
          const int idx = cur + i * 32 + lane;
          vals[i] = idx < rtk ? __ldg(row + idx) : -1;
        }
        int next_cur = min(cur + kBatch * 32, rtk);
#pragma unroll
        for (int i = 0; i < kBatch; ++i) {
          if (!done) {
            const int idx = cur + i * 32 + lane;
            const int e = vals[i];
            const bool valid = idx < rtk && e >= 0 && e < vis;
            if (valid && e < we) {
              const int off = e - ws;
              atomicOr(&s.wmask[off >> 1], bit << ((off & 1) << 4));
            }
            const uint32_t beyond = __ballot_sync(0xffffffffu, valid && e >= we);
            if (beyond != 0) {
              const int f = __ffs(beyond) - 1;
              nxt = __shfl_sync(0xffffffffu, e, f);
              next_cur = cur + i * 32 + f;
              done = true;
            }
          }
        }
        cur = next_cur;
      }
      __syncwarp();  // every lane has read cursor and next
      if (lane == 0) {
        s.cursor[qi] = cur;
        s.next[qi] = nxt;
      }
    }
  }
  cta_sync();
  const uint32_t word = s.wmask[tid];
  const uint32_t m0 = word & 0xffffu;
  const uint32_t m1 = word >> 16;
  const int pos0 = ws + 2 * tid;
  const int32_t s0 = m0 ? slot_of(p, g, pos0) : -1;
  const int32_t s1 = m1 ? slot_of(p, g, pos0 + 1) : -1;
  const int c0 = (m0 != 0u && s0 >= 0) ? 1 : 0;
  const int c1 = (m1 != 0u && s1 >= 0) ? 1 : 0;
  int total;
  const int off = block_exclusive_scan(s, c0 + c1, lane, warp, total);
  const int produced = s.produced;
  if (c0) {
    const int at = (produced + off) & (kRing - 1);
    s.ring_slot[at] = s0;
    s.ring_mask[at] = static_cast<uint16_t>(m0);
  }
  if (c1) {
    const int at = (produced + off + c0) & (kRing - 1);
    s.ring_slot[at] = s1;
    s.ring_mask[at] = static_cast<uint16_t>(m1);
  }
  cta_sync();
  if (tid == 0) s.produced = produced + total;
  cta_sync();
}

// Fallback: every query's counted entries in row order, query after query.
__device__ __noinline__ void produce_direct(Smem& s, const Params& p, const Group& g, int tid, int lane, int warp) {
  cta_sync();  // every thread has read produced and exhausted in fill()
  if (warp == 0) {
    int qi = s.direct_query;
    int cur = s.direct_cursor;
    int appended = 0;
    const int produced = s.produced;
    while (qi < kGroupQueries && appended <= kWindow - 32) {
      const bool live = present(g, qi);
      const int rtk = live ? row_topk_of(p, g, qi) : 0;
      if (cur >= rtk) {
        ++qi;
        cur = 0;
        continue;
      }
      const int32_t* row = index_row(p, g, qi);
      const int vis = visible_of(g, qi);
      const int idx = cur + lane;
      const int e = idx < rtk ? __ldg(row + idx) : -1;
      const bool valid = idx < rtk && e >= 0 && e < vis;
      const int32_t slot = valid ? slot_of(p, g, e) : -1;
      const bool keep = valid && slot >= 0;
      const uint32_t kept = __ballot_sync(0xffffffffu, keep);
      if (keep) {
        const int at = (produced + appended + __popc(kept & ((1u << lane) - 1u))) & (kRing - 1);
        s.ring_slot[at] = slot;
        s.ring_mask[at] = static_cast<uint16_t>(1u << qi);
      }
      appended += __popc(kept);
      cur += 32;
    }
    __syncwarp();  // every lane has read the cursor
    if (lane == 0) {
      s.direct_query = qi;
      s.direct_cursor = cur;
      s.produced = produced + appended;
      s.exhausted = qi >= kGroupQueries ? 1 : 0;
    }
  }
  cta_sync();
}

// Slot of union entry idx, -1 past the produced end or for a dropped slot.
SGL_DEVICE int32_t ring_slot_at(const Smem& s, int idx, int produced) {
  return idx < produced ? s.ring_slot[idx & (kRing - 1)] : -1;
}

// Produce union entries until `need` exist or the union is exhausted. Called by all
// threads at the same point of both teams' loops; the decision is block-uniform.
SGL_DEVICE void fill(Smem& s, const Params& p, const Group& g, bool direct, int need, int tid, int lane, int warp) {
  while (s.exhausted == 0 && s.produced < need) {
    if (direct) {
      produce_direct(s, p, g, tid, lane, warp);
    } else {
      produce_window(s, p, g, tid, lane, warp);
    }
  }
}

// Score team: warp w computes rows 16 (w & 3) .. +15 and keys 16 (w >> 2) .. +15 of
// each tile and keeps the running max and sum of its two accumulator rows.
SGL_DEVICE void score_team(Smem& s, const Params& p, const Group& g, bool direct, int tid, int lane, int warp) {
  const int qp = (lane >> 2) & 3;
  const int r8 = (lane & 3) | ((lane >> 4) << 2);
  const int rg = warp & 3;
  const int kh = warp >> 2;
  const half* qa = s.qs + (16 * rg + 8 * (qp & 1) + r8) * kQStride;
  const half* kb = s.ks + (16 * kh + 8 * (qp >> 1) + r8) * kKStride;
  // This lane's accumulator rows r0 and r0 + 2 (one query) and keys c0 + {0, 1, 4, 5}.
  const int r0 = 16 * rg + 8 * (qp & 1) + ((lane & 1) | ((lane >> 4) << 2));
  const int c0 = 16 * kh + 8 * (qp >> 1) + (lane & 2);
  const int query = r0 >> 2;
  // Lanes with bits 1 and 3 clear hold every row of the warp once.
  const bool row_writer = (lane & 0xa) == 0;
  float m_run[2] = {kMaskedScore, kMaskedScore};
  float l_run[2] = {0.f, 0.f};

  // K staging: warp w moves key rows w, w + 8, w + 16, w + 24; lane = two 8-byte
  // pieces (bytes 8 lane and 256 + 8 lane of the row).
  uint2 kst[4][2];
  auto load_k = [&](int tile, int produced) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const int32_t slot = ring_slot_at(s, tile * kTileKeys + warp + 8 * h, produced);
      const half* src = p.k_cache + static_cast<int64_t>(max(slot, 0)) * p.kv_stride + 4 * lane;
      kst[h][0] = ldg_nc_v2(src);
      kst[h][1] = ldg_nc_v2(src + 128);
    }
  };
  // V staging, same rows: loaded in step t, stored at the start of step t + 1 (the
  // output team reads V(t - 1) during step t).
  uint4 vst[4];
  auto load_v = [&](int tile, int produced) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const int32_t slot = ring_slot_at(s, tile * kTileKeys + warp + 8 * h, produced);
      vst[h] = ldg_nc_v4(
          reinterpret_cast<const uint4*>(p.v_cache + static_cast<int64_t>(max(slot, 0)) * p.kv_stride) + lane);
    }
  };
  auto store_v = [&](int tile, int produced) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      // Zeros for a missing key, so that P = 0 times its V stays 0.
      const bool keep = ring_slot_at(s, tile * kTileKeys + warp + 8 * h, produced) >= 0;
      *reinterpret_cast<uint4*>(s.vs + (warp + 8 * h) * kVStride + 8 * lane) =
          keep ? vst[h] : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto store_k = [&](int tile, int produced) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      // A missing key read slot 0; store zeros instead (looked up again here so no
      // flag stays live while the load is in flight).
      const bool keep = ring_slot_at(s, tile * kTileKeys + warp + 8 * h, produced) >= 0;
      uint2* dst = reinterpret_cast<uint2*>(s.ks + (warp + 8 * h) * kKStride + 4 * lane);
      dst[0] = keep ? kst[h][0] : make_uint2(0u, 0u);
      dst[32] = keep ? kst[h][1] : make_uint2(0u, 0u);
    }
  };

  for (int t = 0;; ++t) {
    fill(s, p, g, direct, (t + 2) * kTileKeys, tid, lane, warp);
    const int produced = s.produced;
    if (t > 0 && (t - 1) * kTileKeys >= produced) break;
    if (t > 0) {
      // The output team finished P*V(t - 2) before the last block barrier.
      store_v(t - 1, produced);
      handoff_arrive(kVReadyBarrier);
    }
    if (t * kTileKeys < produced) {
      const bool has_next = (t + 1) * kTileKeys < produced;
      if (has_next) load_k(t + 1, produced);
      load_v(t, produced);

      // S = Q K^T over 256 dims, even and odd k-steps in two accumulators.
      float acc0[8], acc1[8];
#pragma unroll
      for (int e = 0; e < 8; ++e)
        acc0[e] = acc1[e] = 0.f;
#pragma unroll
      for (int k = 0; k < kDim / 4; k += 2) {
        const uint2 a0 = *reinterpret_cast<const uint2*>(qa + 4 * k);
        const uint2 b0 = *reinterpret_cast<const uint2*>(kb + 4 * k);
        const uint2 a1 = *reinterpret_cast<const uint2*>(qa + 4 * k + 4);
        const uint2 b1 = *reinterpret_cast<const uint2*>(kb + 4 * k + 4);
        mma884(acc0, a0.x, a0.y, b0.x, b0.y);
        mma884(acc1, a1.x, a1.y, b1.x, b1.y);
      }

      // Masks of this lane's keys c0, c0 + 1 and c0 + 4, c0 + 5 (all one query).
      const int idx0 = t * kTileKeys + c0;
      const uint32_t mlo = *reinterpret_cast<const uint32_t*>(s.ring_mask + (idx0 & (kRing - 1)));
      const uint32_t mhi = *reinterpret_cast<const uint32_t*>(s.ring_mask + ((idx0 + 4) & (kRing - 1)));
      float sc[8];
      bool valid[8];
      float pmax[2] = {kMaskedScore, kMaskedScore};
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int dk = (e & 4) | (e & 1);
        const uint32_t m16 = ((e & 4) ? mhi : mlo) >> (16 * (e & 1));
        valid[e] = idx0 + dk < produced && ((m16 >> query) & 1u);
        sc[e] = (acc0[e] + acc1[e]) * p.scale_log2;
        if (valid[e]) pmax[(e >> 1) & 1] = fmaxf(pmax[(e >> 1) & 1], sc[e]);
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        pmax[j] = fmaxf(pmax[j], __shfl_xor_sync(0xffffffffu, pmax[j], 2));
        pmax[j] = fmaxf(pmax[j], __shfl_xor_sync(0xffffffffu, pmax[j], 8));
      }
      if (row_writer) {
        s.xmax[kh][r0] = pmax[0];
        s.xmax[kh][r0 + 2] = pmax[1];
      }
      team_sync(kScoreBarrier);  // also: every score warp is done reading ks
      if (has_next) store_k(t + 1, produced);

      float m_new[2], alpha[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int r = r0 + 2 * j;
        m_new[j] = fmaxf(m_run[j], fmaxf(s.xmax[0][r], s.xmax[1][r]));
        alpha[j] = exp2f(m_run[j] - m_new[j]);
      }
      half* pdst = s.ps[t & 1];
      float psum[2] = {0.f, 0.f};
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int j = (e >> 1) & 1;
        const __half2 pr = __floats2half2_rn(
            valid[e] ? exp2f(sc[e] - m_new[j]) : 0.f, valid[e + 1] ? exp2f(sc[e + 1] - m_new[j]) : 0.f);
        psum[j] += __low2float(pr);
        psum[j] += __high2float(pr);
        *reinterpret_cast<__half2*>(pdst + (r0 + 2 * j) * kPStride + c0 + (e & 4)) = pr;
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        psum[j] += __shfl_xor_sync(0xffffffffu, psum[j], 2);
        psum[j] += __shfl_xor_sync(0xffffffffu, psum[j], 8);
      }
      if (row_writer) {
        s.xsum[kh][r0] = psum[0];
        s.xsum[kh][r0 + 2] = psum[1];
        if (kh == 0) {
          s.alpha[t & 1][r0] = alpha[0];
          s.alpha[t & 1][r0 + 2] = alpha[1];
        }
      }
      team_sync(kScoreBarrier);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int r = r0 + 2 * j;
        l_run[j] = l_run[j] * alpha[j] + (s.xsum[0][r] + s.xsum[1][r]);
        m_run[j] = m_new[j];
      }
    }
    cta_sync();
  }
  if (row_writer && kh == 0) {
    s.lsum[r0] = l_run[0];
    s.lsum[r0 + 2] = l_run[1];
  }
  cta_sync();
}

// Output team: warp w owns output dims 32 (w - 8) .. +31 of all 64 rows and adds
// P(t - 1) V(t - 1) while the score team works on tile t. With kClampV it reads
// +-Inf in V as +-65504. Returns whether this lane wrote a non-finite output.
template <bool kClampV>
SGL_DEVICE bool output_team(Smem& s, const Params& p, const Group& g, bool direct, int tid, int lane, int warp) {
  const int qp = (lane >> 2) & 3;
  const int r8 = (lane & 3) | ((lane >> 4) << 2);
  const int acc_row = (lane & 1) | ((lane >> 4) << 2);
  const int wo = warp - kTeamWarps;
  // B = V row-major: lane holds key 4k + (lane & 3), dims 4 * (lane >> 4) + 0..3 of its block.
  const half* vb = s.vs + (lane & 3) * kVStride + kOutDims * wo + 8 * (qp >> 1) + 4 * (lane >> 4);
  float o[4][2][8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int e = 0; e < 8; ++e)
        o[i][j][e] = 0.f;
    }
  }

  for (int t = 0;; ++t) {
    fill(s, p, g, direct, (t + 2) * kTileKeys, tid, lane, warp);
    const int produced = s.produced;
    if (t > 0 && (t - 1) * kTileKeys >= produced) break;
    if (t > 0) {
      handoff_wait(kVReadyBarrier);  // V(t - 1) is in vs
      const int pb = (t - 1) & 1;
      const half* ps = s.ps[pb];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float a_lo = s.alpha[pb][16 * i + 8 * (qp & 1) + acc_row];
        const float a_hi = s.alpha[pb][16 * i + 8 * (qp & 1) + (acc_row | 2)];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
          for (int e = 0; e < 8; ++e)
            o[i][j][e] *= (e & 2) ? a_hi : a_lo;
        }
      }
#pragma unroll
      for (int k = 0; k < kTileKeys / 4; ++k) {
        uint2 b0 = *reinterpret_cast<const uint2*>(vb + 4 * k * kVStride);
        uint2 b1 = *reinterpret_cast<const uint2*>(vb + 4 * k * kVStride + 16);
        if constexpr (kClampV) {
          b0.x = clamp_inf_half2(b0.x);
          b0.y = clamp_inf_half2(b0.y);
          b1.x = clamp_inf_half2(b1.x);
          b1.y = clamp_inf_half2(b1.y);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint2 a = *reinterpret_cast<const uint2*>(ps + (16 * i + 8 * (qp & 1) + r8) * kPStride + 4 * k);
          mma884_rr(o[i][0], a.x, a.y, b0.x, b0.y);
          mma884_rr(o[i][1], a.x, a.y, b1.x, b1.y);
        }
      }
    }
    cta_sync();
  }
  cta_sync();  // lsum written by the score team

  bool nonfinite = false;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const int row = 16 * i + 8 * (qp & 1) + (acc_row | (e & 2));
      const int qi = row >> 2;
      if (!present(g, qi)) continue;
      const float l = s.lsum[row];
      const float inv_l = l > 0.f ? 1.f / l : 0.f;
      half* dst = p.out + (static_cast<int64_t>(g.base + qi - g.first_pos) * kHeads + (row & 3)) * kDim;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int dim = kOutDims * wo + 16 * j + 8 * (qp >> 1) + ((lane & 2) | (e & 4));
        const float x0 = o[i][j][e] * inv_l;
        const float x1 = o[i][j][e + 1] * inv_l;
        nonfinite |= !(fabsf(x0) <= FLT_MAX) || !(fabsf(x1) <= FLT_MAX);
        *reinterpret_cast<__half2*>(dst + dim) = __floats2half2_rn(x0, x1);
      }
    }
  }
  return nonfinite;
}

// kClampV false: the first pass, every group, writes flags. True: the second pass,
// only the flagged groups, V clamped.
template <bool kClampV>
__global__ void __launch_bounds__(kThreads, 1) grouped_prefill_kernel(const Params p) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  Smem& s = *reinterpret_cast<Smem*>(smem_raw);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  Group g;
  g.seq_len = p.seq_lens[0];
  g.req = p.req_indices[0];
  g.first_pos = g.seq_len - p.rows;
  // Last group first: later positions see more tokens and tend to have larger unions,
  // so the long CTAs start early and the short ones fill the tail.
  g.base = (floor_div16(g.first_pos) + static_cast<int>(gridDim.x - 1 - blockIdx.x)) * kGroupQueries;
  g.pos_begin = max(g.base, g.first_pos);
  g.pos_end = min(g.base + kGroupQueries, g.seq_len);
  if constexpr (kClampV) {
    if (p.flags[blockIdx.x] == 0) return;
  } else if (g.pos_begin >= g.pos_end) {
    if (tid == 0) p.flags[blockIdx.x] = 0;
    return;
  }

  // Q of the group into shared memory, zeros for rows outside this call.
  for (int u = tid; u < kRows * (kDim / 8); u += kThreads) {
    const int row = u / (kDim / 8);
    const int chunk = u % (kDim / 8);
    const int qi = row >> 2;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (present(g, qi)) {
      v = __ldg(
          reinterpret_cast<const uint4*>(
              p.q + (static_cast<int64_t>(g.base + qi - g.first_pos) * kHeads + (row & 3)) * kDim) +
          chunk);
    }
    uint2* dst = reinterpret_cast<uint2*>(s.qs + row * kQStride + 8 * chunk);
    dst[0] = make_uint2(v.x, v.y);
    dst[1] = make_uint2(v.z, v.w);
  }

  // Validate the rows and find their first counted entries.
  {
    const int qi = warp;
    int first_idx = 0, first_val = kNone;
    bool ok = true;
    if (present(g, qi)) ok = scan_row(p, g, qi, lane, first_idx, first_val);
    if (lane == 0) {
      s.cursor[qi] = first_idx;
      s.next[qi] = first_val;
    }
    if (tid == 0) {
      s.produced = 0;
      s.exhausted = 0;
      s.direct = 0;
      s.direct_query = 0;
      s.direct_cursor = 0;
    }
    cta_sync();
    if (lane == 0 && !ok) atomicOr(&s.direct, 1);
    cta_sync();
  }
  const bool direct = s.direct != 0;

  // K(0) here; the score team loads every later K and every V inside its loop.
  fill(s, p, g, direct, 2 * kTileKeys, tid, lane, warp);
  {
    const int produced = s.produced;
    for (int u = tid; u < kTileKeys * (kDim / 8); u += kThreads) {
      const int key = u / (kDim / 8);
      const int chunk = u % (kDim / 8);
      const int32_t slot = ring_slot_at(s, key, produced);
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        v = __ldg(reinterpret_cast<const uint4*>(p.k_cache + static_cast<int64_t>(slot) * p.kv_stride) + chunk);
      }
      uint2* dst = reinterpret_cast<uint2*>(s.ks + key * kKStride + 8 * chunk);
      dst[0] = make_uint2(v.x, v.y);
      dst[1] = make_uint2(v.z, v.w);
    }
  }
  cta_sync();

  bool nonfinite = false;
  if (warp < kTeamWarps) {
    score_team(s, p, g, direct, tid, lane, warp);
  } else {
    nonfinite = output_team<kClampV>(s, p, g, direct, tid, lane, warp);
  }
  if constexpr (!kClampV) {
    const int any = __syncthreads_or(nonfinite);
    if (tid == 0) p.flags[blockIdx.x] = any != 0 ? 1 : 0;
  }
}

}  // namespace sm70_qsa_grouped_prefill

/// \brief QSA chunk-prefill for 4 q heads per KV head, head dim 256, fp16 KV, one request.
struct Sm70QsaGroupedPrefill {
  /// \param q [rows, 4, 256] fp16, contiguous.
  /// \param k_cache, v_cache [pool, 1, 256] fp16, rows 16-byte aligned.
  /// \param req_to_token int32 [requests, max_len], last dim contiguous.
  /// \param req_indices int32 [1]; seq_lens int32 [1].
  /// \param indices int32 [rows, topk] logical positions, contiguous.
  /// \param out [rows, 4, 256] fp16, contiguous.
  /// \param flags int32 scratch, at least ceil(rows / 16) + 1 entries.
  /// \param scale_log2 softmax scale times log2(e).
  static void
  run(tvm::ffi::TensorView q,
      tvm::ffi::TensorView k_cache,
      tvm::ffi::TensorView v_cache,
      tvm::ffi::TensorView req_to_token,
      tvm::ffi::TensorView req_indices,
      tvm::ffi::TensorView indices,
      tvm::ffi::TensorView seq_lens,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView flags,
      double scale_log2) {
    using namespace host;
    namespace k = sm70_qsa_grouped_prefill;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto rows = SymbolicSize{"rows"}, pool = SymbolicSize{"pool"}, kv_stride = SymbolicSize{};
    auto req_stride = SymbolicSize{}, topk = SymbolicSize{"topk"};
    TensorMatcher({rows, k::kHeads, k::kDim})  //
        .with_dtype<fp16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(q)
        .verify(out);
    TensorMatcher({pool, 1, k::kDim})  //
        .with_strides({kv_stride, -1, 1})
        .with_dtype<fp16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(k_cache)
        .verify(v_cache);
    TensorMatcher({-1, -1})  //
        .with_strides({req_stride, 1})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(req_to_token);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(req_indices).verify(seq_lens);
    TensorMatcher({rows, topk}).with_dtype<int32_t>().with_device(device).verify(indices);
    auto num_flags = SymbolicSize{"flags"};
    TensorMatcher({num_flags}).with_dtype<int32_t>().with_device(device).verify(flags);
    const int64_t n = rows.unwrap();
    CHECK_HOST(n <= INT32_MAX / 2) << "too many query rows: " << n;
    CHECK_HOST(topk.unwrap() >= 1 && topk.unwrap() <= INT32_MAX / n) << "topk " << topk.unwrap();
    if (n == 0) return;
    k::Params p;
    p.q = static_cast<const half*>(q.data_ptr());
    p.k_cache = static_cast<const half*>(k_cache.data_ptr());
    p.v_cache = static_cast<const half*>(v_cache.data_ptr());
    p.kv_stride = kv_stride.unwrap();
    p.req_to_token = static_cast<const int32_t*>(req_to_token.data_ptr());
    p.req_stride = req_stride.unwrap();
    p.req_indices = static_cast<const int32_t*>(req_indices.data_ptr());
    p.indices = static_cast<const int32_t*>(indices.data_ptr());
    p.seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr());
    p.out = static_cast<half*>(out.data_ptr());
    p.flags = static_cast<int32_t*>(flags.data_ptr());
    p.rows = static_cast<int32_t>(n);
    p.topk = static_cast<int32_t>(topk.unwrap());
    p.scale_log2 = static_cast<float>(scale_log2);
    // n rows starting anywhere touch at most ceil(n / 16) + 1 groups; extra CTAs exit.
    const auto grid = static_cast<uint32_t>((n + k::kGroupQueries - 1) / k::kGroupQueries + 1);
    CHECK_HOST(num_flags.unwrap() >= static_cast<int64_t>(grid)) << "flags needs " << grid << " entries";
    constexpr std::size_t kSmemBytes = sizeof(k::Smem);
    const DLDevice dev = device.unwrap();
    runtime::set_max_dynamic_smem_per_device<k::grouped_prefill_kernel<false>>(dev.device_id, kSmemBytes);
    runtime::set_max_dynamic_smem_per_device<k::grouped_prefill_kernel<true>>(dev.device_id, kSmemBytes);
    LaunchKernel(grid, k::kThreads, dev, kSmemBytes)(k::grouped_prefill_kernel<false>, p);
    // Groups with a non-finite output again, with infinite V clamped (see the top).
    LaunchKernel(grid, k::kThreads, dev, kSmemBytes)(k::grouped_prefill_kernel<true>, p);
  }
};

}  // namespace sglang
