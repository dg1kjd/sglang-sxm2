"""NVFP4 routed-expert MoE prefill on SM70 (sm70_nvfp4_moe_prefill).

Qwen4-35B-A3B at TP4 (hidden 2048, 256 experts, top-8, I = 128 per rank).
Against an fp64 reference built from the checkpoint-format codes and scales,
and against ``fused_marlin_moe`` (the path it replaces):

- per stage, on the kernels' own intermediates (NaN-poisoned buffers with
  guard rows): each gate_up row and each route's down row against fp64 rounded
  at the same point, within the bound fp32 accumulation allows; padding rows
  and routes with id -1 untouched, routes with id >= E exactly zero; the route
  sum bit for bit the masked fp32 sum of the down rows;
- outputs against fp64 and Marlin within the bound those rounding points
  allow, with this op's and Marlin's error against fp64 side by side, and
  frozen output hashes of both at fixed seeds;
- bit-exact by construction: one nonzero weight per output column (every dot
  product one exact product) over all 14 nonzero codes, both zero codes and
  all 126 finite positive scale bytes at every k position and column; and
  nonzeros per column whose sum depends on the order they are added in (the
  documented order: one mma chain per 32-k stage, the stages added with round
  to nearest in ascending order), for gate_up and down;
- batch invariance: every token's output bit for bit its output alone, at
  M = 2 .. 8192, every tile height, repeated tokens, few experts, experts with
  0 / 1 / 65 routes, ids -1 and >= E;
- determinism over 20 runs on NaN-seeded memory; CUDA graph replay equal to
  eager; a first call inside capture raises; NaN rows stay in their token;
- in a fresh process, calls after the warmup load no new JIT module and
  compile no new Triton variant.

Not registered for GPU CI (V100 worktree only).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(
    est_time=600,
    stage="base-b-kernel-unit",
    runner_config="1-gpu-large",
    disabled="SM70 V100 worktree only; do not register GPU CI",
)

E = 256
H = 2048
I = 128
TOPK = 8
LEVELS = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
TILES = (16, 32, 48, 64)
U32 = 2.0**-23

# sha256 of the fp16 output bytes at fixed seeds (``_frozen_case``), taken on
# V100 with torch 2.9.1 on 2026-12-19. Marlin's pins the baseline this op is
# compared against; ours pins the op.
FROZEN = {
    "marlin": {
        16: "7aee1e1bfe5384a97121e0004d5db68d64fd61ea7ccee6608cb85717ea83427e",
        300: "ecb2840f19c9f3f19fdf56ca91fef668b5c0e205e72a907a57545366d18b07b6",
        4096: "8939008885839cdced66cfa63370db178b95c95c62eda4880d2b0fe698845fe2",
    },
    "prefill": {
        16: "f93debb54c745bd7fc3376bbeefbf907ed4e30d1e92a48b6a8f8b358fb17d9ef",
        300: "3e16b761fff337766eae506522cb41eab453c741e1ec4bc89279434283287437",
        4096: "c78fe6b167af41a38ab3ebb8b86487263ad1c190a9d461959f9d8dfb4ac21440",
    },
}


# Run in a fresh process by test_warmup_covers_later_calls: warmup, then calls
# of several sizes, counting JIT module loads and Triton route-sum variants.
_WARMUP_PROBE = r"""
import importlib.util, json, sys
import torch, tvm_ffi
spec = importlib.util.spec_from_file_location("t_prefill", sys.argv[1])
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)
op = t._op()
from sglang.kernels.ops.moe import fused_moe_triton_kernels as fk
gen = torch.Generator(device="cuda")
gen.manual_seed(5)
w13 = t._make_dense(2 * t.I, t.H, gen)
w2 = t._make_dense(t.H, t.I, gen)
loads = []
real_load = tvm_ffi.load_module
def counting_load(path, *a, **k):
    loads.append(str(path))
    return real_load(path, *a, **k)
tvm_ffi.load_module = counting_load
def triton_variants():
    caches = getattr(fk._moe_sum_reduce_kernel, "device_caches", None)
    return -1 if caches is None else sum(len(c[0]) for c in caches.values())
w = (w13.packed, w2.packed, w13.scales, w2.scales, w13.gscale, w2.gscale)
op.sm70_nvfp4_moe_prefill_warmup(*w, t.TOPK)
torch.cuda.synchronize()
warm = (len(loads), triton_variants())
for m in [int(v) for v in sys.argv[2].split(",")]:
    x = torch.randn(m, t.H, device="cuda", generator=gen).half()
    perm = torch.argsort(torch.rand(m, t.E, device="cuda", generator=gen), dim=1)
    ids = perm[:, : t.TOPK].int().contiguous()
    wts = torch.rand(m, t.TOPK, device="cuda", generator=gen)
    op.sm70_nvfp4_moe_prefill(x, *w, ids, wts)
torch.cuda.synchronize()
print("PROBE " + json.dumps({"warm_loads": warm[0], "warm_triton": warm[1],
      "later_loads": loads[warm[0]:], "later_triton": triton_variants() - warm[1]}))
"""


def _sm70() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 0)


def _op():
    from sglang.kernels.ops.moe import sm70_nvfp4_moe_prefill

    return sm70_nvfp4_moe_prefill


def _leave_stale_nan() -> None:
    # Volta's L1 shares SRAM with shared memory, so this also seeds shared memory.
    junk = torch.full((64 << 20,), float("nan"), device="cuda")
    junk.sum()
    del junk


def _pack(raw: torch.Tensor, scales: torch.Tensor, gscale: torch.Tensor):
    """Checkpoint-format NVFP4 (``raw`` uint8 [e, n, k/2], low nibble first;
    e4m3 ``scales`` [e, n, k/16]; fp32 ``gscale`` [e]) packed like the SM70
    loader does: Marlin pack, encoded scales, processed global scale.
    (As in test_sm70_hy4_nvfp4_moe.py.)"""
    import sglang.srt.layers.quantization  # noqa: F401  (import order)
    from sglang.srt.hardware_backend.gpu.quantization.gptq_kernels import (
        gptq_marlin_moe_repack,
    )
    from sglang.srt.layers.quantization.marlin_utils import (
        sm70_nvfp4_marlin_process_global_scale,
        sm70_nvfp4_marlin_process_scales,
    )

    e, n, k = raw.shape[0], raw.shape[1], raw.shape[2] * 2
    packed = gptq_marlin_moe_repack(
        raw.view(torch.int32).transpose(1, 2).contiguous(),
        torch.empty((e, 0), dtype=torch.int32, device=raw.device),
        k,
        n,
        4,
    )
    enc, factor = sm70_nvfp4_marlin_process_scales(
        scales.transpose(1, 2).contiguous(), torch.float16
    )
    g = sm70_nvfp4_marlin_process_global_scale(gscale, torch.float16) / factor
    return packed, enc, g


def _codes_to_raw(codes: torch.Tensor) -> torch.Tensor:
    """int codes [e, n, k] -> uint8 [e, n, k/2], low nibble first."""
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)


def _finish(codes, scales, gscale) -> SimpleNamespace:
    packed, enc, g = _pack(_codes_to_raw(codes), scales, gscale)
    return SimpleNamespace(
        packed=packed, scales=enc, gscale=g, codes=codes, raw_scales=scales
    )


def _make_dense(n: int, k: int, gen: torch.Generator) -> SimpleNamespace:
    codes = torch.randint(0, 16, (E, n, k), device="cuda", generator=gen)
    scales = (torch.rand(E, n, k // 16, device="cuda", generator=gen) + 0.5).to(
        torch.float8_e4m3fn
    )
    gscale = torch.rand(E, device="cuda", generator=gen) * 0.01 + 0.005
    return _finish(codes, scales, gscale)


def _make_sparse(n: int, k: int, gen: torch.Generator) -> SimpleNamespace:
    """One nonzero code per output column n at a random k; every finite
    positive scale byte (0x01 .. 0x7E) and every code, zeros included, spread
    over the columns. ``kpos`` and ``val`` (fp64 weight before the processed
    global scale) give the nonzero."""
    kpos = torch.randint(0, k, (E, n), device="cuda", generator=gen)
    code = torch.randint(0, 16, (E, n), device="cuda", generator=gen)
    codes = torch.zeros((E, n, k), dtype=torch.long, device="cuda")
    codes.scatter_(2, kpos.unsqueeze(-1), code.unsqueeze(-1))
    # The other bytes of the group: random too (they multiply zero codes).
    byte = torch.randint(1, 127, (E, n, k // 16), device="cuda", generator=gen)
    scales = byte.to(torch.uint8).view(torch.float8_e4m3fn)
    gscale = torch.rand(E, device="cuda", generator=gen) * 0.01 + 0.005
    w = _finish(codes, scales, gscale)
    levels = torch.tensor(LEVELS, dtype=torch.float64, device="cuda")
    s = scales.double().gather(2, (kpos // 16).unsqueeze(-1)).squeeze(-1)
    w.kpos = kpos
    w.val = levels[code] * s * 2.0**-7
    w.code = code
    w.byte = byte.gather(2, (kpos // 16).unsqueeze(-1)).squeeze(-1)
    return w


# Order designs for the documented sum: per 32-k stage one mma chain from +0
# over its 8 k-steps, the stage results added in fp32 (round to nearest) in
# ascending stage order. Inputs are 2^15 on the first 8 k of every 16-k group
# (k-steps 0, 1, 4, 5 of a stage) and 2^-7 on the last 8 (steps 2, 3, 6, 7);
# every group's scale is 256, so codes +-4 give weights +-8 (products
# B = +-2^18 on a 2^15 input), code 0.5 weight 1 (s = 2^-7 on a 2^-7 input),
# code 1.5 weight 3 (3s). B's ulp is 2^-5. Each column is one of:
# A (stage order): one product per stage: B in stage tB (a multiple of 4),
#   -B in the last stage, s in every other. The s before B sum exactly, B
#   adds exactly, each later s is below half an ulp of the sum and is
#   rounded away, -B cancels: tB * 2^-7.
# B (k-step order in a stage): B, then -B at a later step, s at another step
#   of the same stage. Only sums that are exact or a same-sign absorption far
#   below half an ulp occur, whatever the mma's rounding: s if s comes after
#   -B, else 0.
# C (round to nearest between stages): B, 3s, -B in three stages. B + 3s is
#   0.75 ulp above B and rounds up to B + 2^-5: the result is 2^-5. (One
#   truncating mma chain would give 0.)
ORDER_E = 32
ORDER_BIG = 2.0**15
ORDER_SMALL = 2.0**-7


def _make_order(n: int, k: int, gen: torch.Generator, e: int = ORDER_E) -> SimpleNamespace:
    dev = "cuda"
    stages = k // 32
    cols = (e, n)

    def rint(lo, hi, shape):
        return torch.randint(lo, hi, shape, device=dev, generator=gen)

    def k_big(t):  # a k of a big step of stage t
        return 32 * t + 4 * (rint(0, 2, t.shape) + 4 * rint(0, 2, t.shape)) + rint(0, 4, t.shape)

    def k_small(t):
        return 32 * t + 4 * (2 + rint(0, 2, t.shape) + 4 * rint(0, 2, t.shape)) + rint(0, 4, t.shape)

    kind = rint(0, 3, cols)
    codes = torch.zeros((e, n, k), dtype=torch.long, device=dev)
    result = torch.zeros(cols, dtype=torch.float32, device=dev)
    code_b, code_mb, code_s, code_3s = 6, 14, 1, 3
    # A
    t = torch.arange(stages, device=dev).expand(e, n, stages)
    tb = rint(0, (stages - 2) // 4 + 1, cols) * 4
    role = torch.where(t == tb[..., None], 0, torch.where(t == stages - 1, 2, 1))
    kpos = torch.where(role == 1, k_small(t), k_big(t))
    code = torch.tensor([code_b, code_s, code_mb], device=dev)[role]
    codes.scatter_add_(2, kpos, code * (kind == 0)[..., None])
    result = torch.where(kind == 0, tb.float() * ORDER_SMALL, result)
    # B
    ts = rint(0, stages, cols)
    big = torch.tensor([0, 1, 4, 5], device=dev)
    pick = torch.sort(torch.argsort(torch.rand(e, n, 4, device=dev, generator=gen), dim=2)[..., :2], dim=2).values
    step_b, step_mb = big[pick[..., 0]], big[pick[..., 1]]
    step_s = torch.tensor([2, 3, 6, 7], device=dev)[rint(0, 4, cols)]
    kp = torch.stack([32 * ts + 4 * st + rint(0, 4, cols) for st in (step_b, step_mb, step_s)], dim=2)
    cd = torch.tensor([code_b, code_mb, code_s], device=dev).expand(e, n, 3)
    codes.scatter_add_(2, kp, cd * (kind == 1)[..., None])
    result = torch.where(kind == 1, torch.where(step_s > step_mb, ORDER_SMALL, 0.0), result)
    # C
    tt = torch.sort(torch.argsort(torch.rand(e, n, stages, device=dev, generator=gen), dim=2)[..., :3], dim=2).values
    kp = torch.stack([k_big(tt[..., 0]), k_small(tt[..., 1]), k_big(tt[..., 2])], dim=2)
    cd = torch.tensor([code_b, code_3s, code_mb], device=dev).expand(e, n, 3)
    codes.scatter_add_(2, kp, cd * (kind == 2)[..., None])
    result = torch.where(kind == 2, torch.full_like(result, 2.0**-5), result)
    scales = torch.full((e, n, k // 16), 256.0, device=dev).to(torch.float8_e4m3fn)
    gscale = torch.rand(e, device=dev, generator=gen) * 0.01 + 0.005
    w = _finish(codes, scales, gscale)
    w.result = result
    w.kind = kind
    return w


def _order_row(k: int) -> torch.Tensor:
    pos = torch.arange(k, device="cuda") % 16
    big = torch.full((k,), ORDER_BIG, device="cuda")
    return torch.where(pos < 8, big, torch.full_like(big, ORDER_SMALL)).half()


def _weight64(w: SimpleNamespace) -> torch.Tensor:
    """fp64 [E, n, k] weights before the processed global scale: fp4 value *
    scale * 2^-7 (the dequantizer yields value * 2^-14, the scale byte decodes
    to scale * 2^7, the processed global scale carries the 2^7 back)."""
    levels = torch.tensor(LEVELS, dtype=torch.float64, device="cuda")
    s = w.raw_scales.double().repeat_interleave(16, dim=2)
    return levels[w.codes] * s * 2.0**-7


def _ulp16(a: torch.Tensor) -> torch.Tensor:
    a = a.abs().double()
    exp = torch.floor(torch.log2(a.clamp_min(2.0**-14)))
    return torch.exp2(exp - 10)


def _silu_and_mul(gate_up: torch.Tensor) -> torch.Tensor:
    from sglang.kernels.ops.activation.activation import silu_and_mul

    out = torch.empty(
        (gate_up.shape[0], gate_up.shape[1] // 2),
        dtype=torch.float16,
        device=gate_up.device,
    )
    silu_and_mul(gate_up, out)
    return out


def _route_sum(rows: torch.Tensor, ids: torch.Tensor, routed: float) -> torch.Tensor:
    """moe_sum_reduce_triton with the route mask: rows [M, TOPK, H]; routes
    with a negative id add +0.0; fp32 sum in slot order, times the scale."""
    acc = torch.zeros(
        (rows.shape[0], rows.shape[2]), dtype=torch.float32, device=rows.device
    )
    for k in range(rows.shape[1]):
        term = torch.where(
            (ids[:, k] >= 0)[:, None], rows[:, k].float(), torch.zeros_like(acc)
        )
        acc = acc + term
    return (acc * routed).half()


def _marlin(x, w13, w2, ids, wts, routed=None) -> torch.Tensor:
    from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
        fused_marlin_moe,
    )

    return fused_marlin_moe(
        hidden_states=x,
        w1=w13.packed,
        w2=w2.packed,
        w1_scale=w13.scales,
        w2_scale=w2.scales,
        gating_output=torch.empty((x.shape[0], E), dtype=torch.float32, device=x.device),
        topk_weights=wts,
        topk_ids=ids,
        global_num_experts=-1,
        expert_map=None,
        is_expert_parallel=False,
        w1_global_scale=w13.gscale,
        w2_global_scale=w2.gscale,
        workspace=None,
        num_bits=4,
        is_k_full=True,
        inplace=False,
        routed_scaling_factor=routed,
        activation="silu",
        is_gated=True,
    ).to(x.dtype)


def _sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


@unittest.skipUnless(_sm70(), "SM70 (V100) only")
class TestSm70Nvfp4MoePrefill(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.layers.quantization.marlin_utils import (
            _sm70_marlin_v100_repack_ops,
        )

        # Without marlin_v100's SM70 repack the stock one is a stub that writes
        # nothing: every weight would be stale memory.
        if _sm70_marlin_v100_repack_ops()[0] is None:
            raise AssertionError("marlin_v100's SM70 repack is not available")
        gen = torch.Generator(device="cuda")
        gen.manual_seed(1234)
        cls.gen = gen
        cls.w13 = _make_dense(2 * I, H, gen)
        cls.w2 = _make_dense(H, I, gen)
        cls.W13 = _weight64(cls.w13)  # [E, 2I, H] fp64, 1 GiB
        cls.W2 = _weight64(cls.w2)  # [E, H, I] fp64, 0.5 GiB
        cls.op = _op()

    # -- inputs ----------------------------------------------------------------

    def _inputs(self, m: int, pool: int = E, gen=None):
        """Tokens alternate loud (x * 8) and quiet; each token's 8 ids are
        distinct, from the first ``pool`` experts."""
        gen = gen or self.gen
        x = torch.randn(m, H, dtype=torch.float32, device="cuda", generator=gen)
        loud = torch.tensor([8.0 if t % 2 == 0 else 1.0 for t in range(m)], device="cuda")
        x = (x * loud[:, None]).half()
        perm = torch.argsort(torch.rand(m, pool, device="cuda", generator=gen), dim=1)
        ids = perm[:, :TOPK].int().contiguous()
        wts = torch.rand(m, TOPK, device="cuda", generator=gen) * 0.2 + 0.01
        return x, ids, wts

    def _run(self, x, ids, wts, w13=None, w2=None, block_m=None, out=None, routed=None):
        w13 = w13 or self.w13
        w2 = w2 or self.w2
        if out is None:
            out = torch.full_like(x, float("nan"))
        return self.op.sm70_nvfp4_moe_prefill(
            x,
            w13.packed,
            w2.packed,
            w13.scales,
            w2.scales,
            w13.gscale,
            w2.gscale,
            ids,
            wts,
            routed,
            out=out,
            block_m=block_m,
        )

    def _stages(self, x, ids, wts, w13=None, w2=None, block_m=16, act=None):
        """The op's steps with NaN-poisoned buffers that have 64 guard rows on
        each side. Returns the sorted ids, gate_up (sorted rows), act and the
        down rows (by route), each without the guards, and the guards."""
        op = self.op
        w13 = w13 or self.w13
        w2 = w2 or self.w2
        m = x.shape[0]
        routes = m * TOPK
        tile = op._tile_of(block_m, I, H)
        module = op._module(block_m, *tile)
        sorted_ids, expert_ids, num_post_pad = op._align(ids, block_m, int(w13.packed.shape[0]))
        rows = sorted_ids.numel()
        g = 64

        def poisoned(n, width):
            buf = torch.full((n + 2 * g, width), float("nan"), dtype=torch.float16, device="cuda")
            return buf, buf[g : g + n]

        gu_buf, gu = poisoned(rows, 2 * I)
        module.gate_up(
            gu, x, w13.packed, w13.scales, w13.gscale, sorted_ids, expert_ids, num_post_pad, TOPK
        )
        if act is None:
            from sglang.kernels.ops.activation.activation import silu_and_mul

            act = torch.zeros((rows, I), dtype=torch.float16, device="cuda")
            silu_and_mul(
                gu,
                act,
                expert_ids,
                block_m,
                sorted_token_ids=sorted_ids,
                num_tokens_post_padded=num_post_pad,
                num_valid_tokens=routes,
            )
        d_buf, d = poisoned(routes, H)
        module.down(
            d,
            act,
            w2.packed,
            w2.scales,
            w2.gscale,
            sorted_ids,
            expert_ids,
            num_post_pad,
            wts.reshape(-1).contiguous(),
            ids.reshape(-1).contiguous(),
        )
        torch.cuda.synchronize()
        guards = [gu_buf[:g], gu_buf[g + rows :], d_buf[:g], d_buf[g + routes :]]
        return SimpleNamespace(
            sorted_ids=sorted_ids,
            npp=int(num_post_pad.item()),
            gu=gu,
            act=act,
            down=d,
            guards=guards,
        )

    def _reference(self, x, ids, wts, routed=1.0):
        """fp64 dots with Marlin's fp16 rounding points, per route: gate_up
        (exact, |terms| sum, fp16), down rows from the reference act (exact,
        fp16), output."""
        m = x.shape[0]
        flat = ids.reshape(-1).long()
        tok = torch.arange(m * TOPK, device="cuda") // TOPK
        g13 = self.w13.gscale.double()
        g2 = self.w2.gscale.double()
        gu_exact = torch.zeros(m * TOPK, 2 * I, dtype=torch.float64, device="cuda")
        gu_abs = torch.zeros_like(gu_exact)
        for e in torch.unique(flat).tolist():
            if not 0 <= e < E:
                continue
            r = (flat == e).nonzero().squeeze(1)
            xe = x[tok[r]].double()
            gu_exact[r] = (xe @ self.W13[e].T) * g13[e]
            gu_abs[r] = (xe.abs() @ self.W13[e].abs().T) * g13[e]
        gu = gu_exact.half()
        act = _silu_and_mul(gu)
        rows_exact = torch.zeros(m * TOPK, H, dtype=torch.float64, device="cuda")
        for e in torch.unique(flat).tolist():
            if not 0 <= e < E:
                continue
            r = (flat == e).nonzero().squeeze(1)
            scale = wts.reshape(-1)[r].double() * g2[e]
            rows_exact[r] = (act[r].double() @ self.W2[e].T) * scale[:, None]
        rows = rows_exact.half()
        out = _route_sum(rows.view(m, TOPK, H), ids, routed)
        return SimpleNamespace(
            gu=gu, gu_exact=gu_exact, gu_abs=gu_abs, rows=rows, out=out, valid=(flat >= 0) & (flat < E)
        )

    def _check_bound(self, got, exact, abs_sum, depth, label):
        """|got - exact| <= 1 fp16 ulp + depth fp32 roundings of the |terms| sum."""
        tol = _ulp16(torch.maximum(got.double().abs(), exact.abs())) + depth * U32 * abs_sum
        err = (got.double() - exact).abs()
        self.assertFalse(bool(torch.isnan(got).any()), label + " NaN")
        self.assertTrue(
            bool((err <= tol).all()), f"{label}: worst {float((err / tol).max()):.3f} of the bound"
        )

    def _check_output(self, y, want, ref, label):
        """Within 8 fp16 ulps of the route rows' magnitude sum plus one ulp of
        the output (each row may move one ulp at each rounding point)."""
        mag = ref.rows.double().abs().view(y.shape[0], TOPK, H).sum(dim=1)
        tol = 8 * _ulp16(mag) + _ulp16(torch.maximum(y.double().abs(), want.double().abs()))
        err = (y.double() - want.double()).abs()
        self.assertFalse(bool(torch.isnan(y).any()), label + " NaN")
        self.assertTrue(
            bool((err <= tol).all()), f"{label}: worst {float((err / tol).max()):.3f} of the bound"
        )

    def _assert_rows_equal(self, y, want, label):
        same = (y.view(torch.int16) == want.view(torch.int16)).all(dim=1)
        if not bool(same.all()):
            bad = (~same).nonzero().squeeze(1)[:8].tolist()
            self.fail(f"{label}: rows {bad} differ bitwise ({int((~same).sum())} rows)")

    # -- per stage -------------------------------------------------------------

    def test_stages_against_reference(self):
        """gate_up rows, down rows and the route sum on the kernels' own
        intermediates; padding, id -1 and id >= E routes; guard rows."""
        for m, pool, block_m in ((16, E, 16), (65, 24, 32), (300, E, 48), (300, 40, 64)):
            x, ids, wts = self._inputs(m, pool)
            # Graph padding (-1) and ids past the experts on a few routes.
            ids[1, 3] = -1
            ids[2] = -1
            ids[3, 0] = E
            ids[4, 5] = E + 77
            label = f"M={m} pool={pool} block_m={block_m}"
            _leave_stale_nan()
            st = self._stages(x, ids, wts, block_m=block_m)
            for gbuf in st.guards:
                self.assertTrue(bool(torch.isnan(gbuf).all()), label + " guard rows written")
            ref = self._reference(x, ids, wts)
            sids = st.sorted_ids[: st.npp].long()
            routes = m * TOPK
            valid_pos = (sids < routes).nonzero().squeeze(1)
            slot = sids[valid_pos]
            flat = ids.reshape(-1).long()
            in_range = (flat[slot] >= 0) & (flat[slot] < E)
            pos, slot = valid_pos[in_range], slot[in_range]
            # gate_up rows of valid in-range routes.
            gu = st.gu[pos]
            self._check_bound(
                gu, ref.gu_exact[slot], ref.gu_abs[slot], 2 * (H // 4 + 1), label + " gate_up"
            )
            gu_eq = float((gu.view(torch.int16) == ref.gu[slot].view(torch.int16)).float().mean())
            # Padding rows of the sorted order: never written.
            pad = (st.sorted_ids[: st.npp] >= routes).nonzero().squeeze(1)
            self.assertTrue(bool(torch.isnan(st.gu[pad]).all()), label + " padding rows written")
            # down rows from the kernel's own act.
            w = wts.reshape(-1).double()
            g2 = self.w2.gscale.double()
            act = st.act[pos].double()
            e_of = flat[slot]
            exact = torch.zeros(slot.numel(), H, dtype=torch.float64, device="cuda")
            abs_sum = torch.zeros_like(exact)
            for e in torch.unique(e_of).tolist():
                r = (e_of == e).nonzero().squeeze(1)
                sc = (w[slot[r]] * g2[e])[:, None]
                exact[r] = (act[r] @ self.W2[e].T) * sc
                abs_sum[r] = (act[r].abs() @ self.W2[e].abs().T) * sc.abs()
            rows = st.down[slot]
            self._check_bound(rows, exact, abs_sum, 2 * (I // 4 + 1) + 4, label + " down")
            rows_eq = float((rows.view(torch.int16) == exact.half().view(torch.int16)).float().mean())
            # id -1: never written; id >= E: written as +0.
            neg = (flat < 0).nonzero().squeeze(1)
            self.assertTrue(bool(torch.isnan(st.down[neg]).all()), label + " id -1 row written")
            big = (flat >= E).nonzero().squeeze(1)
            self.assertTrue(
                bool((st.down[big].view(torch.int16) == 0).all()), label + " id >= E row not +0"
            )
            # The op's output: bit for bit the masked route sum of these rows.
            y = self._run(x, ids, wts, block_m=block_m)
            want = _route_sum(st.down.view(m, TOPK, H), ids, 1.0)
            self._assert_rows_equal(y, want, label + " route sum")
            y2 = self._run(x, ids, wts, block_m=block_m, routed=2.5)
            self._assert_rows_equal(y2, _route_sum(st.down.view(m, TOPK, H), ids, 2.5), label + " routed 2.5")
            print(f"{label}: bitwise equal to fp64-rounded gate_up {gu_eq:.4f} down rows {rows_eq:.4f}")

    # -- against fp64 and Marlin ------------------------------------------------

    def test_against_reference_and_marlin(self):
        """Output against fp64 and Marlin; each one's error against fp64."""
        stats = []
        for m, pool in ((5, E), (16, E), (65, 24), (300, E), (1024, E), (2048, E), (2450, E), (4096, E), (8192, E)):
            x, ids, wts = self._inputs(m, pool)
            _leave_stale_nan()
            y = self._run(x, ids, wts)
            ref = self._reference(x, ids, wts)
            want = _marlin(x, self.w13, self.w2, ids, wts)
            torch.cuda.synchronize()
            label = f"M={m} pool={pool}"
            self._check_output(y, ref.out, ref, label + " vs fp64")
            self._check_output(want, ref.out, ref, label + " marlin vs fp64")
            self._check_output(y, want, ref, label + " vs marlin")
            row = [label]
            for got in (y, want):
                err = (got.double() - ref.out.double()).abs() / _ulp16(ref.out)
                row += [
                    float((got.view(torch.int16) == ref.out.view(torch.int16)).float().mean()),
                    float(err.mean()),
                    float(err.max()),
                ]
            row.append(float((y.view(torch.int16) == want.view(torch.int16)).float().mean()))
            stats.append(row)
        print("case: ours (equal to fp64-rounded, mean ulp, max ulp) | marlin (same) | ours == marlin")
        for r in stats:
            print(
                f"{r[0]}: ours {r[1]:.4f} {r[2]:.4f} {r[3]:.1f} | marlin {r[4]:.4f} "
                f"{r[5]:.4f} {r[6]:.1f} | equal {r[7]:.4f}"
            )
        for r in stats:
            # Not worse than Marlin on average (both against the same fp64).
            self.assertLessEqual(r[2], r[5] * 1.25 + 1e-3, r[0])

    def _frozen_case(self, m: int):
        gen = torch.Generator(device="cuda")
        gen.manual_seed(4242 + m)
        return self._inputs(m, E, gen)

    def test_frozen_hashes(self):
        got = {"marlin": {}, "prefill": {}}
        for m in (16, 300, 4096):
            x, ids, wts = self._frozen_case(m)
            got["marlin"][m] = _sha(_marlin(x, self.w13, self.w2, ids, wts))
            got["prefill"][m] = _sha(self._run(x, ids, wts))
        print("FROZEN =", got)
        if not FROZEN["marlin"]:
            self.skipTest("no frozen hashes recorded yet")
        self.assertEqual(got, FROZEN)

    # -- bit-exact by construction ---------------------------------------------

    def test_one_nonzero_per_column_bit_exact(self):
        """Every dot product is one exact product: gate_up fp16(p * g13), down
        fp16((p * w) * g2), route sum, all bit for bit, at every tile height."""
        gen = torch.Generator(device="cuda")
        gen.manual_seed(7)
        w13 = _make_sparse(2 * I, H, gen)
        w2 = _make_sparse(H, I, gen)
        # Coverage of the design.
        for w in (w13, w2):
            self.assertEqual(set(torch.unique(w.code).tolist()), set(range(16)))
            self.assertEqual(set(torch.unique(w.byte).tolist()), set(range(1, 127)))
        self.assertEqual(int(torch.unique(w13.kpos).numel()), H)
        self.assertEqual(int(torch.unique(w2.kpos).numel()), I)
        m = 300
        x = torch.randn(m, H, device="cuda", generator=gen)
        x = torch.where(x.abs() < 2.0**-10, torch.full_like(x, 2.0**-10), x).half()
        # All experts (about 9 routes each), and 8 experts (300 routes each, so
        # the second row warp of tiles 48 and 64 holds real rows).
        for pool in (E, 8):
            self._sparse_case(x, w13, w2, pool, gen)

    def _sparse_case(self, x, w13, w2, pool, gen):
        m = x.shape[0]
        perm = torch.argsort(torch.rand(m, pool, device="cuda", generator=gen), dim=1)
        ids = perm[:, :TOPK].int().contiguous()
        # Router weights 2^0 .. 2^-15 so the route sum rounds.
        wts = torch.exp2(-torch.randint(0, 16, (m, TOPK), device="cuda", generator=gen).float())
        flat = ids.reshape(-1).long()
        tok = torch.arange(m * TOPK, device="cuda") // TOPK
        # gate_up: acc = +0 + p (fp32, exact), then fp16(acc * g13).
        p = x.double()[tok[:, None], w13.kpos[flat]] * w13.val[flat]
        p32 = p.float()
        self.assertTrue(torch.equal(p32.double(), p), "products must be exact in fp32")
        gu_want = ((0.0 + p32) * w13.gscale[flat][:, None]).half()
        act = _silu_and_mul(gu_want)
        q = act.double()[torch.arange(m * TOPK, device="cuda")[:, None], w2.kpos[flat]] * w2.val[flat]
        q32 = q.float()
        self.assertTrue(torch.equal(q32.double(), q), "down products must be exact in fp32")
        rows_want = (((0.0 + q32) * wts.reshape(-1)[:, None]) * w2.gscale[flat][:, None]).half()
        out_want = _route_sum(rows_want.view(m, TOPK, H), ids, 1.0)
        for block_m in TILES:
            label = f"sparse pool={pool} block_m={block_m}"
            _leave_stale_nan()
            st = self._stages(x, ids, wts, w13, w2, block_m=block_m)
            sids = st.sorted_ids[: st.npp].long()
            pos = (sids < m * TOPK).nonzero().squeeze(1)
            slot = sids[pos]
            got = st.gu[pos]
            self._assert_rows_equal(got, gu_want[slot], label + " gate_up")
            self._assert_rows_equal(st.down, rows_want, label + " down")
            y = self._run(x, ids, wts, w13, w2, block_m=block_m)
            self._assert_rows_equal(y, out_want, label + " output")

    def test_sum_order_bit_exact(self):
        """The documented sum, bit for bit (designs above), gate_up and down."""
        gen = torch.Generator(device="cuda")
        gen.manual_seed(11)
        w13 = _make_order(2 * I, H, gen)
        w2 = _make_order(H, I, gen)
        for w in (w13, w2):
            self.assertEqual(set(torch.unique(w.kind).tolist()), {0, 1, 2})
            self.assertGreater(int((w.result == ORDER_SMALL).sum()), 0)
        m = 65
        x = _order_row(H)[None].expand(m, H).contiguous()
        perm = torch.argsort(torch.rand(m, ORDER_E, device="cuda", generator=gen), dim=1)
        ids = perm[:, :TOPK].int().contiguous()
        wts = torch.ones(m, TOPK, device="cuda")
        flat = ids.reshape(-1).long()
        gu_want = (w13.result[flat] * w13.gscale[flat][:, None]).half()
        rows_want = ((w2.result[flat] * 1.0) * w2.gscale[flat][:, None]).half()
        for block_m in TILES:
            label = f"order block_m={block_m}"
            _leave_stale_nan()
            # down on a crafted act: the order row in every sorted row.
            sorted_rows = self.op._align(ids, block_m, ORDER_E)[0].numel()
            act = _order_row(I)[None].expand(sorted_rows, I).contiguous()
            st = self._stages(x, ids, wts, w13, w2, block_m=block_m, act=act)
            sids = st.sorted_ids[: st.npp].long()
            pos = (sids < m * TOPK).nonzero().squeeze(1)
            self._assert_rows_equal(st.gu[pos], gu_want[sids[pos]], label + " gate_up")
            self._assert_rows_equal(st.down, rows_want, label + " down")

    # -- batch invariance ------------------------------------------------------

    def _token_pool(self, n: int):
        """n tokens plus special ones, and each token's output run alone (M=1).
        Tokens 5..9: an id -1, two ids >= E, a repeated id, all ids -1, and
        (9) every route on expert 0."""
        x, ids, wts = self._inputs(n)
        ids[5, 2] = -1
        ids[6, 0] = E
        ids[6, 7] = 1000
        ids[7, 1] = ids[7, 0]
        ids[8] = -1
        ids[9] = 0
        alone = torch.empty_like(x)
        for t in range(n):
            alone[t] = self._run(x[t : t + 1], ids[t : t + 1], wts[t : t + 1])[0]
        return x, ids, wts, alone

    def test_batch_invariance(self):
        n = 2048
        x, ids, wts, alone = self._token_pool(n)
        pick = torch.Generator(device="cpu")
        pick.manual_seed(99)
        for m in (2, 5, 16, 17, 63, 64, 65, 127, 1000, 1024, 4004, 4096, 8192):
            for trial in range(2):
                idx = torch.randint(0, n, (m,), generator=pick)
                if trial == 0:
                    k = min(5, max(1, m // 2))
                    pos = torch.randperm(m, generator=pick)[:k]
                    idx[pos] = 5 + torch.randperm(5, generator=pick)[:k]
                idx = idx.cuda()
                xb, ib, wb = x[idx], ids[idx].contiguous(), wts[idx].contiguous()
                want = alone[idx]
                _leave_stale_nan()
                self._assert_rows_equal(self._run(xb, ib, wb), want, f"M={m} auto")
                if trial == 0:
                    for block_m in TILES:
                        y = self._run(xb, ib, wb, block_m=block_m)
                        self._assert_rows_equal(y, want, f"M={m} block_m={block_m}")

    def test_batch_invariance_few_experts(self):
        """All routes on 8 experts; experts with 0, 1 and 65 routes."""
        x, ids, wts = self._inputs(4096, pool=8)
        for block_m in TILES:
            y = self._run(x, ids, wts, block_m=block_m)
            for t in (0, 1, 777, 4095):
                one = self._run(x[t : t + 1], ids[t : t + 1], wts[t : t + 1], block_m=block_m)
                self._assert_rows_equal(y[t : t + 1], one, f"few experts block_m={block_m} t={t}")
        # Expert 3: 65 routes, expert 200: one, all others none; the other
        # routes -1 or >= E.
        x, _, wts = self._inputs(65)
        ids = torch.full((65, TOPK), -1, dtype=torch.int32, device="cuda")
        ids[:, 0] = 3
        ids[0, 1] = 200
        ids[1:, 4] = E + 3
        alone = torch.cat([self._run(x[t : t + 1], ids[t : t + 1], wts[t : t + 1]) for t in range(65)])
        for block_m in TILES:
            self._assert_rows_equal(self._run(x, ids, wts, block_m=block_m), alone, f"0/1/65 block_m={block_m}")

    def test_nan_row_stays_in_its_token(self):
        x, ids, wts = self._inputs(64)
        want = self._run(x, ids, wts)
        xb = x.clone()
        xb[10, 5] = float("nan")
        xb[20, 7] = float("inf")
        y = self._run(xb, ids, wts)
        keep = torch.ones(64, dtype=torch.bool, device="cuda")
        keep[10] = keep[20] = False
        self._assert_rows_equal(y[keep], want[keep], "other tokens")
        self.assertTrue(bool(torch.isnan(y[10]).any()))

    # -- runs, graphs, aliasing ------------------------------------------------

    def test_determinism(self):
        for m in (65, 4096):
            x, ids, wts = self._inputs(m)
            first = self._run(x, ids, wts).clone()
            for _ in range(19):
                _leave_stale_nan()
                self._assert_rows_equal(self._run(x, ids, wts), first, f"M={m} repeat")

    def test_cuda_graph_replay(self):
        for m in (300, 1024):
            x, ids, wts = self._inputs(m)
            ids[-3:] = -1  # graph padding rows
            out = torch.empty_like(x)
            self._run(x, ids, wts, out=out)  # first call outside capture
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._run(x, ids, wts, out=out)
            for trial in range(3):
                x2, ids2, wts2 = self._inputs(m, pool=E if trial else 16)
                ids2[-3:] = -1
                x.copy_(x2)
                ids.copy_(ids2)
                wts.copy_(wts2)
                graph.replay()
                torch.cuda.synchronize()
                self._assert_rows_equal(out, self._run(x2, ids2, wts2), f"M={m} replay {trial}")

    def test_first_call_inside_capture_raises(self):
        x, ids, wts = self._inputs(32)
        self._run(x, ids, wts, block_m=16)
        key = (16, self.op._tile_of(16, I, H), I, H, TOPK, x.device)
        self.assertIn(key, self.op._LAUNCHED)
        self.op._LAUNCHED.discard(key)
        try:
            graph = torch.cuda.CUDAGraph()
            with self.assertRaises(RuntimeError):
                with torch.cuda.graph(graph):
                    self._run(x, ids, wts, block_m=16)
        finally:
            self.op._LAUNCHED.add(key)

    def test_output_may_alias_input(self):
        x, ids, wts = self._inputs(100)
        want = self._run(x, ids, wts)
        xa = x.clone()
        self._assert_rows_equal(self._run(xa, ids, wts, out=xa), want, "aliased")

    def test_warmup_and_tile_choice(self):
        op = self.op
        op.sm70_nvfp4_moe_prefill_warmup(
            self.w13.packed, self.w2.packed, self.w13.scales, self.w2.scales,
            self.w13.gscale, self.w2.gscale, TOPK,
        )
        for bm in op.DISPATCH_BLOCK_MS:
            self.assertIn((bm, op._tile_of(bm, I, H), I, H, TOPK, self.w13.packed.device), op._LAUNCHED)
        self.assertEqual(op.select_block_m(17, TOPK, E), 16)
        self.assertEqual(op.select_block_m(1536, TOPK, E), 16)
        self.assertEqual(op.select_block_m(2048, TOPK, E), 32)
        self.assertEqual(op.select_block_m(4096, TOPK, E), 32)
        self.assertEqual(op.select_block_m(8192, TOPK, E), 32)

    def test_warmup_covers_later_calls(self):
        """After the warmup (a fresh process), calls of 5 to 4096 tokens, both
        tile heights and both moe_align variants, load nothing new."""
        sizes = "5,64,200,1000,2048,4096"
        r = subprocess.run(
            [sys.executable, "-c", _WARMUP_PROBE, os.path.abspath(__file__), sizes],
            capture_output=True,
            text=True,
            timeout=1800,
        )
        line = [l for l in r.stdout.splitlines() if l.startswith("PROBE ")]
        self.assertTrue(line, r.stderr[-3000:])
        got = json.loads(line[0][len("PROBE "):])
        print("warmup probe:", got)
        # The counters work: the warmup itself loaded the modules.
        self.assertGreaterEqual(got["warm_loads"], 4)
        self.assertEqual(got["later_loads"], [])
        if got["warm_triton"] >= 0:
            self.assertGreater(got["warm_triton"], 0)
            self.assertEqual(got["later_triton"], 0)

    def test_eligibility(self):
        op = self.op
        x, ids, wts = self._inputs(32)
        w = (
            self.w13.packed, self.w2.packed, self.w13.scales, self.w2.scales,
            self.w13.gscale, self.w2.gscale,
        )
        self.assertTrue(op.sm70_nvfp4_moe_prefill_eligible(x, *w, ids, wts))
        bad = [
            ("bf16", (x.bfloat16(), *w, ids, wts)),
            ("3-D", (x[None], *w, ids, wts)),
            ("int64 ids", (x, *w, ids.long(), wts)),
            ("fp16 weights", (x, *w, ids, wts.half())),
            ("ids rows", (x, *w, ids[:-1], wts[:-1])),
            ("strided x", (torch.empty(32, 2 * H, dtype=torch.float16, device="cuda")[:, :H], *w, ids, wts)),
            ("misaligned x", (torch.empty(32 * H + 4, dtype=torch.float16, device="cuda")[4:].view(32, H), *w, ids, wts)),
            ("no global scale", (x, *w[:4], None, w[5], ids, wts)),
            ("uint8 scales", (x, w[0], w[1], w[2].view(torch.uint8), w[3], w[4], w[5], ids, wts)),
            ("w2 shape", (x, w[0], w[1][:, :4], w[2], w[3], w[4], w[5], ids, wts)),
        ]
        for name, args in bad:
            self.assertFalse(op.sm70_nvfp4_moe_prefill_eligible(*args), name)


if __name__ == "__main__":
    unittest.main()
