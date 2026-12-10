"""SM70 QSA sparse chunk-prefill, grouped kernel (sm70_qsa_grouped_prefill).

Checks the kernel against a float64 reference over exactly the entries each row
counts (and the per-query kernel it replaces for Qwen4 at TP 4 against the same
reference), bitwise repeatability, bitwise invariance to a chunk split at a
multiple of 16 positions, the fallback for rows that are not strictly ascending,
the largest possible union, edge rows, and compute-sanitizer (memcheck,
racecheck, synccheck).
``TestPlantedBugs`` builds broken copies of the kernel and checks that these
tests catch them.

Not registered for GPU CI (V100 worktree only).
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.qsa_prefill import (
    DIM,
    HEADS,
    REQ,
    chunk_of,
    counted_entries,
    errors,
    make_case,
    reference,
    run_grouped,
    run_per_query,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(
    est_time=300,
    stage="base-b-kernel-unit",
    runner_config="1-gpu-large",
    disabled="SM70 V100 worktree only; do not register GPU CI",
)

# Max abs error over the largest reference magnitude. Both kernels measure ~4e-4
# (fp16 output rounding); the planted bugs give 1e-2 or more.
REL_TOL = 2e-3
TOPK = 2051  # Qwen4-35B-A3B QSA: 512 blocks of 4 plus 3 recent tokens


def _sm70() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 0)


def _leave_stale_nan() -> None:
    # Volta's L1 shares SRAM with shared memory, so this also seeds shared memory.
    junk = torch.full((64 << 20,), float("nan"), device="cuda")
    junk.sum()
    del junk


def _accuracy_cases():
    # (prefix, rows, topk, options). Chunk starts at, and away from, multiples of
    # 16; rows wider and narrower than topk; holes, future entries, dropped slots.
    return [
        (0, 300, TOPK, dict(seed=1)),
        (4096 - 7, 333, TOPK, dict(seed=2, holes=37, future=53, missing_slots=101)),
        (30000, 80, TOPK, dict(seed=3, holes=29, future=41)),
        (200, 77, 31, dict(seed=4, future=7)),
        (1000, 1, TOPK, dict(seed=5, future=11)),
        (16 * 9 + 3, 5, 64, dict(seed=6, missing_slots=3)),
        (2500, 96, TOPK, dict(seed=7, shared=0.0, future=5)),
    ]


def _ascending_order_case() -> dict:
    """One group whose early keys score far below its late keys.

    P is rounded to fp16 against the running maximum, so keys processed before the
    high ones keep full precision (their weight is rescaled in fp32 later), while
    keys processed after them would get a subnormal fp16 P with a few bits. With
    the large V of the early keys that shows in the output.
    """
    prefix, rows = 4096, 16
    seq_len = prefix + rows
    pool = seq_len
    low, high = torch.arange(64), torch.arange(100, 104)
    sel = torch.cat([low, high]).int()
    k = torch.zeros(pool, 1, DIM)
    v = torch.zeros(pool, 1, DIM)
    k[low] = 0.1
    k[high] = 1.0
    v[low] = 30000.0 * torch.sign(
        torch.randn(64, 1, DIM, generator=torch.Generator().manual_seed(9))
    )
    req_to_token = torch.full((2, seq_len), -1, dtype=torch.int32)
    req_to_token[REQ] = torch.arange(seq_len, dtype=torch.int32)
    return dict(
        q=torch.ones(rows, HEADS, DIM).half().cuda(),
        k=k.half().cuda(),
        v=v.half().cuda(),
        req_to_token=req_to_token.cuda(),
        req_indices=torch.tensor([REQ], dtype=torch.int32).cuda(),
        indices=sel.repeat(rows, 1).cuda(),
        seq_lens=torch.tensor([seq_len], dtype=torch.int32).cuda(),
    )


def _infinite_v_case():
    """One 16-row group plus a key whose V is +-Inf.

    Row 7 selects the key with a large weight; row 9 selects it with a weight that
    rounds to 0 in fp16 (the per-query kernel skips it); no other row selects it.
    Returns the case, the key's position and its pool slot.
    """
    case = make_case(4096, 32, TOPK, seed=71, shared=0.8)
    seq_len = int(case["seq_lens"][0])
    pos = 1000  # visible to every row
    slot = int(case["req_to_token"][REQ, pos])
    idx = case["indices"]
    rows = idx.shape[0]
    for r in range(rows):
        row = idx[r]
        row[row == pos] = -1  # nobody else counts it
    for r, weight in ((7, 3.0), (9, -40.0)):
        row = idx[r]
        counted = row[(row >= 0) & (row < seq_len)]
        new = torch.cat(
            [counted, torch.tensor([pos], device="cuda", dtype=torch.int32)]
        )
        new = new.sort().values[:TOPK]  # drops the latest entry of a full row
        row[: new.numel()] = new
        case["q"][r, :, 0] = weight
    k = case["k"]
    k[slot] = 0
    k[slot, 0, 0] = 8.0  # score 8 * weight / 16: row 7 +1.5, row 9 -20 (P ~ 2^-29)
    v = case["v"]
    v[slot, 0, : DIM // 2] = float("inf")
    v[slot, 0, DIM // 2 :] = float("-inf")
    return case, pos, slot


def _nan_pool_case():
    """A case whose every slot that no row counts holds NaN K and V: slot 0 (what
    a missing key reads), the spare pool rows, and the slots of positions past
    seq_len, of uncounted (future, past row_topk) entries and of unselected ones."""
    case = make_case(
        3000 + 7, 150, TOPK, seed=81, shared=0.6, holes=13, future=9, missing_slots=17
    )
    r2t = case["req_to_token"]
    seq_len = int(case["seq_lens"][0])
    pool = case["k"].shape[0]
    mapped = r2t[REQ, :seq_len]
    unused = torch.ones(pool, dtype=torch.bool, device="cuda")
    unused[mapped[mapped >= 0].long()] = False
    unused[0] = False
    spare = int(torch.nonzero(unused)[0])
    for name in ("k", "v"):
        case[name][spare] = case[name][0]
    mapped[mapped == 0] = spare  # slot 0 holds no token
    counted = torch.zeros(pool, dtype=torch.bool, device="cuda")
    for row in range(case["q"].shape[0]):
        counted[counted_entries(case, row)] = True
    r2t[REQ, seq_len:] = 0  # positions past seq_len map to a NaN slot
    for name in ("k", "v"):
        case[name][~counted] = float("nan")
    return case


class _Checks:
    """The checks, run against `self.op` (the kernel or a planted-bug copy)."""

    op = None

    def _grouped(self, case):
        return run_grouped(case, op=self.op)

    def check_matches_reference(self, report=False):
        for prefix, rows, topk, opts in _accuracy_cases():
            case = make_case(prefix, rows, topk, **opts)
            ref = reference(case)
            _leave_stale_nan()
            new_abs, new_rel = errors(self._grouped(case), ref)
            label = f"prefix {prefix} rows {rows} topk {topk} {opts}"
            if report:
                old_abs, old_rel = errors(run_per_query(case), ref)
                print(
                    f"{label}: grouped abs {new_abs:.2e} rel {new_rel:.2e}; "
                    f"per-query abs {old_abs:.2e} rel {old_rel:.2e}"
                )
            self.assertLessEqual(new_rel, REL_TOL, label)

    def check_ascending_order(self):
        case = _ascending_order_case()
        ref = reference(case)
        _, rel = errors(self._grouped(case), ref)
        self.assertLessEqual(rel, REL_TOL, "union not in ascending position order")

    def check_infinite_v(self):
        case, _, slot = _infinite_v_case()
        out = self._grouped(case)
        finite = case["v"].clone()
        finite[slot] = 0
        ref = reference(dict(case, v=finite))
        others = torch.ones(out.shape[0], dtype=torch.bool)
        others[7] = False
        self.assertTrue(torch.isfinite(out[others]).all(), "Inf V reached other rows")
        _, rel = errors(out[others], ref[others])
        self.assertLessEqual(rel, REL_TOL, "rows next to an infinite V")
        self.assertTrue(torch.isfinite(out[7]).all(), "row 7 not finite")

    def check_repeatable(self):
        case = make_case(6000, 512, TOPK, seed=21, shared=0.5, holes=31)
        first = self._grouped(case)
        for _ in range(2):
            _leave_stale_nan()
            self.assertTrue(torch.equal(first, self._grouped(case)), "runs differ")

    def check_chunk_split(self):
        prefix, rows = 3000 + 5, 700  # chunk start off a multiple of 16
        case = make_case(prefix, rows, TOPK, seed=22, shared=0.7, future=17)
        whole = self._grouped(case)
        # Cut at a multiple of 16 positions: every row bitwise the same.
        cut = 16 * ((prefix + 333) // 16) - prefix
        parts = torch.cat(
            [
                self._grouped(chunk_of(case, 0, cut)),
                self._grouped(chunk_of(case, cut, rows)),
            ]
        )
        self.assertTrue(torch.equal(whole, parts), f"split at row {cut} changed bits")
        # Cut inside a group: only that group's rows may change (rounding only).
        cut += 5
        parts = torch.cat(
            [
                self._grouped(chunk_of(case, 0, cut)),
                self._grouped(chunk_of(case, cut, rows)),
            ]
        )
        group = torch.zeros(rows, dtype=torch.bool)
        first = 16 * ((prefix + cut) // 16) - prefix
        group[first : first + 16] = True
        self.assertTrue(
            torch.equal(whole[~group], parts[~group]),
            "rows outside the cut group changed",
        )
        _, rel = errors(parts[group], reference(case)[group])
        self.assertLessEqual(rel, REL_TOL, "cut group")


@unittest.skipUnless(_sm70(), "SM70 QSA grouped prefill requires an NVIDIA V100")
class TestSm70QsaGroupedPrefill(CustomTestCase, _Checks):
    def test_matches_float64_reference(self):
        self.check_matches_reference(report=True)

    def test_union_in_ascending_position_order(self):
        self.check_ascending_order()
        # The per-query kernel reads the row in order, so it agrees.
        case = _ascending_order_case()
        _, rel = errors(run_per_query(case), reference(case))
        self.assertLessEqual(rel, REL_TOL)

    def test_infinite_v_stays_in_its_rows(self):
        self.check_infinite_v()
        # The per-query kernel: Inf in row 7 only.
        case, _, _ = _infinite_v_case()
        old = run_per_query(case)
        self.assertFalse(torch.isfinite(old[7]).all())
        others = torch.ones(old.shape[0], dtype=torch.bool)
        others[7] = False
        self.assertTrue(torch.isfinite(old[others]).all())

    def test_nan_in_unselected_slots_is_never_read(self):
        case = _nan_pool_case()
        ref = reference(case)
        self.assertTrue(torch.isfinite(ref).all())
        for name, run in (("grouped", run_grouped), ("per-query", run_per_query)):
            _leave_stale_nan()
            out = run(case)
            self.assertTrue(torch.isfinite(out).all(), name)
            _, rel = errors(out, ref)
            self.assertLessEqual(rel, REL_TOL, name)
        # The fallback path too.
        case["indices"][5, :40] = case["indices"][5, :40].flip(0)
        out = run_grouped(case)
        self.assertTrue(torch.isfinite(out).all(), "fallback")
        _, rel = errors(out, reference(case))
        self.assertLessEqual(rel, REL_TOL, "fallback")

    def test_runs_are_bitwise_identical(self):
        self.check_repeatable()

    def test_chunk_split_is_bitwise_invariant(self):
        self.check_chunk_split()

    def test_rows_not_ascending_fall_back(self):
        # A descent or a repeated entry makes the whole group run each row's entries
        # in row order; repeats count twice, as in the per-query kernel.
        case = make_case(5000, 64, TOPK, seed=31, holes=23)
        idx = case["indices"]
        idx[3, :200] = idx[3, :200].flip(0)  # descending run
        idx[20, 10] = idx[20, 9]  # one repeat
        idx[40, 100:110] = idx[40, 0]  # many repeats of one entry
        ref = reference(case)
        _leave_stale_nan()
        _, rel = errors(run_grouped(case), ref)
        self.assertLessEqual(rel, REL_TOL, "fallback groups")
        _, rel = errors(run_per_query(case), ref)
        self.assertLessEqual(rel, REL_TOL, "per-query kernel on the same rows")

    def test_largest_union(self):
        # 16 rows of one group with disjoint selections: 16 x 2051 union entries,
        # 32 windows; then one window where every row selects every position.
        prefix = 16 * TOPK + 64
        case = make_case(prefix, 16, TOPK, seed=41)
        perm = torch.randperm(prefix, generator=torch.Generator().manual_seed(42))
        disjoint = perm[: 16 * TOPK].view(16, TOPK).sort(-1).values
        case["indices"] = disjoint.int().cuda()
        _, rel = errors(run_grouped(case), reference(case))
        self.assertLessEqual(rel, REL_TOL, "disjoint selections")
        dense = make_case(1024, 16, 1024, seed=43)
        dense["indices"] = torch.arange(1024, dtype=torch.int32).repeat(16, 1).cuda()
        _, rel = errors(run_grouped(dense), reference(dense))
        self.assertLessEqual(rel, REL_TOL, "full window")

    def test_edge_rows(self):
        case = make_case(700, 40, TOPK, seed=51, future=3)
        idx = case["indices"]
        idx[0] = -1  # nothing selected
        idx[1, :] = case["seq_lens"].item() - 1  # only future positions
        r2t = case["req_to_token"]
        r2t[REQ, idx[2, :50].long()] = -1  # some slots dropped
        idx[3, 600:] = -1
        ref = reference(case)
        _leave_stale_nan()
        out = run_grouped(case)
        self.assertEqual(out[0].abs().max().item(), 0.0, "empty row")
        self.assertEqual(out[1].abs().max().item(), 0.0, "row with only future entries")
        _, rel = errors(out, ref)
        self.assertLessEqual(rel, REL_TOL)
        # seq_len below topk, chunk from position 0: rows see 1..17 tokens.
        tiny = make_case(0, 17, TOPK, seed=52)
        _, rel = errors(run_grouped(tiny), reference(tiny))
        self.assertLessEqual(rel, REL_TOL, "first 17 positions")

    def test_compute_sanitizer(self):
        # memcheck: out-of-bounds and misaligned accesses; racecheck: shared-memory
        # hazards between the warp teams; synccheck: barrier use.
        tool = shutil.which("compute-sanitizer") or os.path.join(
            os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "compute-sanitizer"
        )
        if not os.path.exists(tool):
            self.skipTest("compute-sanitizer not found")
        run_grouped(make_case(40, 20, 64, seed=61))  # build before the sanitizer runs
        script = textwrap.dedent(
            """
            import torch
            from sglang.test.kernels.qsa_prefill import make_case, run_grouped
            for prefix, rows, topk, opts in [
                (40, 20, 64, dict(seed=61, holes=5, future=7, missing_slots=9)),
                (1200, 40, 300, dict(seed=62, shared=0.3)),
                (3000, 16, 2051, dict(seed=63, shared=0.0)),
            ]:
                case = make_case(prefix, rows, topk, **opts)
                run_grouped(case)
                case["indices"][3, :20] = case["indices"][3, :20].flip(0)
                run_grouped(case)  # the fallback
            case = make_case(300, 32, 400, seed=64)
            case["v"][int(case["req_to_token"][1, 100]), 0, 3] = float("inf")
            run_grouped(case)  # the second pass
            torch.cuda.synchronize()
            print("sanitizer run done")
            """
        )
        clean = {
            "memcheck": "ERROR SUMMARY: 0 errors",
            "racecheck": "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)",
            "synccheck": "ERROR SUMMARY: 0 errors",
        }
        for name, summary in clean.items():
            proc = subprocess.run(
                [
                    tool,
                    "--tool",
                    name,
                    "--error-exitcode",
                    "3",
                    sys.executable,
                    "-c",
                    script,
                ],
                capture_output=True,
                text=True,
                timeout=1800,
            )
            output = proc.stdout + proc.stderr
            self.assertEqual(proc.returncode, 0, f"{name}: {output[-4000:]}")
            self.assertIn("sanitizer run done", output, name)
            self.assertIn(summary, output, f"{name}: {output[-4000:]}")


# Broken copies of the kernel: (name, [(source text, replacement)], check that
# must fail). Every replaced text must occur exactly once in the kernel.
_PLANTED_BUGS = [
    (
        "causal limit dropped",
        [("return min(g.seq_len, g.base + qi + 1);", "return g.seq_len;")],
        "check_matches_reference",
    ),
    (
        "causal mask off by one",
        [
            (
                "return min(g.seq_len, g.base + qi + 1);",
                "return min(g.seq_len, g.base + qi + 2);",
            )
        ],
        "check_matches_reference",
    ),
    (
        "union reversed inside each window",
        [
            (
                "const int at = (produced + off) & (kRing - 1);",
                "const int at = (produced + total - 1 - off) & (kRing - 1);",
            ),
            (
                "const int at = (produced + off + c0) & (kRing - 1);",
                "const int at = (produced + total - 1 - off - c0) & (kRing - 1);",
            ),
        ],
        "check_ascending_order",
    ),
    (
        "no second pass for an infinite V",
        [
            (
                "LaunchKernel(grid, k::kThreads, dev, kSmemBytes)(k::grouped_prefill_kernel<true>, p);",
                "",
            )
        ],
        "check_infinite_v",
    ),
    (
        "last tile reads one entry too many",
        [("valid[e] = idx0 + dk < produced &&", "valid[e] = idx0 + dk <= produced &&")],
        "check_matches_reference",
    ),
]


def _planted_op(name, edits):
    from sglang.kernels.jit.utils import load_jit
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

    src_path = KERNEL_PATH / "csrc" / "attention" / "sm70_qsa_grouped_prefill.cuh"
    src = src_path.read_text()
    for old, new in edits:
        assert src.count(old) == 1, f"{name}: {old!r} not found once"
        src = src.replace(old, new)
    # Own C++ names: the modules share one process, and same-named inline functions
    # (the per-kernel launch setup) would resolve to the real kernel's copy.
    tag = "_planted_" + "".join(c if c.isalnum() else "_" for c in name)
    src = src.replace(
        "namespace sm70_qsa_grouped_prefill", "namespace sm70_qsa_grouped_prefill" + tag
    )
    src = src.replace(
        "namespace k = sm70_qsa_grouped_prefill;",
        f"namespace k = sm70_qsa_grouped_prefill{tag};",
    )
    src = src.replace("Sm70QsaGroupedPrefill", "Sm70QsaGroupedPrefill" + tag)
    tmp = tempfile.mkdtemp(prefix="qsa_planted_")
    path = os.path.join(tmp, "sm70_qsa_grouped_prefill.cuh")
    with open(path, "w") as f:
        f.write(src)
    module = load_jit(
        "sm70_qsa_grouped_prefill_planted",
        name.replace(" ", "_"),
        cuda_files=[path],
        cuda_wrappers=[("run", f"Sm70QsaGroupedPrefill{tag}::run")],
        extra_cuda_cflags=["-O3"],
    )

    def op(q, k, v, req_to_token, req_indices, indices, seq_lens, scale):
        out = torch.empty_like(q)
        flags = torch.empty(q.shape[0] // 16 + 2, dtype=torch.int32, device=q.device)
        module.run(
            q,
            k,
            v,
            req_to_token,
            req_indices,
            indices,
            seq_lens,
            out,
            flags,
            scale / math.log(2.0),
        )
        return out

    return op


@unittest.skipUnless(_sm70(), "SM70 QSA grouped prefill requires an NVIDIA V100")
class TestPlantedBugs(CustomTestCase, _Checks):
    def test_planted_bugs_are_caught(self):
        for name, edits, check in _PLANTED_BUGS:
            with self.subTest(bug=name):
                self.op = _planted_op(name, edits)
                with self.assertRaises(AssertionError, msg=f"{check} missed: {name}"):
                    getattr(self, check)()
                print(f"planted bug caught by {check}: {name}")


if __name__ == "__main__":
    unittest.main()
