"""Error of the GDN chunked prefill against a float64 reference: HMMA port vs TileLang.

For each synthetic case (``sglang.test.kernels.gdn_chunk_prefill.make_case``) prints
max / RMS error of the output, the final state and every chunk-start checkpoint for
the HMMA port (``sm70_gdn_chunk_prefill``) and the frozen TileLang pair, against the
float64 token-by-token reference from the prepared kernel inputs ("core"; isolates the
chunk kernels) and, with ``--from-raw``, from the raw fp16 inputs ("full"; includes the
shared q/k norm and gate preparation). ``ratio`` = port RMS / TileLang RMS.

Run on a V100:
    python test/manual/kernels/attention/report_sm70_gdn_chunk_numerics.py [--quick]
"""

from __future__ import annotations

import argparse
import itertools

import torch

from sglang.test.kernels import gdn_chunk_prefill as G

LENGTHS = [[64], [65], [129], [448], [449], [4096], [8100], [73, 4023], [503, 521, 3072]]


def report(case: G.Case, from_raw: bool) -> dict:
    prepared = G.prepare(case)
    port = G.run_port(case, prepared)
    tl = G.run_tilelang(case, prepared)
    torch.cuda.synchronize()
    rows = {}
    for mode in ("core", "full") if from_raw else ("core",):
        ref = G.reference_float64(case, prepared, from_raw=mode == "full")
        ep = G.errors(port, ref, case)
        et = G.errors(tl, ref, case)
        rows[mode] = (ep, et)
        ratio = " ".join(
            f"{name} {ep[name + '_rms'] / max(et[name + '_rms'], 1e-30):.3f}"
            for name in ("out", "state", "ckpt")
        )
        print(f"{case.tag} [{mode}]")
        print(f"    port     {G.format_errors(ep)}")
        print(f"    tilelang {G.format_errors(et)}")
        print(f"    ratio    {ratio}")
    same = {
        name: torch.equal(port[name], tl[name]) for name in ("output", "state", "checkpoints")
    }
    print(f"    bit-identical: {same}")
    return rows, same


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="T <= 4096, fp16 pool only")
    parser.add_argument("--from-raw", action="store_true")
    parser.add_argument("--value-heads", type=int, nargs="+", default=[8, 12])
    args = parser.parse_args()
    lengths = [x for x in LENGTHS if sum(x) <= 4096] if args.quick else LENGTHS
    dtypes = [torch.float16] if args.quick else [torch.float16, torch.float32]
    cases = []
    for hv, lens, initial, dtype in itertools.product(
        args.value_heads, lengths, ("random", "zero"), dtypes
    ):
        cases.append(dict(lengths=lens, value_heads=hv, state_dtype=dtype, initial=initial))
    for hv, lens in itertools.product(args.value_heads, ([4096], [503, 521, 3072])):
        cases.append(dict(lengths=lens, value_heads=hv, predictable=True))
    identical = {"output": 0, "state": 0, "checkpoints": 0}
    worst = {}
    for seed, spec in enumerate(cases, start=1):
        rows, same = report(G.make_case(seed=seed, **spec), args.from_raw)
        for name, flag in same.items():
            identical[name] += flag
        for mode, (ep, et) in rows.items():
            for name in ("out", "state", "ckpt"):
                ratio = ep[name + "_rms"] / max(et[name + "_rms"], 1e-30)
                worst[(mode, name)] = max(worst.get((mode, name), 0.0), ratio)
    print(f"== {len(cases)} cases; bit-identical port vs TileLang: {identical}")
    print("== largest port/TileLang RMS ratio: " + ", ".join(
        f"{mode} {name} {ratio:.3f}" for (mode, name), ratio in sorted(worst.items())
    ))


if __name__ == "__main__":
    main()
