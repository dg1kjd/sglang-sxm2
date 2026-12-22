"""Mutation check for the SM70 GDN chunked prefill tests.

Builds deliberately broken copies of ``sm70_gdn_chunk_prefill.cu`` (each into its
own build directory) and runs every ``check_*`` of
test/registered/kernels/ops/attention/test_sm70_gdn_chunk_prefill.py on each. A
mutation that no check catches means the tests miss that kind of bug.

Run on a V100:
    python test/manual/kernels/attention/mutate_sm70_gdn_chunk_prefill.py [--only NAME ...]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import pathlib
import traceback

import torch

from sglang.kernels.ops.attention import sm70_gdn_chunk_prefill as port

_TEST = (
    pathlib.Path(__file__).resolve().parents[3]
    / "registered/kernels/ops/attention/test_sm70_gdn_chunk_prefill.py"
)

# name -> list of (old, new, expected count). Each old text must occur exactly that often.
MUTATIONS = {
    # Kernel 2: the barrier between delta (written by warps 0-3) and A_b delta (reads all rows).
    "drop delta barrier": [
        ("    __syncthreads();  // B2: delta ready\n", "\n", 1),
    ],
    # Kernel 2: the barrier before the next chunk's K/A/V/g overwrite the current ones.
    "drop next-chunk barrier": [
        ("      __syncthreads();  // B4: every warp is done with s_k, s_vsc and g_last\n", "\n", 1),
    ],
    # Kernel 3 reads the chunk-start state of the next / previous chunk.
    "kernel 3 reads H of chunk +1": [
        ("static_cast<int64_t>(chunk_offsets[seq]) + loc_c;", "static_cast<int64_t>(chunk_offsets[seq]) + loc_c + 1;", 1),
    ],
    "kernel 3 reads H of chunk -1": [
        ("static_cast<int64_t>(chunk_offsets[seq]) + loc_c;", "static_cast<int64_t>(chunk_offsets[seq]) + max(loc_c - 1, 0);", 1),
    ],
    # Kernel 2 treats every row of a partial (tail) chunk as valid.
    "skip the tail mask": [
        ("  return r < valid_t;\n", "  return r < kBT;\n", 1),
    ],
    # Kernel 2 stores each chunk's end state as its checkpoint: row c gets the state at
    # the start of chunk c + 1 (the last row is left unwritten).
    "checkpoint at chunk end": [
        (
            "      __half* dst = ckpt_out + ((ckpt_row * Hv + hv) * kDim + vb * 16) * kDim;\n",
            "      __half* dst = ckpt_out + (((lc > 0 ? ckpt_row - 1 : ckpt_row) * Hv + hv) * kDim + vb * 16) * kDim;\n",
            1,
        ),
    ],
    # The gate cumsum rounded to fp16 where kernel 2 loads it.
    "g rounded to fp16": [
        (
            "      rg = __ldg(g_cumsum + (static_cast<int64_t>(ct0) + tid) * Hv + hv);\n",
            "      rg = __half2float(__float2half_rn(__ldg(g_cumsum + (static_cast<int64_t>(ct0) + tid) * Hv + hv)));\n",
            1,
        ),
    ],
    # The state is not decayed between chunks.
    "drop the decay of H": [
        ("    for (int i = 0; i < 8; ++i) h[i] = h[i] * decay;\n", "\n", 1),
    ],
}


def _mutated_source(edits) -> str:
    src = port._SRC_PATH.read_text()
    for old, new, count in edits:
        found = src.count(old)
        if found != count:
            raise SystemExit(f"mutation text found {found} times, expected {count}: {old!r}")
        src = src.replace(old, new)
    return src


def _load_checks():
    spec = importlib.util.spec_from_file_location("gdn_chunk_tests", _TEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CHECKS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", default=None)
    args = parser.parse_args()
    checks = _load_checks()
    names = args.only or list(MUTATIONS)
    summary = {}
    for name in names:
        src = _mutated_source(MUTATIONS[name])
        tag = hashlib.sha1(src.encode()).hexdigest()[:10]
        ext = port.load_extension(src, name=f"gdnpf_mut_{tag}")
        failed = []
        for check in checks:
            try:
                check(ext)
                torch.cuda.synchronize()
            except Exception as exc:  # noqa: BLE001 - any failure counts as caught
                first = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
                failed.append(f"{check.__name__}: {first[:160]}")
                if isinstance(exc, torch.cuda.OutOfMemoryError) or "CUDA error" in str(exc):
                    traceback.print_exc()
                    break
        summary[name] = failed
        print(f"== {name}: caught by {len(failed)} of {len(checks)} checks")
        for line in failed:
            print(f"     {line}")
    missed = [n for n, f in summary.items() if not f]
    print("missed mutations:", missed or "none")


if __name__ == "__main__":
    main()
