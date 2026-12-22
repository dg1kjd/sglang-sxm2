"""Replay captured chunked GDN prefill inputs through the HMMA port and TileLang.

Reads files written by ``sglang.srt.layers.attention.linear.kernels.gdn_capture``
(``SGLANG_DEBUG_GDN_CAPTURE_DIR``), rebuilds the call (production preparation, chunk
tables, the captured pool state of each sequence) and prints, per file, the max / RMS
error of output, final state and checkpoints of both kernels against the float64
token-by-token reference, and whether the two kernels agree bit for bit.

Run on a V100:
    python test/manual/kernels/attention/replay_sm70_gdn_capture.py \
        CAPTURE.pt [...] [--from-raw]
"""

from __future__ import annotations

import argparse

import torch

from sglang.test.kernels import gdn_chunk_prefill as G


def load_case(path: str) -> G.Case:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("version") != 1:
        raise SystemExit(f"{path}: unknown capture format {data.get('version')}")
    hv = data["value_heads"]
    mixed = data["mixed_qkv"]
    hq = (mixed.shape[1] - hv * G.DIM) // (2 * G.DIM)
    if hq != G.Q_HEADS or abs(data["scale"] - G.SCALE) > 1e-12:
        raise SystemExit(
            f"{path}: {hq} key heads, scale {data['scale']}; "
            "the helpers assume 4 and 128^-0.5"
        )
    if mixed.dtype != torch.float16 or data["gate_a"].dtype != torch.float16:
        raise SystemExit(f"{path}: expected fp16 activations and gates")
    cu = data["cu_seqlens"].to(torch.int32)
    lengths = (cu[1:] - cu[:-1]).tolist()
    slots = data["state_indices"]
    # Sequence i reads row i of the captured states; padding sequences keep slot -1.
    rows = torch.arange(len(lengths), dtype=torch.int32)
    remapped = torch.where(slots >= 0, rows, -1)
    dev = dict(device="cuda")
    return G.Case(
        lengths=lengths,
        value_heads=hv,
        mixed_qkv=mixed.to(**dev).contiguous(),
        gate_a=data["gate_a"].to(**dev).contiguous(),
        gate_b=data["gate_b"].to(**dev).contiguous(),
        a_log=data["a_log"].float().to(**dev),
        dt_bias=data["dt_bias"].to(**dev),
        cu_seqlens=cu.to(**dev),
        state_indices=remapped.to(torch.int32).to(**dev),
        initial_state=data["initial_states"].to(**dev).contiguous(),
        tag=f"layer {data['layer_id']} call {data['call']} lens={lengths} Hv={hv} "
        f"pool {str(data['initial_states'].dtype).replace('torch.', '')}",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--from-raw", action="store_true")
    args = parser.parse_args()
    for path in args.paths:
        case = load_case(path)
        prepared = G.prepare(case)
        port = G.run_port(case, prepared)
        tilelang = G.run_tilelang(case, prepared)
        torch.cuda.synchronize()
        g = prepared["g"][0]
        state_rms = case.initial_state.float().pow(2).mean().sqrt().item()
        print(
            f"{path}\n  {case.tag}; g cumsum min {g.min().item():.3g}, "
            f"initial state rms {state_rms:.3g}"
        )
        for mode in ("core", "full") if args.from_raw else ("core",):
            ref = G.reference_float64(case, prepared, from_raw=mode == "full")
            for name, result in (("port    ", port), ("tilelang", tilelang)):
                errors = G.format_errors(G.errors(result, ref, case))
                print(f"  [{mode}] {name} {errors}")
        # Rows and chunks of padding sequences (slot -1) are not written by TileLang.
        real = (case.state_indices >= 0).tolist()
        cu = case.cu_seqlens.tolist()
        offs = prepared["chunk_offsets"].tolist()
        seqs = [i for i in range(len(case.lengths)) if real[i]]
        rows = torch.cat([torch.arange(cu[i], cu[i + 1]) for i in seqs]).cuda()
        chunks = torch.cat([torch.arange(offs[i], offs[i + 1]) for i in seqs]).cuda()
        same = {
            "output": torch.equal(port["output"][:, rows], tilelang["output"][:, rows]),
            "state": torch.equal(port["state"], tilelang["state"]),
            "checkpoints": torch.equal(
                port["checkpoints"][:, chunks], tilelang["checkpoints"][:, chunks]
            ),
        }
        print(f"  bit-identical port vs tilelang: {same}")


if __name__ == "__main__":
    main()
