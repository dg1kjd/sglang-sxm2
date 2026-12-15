#!/usr/bin/env python3
"""Alcohol screening: a vision and reasoning sign-off test for a served model.

Each puzzle is a word game board drawn with PIL: letter tiles on a grid, one
slot outlined in yellow (some of its cells already hold letters from crossing
words), and a rack of seven tiles below the board. The model must read the
board and the rack, find the one English word that fills the slot with rack
tiles, and stop. A model whose numerics are off (too much quantization noise,
like too much alcohol) misreads letters, proposes words that do not fit, or
keeps checking and never answers. Every puzzle has exactly one answer among
~370k English words (checked with --check --wordlist).

Requests send no sampling parameters, so each model runs with the defaults
from its generation_config.json; --param sets request fields for a model that
ships none (DeepSeek-V4.1-Flash-1214: --param temperature=1 top_p=1.0
'chat_template_kwargs={"thinking": true}'). A run passes when the final ANSWER
is the key and the reply finished before --max-tokens.

Models differ a lot (some misread the slot, some loop), so a release is judged
against the model's accepted earlier run (--baseline, its results.json): FAIL
when passes fall by --max-pass-drop or more, or runs at the token cap rise by
--max-cap-rise or more. Without --baseline the run is only recorded. Requests
that fail outright (HTTP, timeout) always give a nonzero exit code.

    python3 scripts/testbench/alcohol_screening.py --port 11435 --repeats 3
    python3 scripts/testbench/alcohol_screening.py --check [--wordlist words.txt]
    python3 scripts/testbench/alcohol_screening.py --render-only --out DIR [--upscale 2]
"""

from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures as cf
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

SIZE = 11  # board cells per side

PROMPT = (
    "This is a word game in progress. The cells outlined in yellow on the board form one "
    "slot that must be filled; read it left to right if it runs across, top to bottom if it "
    "runs down. Some of its cells already hold letters from words on the board. My tiles are "
    "on the rack below the board. Using only my tiles, each tile at most once, fill the empty "
    "cells of the slot so that the whole slot spells one common English word. What is the "
    "word? End your reply with a line of the form ANSWER: WORD"
)

# Words are (word, row, col, "H" or "V"). The slot's fixed letters come from
# the crossing words; decoys are elsewhere on the board and touch nothing.
PUZZLES = [
    {
        "name": "jungle",
        "answer": "JUNGLE",
        "slot": (5, 2, "H"),
        "rack": "GNJTKME",
        "words": [("HOUSE", 3, 3, "V"), ("BLUE", 4, 6, "V"), ("RIVER", 1, 2, "H"), ("MOON", 6, 9, "V")],
        "style": "clean",
    },
    {
        "name": "lantern",
        "answer": "LANTERN",
        "slot": (2, 5, "V"),
        "rack": "YFSERAN",
        "words": [("GLOW", 2, 4, "H"), ("STAR", 5, 4, "H"), ("SNOW", 8, 4, "H"), ("TREE", 0, 0, "H"), ("BIRD", 3, 9, "V")],
        "style": "clean",
    },
    {
        "name": "thunder",
        "answer": "THUNDER",
        "slot": (6, 1, "H"),
        "rack": "RNLUNET",
        "words": [("CHAIR", 5, 2, "V"), ("CODE", 4, 5, "V"), ("LAMP", 1, 4, "H"), ("FISH", 7, 9, "V")],
        "style": "photo",
    },
    {
        "name": "forest",
        "answer": "FOREST",
        "slot": (1, 4, "V"),
        "rack": "LRSGTMO",
        "words": [("GIFT", 1, 2, "H"), ("BEAR", 4, 3, "H"), ("CLOUD", 9, 1, "H"), ("KITE", 0, 9, "V")],
        "style": "photo",
    },
    {
        "name": "blanket",
        "answer": "BLANKET",
        "slot": (3, 2, "H"),
        "rack": "VLARKYE",
        "words": [("ROBOT", 1, 2, "V"), ("SNAKE", 2, 5, "V"), ("TOY", 3, 8, "V"), ("PEAR", 9, 0, "H"), ("MILK", 6, 10, "V")],
        "style": "clean",
    },
]


def _cells(word: str, row: int, col: int, d: str):
    for i, ch in enumerate(word):
        yield (row + i, col) if d == "V" else (row, col + i), ch


def board_of(p: dict) -> dict:
    """Letters on the board before the move: {(row, col): letter}."""
    grid: dict = {}
    for w in p["words"]:
        for pos, ch in _cells(*w):
            if grid.get(pos, ch) != ch:
                raise ValueError(f"{p['name']}: {w[0]} clashes at {pos}")
            grid[pos] = ch
    return grid


def slot_cells(p: dict) -> list:
    r, c, d = p["slot"]
    return [pos for pos, _ in _cells(p["answer"], r, c, d)]


def pattern_of(p: dict) -> str:
    grid = board_of(p)
    return "".join(grid.get(pos, "_") for pos in slot_cells(p))


def fits(p: dict, word: str) -> bool:
    """The word matches the slot's fixed letters and the rack covers the rest."""
    pat = pattern_of(p)
    if len(word) != len(pat):
        return False
    need = collections.Counter()
    for ch, fixed in zip(word, pat):
        if fixed == "_":
            need[ch] += 1
        elif ch != fixed:
            return False
    return not (need - collections.Counter(p["rack"]))


def check_puzzle(p: dict, words: set | None) -> list:
    """Board consistency: every run of two or more letters on the solved board is a
    placed word or the slot, the slot reads the key, and the key is the only fit."""
    errs = []
    grid = board_of(p)
    solved = dict(grid)
    for pos, ch in zip(slot_cells(p), p["answer"]):
        if grid.get(pos, ch) != ch:
            errs.append(f"slot letter {ch} at {pos} differs from the board's {grid[pos]}")
        solved[pos] = ch
    if not all(0 <= r < SIZE and 0 <= c < SIZE for r, c in solved):
        errs.append("a letter lies outside the board")
    placed = {w[0] for w in p["words"]} | {p["answer"]}
    for d in "HV":
        for a in range(SIZE):
            run = ""
            for b in range(SIZE + 1):
                pos = (a, b) if d == "H" else (b, a)
                ch = solved.get(pos) if b < SIZE else None
                if ch:
                    run += ch
                    continue
                if len(run) >= 2 and run not in placed:
                    errs.append(f"stray {d} run {run!r}")
                run = ""
    if not fits(p, p["answer"]):
        errs.append("the rack does not cover the key")
    if words is not None:
        others = sorted(w for w in words if w != p["answer"] and fits(p, w))
        if others:
            errs.append(f"other words fit: {others[:10]}")
    return errs


# ---------------------------------------------------------------- rendering


def _font(size: int):
    from PIL import ImageFont

    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def _tile(draw, x: int, y: int, s: int, ch: str, font) -> None:
    draw.rounded_rectangle([x + 3, y + 5, x + s - 1, y + s + 1], radius=7, fill=(120, 96, 60))
    draw.rounded_rectangle([x + 2, y + 2, x + s - 3, y + s - 3], radius=7, fill=(243, 226, 184))
    draw.text((x + s / 2, y + s / 2), ch, font=font, fill=(60, 40, 20), anchor="mm")


def render(p: dict):
    from PIL import Image, ImageDraw

    cell, margin = 64, 36
    board_px = cell * SIZE
    width, height = board_px + 2 * margin, board_px + 2 * margin + 150
    img = Image.new("RGB", (width, height), (235, 232, 224))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([margin - 12, margin - 12, margin + board_px + 12, margin + board_px + 12], radius=14, fill=(46, 104, 88))
    font = _font(36)
    grid = board_of(p)
    for r in range(SIZE):
        for c in range(SIZE):
            x, y = margin + c * cell, margin + r * cell
            draw.rectangle([x + 1, y + 1, x + cell - 2, y + cell - 2], fill=(206, 226, 218))
            if (r, c) in grid:
                _tile(draw, x, y, cell, grid[(r, c)], font)
    for r, c in slot_cells(p):
        x, y = margin + c * cell, margin + r * cell
        draw.rectangle([x - 1, y - 1, x + cell, y + cell], outline=(242, 194, 0), width=6)
    rack_y = margin + board_px + 40
    rack_w = 7 * 78 + 30
    rx = (width - rack_w) // 2
    draw.rounded_rectangle([rx, rack_y + 62, rx + rack_w, rack_y + 92], radius=6, fill=(139, 90, 43))
    for i, ch in enumerate(p["rack"]):
        _tile(draw, rx + 15 + i * 78, rack_y, 70, ch, font)
    if p["style"] == "photo":
        img = _photo(img, seed=sum(map(ord, p["name"])))
    return img


def _photo(img, seed: int):
    """Tilt, uneven light, blur, sensor noise and JPEG, like a phone picture."""
    import numpy as np
    from PIL import Image, ImageFilter

    w, h = img.size
    img = img.rotate(-3.5, resample=Image.BICUBIC, expand=True, fillcolor=(96, 78, 62))
    w2, h2 = img.size
    # Mild keystone: the top edge appears narrower than the bottom.
    k = 0.035
    coeffs = _perspective_coeffs(
        [(0, 0), (w2, 0), (w2, h2), (0, h2)],
        [(w2 * k, 0), (w2 * (1 - k), 0), (w2, h2), (0, h2)],
    )
    img = img.transform((w2, h2), Image.PERSPECTIVE, coeffs, Image.BICUBIC, fillcolor=(96, 78, 62))
    a = np.asarray(img).astype(np.float32)
    yy, xx = np.mgrid[0:h2, 0:w2]
    light = 0.78 + 0.3 * (xx / w2) * (1 - 0.4 * yy / h2)
    a *= light[..., None]
    a += np.random.default_rng(seed).normal(0, 7, a.shape)
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    img = img.filter(ImageFilter.GaussianBlur(1.1)).resize((int(w2 * 0.85), int(h2 * 0.85)), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=55)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def _perspective_coeffs(src, dst):
    import numpy as np

    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([u, v, 1, 0, 0, 0, -x * u, -x * v])
        rows.append([0, 0, 0, u, v, 1, -y * u, -y * v])
    b = np.array([c for pt in src for c in pt], dtype=float)
    return np.linalg.solve(np.array(rows, dtype=float), b).tolist()


def image_url(img) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- running


def _post(base: str, payload: dict, timeout: int) -> dict:
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def run_one(base: str, model: str, p: dict, url: str, max_tokens: int, timeout: int, params: dict) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": PROMPT}]}],
        "max_tokens": max_tokens,
        **params,
    }
    t0 = time.time()
    try:
        d = _post(base, payload, timeout)
    except Exception as e:  # noqa: BLE001 - report the failure as this run's result
        return {"puzzle": p["name"], "verdict": "error", "error": repr(e)[:300], "seconds": round(time.time() - t0, 1)}
    secs = time.time() - t0
    ch = d["choices"][0]
    msg = ch["message"]
    content = msg.get("content") or ""
    usage = d.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    found = re.findall(r"ANSWER:\s*[*_`\"']*\s*([A-Za-z]+)", content)
    answer = found[-1].upper() if found else None
    if ch.get("finish_reason") == "length":
        verdict = "cap"  # still going at the token cap: the failure this test exists for
    elif answer is None:
        verdict = "no answer"
    elif answer == p["answer"]:
        verdict = "pass"
    elif fits(p, answer):
        verdict = "fits, check by hand"
    else:
        verdict = "wrong"
    reasoning = msg.get("reasoning_content") or ""
    return {
        "puzzle": p["name"],
        "key": p["answer"],
        "answer": answer,
        "verdict": verdict,
        "why": why_wrong(p, answer) if verdict == "wrong" else None,
        "finish_reason": ch.get("finish_reason"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": details.get("reasoning_tokens", usage.get("reasoning_tokens")),
        "seconds": round(secs, 1),
        "content_tail": content[-400:],
        "reasoning_chars": len(reasoning),
        "reply": f"=== reasoning\n{reasoning}\n=== content\n{content}\n",
    }


def why_wrong(p: dict, word: str) -> str:
    """Tells a misread board (length, fixed letters) from a misread or misused rack."""
    pat = pattern_of(p)
    if len(word) != len(pat):
        return f"{len(word)} letters, the slot has {len(pat)}"
    bad = [f"{fixed} at {i + 1}" for i, (ch, fixed) in enumerate(zip(word, pat)) if fixed != "_" and ch != fixed]
    if bad:
        return "misses the fixed " + ", ".join(bad)
    need = collections.Counter(ch for ch, fixed in zip(word, pat) if fixed == "_")
    return "needs tiles not on the rack: " + "".join(sorted((need - collections.Counter(p["rack"])).elements()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=11435)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=0, help="0: the server's max_running_requests")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per request")
    ap.add_argument("--baseline", help="results.json of the model's accepted earlier run, same puzzles and repeats")
    ap.add_argument("--max-pass-drop", type=int, default=3, help="FAIL at this many fewer passes than the baseline")
    ap.add_argument("--max-cap-rise", type=int, default=2, help="FAIL at this many more runs at the cap than the baseline")
    ap.add_argument("--only", nargs="+", help="puzzle names")
    ap.add_argument("--param", nargs="+", default=[], metavar="KEY=VALUE", help="request fields sent with each request (sampling, chat_template_kwargs)")
    ap.add_argument("--out", help="directory for images and results")
    ap.add_argument("--check", action="store_true", help="check the boards, no server")
    ap.add_argument("--wordlist", help="with --check: one word per line; every other fit is an error")
    ap.add_argument("--render-only", action="store_true", help="write the images to --out and stop")
    ap.add_argument("--upscale", type=int, default=1, help="enlarge the finished images N times (bicubic): same content, more image tokens per board cell")
    a = ap.parse_args()
    puzzles = [p for p in PUZZLES if not a.only or p["name"] in a.only]
    params = {k: json.loads(v) for k, v in (kv.split("=", 1) for kv in a.param)}
    baseline = json.loads(Path(a.baseline).read_text()) if a.baseline else None

    if a.check:
        words = None
        if a.wordlist:
            words = {w.strip().upper() for w in open(a.wordlist, encoding="utf-8", errors="ignore") if w.strip().isalpha()}
        bad = 0
        for p in puzzles:
            errs = check_puzzle(p, words)
            bad += bool(errs)
            print(f"{p['name']:8} {pattern_of(p)}  rack {p['rack']}  {'OK' if not errs else '; '.join(errs)}")
        return 1 if bad else 0

    out = Path(a.out or f"alcohol_screening_{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    images = {}
    for p in puzzles:
        img = render(p)
        if a.upscale > 1:
            img = img.resize((img.width * a.upscale, img.height * a.upscale), resample=3)  # 3 = PIL BICUBIC
        img.save(out / f"{p['name']}.png")
        images[p["name"]] = image_url(img)
    if a.render_only:
        print(f"images in {out}")
        return 0

    base = f"http://{a.host}:{a.port}"
    with urllib.request.urlopen(base + "/v1/models", timeout=30) as resp:
        model = json.load(resp)["data"][0]["id"]
    with urllib.request.urlopen(base + "/server_info", timeout=30) as resp:
        info = json.load(resp)
    # More requests than the server runs at once would only queue, and the queue time counts against --timeout.
    concurrency = a.concurrency or info.get("max_running_requests") or 1
    print(
        f"model {model} ({info.get('model_path')}), {len(puzzles)} puzzles x {a.repeats}, "
        f"{concurrency} at a time, max_tokens {a.max_tokens}, sampling {params or 'model defaults'}, results in {out}",
        flush=True,
    )
    (out / "replies").mkdir(exist_ok=True)
    jobs = [(p, i) for i in range(a.repeats) for p in puzzles]
    results = []
    t0 = time.time()
    with cf.ThreadPoolExecutor(concurrency) as ex:
        futs = {ex.submit(run_one, base, model, p, images[p["name"]], a.max_tokens, a.timeout, params): (p, i) for p, i in jobs}
        for f in cf.as_completed(futs):
            r = f.result()
            r["repeat"] = futs[f][1]
            (out / "replies" / f"{r['puzzle']}-{r['repeat']}.txt").write_text(r.pop("reply", r.get("error", "")))
            results.append(r)
            print(
                f"  {r['puzzle']:8} #{r['repeat']} {r['verdict']:20} answer={r.get('answer')} "
                f"tokens={r.get('completion_tokens')} think={r.get('reasoning_tokens')} {r['seconds']}s"
                + (f" ({r['why']})" if r.get("why") else ""),
                flush=True,
            )
    results.sort(key=lambda r: (r["puzzle"], r["repeat"]))
    n_pass = sum(r["verdict"] == "pass" for r in results)
    n_cap = sum(r["verdict"] == "cap" for r in results)
    n_err = sum(r["verdict"] == "error" for r in results)
    print(f"\n{'puzzle':8} {'pass':>5} {'median tokens':>14} {'median s':>9}  answers")
    for p in puzzles:
        rs = [r for r in results if r["puzzle"] == p["name"]]
        toks = sorted(r.get("completion_tokens") or 0 for r in rs)
        secs = sorted(r["seconds"] for r in rs)
        print(
            f"{p['name']:8} {sum(r['verdict'] == 'pass' for r in rs):>2}/{len(rs):<2} {toks[len(toks) // 2]:>14} "
            f"{secs[len(secs) // 2]:>9}  {', '.join(str(r.get('answer')) for r in rs)}"
        )
    result, why = judge(n_pass=n_pass, n_cap=n_cap, n_runs=len(results), baseline=baseline, args=a)
    if n_err:
        result, why = "FAIL", f"{n_err} requests failed (HTTP or timeout); {why}"
    summary = {
        "model": model,
        "model_path": info.get("model_path"),
        "concurrency": concurrency,
        "sampling": params or "model defaults",
        "passed": n_pass,
        "runs": len(results),
        "at_cap": n_cap,
        "errors": n_err,
        "max_tokens": a.max_tokens,
        "upscale": a.upscale,
        "wall_seconds": round(time.time() - t0, 1),
        "baseline": a.baseline,
        "result": result,
    }
    (out / "results.json").write_text(json.dumps({"summary": summary, "runs": results}, indent=1))
    print(f"\n{result}: {n_pass}/{len(results)} pass, {n_cap} at the cap; {why} ({out}/results.json)")
    return 1 if result == "FAIL" else 0


def judge(*, n_pass: int, n_cap: int, n_runs: int, baseline: dict | None, args) -> tuple[str, str]:
    if baseline is None:
        return "RECORDED", "no baseline given"
    runs = baseline["runs"]
    if len(runs) != n_runs:
        return "FAIL", f"baseline has {len(runs)} runs, this run {n_runs}: use the same puzzles and repeats"
    base_pass = sum(r["verdict"] == "pass" for r in runs)
    base_cap = sum(r["verdict"] == "cap" for r in runs)
    why = f"baseline {base_pass}/{len(runs)} pass, {base_cap} at the cap"
    if base_pass - n_pass >= args.max_pass_drop or n_cap - base_cap >= args.max_cap_rise:
        return "FAIL", why
    return "PASS", why


if __name__ == "__main__":
    sys.exit(main())
