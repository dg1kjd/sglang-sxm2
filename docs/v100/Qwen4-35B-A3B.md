# Qwen4-35B-A3B on 4× V100

Qwen's official checkpoint, served unquantized: the BF16 weights run in fp16 on four V100s with the model's full 1,048,576-token context. Image and video input included. local-inference-lab's NVFP4 checkpoint runs too, with the full 1M context: ~274 tok/s with MTP, and ~483 tok/s on code (~253 on mixed text) with RadixArk's DFlash2 draft (`dflash` mode, recommended for NVFP4).

## Get the model

```bash
# `hf` comes with the venv (huggingface_hub is in requirements.txt).
hf download Qwen/Qwen4-35B-A3B \
  --revision 849378c8db0d4537b7c6731738147378729d8920 \
  --local-dir ~/models/Qwen4-35B-A3B

export QWEN4_MODEL=~/models/Qwen4-35B-A3B

# Or the NVFP4 checkpoint (32 GiB). Its .py files are the official remote code, which the script does not load.
hf download local-inference-lab/Qwen4-35B-A3B-NVFP4 \
  --revision d4288c411cc6b413f746a7c3ff4f6d22a197766d \
  --exclude "*.py" --local-dir ~/models/Qwen4-35B-A3B-NVFP4-QAD

export QWEN4_MODEL=~/models/Qwen4-35B-A3B-NVFP4-QAD

# For `dflash` mode: RadixArk's DFlash2 draft (0.8 GiB), next to the model directory.
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 \
  --exclude "*.py" --local-dir ~/models/Qwen4-35B-A3B-Dflash2
```

Or set `SGLANG_V100_FETCH_WEIGHTS=1` when you start the serve script: it downloads the pinned revision into the model directory (the NVFP4 checkpoint when the directory name contains NVFP4, else the BF16 one) if that does not exist yet, and checks every file's size and safetensors header before the first load. In `dflash` mode it fetches the draft the same way.

| | |
|---|---|
| checkpoint | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), revision `849378c8db`; NVFP4: [`local-inference-lab/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4), revision `d4288c411c` (their `step5250`) |
| model | 35B MoE, 3B active: 40 layers (30 Gated DeltaNet, 10 sparse full attention), 256 experts, top-8, hyper-connections, n-gram (PLE) table |
| weights | BF16, 106 GiB with the 38 GiB PLE table; served in fp16 (`--dtype float16`, Volta has no BF16), fp16 KV cache. NVFP4: 32 GiB (NVFP4 experts and PLE table; MXFP8 attention, GDN, shared experts and lm_head), trained by quantization-aware distillation from the BF16 model |

**The NVFP4 checkpoint changed on 2026-12-22.** local-inference-lab replaced the contents of its repository, and the revision we used before (`42496ec4a7`) can no longer be downloaded. The new one is a quantization-aware distilled checkpoint, which its authors still call work in progress. Before switching we ran our release tests on it: long-context search 5/5 at 1M tokens and tool calls pass, as with the old one; GSM8K (200 questions) gives 97.0% (`mtp`) and 97.5% (`dflash`), where the old one gave 97.5% and 98.5% in two `mtp` runs; our picture word game 15 of 15, before 14 of 15. The DFlash2 draft's proposals fit the new weights a little less often: 483 tok/s on code against 517 on the same engine code. On mixed text there is no loss (253 tok/s, 247 before). If you still have the old files, they keep working: point `QWEN4_MODEL` at them.

The checkpoint's own tokenizer and processor are remote code (`tokenization_qwen4.py`, `processing_qwen4.py`). The script loads none of it: it uses the Jinja tokenizer the checkpoint ships in `tokenizer-compat/`, and transformers' Qwen3-VL processor with the checkpoint's own image and video settings in place of `processing_qwen4.py` (it expands the image and video placeholders the same way).

## Run

```bash
bash scripts/serve_qwen4_35b_a3b_v100.sh          # full 1M context
bash scripts/serve_qwen4_35b_a3b_v100.sh mtp      # built-in MTP, ~2x decode, ~917k context
bash scripts/serve_qwen4_35b_a3b_v100.sh dflash   # NVFP4: DFlash2 draft, 8-token blocks, full 1M context
```

`dflash` (`QWEN4_DFLASH_MODEL`, default `Qwen4-35B-A3B-Dflash2` next to the model) is measured on the NVFP4 checkpoint;
use `mtp` with the BF16 checkpoint.

Four GPUs of one NVLink domain (`QWEN4_GPUS`, default `0,1,2,3`), port 11435 (`SGLANG_V100_PORT`). Ready in 2 to 3 minutes once the JIT kernels are built; the first launch on a machine builds them and takes about 16 minutes.

## Talking to it

```bash
# OpenAI-compatible
curl http://127.0.0.1:11435/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}],"max_tokens":1024}'

# Anthropic Messages API — Claude Code connects to this directly
curl http://127.0.0.1:11435/v1/messages \
  -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"qwen4-35b-a3b","max_tokens":1024,"messages":[{"role":"user","content":"Hello"}]}'
```

Thinking is on by default, at effort `high`. `reasoning_effort` (OpenAI) or `output_config.effort` (Anthropic) picks `low`, `high` or `xhigh`; `"none"`, `"chat_template_kwargs": {"enable_thinking": false}` or Anthropic `thinking: {"type": "disabled"}` turns it off ([Reasoning effort](Reasoning-Effort.md)). An empty `content` alongside a large `completion_tokens` means the reply hit `max_tokens` while still thinking. Raise the limit.

Tool calls stream as `tool_calls` (OpenAI) and `tool_use` blocks (Anthropic), parsed by the `qwen4` tool-call parser.

**Sampling.** Temperature 1.0, top_k 20 and top_p 0.95 come from the model's `generation_config.json` and apply to requests that do not set them.

## Measured performance

2026-12-22, except where a date is given,
`scripts/serve_qwen4_35b_a3b_v100.sh`: 4× V100-SXM2-32GB, NVLink, TP=4, defaults. NVFP4 is
`local-inference-lab/Qwen4-35B-A3B-NVFP4` (revision `d4288c411c`); the script
detects it from `hf_quant_config.json`.

| | BF16, target only | BF16, `mtp` | NVFP4, `mtp` | NVFP4, `dflash` |
|---|---:|---:|---:|---:|
| KV pool (fp16) | 1,093,824 tokens † | 917,504 tokens | 1,811,584 tokens | 1,574,208 tokens |
| context | 1,048,576 | 917,504 (the pool) | 1,048,576 | 1,048,576 |
| decode, one stream, code prompt, temperature 0 | 71.8 tok/s * | 198.0 tok/s (3.04 per step) | 274.2 tok/s (2.97 per step) | 483.0 tok/s (5.79 per step) |
| decode, same prompt, temperature 1 | | 181.4 tok/s (2.90 per step) | 248.9 tok/s (2.84 per step) | 498.2 tok/s (6.08 per step) |
| decode, eight mixed prompts (code, prose, math, German, agent planning) | | 150.6 tok/s (2.31 per step) | 208.5 tok/s (2.27 per step) | 252.8 tok/s (3.05 per step) |

\* Measured 2026-12-04, before the Volta kernels for Qwen4's sizes (below); not re-measured.
† Measured text only; with vision on (the default) the pool is about 15k tokens larger, as in the `mtp` columns.

**DFlash2 draft** (`dflash`): RadixArk's 5-layer draft proposes a block of 8 tokens in one pass over the target's
hidden states, and the target checks all 8 in one verify pass. Verify passes of 8-16 token rows run on Volta kernels
written for them (fp16 small projections on tensor cores, the NVFP4 expert decode reading each expert's weights once
for up to four of its routes, the hyper-connection mix on tensor cores): a step takes 12.1 ms for 3.05 tokens on the
mixed prompts, against 10.9 ms for 2.27 tokens with MTP. The draft keeps its own KV (5 layers, 2.5 KB per token per
GPU), so the pool is 1,574,208 tokens, still above the 1M context. `QWEN4_DFLASH_BLOCK=4` verifies 4 tokens per step
(10.7 ms, 2.54 tokens; its greedy text equals `mtp`'s). At 8 tokens per step the greedy text differs from `mtp`'s in
places: the new 8-row kernels round differently from the 4-row ones (closer to the exact result: on one projection
0.5% of outputs miss the correctly rounded value, cuBLAS 32%). With three requests at once (24 rows) the verify pass
takes the slower general paths.

12-10 also removed a stall at the start of every forward: the host-memory PLE gather read row 0 of the table for
every token outside the GPU's share (three in four at TP4), and those reads queued on the host. Every mode gains
about 1.6% (NVFP4 `mtp` 11.97 -> 11.78 ms per step); outputs are unchanged.

**Volta kernels for Qwen4's sizes.** The first build ran Qwen4 on generic paths wherever our hand-written
Volta kernels were built for Qwen3.8-Flash-Next's sizes: the NVFP4 expert decode, the hyper-connection mix and
combine, the 4-head attention merge, the small fp16 projections, and the K/V FP4 rounding (about 50 small torch
kernels per attention call). With those kernels, an NVFP4 MTP step takes 11.9 ms instead of 19.3 ms (eight mixed
prompts). Qwen3.8-Flash-Next is unchanged by this work (same repeat-check outputs, same speed).

**Time to first token** (new prompt, nothing cached): NVFP4 `dflash` 1k tokens 0.27 s, 15.5k 1.11 s, 62k 4.44 s (about
14,000 tokens/s), 1.0M tokens 99 s. BF16 `mtp` 1k 0.22 s, 15.5k 1.6 s, 62k 6.3 s (about 9,800 tokens/s), 837k 107 s.
Up to 128k tokens, the sparse attention layers use a Volta kernel that serves 16 neighbouring query rows at once
(`SGLANG_OPT_SM70_QSA_GROUPED_PREFILL=0` goes back to one row at a time); NVFP4 adds prefill CUDA graphs and
sequence parallelism (recipe below).

**Volta prefill kernels** (new on 2026-12-22, on by default). Two kernels move prefill work onto the V100's tensor cores:
the NVFP4 experts (`QWEN4_MOE_PREFILL`), and the recurrent update of the Gated DeltaNet layers
(`SGLANG_OPT_SM70_GDN_CHUNK_HMMA`; the same bits as before, on Qwen3.8-Flash-Next too). Off and on, NVFP4 `dflash`, measured on
the previous NVFP4 checkpoint:

| | off | on |
|---|---:|---:|
| new prompt, 8.1k tokens | 0.67 s | 0.50 s |
| new prompt, 33.5k tokens | 2.96 s | 2.28 s |
| new prompt, 100k tokens | 9.18 s | 7.16 s |
| new prompt, 1.0M tokens | 118.8 s | 99.2 s |
| ~850 new tokens on a cached 8k conversation | 0.17 s | 0.14 s |

Decode speed does not change. The expert kernel rounds differently from the one before, so greedy text can differ from
older releases where two tokens are nearly tied.

**Agent turns** (NVFP4 `dflash`): an agent session through the chat API, with source code as the first message, then
three turns that each add a tool call and its result (~500-850 new tokens). The conversation stays cached, so a turn
processes only the new tokens. Time to the first token:

| context | cold first turn | tool turns 1 / 2 / 3 |
|---|---:|---:|
| 32k tokens | 2.2 s | 0.15 / 0.14 / 0.12 s |
| 128k tokens | 9.2 s | 0.18 / 0.16 / 0.15 s |
| 190k tokens | 14.8 s | 0.20 / 0.18 / 0.15 s |
| 1.0M tokens | 99 s | 0.44 / 0.37 / 0.36 s |

Short tool results on an 8k conversation: 0.11 s for ~170 new tokens, 0.15 s for ~850, 0.28 s for ~2.4k (0.27-0.50 s
before the prefill work).

**Accuracy.** GSM8K (sgl-eval 0.1.3, 200 examples, thinking on, temperature 1.0, top_p 0.95, top_k 20, max 32,768
tokens): BF16 98.5% (target only, 2026-12-04) and 96.5% (`mtp`); NVFP4 97.0% (`mtp`) and 97.5%
(`dflash`). The following was measured on the previous NVFP4 checkpoint: against the BF16 model as judge, it picks about five
times as many tokens the BF16 model finds very unlikely (6.4 vs 1.3 per 10k tokens below p = 0.001, sampled at
temperature 1), mostly word choices in German text. The BF16 model itself sometimes switches to Chinese inside
German text; NVFP4 does not add to that.

**Images and video.** On by default (`QWEN4_VISION=0` serves text only). On V100 the vision tower's weights
stay in pinned host memory, 211 MiB per GPU, and each block copies its weights to the GPU only while it runs. The
image cache is in host memory, and images are preprocessed on the CPU. So vision costs no KV pool. The pool is even
~15k tokens larger than in text-only mode, which allocates the tower on the GPU without loading it. Measured with
numbered test images (answer by text, temperature 0), NVFP4: 448×448 0.4 s, 2048×1536 0.9-1.1 s, 3840×2160 (8,213
prompt tokens) 3.6 s, 4032×3024 6.5 s, 4096×4096 (16,437 prompt tokens) 11 s end to end, all correct; an 8-second 640×360 clip 0.7 s, correct. BF16 the same within
0.5 s. While an image is encoded, GPU memory rises by up to ~1 GB per card for activations.

**Long context.** Needle retrieval (five codes hidden at several depths, temperature 0; one question for all
five codes, then one per code). With thinking off: NVFP4 5/5 and 5/5 at 1.03M tokens (`mtp` and `dflash`), BF16
(`mtp`) 5/5 and 5/5 at 868k. With thinking on: the previous NVFP4 checkpoint 5/5 and 5/5 at 1.03M (12-08); BF16
3/3 at 587k and 1,040k tokens (target only, 12-04), and at 874k (`mtp`, 12-09) 5/5 for all codes at once and 4/5
one at a time: for one code the model mixed up two of the hidden codes, then declined to answer, calling them
planted test secrets. With the one-row attention kernel (`SGLANG_OPT_SM70_QSA_GROUPED_PREFILL=0`) that question
passes. Against a float64 reference the two kernels are equally accurate (the 16-row kernel slightly closer);
they round differently, which tips this near-tie one way or the other.

**Host memory.** The 1 GiB hugepages hold the PLE table (per rank 10 pages in BF16, 3 in NVFP4) and the host KV
tier, which the script sizes at 1.2 times the GPU pools (`--hicache-ratio`). With `mtp`: BF16 88 pages in total
(12 GiB host KV per rank), NVFP4 112 pages (25 per rank for KV, as its GPU pool is about twice as large). NVFP4
`dflash` takes 116 pages: per rank 21 for the model's KV and 5 for the draft's. Add about 15 GiB
for the engine processes and a few GiB of kernel and driver memory. The hugepages are optional: the engine uses
them when the host has that pool reserved and ordinary pinned memory otherwise (`SGLANG_QWEN_HOST_HUGETLB=0` skips
the pool).

## Reference recipe

The script shares the Qwen3.8-Flash-Next recipe ([its page](Qwen3.8-Flash-Next.md) explains each flag); the differences:

| Flag | Value | Why |
|---|---|---|
| `--dtype float16` | fp16 | Volta has no BF16 math. The model's K and V are rounded to FP4 values (16-value blocks, E4M3 scale) before they are cached, and fp16 holds those exactly |
| `--kv-cache-dtype float16` | fp16 | Upstream's packed FP4 KV cache needs Blackwell kernels. fp16 stores the same FP4 values exactly, at 16 bits each; `float16` also overrides the NVFP4 export's FP8 KV request |
| `--hicache-ratio` | 1.2 | Host KV tier larger than the GPU pool. With a smaller one, a long prefix could not be backed up for eviction and a ~1M prefill stopped with "Prefill out of memory" |
| `--quantization modelopt_fp4` | NVFP4 only | Set when `hf_quant_config.json` is present; MXFP8 layers run 8-bit weights with fp16 math |
| `--context-length` | 1,048,576 | The model's maximum. Each token costs about 10 KB of KV per GPU |
| `--mem-fraction-static` | 0.89 NVFP4, 0.93 BF16 | Fits a KV pool above 1M tokens and leaves room for activations (`QWEN4_MEM_FRACTION`); NVFP4 also holds its prefill graphs (~1.6 GB per GPU). In `mtp` mode the draft layer's weights and KV take the difference, so the BF16 pool is 917,504 tokens |
| prefill CUDA graphs | NVFP4: passes up to 1,024 tokens (`--cuda-graph-backend-prefill breakable --cuda-graph-max-bs-prefill 1024`); BF16: off | An eager prefill pass spends ~270 ms of CPU issuing its kernels whatever its size, so a tool-call turn of a few hundred new tokens was CPU-bound (`QWEN4_PREFILL_GRAPHS=1/0`) |
| `--enable-layernorm-sp --layernorm-sp-min-tokens 1024` | NVFP4 only | Passes over 1,024 tokens split their tokens across the four GPUs between the layers' all-reduces (sequence parallelism; `QWEN4_SP=1/0`) |
| `QWEN4_MOE_PREFILL` | 1, NVFP4 only | Volta kernel for the NVFP4 experts in prefill (0: the general path) |
| `SGLANG_OPT_SM70_GDN_CHUNK_HMMA` | 1 | Volta kernel for the Gated DeltaNet layers in prefill, bit-identical to the one it replaces (0: the old one) |
| `--max-mamba-cache-size` | 64 NVFP4, 20 BF16 | Recurrent-state slots. Every finished request keeps a state; once the slots are full, a new request first evicts the oldest and waits for its host copy (20-40 ms on a short tool turn). BF16 keeps 20 because its pool is below 1M tokens (`QWEN4_MAMBA_SLOTS`) |
| `--tokenizer-path` | `tokenizer-compat/` | No remote code |
| vision | on (`QWEN4_VISION=0`: `--disable-multimodal`) | Tower weights and image cache in host memory, CPU preprocessing (`SGLANG_USE_HOST_VLM_CACHE=1`, `SGLANG_FORCE_CPU_IMAGE_PREPROCESSING=1`) |
| `--reasoning-parser`, `--tool-call-parser` | `qwen4` | The model's thinking and tool-call formats |
| `mtp` mode | EAGLE 3 steps, top-1, 4 draft tokens | The checkpoint's own MTP layer as the draft |
| `dflash` mode | DFLASH, block 8 (`QWEN4_DFLASH_BLOCK`), block verification, draft window 2048 on the Triton backend | RadixArk's DFlash2 draft, revision `162f0a55c9` |

## Limitations

- Video input is checked with one short clip only.
- Tested checkpoints: the official BF16 one and local-inference-lab's NVFP4 one. Other NVFP4 exports in the same ModelOpt format should load, but we do not test them.
- BF16 in `mtp` mode: the context is limited by the KV pool, 917,504 tokens. NVFP4 keeps the full 1M with `mtp` and `dflash`.
- `dflash` is measured on NVFP4 only. The draft was trained against another NVFP4 export (RadixArk's); it accepts fewer tokens on prose than on code.
- Checked: gsm8k, needle, tool calls, repeatability, a headless Claude Code session (42 tool calls, no errors) and
  interactive Claude Code sessions in `mtp` and `dflash` mode. No multi-day agentic sessions yet.
- Untested on PCIe V100s.
