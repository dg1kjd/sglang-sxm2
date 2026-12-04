# Qwen4-35B-A3B on 4× V100 (day-0)

Day-0 support for Qwen's official checkpoint, served unquantized: the BF16 weights run in fp16 on four V100s with the model's full 1,048,576-token context. Image and video input included. local-inference-lab's NVFP4 export runs too: faster (~250 tok/s with MTP) and with the full 1M context in `mtp` mode.

## Get the model

```bash
# `hf` comes with the venv (huggingface_hub is in requirements.txt).
hf download Qwen/Qwen4-35B-A3B \
  --revision 849378c8db0d4537b7c6731738147378729d8920 \
  --local-dir ~/models/Qwen4-35B-A3B

export QWEN4_MODEL=~/models/Qwen4-35B-A3B

# Or the NVFP4 export (43 GiB). Its .py files are the official remote code, which the script does not load.
hf download local-inference-lab/Qwen4-35B-A3B-NVFP4 \
  --revision 42496ec4a707b56858943534cf3cd5b5aab93f15 \
  --exclude "*.py" --local-dir ~/models/Qwen4-35B-A3B-NVFP4

export QWEN4_MODEL=~/models/Qwen4-35B-A3B-NVFP4
```

Or set `SGLANG_V100_FETCH_WEIGHTS=1` when you start the serve script: it downloads the pinned revision into the model directory (the NVFP4 export when the directory name contains NVFP4, else the BF16 checkpoint) if that does not exist yet, and checks every file's size and safetensors header before the first load.

| | |
|---|---|
| checkpoint | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), revision `849378c8db`; NVFP4: [`local-inference-lab/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4), revision `42496ec4a7` |
| model | 35B MoE, 3B active: 40 layers (30 Gated DeltaNet, 10 sparse full attention), 256 experts, top-8, hyper-connections, n-gram (PLE) table |
| weights | BF16, 106 GiB with the 38 GiB PLE table; served in fp16 (`--dtype float16`, Volta has no BF16), fp16 KV cache. NVFP4: 43 GiB (NVFP4 experts, MXFP8 attention and GDN projections, FP8 PLE) |

The checkpoint's own tokenizer and processor are remote code (`tokenization_qwen4.py`, `processing_qwen4.py`). The script loads none of it: it uses the Jinja tokenizer the checkpoint ships in `tokenizer-compat/`, and transformers' Qwen3-VL processor with the checkpoint's own image and video settings in place of `processing_qwen4.py` (it expands the image and video placeholders the same way).

## Run

```bash
bash scripts/serve_qwen4_35b_a3b_v100.sh          # full 1M context
bash scripts/serve_qwen4_35b_a3b_v100.sh mtp      # built-in MTP, ~2x decode, ~917k context
```

Four GPUs of one NVLink domain (`QWEN4_GPUS`, default `0,1,2,3`), port 11435 (`SGLANG_V100_PORT`). Ready in about 2 minutes once the JIT kernels are built.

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

2026-12-04, `scripts/serve_qwen4_35b_a3b_v100.sh`: 4× V100-SXM2-32GB, NVLink, TP=4, defaults. NVFP4 is
`local-inference-lab/Qwen4-35B-A3B-NVFP4` (revision 42496ec4a7), a ModelOpt export (NVFP4 experts, MXFP8 attention and GDN projections, FP8 PLE); the script
detects it from `hf_quant_config.json`.

| | BF16, target only | BF16, `mtp` | NVFP4, `mtp` |
|---|---:|---:|---:|
| KV pool (fp16) | 1,093,824 tokens † | 917,504 tokens | 1,914,368 tokens |
| context | 1,048,576 | 917,504 (the pool) | 1,048,576 |
| decode, one stream, code prompt, temperature 0 | 71.8 tok/s * | 199.8 tok/s (3.11 per step) | 250.0 tok/s (2.96 per step) |
| decode, same prompt, temperature 1 | | 178.8 tok/s (2.89 per step) | 229.5 tok/s (2.86 per step) |
| decode, eight mixed prompts (code, prose, math, German, agent planning) | | 149.5 tok/s (2.32 per step) | 197.9 tok/s (2.35 per step) |

\* Measured before the Volta kernels for Qwen4's sizes (below); not re-measured.
† Measured text only; with vision on (the default) the pool is about 15k tokens larger, as in the `mtp` columns.

**Volta kernels for Qwen4's sizes.** The first day-0 build ran Qwen4 on generic paths wherever our hand-written
Volta kernels were built for Qwen3.8-Flash-Next's sizes: the NVFP4 expert decode, the hyper-connection mix and
combine, the 4-head attention merge, the small fp16 projections, and the K/V FP4 rounding (about 50 small torch
kernels per attention call). With those kernels, an NVFP4 MTP step takes 11.9 ms instead of 19.3 ms (eight mixed
prompts). Qwen3.8-Flash-Next is unchanged by this work (same repeat-check outputs, same speed).

**Time to first token** (new prompt, nothing cached): BF16 1k tokens 0.24 s, 15.5k tokens 2.1 s, 62k tokens 8.0 s,
about 7,400 tokens/s, also at 500k+ tokens. NVFP4 about 6,900 tokens/s.

**Accuracy.** GSM8K (sgl-eval 0.1.3, 200 examples, thinking on, temperature 1.0, top_p 0.95, top_k 20, max 32,768
tokens): BF16 98.5% (target only), NVFP4 97.5% (`mtp`). Against the BF16 model as judge, NVFP4 picks about five
times as many tokens the BF16 model finds very unlikely (6.4 vs 1.3 per 10k tokens below p = 0.001, sampled at
temperature 1), mostly word choices in German text. The BF16 model itself sometimes switches to Chinese inside
German text; NVFP4 does not add to that.

**Images and video.** On by default (`QWEN4_VISION=0` serves text only). On V100 the vision tower's weights
stay in pinned host memory, 211 MiB per GPU, and each block copies its weights to the GPU only while it runs. The
image cache is in host memory, and images are preprocessed on the CPU. So vision costs no KV pool. The pool is even
~15k tokens larger than in text-only mode, which allocates the tower on the GPU without loading it. Measured with
numbered test images (answer by text, temperature 0), NVFP4 `mtp`: 448×448 0.4 s, 2048×1536 1.1-1.5 s, 3840×2160 (8,213
prompt tokens) 4.1-4.4 s end to end, 6/6 correct; an 8-second 640×360 clip 1.0 s, correct. BF16 the same within
0.5 s. While an image is encoded, GPU memory rises by up to ~1 GB per card for activations.

**Long context.** Needle retrieval (codes hidden at several depths, temperature 0, thinking on): BF16 3/3 at 587k
and 1,040k tokens (target only), 5/5 at 874k (`mtp`, 130 s); NVFP4 passes at about 1.03M tokens (`mtp`).

**Host memory.** The 1 GiB hugepages hold the PLE table (per rank 10 pages in BF16, 5 in NVFP4) and the host KV
tier, which the script sizes at 1.2 times the GPU pools (`--hicache-ratio`). With `mtp`: BF16 88 pages in total
(12 GiB host KV per rank), NVFP4 124 pages (26 GiB per rank, as its GPU pool is twice as large). Add about 15 GiB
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
| `--quantization modelopt_fp4` | NVFP4 exports only | Set when `hf_quant_config.json` is present; MXFP8 layers run 8-bit weights with fp16 math |
| `--context-length` | 1,048,576 | The model's maximum. Each token costs about 10 KB of KV per GPU |
| `--mem-fraction-static` | 0.93 | Fits a KV pool above 1M tokens and leaves 2.0 GB per GPU for activations (`QWEN4_MEM_FRACTION`). In `mtp` mode the draft layer's weights and KV take the difference, so the BF16 pool is 917,504 tokens |
| `--tokenizer-path` | `tokenizer-compat/` | No remote code |
| vision | on (`QWEN4_VISION=0`: `--disable-multimodal`) | Tower weights and image cache in host memory, CPU preprocessing (`SGLANG_USE_HOST_VLM_CACHE=1`, `SGLANG_FORCE_CPU_IMAGE_PREPROCESSING=1`) |
| `--reasoning-parser`, `--tool-call-parser` | `qwen4` | The model's thinking and tool-call formats |
| `mtp` mode | EAGLE 3 steps, top-1, 4 draft tokens | The checkpoint's own MTP layer as the draft |

## Limitations

- Video input is checked with one short clip only.
- Tested checkpoints: the official BF16 one and local-inference-lab's NVFP4 export. RadixArk's NVFP4 export also runs (gsm8k, needle, tool calls, repeatability checked once), but in our test it stayed no closer to the BF16 model than local-inference-lab's and decoded 4-6% slower, so we do not test it further.
- BF16 in `mtp` mode: the context is limited by the KV pool, 917,504 tokens. NVFP4 keeps the full 1M with `mtp`.
- Day-0: gsm8k, needle, tool calls, repeatability and a headless Claude Code session (42 tool calls, no errors) are checked; it has not carried long agentic sessions yet.
- Untested on PCIe V100s.
