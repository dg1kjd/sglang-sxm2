# Muse Glimmer 1.5 30B on 4× or 2× V100

Meta's dense 30B agentic-coding model, from the official NVFP4 checkpoint, with Meta's own DFlash-2 draft model. It serves the full 1,048,576-token context on four V100s, and on two, with images and video.

## Get the model

```bash
# `hf` comes with the venv (huggingface_hub is in requirements.txt).
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --revision 10be8b0abc62ea899ac715f7d9ad29517b203604 \
  --exclude "*.py" --local-dir ~/models/Muse-Glimmer-1.5-30B-NVFP4

# For `dflash` mode: Meta's DFlash-2 draft (1.8 GiB), next to the model directory.
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 \
  --exclude "*.py" --local-dir ~/models/Muse-Glimmer-1.5-30B-NVFP4-assistant

export GLIMMER_MODEL=~/models/Muse-Glimmer-1.5-30B-NVFP4
```

Or set `SGLANG_V100_FETCH_WEIGHTS=1` when you start the serve script: it downloads the pinned revision into the model directory if that does not exist yet, and checks every file's size and safetensors header before the first load. In `dflash` mode it fetches the draft the same way.

| | |
|---|---|
| checkpoint | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), revision `10be8b0abc`, Apache 2.0 |
| draft | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant), revision `29586efd30`: DFlash-2, 5 layers |
| model | dense, 52 layers, hidden size 6,656, 32 query heads and 2 KV heads. 39 layers attend to the last 2,048 tokens only, 13 to the whole context |
| weights | NVFP4 (4-bit, trained with quantization in the loop), 17 GiB; served with fp16 activations and an fp16 KV cache |

## Run

```bash
bash scripts/serve_muse_glimmer15_v100.sh dflash               # four GPUs, with the draft (recommended)
bash scripts/serve_muse_glimmer15_v100.sh                      # four GPUs, no draft
GLIMMER_TP=2 bash scripts/serve_muse_glimmer15_v100.sh dflash  # two GPUs
```

The GPUs should share one NVLink domain (`GLIMMER_GPUS`, default the first four, or two with `GLIMMER_TP=2`). Port 11435 (`SGLANG_V100_PORT`). The first launch on a machine builds the kernels and takes about 12 minutes, later ones about 2.

## Talking to it

```bash
# OpenAI-compatible
curl http://127.0.0.1:11435/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1.5-30b","messages":[{"role":"user","content":"Hello"}],"max_tokens":1024}'

# Anthropic Messages API — Claude Code connects to this directly
curl http://127.0.0.1:11435/v1/messages \
  -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"muse-glimmer-1.5-30b","max_tokens":1024,"messages":[{"role":"user","content":"Hello"}]}'
```

The model always reasons before it answers. `reasoning_effort` (OpenAI) or `output_config.effort` (Anthropic) picks `low`, `medium`, `high` or `xhigh` (the default); Meta recommends `high` or `xhigh` for coding and agentic work. `max` runs as `xhigh`, `minimal` and `none` as `low` ([Reasoning effort](Reasoning-Effort.md)). An empty `content` alongside a large `completion_tokens` means the reply hit `max_tokens` while still reasoning. Raise the limit.

Tool calls stream as `tool_calls` (OpenAI) and `tool_use` blocks (Anthropic), parsed by the `muse` tool-call parser.

**Sampling.** Temperature 1.0, top_p 0.95 and top_k 64 are Meta's recommended settings; the checkpoint's `generation_config.json` carries them, so they apply to requests that do not set them.

**The date is in the prompt.** The chat template writes "Current date" at the top of the system prompt, so the first turn after midnight prefills the conversation again.

## Measured performance

2026-12-22, `scripts/serve_muse_glimmer15_v100.sh`: V100-SXM2-32GB, NVLink, one request at a time unless noted.

| | 4 GPUs, `dflash` | 4 GPUs, no draft | 2 GPUs, `dflash` | 2 GPUs, no draft |
|---|---:|---:|---:|---:|
| KV pool (fp16) | 2,427,744 tokens | 2,774,992 tokens | 1,784,672 tokens | 2,198,256 tokens |
| decode, short code prompt, temperature 0 | 283.4 tok/s (4.74 per step) | 102.1 tok/s | 209.4 tok/s (4.77 per step) | 69.3 tok/s |
| same prompt, temperature 1 | 291.3 tok/s (4.93 per step) | | 218.4 tok/s (5.04 per step) | |
| 24 GSM8K questions, one at a time | 238.3 tok/s (4.52 per step) | | 179.6 tok/s (4.53 per step) | |
| the same, three at a time (sum) | 379.6 tok/s | | 277.5 tok/s | |

**Time to first token** (new prompt, nothing cached), `dflash`:

| prompt | 4 GPUs | 2 GPUs |
|---|---:|---:|
| 1.4k tokens | 0.37 s | 0.63 s |
| 7.3k tokens | 1.79 s | 3.20 s |
| 30k tokens | 8.5 s | 15.5 s |

That is 3,500 to 4,000 tokens/s on four GPUs. Every token passes through all 30B parameters, so a long new prompt takes longer here than on Qwen4-35B-A3B (3B active, about 14,000 tokens/s).

**Agent turns.** A turn that extends a cached conversation prefills only the new tokens. Four GPUs, 7.3k tokens cached: 130 new tokens 0.15 s, 320 0.17 s, 750 0.27 s, 2,200 0.63 s. Two GPUs: 0.19, 0.28, 0.44 and 1.10 s.

A coding-agent session through the chat API, four GPUs, 450 to 700 new tokens per turn:

| conversation | first turn, nothing cached | the next three turns |
|---|---:|---:|
| 32k tokens | 9.9 s | 0.40 / 0.35 / 0.32 s |
| 128k tokens | 56 s | 0.90 / 0.76 / 0.73 s |
| 190k tokens | 103 s | 1.23 / 1.02 / 0.98 s |

**Accuracy.** GSM8K, 200 questions with Meta's sampling settings, thinking on: 98.5% and 99% in two runs on four GPUs.

**Long context.** Five codes hidden in a 979,266-token prompt were all found, on four GPUs and on two. Reading a prompt of that size takes 29 minutes on four GPUs and 57 on two, so the full context is for conversations that grow into it, not for pasting it in at once.

**The draft.** Meta trained it for blocks of 16 tokens. We verify 8 per step. On two GPUs, 16 is 10% faster on code (225 against 205 tok/s) and the same on math questions one at a time, but 16% slower with three requests at once, and it leaves 12% less KV pool. It also needs `GLIMMER_MEM_FRACTION=0.82`: at the default 0.88 the four-GPU engine runs out of memory on its first prompt. Blocks of 4 are slower (206 tok/s on code on four GPUs, against 279).

**Volta kernels.** Two are new for this model:
- The 4-bit linears run on one packed copy of the checkpoint's weights: small batches (decode, speculative verify) multiply straight from it, larger ones (prefill) unpack it to fp16 and call cuBLAS. Before, the engine kept two copies in different layouts. On two GPUs weight memory went from 14.8 to 9.7 GB per GPU, the KV pool from 1.57M to 2.20M tokens, decode from 53 to 69 tok/s, and a 33k-token prompt from 25.8 to 16.8 s. `GLIMMER_NVFP4_DENSE=0` goes back.
- The draft's five attention layers look at a whole block at once, in both directions, over the last 2,048 tokens. A kernel for exactly that replaced the general one, which took 82% of each step at 8k tokens of context.

## Images and video

Send images as `image_url` (OpenAI) or `image` blocks (Anthropic), video as `video_url`. An image takes up to 4,096 tokens; a video is sampled to at most 256 frames, 32,768 tokens. On four GPUs a question about a 448x448 picture is answered in about 1 s, about one of 4096x4096 in 3 s, at `low` effort.

Vision costs 0.1% of the KV pool. `GLIMMER_VISION=0` serves text only.

Checked with generated pictures up to 4096x4096 and a short video, and with the picture word game in `scripts/testbench/alcohol_screening.py`: 15 of 15 on four GPUs and on two. The encoder runs in fp16, with its last steps in fp32; measured against fp32 its output is at least as close as that of BF16, the checkpoint's own format.

## Reference recipe

| Flag | Value | Why |
|---|---|---|
| `--dtype float16` | fp16 | Volta has no BF16 math; the 4-bit weights are multiplied in fp16 |
| `--tensor-parallel-size` | 4 (`GLIMMER_TP=2` for two GPUs) | The model has only two KV heads. On four GPUs each KV head is held by two of them, so a token costs the same KV memory per GPU as on two; the weights per GPU halve |
| `--context-length` | 1,048,576 (`GLIMMER_CONTEXT`) | The full context |
| `--swa-full-tokens-ratio` | 0.1 (`GLIMMER_SWA_RATIO`) | 39 of 52 layers need only the last 2,048 tokens. Upstream's 0.8 kept about 70% of the pool's memory for them; at 0.1 that memory holds more context |
| `--mem-fraction-static` | 0.88 (`GLIMMER_MEM_FRACTION`) | |
| `--max-running-requests` | 8 (`GLIMMER_MAX_RUNNING`) | |
| `--language-model-only` | only with `GLIMMER_VISION=0` | Leaves the vision encoder out |
| `--reasoning-parser`, `--tool-call-parser` | `muse` | The model's channel format |
| `dflash` mode | DFLASH, block 8 (`GLIMMER_DFLASH_BLOCK`), block verification, draft window 2048 | Meta's draft. Its KV shares the target's sliding-window slots |

## Limitations

- **`tool_choice: "required"` and `parallel_tool_calls: false` are not enforced** (upstream's Muse parser has no grammar for them). Claude Code uses neither.
- **At temperature 0 the text can differ between two and four GPUs, and with or without the draft**, where two tokens are nearly tied. The same request to the same server gives the same text.
- Agent sessions were tested with scripted tool turns up to 192k tokens of conversation. Long real sessions have had little testing so far.
- Untested on PCIe V100s.
