<div align="center" id="top">

# sglang-sxm2

*"Because I am **not** a lawyer with 8x V100 and too much time on hand"-RELEASE*

**An agentic-coding inference engine for N× V100-SXM2.**

Current open-weight models on Volta GPUs, with long context, tool calls, and the native Anthropic Messages API, so Claude Code connects directly.
SXM2 (NVLink) is only needed for speed. Any set of 32 GB V100s works, PCIe cards included.

</div>

---

## Models

| Model | GPUs | Context | Use it for |
|---|---|---|---|
| **[GLM-5.3-Flash](docs/v100/GLM-5.3-Flash.md)**, 320B MoE, NVFP4, MTP | 8× V100 32 GB | 240k | **Agentic coding.** The primary model, with image and video input |
| **[Qwen3.8-Flash-Next](docs/v100/Qwen3.8-Flash-Next.md)**, 125B MoE, NVFP4, MTP | 4× V100 32 GB | 262k | Coding and chat on four cards, image input, up to 3 parallel requests |
| **[DeepSeek-V4.1-Flash](docs/v100/DeepSeek-V4.1-Flash.md)**, official MXFP8 + MXFP4, DSpark | 8× V100 32 GB, ~300 GiB host RAM | 256k | **Best reasoning and world knowledge** here. The full official checkpoint, for agentic coding where answer quality matters more than speed |
| **[Hy4-flash](docs/v100/Hy4-flash.md)**, 220B MoE, NVFP4, DFly | 8× V100 32 GB | 262k | New. Fast tool-call turns over the full 262k context, image and video input. Still being evaluated against GLM-5.3-Flash |
| **[MiniMax-H3](docs/v100/MiniMax-H3.md)**, video + audio | 4× V100 32 GB | 4–15 s clips | Text-to-video, keyframes, reference image/video/audio |
| **[SenseNova-Loop-9B](docs/v100/SenseNova-Loop-9B.md)**, 9B looped, fp16 *(experimental)* | 4× V100 32 GB | 262k | Experimental. A small model with image input, 12 parallel requests per 4 GPUs. With 8 GPUs, `SENSENOVA_DP=2` runs a second copy |

Each model page has the full measurements, the exact launch recipe, and why each flag has its value. Other models may load, but they are untested here.

**Which one fits?**
- **8 cards:** GLM-5.3-Flash for fast turns, with images and video. DeepSeek-V4.1-Flash for the hardest problems, if the host has the RAM.
- **4 cards:** Qwen3.8-Flash-Next for text and images, MiniMax-H3 for video.
- **16 GB cards:** none of the recipes fit. Qwen's weights alone take ~20 GiB per GPU on four cards.

## Performance

Measured on 8× V100-SXM2-32GB (two NVLink quads joined by bridges), one request at a time unless noted, temperature 0. The model pages have the full measurements.

### GLM-5.3-Flash: fast tool-call turns

In an agent loop most turns append a tool result of a few hundred tokens to a long conversation. Those turns only prefill the new tokens, so the answer starts in well under a second, up to 190k context from the second tool turn on.

| Conversation length | First turn (cold) | Each following tool-call turn |
|---|---:|---:|
| 32k tokens | 16 s | 0.52–0.60 s |
| 128k tokens | 67 s | 0.62–0.71 s |
| 190k tokens | 110 s | 0.64–1.17 s |

- **Decode:** ~177 tok/s, with MTP accepting ~2.9 tokens per step.
- **Images and video cost no context.** The vision tower runs from host memory. A 3840×2160 image takes ~6 s.
- **Subagents don't evict the main session.** With a 190k main session, a fresh 17k subagent costs ~8.5 s once, and the next main turn answers in ~1 s without prefilling the main session again.

### Qwen3.8-Flash-Next: fast tool-call turns on four cards

| Conversation length | First turn (cold) | Each following tool-call turn |
|---|---:|---:|
| 32k tokens | 7 s | 0.33–0.34 s |
| 128k tokens | 30 s | 0.39–0.40 s |
| 190k tokens | 45 s | 0.42–0.45 s |

- **Decode:** ~189 tok/s for one stream, with MTP accepting ~2.9 tokens per step. Up to three streams run at once, ~265 tok/s in total.
- **Subagents don't evict the main session.** With a 190k main session, a fresh 19k subagent costs ~4.4 s once, and the next main turn still answers in ~0.4 s.

### DeepSeek-V4.1-Flash: the most capable model, running locally

DeepSeek-V4.1-Flash is the strongest model here for reasoning and world knowledge. It runs from the official checkpoint, with Engram tables in host RAM, experts spilled to the host, and sparse attention, on hardware it was never meant for. As far as we know, no other engine runs it on V100s, let alone for local agentic coding. It has carried a multi-hour Claude Code session.

It is slow: about 14 tok/s on short code, 7 to 9 on prose. The resident conversation is never re-prefilled, so a turn that adds a 700-token tool result reaches its first token in about 3 s.

### Hy4-flash: fast tool-call turns over 262k (new)

Tencent's 220B MoE with its built-in DFly drafter, over the full 262k context.

| Conversation length | First turn (cold) | Each following tool-call turn |
|---|---:|---:|
| 32k tokens | 8 s | 0.24–0.27 s |
| 128k tokens | 33 s | 0.30–0.36 s |
| 190k tokens | 50 s | 0.37–0.38 s |

- **Decode:** ~197 tok/s, with DFly accepting ~4.1 tokens per step.
- **Images and video cost no context.** The vision tower runs from host memory. A 3840×2160 image takes ~2 s.
- **Subagents don't evict the main session.** With a 190k main session, a fresh 19k subagent costs ~4.5 s once, and the next main turn answers in ~0.37 s.
- **Accuracy:** GSM8K 97.5% (200 questions, sgl-eval, the model's recommended sampling).

### MiniMax-H3

On 4 GPUs, a 5 s 960×544 clip takes 50 steps of 10–12 s each. A 5 s 1344×768 clip takes about 25 minutes.

### SenseNova-Loop-9B (experimental)

A 9B model that runs layers 4–27 twice for each token. It runs in fp16 on 4 GPUs, without MTP.

- **Decode:** ~70 tok/s for one stream, ~617 tok/s summed over 12 streams at ~19k context. Up to 12 requests run at once. The KV pool holds 854k tokens, so about three of them can be at the full 262k context. On an 8-GPU host, `SENSENOVA_DP=2` (or `auto`) runs a second copy on the other four GPUs behind the same port: 1051 tok/s over 24 streams, for batch jobs (each copy keeps its own prefix cache).
- **Turns:** a short tool-call turn answers in ~0.11 s. With a 245k conversation cached, a short follow-up question takes ~1.4 s; the cold 245k prompt takes ~110–130 s.
- **Images:** a 3840×2160 image (8,202 tokens) takes ~4 s.
- **Sampling:** without a top-k cut the model can draw a very unlikely token and then repeat it until `max_tokens` ([Known issues](docs/v100/Known-Issues.md)). The serve script therefore sets top_k 20 for requests that set none. A request's own `top_k` wins.
- **Thinking** is on by default. Turn it off with `"chat_template_kwargs": {"enable_thinking": false}` (OpenAI) or `"thinking": {"type": "disabled"}` (Anthropic). There are no effort levels.

### What makes the turns fast

- **Prefix cache:** a turn that extends a cached conversation prefills only the new tokens.
- **Volta kernels for MTP verify:** they check 2–4 draft tokens per step and give each row the same result as batch 1.
- **Tokenizer cache:** the server caches tokenized prompt pieces, so a long chat is not re-tokenized from scratch every turn.
- **Startup warmup:** the kernels for a cache hit and for a grammar-constrained tool-call decode load at startup, not on the first real tool turn.

## Requirements

- **GPUs:** V100 with **32 GB**. SXM2 with NVLink is the measured setup. PCIe V100s run the same scripts, slower; GLM and Qwen need the interconnect switches under "PCIe V100s" on their pages.
- **Host RAM:** GLM ~23 GB, up to ~29 GB with images. Hy4 ~38 GB, up to ~4 GB more with images. Qwen ~84 GB (PLE table and host KV tier), so plan for 96 GB. DeepSeek ~300 GiB (Engram on 1 GiB hugepages plus pinned expert spill). SenseNova ~15 GB. Each model page has the breakdown.
- **Disk:** GLM 189 GiB, Hy4 150 GiB, Qwen 99 GiB, DeepSeek 475 GiB, SenseNova 18 GiB, plus the H3 checkpoint.
- **CUDA 12.8 or 12.9.** CUDA 13 dropped Volta.
- **GCC ≤ 14** with a working `cc1plus`. CUDA 12.9 rejects GCC 15, which many distros now default to.
- **Python 3.12**, Linux. `ffmpeg` and `ffprobe` for MiniMax-H3.

## Install

```bash
git clone https://github.com/dg1kjd/sglang-sxm2.git
cd sglang-sxm2

# System deps, Python env, patched FlashInfer, TurboMind, sglang-kernel, Marlin.
# About an hour, most of it nvcc.
bash scripts/install_v100.sh
conda activate sglang-v100

# Check that the Volta kernels registered.
bash scripts/smoke_v100.sh
```

Run the smoke check. A server that is missing the Volta kernels still starts and answers, but its MoE layers return zeros. [docs/v100/INSTALL.md](docs/v100/INSTALL.md) walks through each step and what to do when one fails, including running the server as a systemd service.

### Docker

The image builds the same stack from source. No pre-built image is published. You need Docker with the NVIDIA Container Toolkit and a host driver from the R570 series or newer (the image uses CUDA 12.8).

```bash
docker compose -f docker/v100-compose.yaml build glm53  # about an hour; one image for all models
docker compose -f docker/v100-compose.yaml up glm53     # or hy4, qwen38, dsv41, h3
```

Checkpoints are read from `MODELS_DIR` (default `~/models`) under the directory names used in [Run](#run). DeepSeek-V4.1-Flash still needs the 1 GiB hugepages reserved on the host. [INSTALL.md](docs/v100/INSTALL.md#docker) has the details.

## Run

**Upgrading: the server now refuses to start while a removed environment variable is set, and names the replacement. Old DeepSeek-V4.1 setups hit this with `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE`, `SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT` or `SGLANG_OPT_DSV41_ENGRAM_PEER_SHARDS` (now `--engram-config`, which the script passes) and `SGLANG_ENABLE_DSV41_REQUEST_WINDOW` (now `--enable-encoder-swa-bounded-replay`). Unset them, also in a systemd env file or your own launch script.**

**Upgrading, Qwen3.8: we switched to [local-inference-lab's QAD checkpoint](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4) (download below), and Docker's `qwen38` service now loads `Qwen3.8-Flash-Next-NVFP4-QAD` from `MODELS_DIR`. [RadixArk's checkpoint](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) should still work (Docker: `QWEN38_CHECKPOINT=Qwen3.8-Flash-Next-NVFP4`), but we no longer test it. The QAD weights stay closer to the 16-bit model: RadixArk's now and then emit an odd token where 4-bit rounding leaves two tokens nearly tied.**

One language model at a time. All of them bind `0.0.0.0:11435` (`SGLANG_V100_HOST`, `SGLANG_V100_PORT`). The first launch compiles JIT kernels for several minutes.

```bash
pip install -U "huggingface_hub[cli]"

# GLM-5.3-Flash, 8 GPUs
hf download RadixArk/GLM-5.3-Flash-NVFP4 --local-dir ~/models/GLM-5.3-Flash-NVFP4
GLM53_MODEL=~/models/GLM-5.3-Flash-NVFP4 bash scripts/serve_glm53_flash_nvfp4_v100.sh

# Hy4-flash, 8 GPUs, DFly on
hf download Avifenesh/Hy4-flash-NVFP4 --revision f9eac06cf022cfd3dc2e8ed423922466b2adcd87 \
  --local-dir ~/models/Hy4-flash-NVFP4
HY4_MODEL=~/models/Hy4-flash-NVFP4 bash scripts/serve_hy4_flash_nvfp4_v100.sh

# Qwen3.8-Flash-Next, 4 GPUs, MTP on
hf download local-inference-lab/Qwen3.8-Flash-Next-NVFP4 --revision 6c01ac378d22f6652c9f392c87700496eca8e5dc \
  --local-dir ~/models/Qwen3.8-Flash-Next-NVFP4-QAD
FLASH_NEXT_MODEL=~/models/Qwen3.8-Flash-Next-NVFP4-QAD bash scripts/serve_qwen38_flash_next_nvfp4_v100.sh mtp

# DeepSeek-V4.1-Flash, 8 GPUs (reserve 1 GiB hugepages and turn MGLRU off first, see its page)
hf download deepseek-ai/DeepSeek-V4.1-Flash --local-dir ~/models/DeepSeek-V4.1-Flash
MODEL_PATH=~/models/DeepSeek-V4.1-Flash bash scripts/serve_dsv41_v100.sh

# MiniMax-H3 video, 4 GPUs, port 30010
hf download MiniMaxAI/MiniMax-H3 --local-dir ~/models/MiniMax-H3
H3_MODEL=~/models/MiniMax-H3 bash scripts/serve_minimax_h3_v100.sh

# SenseNova-Loop-9B (experimental), 4 GPUs. The repository is gated: accept its
# terms on its Hugging Face page and run `hf auth login` first.
hf download sensenova/SenseNova-Loop-9B --local-dir ~/models/SenseNova-Loop-9B
SENSENOVA_MODEL=~/models/SenseNova-Loop-9B bash scripts/serve_sensenova_loop_v100.sh
```

The server is ready when the log says `The server is fired up and ready to roll!`.

## Connect

OpenAI-compatible and Anthropic Messages endpoints are both native.

```bash
curl http://127.0.0.1:11435/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm53-flash-nvfp4","messages":[{"role":"user","content":"Hello"}],"max_tokens":256}'
```

Claude Code:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:11435
export ANTHROPIC_AUTH_TOKEN=placeholder
export API_TIMEOUT_MS=3000000
export CLAUDE_CODE_ATTRIBUTION_HEADER=0   # keeps the prompt prefix stable, so turns hit the cache
claude
```

These models reason before they answer. An empty `content` with a large `completion_tokens` means the reply hit `max_tokens` while still thinking, so raise the limit. [Reasoning effort](docs/v100/Reasoning-Effort.md) lists how each model reads Claude Code's effort setting.

## Limitations

- **One agent session per server** for GLM, Hy4 and DeepSeek (`--max-running-requests 1`). Further requests queue. Qwen takes up to three streams.
- **DeepSeek-V4.1-Flash keeps one conversation resident** (the last four on disk). A new conversation prefills from scratch, and a long uncached suffix runs at about 300 tok/s.
- **GLM: the first tool turn after a cold 190k prompt takes ~1.15 s** (the next ones 0.64–0.70 s). Not found yet.
- **Not soaked for days.** DeepSeek carried a multi-hour Claude Code session and Qwen an hour of mixed load. GLM and Hy4 have no multi-hour soak yet.
- **SenseNova-Loop-9B is experimental.** It passed short checks (gsm8k, a 245k needle, tool calls, images, thinking on and off) but has not carried a long session.
- **Volta has no bf16 and no FP4/FP8 hardware.** Everything runs as fp16 with weight-only 4/8-bit kernels, so numerics differ slightly from a Hopper run of the same checkpoint.

## Relationship to SGLang

This is a fork of [SGLang](https://github.com/sgl-project/sglang) that is synced with upstream `main` regularly. Upstream's engine (radix and hierarchical caches, speculative decoding, the OpenAI and Anthropic servers, parsers) is used as-is wherever possible. This fork adds the Volta kernels, the model support listed above, and serving recipes tuned for one agentic session.

Report bugs in the Volta path here. Report bugs in SGLang itself upstream.

## Credits

Built on [SGLang](https://github.com/sgl-project/sglang) (Apache 2.0, SGLang Team), which does the hard part. Everyone else whose work is in this fork, and the Volta kernels the installer fetches, are listed in [CREDITS.md](CREDITS.md).

## License

Apache 2.0, inherited from SGLang. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

This is an independent project. It is not affiliated with, endorsed by, or supported by the SGLang project, LMSYS, NVIDIA, or the model authors. It is provided as is, without warranty of any kind (Apache 2.0, Section 7). It drives hardware its vendor no longer supports, so validate it on your own setup before you rely on it.

No model weights are distributed here. Each checkpoint stays under its own license.

## Contact

Issues and pull requests are the preferred channel. For anything that does not belong in public: `git@jens-david-consulting.com`.
