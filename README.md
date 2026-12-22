<div align="center" id="top">

# sglang-sxm2

*"Licensed-AI-users-only-with-at-least-4-COVID-shots-and-minimum-2-recently-bought-PhDs"-RELEASE*

**An agentic-coding inference engine for N× V100-SXM2.**

Current open-weight models on Volta GPUs, with long context, tool calls, and the native Anthropic Messages API, so Claude Code connects directly.
SXM2 (NVLink) is only needed for speed. Any set of 32 GB V100s should work, PCIe cards included, but PCIe has not been tested yet.

</div>

---

## Models

| Model | GPUs | Context | Use it for |
|---|---|---|---|
| **[GLM-5.3-Flash](docs/v100/GLM-5.3-Flash.md)**, 320B MoE, NVFP4, MTP | 8× V100 32 GB | 240k | **Agentic coding.** The primary model, with image and video input |
| **[Qwen4-35B-A3B](docs/v100/Qwen4-35B-A3B.md)**, 35B MoE (3B active), NVFP4 with the DFlash2 draft, or the official BF16 | 4× V100 32 GB | 1M | **Agentic coding on four cards.** The full 1M context, image and video input, ~480 tok/s on code (~250 on mixed text), up to 3 parallel requests |
| **[Muse Glimmer 1.5 30B](docs/v100/Muse-Glimmer-1.5-30B.md)**, dense, official NVFP4 with the DFlash-2 draft | 4× or 2× V100 32 GB | 1M | **Agentic coding, also on two cards.** Meta's December model, with images and video. New prompts take longer to read than on Qwen4 |
| **[DeepSeek-V4.1-Flash-1214](docs/v100/DeepSeek-V4.1-Flash.md)**, official MXFP8 + MXFP4, DSpark | 8× V100 32 GB, ~300 GiB host RAM | 262k | **Best reasoning and world knowledge** here. The full official checkpoint, for agentic coding where answer quality matters more than speed |
| **[Hy4-flash](docs/v100/Hy4-flash.md)**, 220B MoE, NVFP4, DFly | 8× V100 32 GB | 262k | Fast tool-call turns over the full 262k context, image and video input. Still being evaluated against GLM-5.3-Flash |
| **[Qwen3.8-Flash-Next](docs/v100/Qwen3.8-Flash-Next.md)**, 125B MoE, NVFP4, MTP | 4× V100 32 GB | 262k | Coding and chat on four cards, image input, up to 3 parallel requests. Qwen4-35B-A3B has taken its place as the four-card model |
| **[MiniMax-H3](docs/v100/MiniMax-H3.md)**, video + audio | 4× V100 32 GB | 4–15 s clips | Text-to-video, keyframes, reference image/video/audio |
| **[SenseNova-Loop-9B](docs/v100/SenseNova-Loop-9B.md)**, 9B looped, fp16 *(experimental)* | 4× V100 32 GB | 262k | Experimental. A small model with image input, 12 parallel requests per 4 GPUs. With 8 GPUs, `SENSENOVA_DP=2` runs a second copy |
| **[Sophon-Realtime-v2-29B](docs/v100/Sophon-Realtime-v2-29B.md)**, 27B thinker (4-bit or fp16) with its voice | 8× or 4× V100 32 GB | 16k | **A voice assistant.** Talk to it in the browser and it talks back; interrupt it when you like. On 8 cards Qwen4-35B-A3B thinks for it and searches the web. Or run the thinker alone: speech, image and text in, text out |

Each model page has the full measurements, the exact launch recipe, and why each flag has its value. Other models may load, but they are untested here.

**Which one fits?**
- **8 cards:** GLM-5.3-Flash for fast turns, with images and video. DeepSeek-V4.1-Flash for the hardest problems, if the host has the RAM.
- **4 cards:** Qwen4-35B-A3B for agentic coding, with up to 1M context, images and video. Muse Glimmer 1.5 30B as the alternative: a dense model that Meta reports ahead of Qwen4-35B-A3B on agentic coding, but slower on new prompts. Qwen3.8-Flash-Next (125B) is still supported. MiniMax-H3 for video.
- **2 cards:** Muse Glimmer 1.5 30B, with the full 1M context.
- **16 GB cards:** none of the recipes fit. Qwen3.8's weights alone take ~20 GiB per GPU on four cards.

## Performance

Measured on 8× V100-SXM2-32GB (two NVLink quads joined by bridges), one request at a time unless noted, temperature 0. The model pages have the full measurements.

### GLM-5.3-Flash: fast tool-call turns

In an agent loop most turns append a tool result of a few hundred tokens to a long conversation. Those turns only prefill the new tokens, so the answer starts in under a second, up to 190k context.

| Conversation length | First turn (cold) | Each following tool-call turn |
|---|---:|---:|
| 32k tokens | 16 s | 0.52–0.60 s |
| 128k tokens | 67 s | 0.62–0.71 s |
| 190k tokens | 110 s | 0.64–0.82 s |

- **Decode:** ~177 tok/s, with MTP accepting ~2.9 tokens per step.
- **Images and video cost no context.** The vision tower runs from host memory. A 3840×2160 image takes ~6 s.
- **Subagents don't evict the main session.** With a 190k main session, a fresh 17k subagent costs ~8.5 s once, and the next main turn answers in ~1 s without prefilling the main session again.

### Qwen4-35B-A3B: agentic coding on four cards, up to 1M context

The NVFP4 export with RadixArk's DFlash2 draft (`dflash`), over the full 1,048,576-token context.

| Conversation length | First turn (cold) | Each following tool-call turn |
|---|---:|---:|
| 32k tokens | 2.2 s | 0.12–0.15 s |
| 128k tokens | 9 s | 0.15–0.18 s |
| 190k tokens | 15 s | 0.15–0.20 s |
| 1M tokens | 99 s | 0.36–0.44 s |

- **Decode:** ~480 tok/s on code and ~250 on mixed text (prose, math, German, agent planning). The draft proposes 8 tokens per step; a step yields 5.8 tokens on code, 3.05 on the mixed prompts. With the model's own MTP (`mtp`): ~274 and ~209.
- **Prompt processing:** about 14,000 tokens/s on a new prompt: 15.5k tokens in 1.1 s, 62k in 4.4 s.
- **Images and video cost no context.** The vision tower runs from host memory. A 3840×2160 image takes ~3.6 s.
- **Accuracy:** GSM8K 97.5% (200 questions, sgl-eval, the model's recommended sampling). Needle retrieval 5/5 at 1.03M tokens.

### Muse Glimmer 1.5 30B: dense, on four cards or two

Meta's official NVFP4 checkpoint with Meta's DFlash-2 draft (`dflash`), over the full 1,048,576-token context, with images and video.

| | 4 GPUs | 2 GPUs |
|---|---:|---:|
| decode, code | 283 tok/s | 209 tok/s |
| decode, mixed text | 192 tok/s | 137 tok/s |
| new 7.3k-token prompt | 1.8 s | 3.2 s |
| new 30k-token prompt | 8.5 s | 15.5 s |
| KV pool | 2,427,744 tokens | 1,784,672 tokens |

- **Turns:** the first reply token of a tool turn comes after 0.3 to 0.4 s in a 32k-token conversation and 0.7 to 0.9 s at 128k (four cards).
- **Accuracy:** GSM8K 98.5% and 99% (200 questions, two runs).

### DeepSeek-V4.1-Flash: the most capable model, running locally

DeepSeek-V4.1-Flash is the strongest model here for reasoning and world knowledge. It runs from the official checkpoint, with Engram tables in host RAM, experts spilled to the host, and sparse attention, on hardware it was never meant for. As far as we know, no other engine runs it on V100s, let alone for local agentic coding. It has carried a multi-hour Claude Code session.

It is slow: about 14 tok/s on short code, 5 to 9 on prose. The resident conversation is never re-prefilled, so a turn that adds a 700-token tool result reaches its first token in about 3 s.

- **Accuracy:** GSM8K 92.7% for the 1214 checkpoint, 86.8% for the original release (219 questions, 5-shot plain-text prompt, temperature 0, same build; [details](docs/v100/DeepSeek-V4.1-Flash.md#measured-performance)).

### Hy4-flash: fast tool-call turns over 262k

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

- **Decode:** ~70 tok/s for one stream, ~617 tok/s summed over 12 streams at ~19k context. Up to 12 requests run at once. The KV pool holds 860k tokens, so about three of them can be at the full 262k context. On an 8-GPU host, `SENSENOVA_DP=2` (or `auto`) runs a second copy on the other four GPUs behind the same port: 1051 tok/s over 24 streams, for batch jobs (each copy keeps its own prefix cache).
- **Turns:** a short tool-call turn answers in ~0.11 s. With a 245k conversation cached, a short follow-up question takes ~1.4 s; the cold 245k prompt takes ~130 s.
- **Images:** a 3840×2160 image (8,202 tokens) takes ~4 s.
- **Sampling:** without a top-k cut the model can draw a very unlikely token and then repeat it until `max_tokens` ([Known issues](docs/v100/Known-Issues.md)). The serve script therefore sets top_k 20 for requests that set none. A request's own `top_k` wins.
- **Thinking** is on by default. Turn it off with `"chat_template_kwargs": {"enable_thinking": false}` (OpenAI) or `"thinking": {"type": "disabled"}` (Anthropic). There are no effort levels.

### Sophon-Realtime-v2-29B: a voice assistant

Adventists AI's open voice stack, all on your own machine: a 27B model listens and decides when to answer, Sophon-TTS-Flash speaks, and on 8 GPUs Qwen4-35B-A3B thinks behind them, with web search. One script starts it all; you talk to it in the browser. [How to set it up](docs/v100/Sophon-Realtime-v2-29B.md#the-voice-assistant)

- **Answers:** about 1.1 s from the end of your question to the first sound of the answer (8 GPUs, 12 recorded questions: 0.6–1.6 s); 0.7–1.1 s on 4.
- **Languages:** English, German, Chinese.
- **Thinker decode:** ~160 tok/s in 4-bit with its DFlash2 draft, 91 without; fp16 82 and 43.
- **Turns:** 0.16 s to the first token for a short prompt, 0.42 s for 2,000 tokens. A picture question takes ~0.3 s.

### What makes the turns fast

- **Prefix cache:** a turn that extends a cached conversation prefills only the new tokens.
- **Volta kernels for speculative verify:** they check a step's draft tokens in one pass: 2–4 with MTP (each row gets the same result as batch 1), 8 with the DFlash2 drafts of Qwen4, Glimmer and Sophon.
- **Volta kernels for prefill:** the 4-bit experts of Qwen4 NVFP4 and the Gated DeltaNet layers of both Qwen models run on the V100's tensor cores in prefill too. On Qwen4 NVFP4 a new 100k-token prompt takes 7.2 s instead of 9.2 s, and one of 1.0M tokens 99 s instead of 119 s.
- **Tokenizer cache:** the server caches tokenized prompt pieces, so a long chat is not re-tokenized from scratch every turn.
- **Startup warmup:** the kernels for a cache hit and for a grammar-constrained tool-call decode load at startup, not on the first real tool turn.

## Requirements

- **GPUs:** V100 with **32 GB**. SXM2 with NVLink is the measured setup. PCIe V100s run the same scripts, slower; GLM and Qwen3.8 need the interconnect switches under "PCIe V100s" on their pages.
- **Host RAM:** GLM ~23 GB, up to ~29 GB with images. Qwen4 ~135 GiB in NVFP4, ~105 GiB in BF16 (PLE table and host KV tier). Hy4 ~38 GB, up to ~4 GB more with images. Qwen3.8 ~84 GB (PLE table and host KV tier), so plan for 96 GB. DeepSeek ~300 GiB (Engram on 1 GiB hugepages plus pinned expert spill). SenseNova ~15 GB. Glimmer ~20 GiB. Sophon ~14 GiB for the thinker. Each model page has the breakdown.
- **Disk:** GLM 189 GiB, Qwen4 32 GiB in NVFP4 plus 0.8 GiB for the draft (BF16 106 GiB), Hy4 150 GiB, Qwen3.8 99 GiB, DeepSeek 475 GiB, SenseNova 18 GiB, MiniMax-H3 196 GiB, Glimmer 17 GiB plus 1.8 GiB for the draft, Sophon 19 GiB in 4-bit (57 GiB in fp16) plus 3.6 GiB for the draft.
- **CUDA 12.8 or 12.9.** CUDA 13 dropped Volta. The installer uses one that is installed, or installs 12.8 from NVIDIA's apt repository. That repository has no CUDA 12 for Ubuntu 26.04: install 12.9 there with NVIDIA's runfile (toolkit only) first.
- **GCC ≤ 14** with a working `cc1plus`. CUDA 12.9 rejects GCC 15, which many distros now default to.
- **Python 3.12**, Linux. `ffmpeg` and `ffprobe` for MiniMax-H3.

## Install

```bash
git clone https://github.com/dg1kjd/sglang-sxm2.git
cd sglang-sxm2

# System deps, a Python 3.12 venv in ~/sglang-v100-venv (made with uv),
# patched FlashInfer, TurboMind, sglang-kernel, Marlin.
# About an hour, most of it nvcc.
bash scripts/install_v100.sh
source ~/sglang-v100-venv/bin/activate

# Check that the Volta kernels registered.
bash scripts/smoke_v100.sh
```

Run the smoke check. A server that is missing the Volta kernels still starts and answers, but its MoE layers return zeros. [docs/v100/INSTALL.md](docs/v100/INSTALL.md) walks through each step and what to do when one fails, including running the server as a systemd service. Updating an existing setup: read [Upgrading](#upgrading-from-an-earlier-release) first.

### Docker

The image builds the same stack from source. No pre-built image is published. You need Docker with the NVIDIA Container Toolkit and a host driver from the R570 series or newer (the image uses CUDA 12.8).

```bash
docker compose -f docker/v100-compose.yaml build glm53  # about an hour; one image for all models
docker compose -f docker/v100-compose.yaml up glm53     # or qwen4, glimmer15, hy4, qwen38, dsv41, sensenova, sophon, h3
```

Checkpoints live in `MODELS_DIR` (default `~/models`) under the directory names used in [Run](#run). A missing one is downloaded there at the first start, at the tested revision, after a check that the disk has room ([sizes](#requirements)). With `sudo`, give variables after it (`sudo MODELS_DIR=$HOME/models docker compose ...`): sudo drops your environment, and its `~` is `/root`. DeepSeek-V4.1-Flash still needs the 1 GiB hugepages reserved on the host. [INSTALL.md](docs/v100/INSTALL.md#docker) has the details.

## Run

One language model at a time. All of them bind `0.0.0.0:11435` (`SGLANG_V100_HOST`, `SGLANG_V100_PORT`), except Sophon (`127.0.0.1:8001`). The first launch of a model on a machine builds its kernels and takes up to 16 minutes; later launches take 1 to 5 minutes, DeepSeek-V4.1-Flash about 10.

```bash
# `hf` comes with the venv. Each download pins the revision the scripts are tested with.

# GLM-5.3-Flash, 8 GPUs
hf download RadixArk/GLM-5.3-Flash-NVFP4 --revision f46cf340d35a22d0d83d0c1dac8957cf2b1bcd35 \
  --local-dir ~/models/GLM-5.3-Flash-NVFP4
GLM53_MODEL=~/models/GLM-5.3-Flash-NVFP4 bash scripts/serve_glm53_flash_nvfp4_v100.sh

# Qwen4-35B-A3B, 4 GPUs: local-inference-lab's NVFP4 export with RadixArk's DFlash2 draft, full 1M context
hf download local-inference-lab/Qwen4-35B-A3B-NVFP4 --revision d4288c411cc6b413f746a7c3ff4f6d22a197766d \
  --exclude "*.py" --local-dir ~/models/Qwen4-35B-A3B-NVFP4-QAD
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 \
  --exclude "*.py" --local-dir ~/models/Qwen4-35B-A3B-Dflash2
QWEN4_MODEL=~/models/Qwen4-35B-A3B-NVFP4-QAD bash scripts/serve_qwen4_35b_a3b_v100.sh dflash
# or Qwen's official BF16 checkpoint. Add `mtp` for ~2x decode at ~917k context.
hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920 \
  --local-dir ~/models/Qwen4-35B-A3B
QWEN4_MODEL=~/models/Qwen4-35B-A3B bash scripts/serve_qwen4_35b_a3b_v100.sh

# Muse Glimmer 1.5 30B, 4 GPUs (GLIMMER_TP=2 for two), with Meta's DFlash-2 draft
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --revision 10be8b0abc62ea899ac715f7d9ad29517b203604 \
  --exclude "*.py" --local-dir ~/models/Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 \
  --exclude "*.py" --local-dir ~/models/Muse-Glimmer-1.5-30B-NVFP4-assistant
GLIMMER_MODEL=~/models/Muse-Glimmer-1.5-30B-NVFP4 bash scripts/serve_muse_glimmer15_v100.sh dflash

# Hy4-flash, 8 GPUs, DFly on
hf download Avifenesh/Hy4-flash-NVFP4 --revision f9eac06cf022cfd3dc2e8ed423922466b2adcd87 \
  --local-dir ~/models/Hy4-flash-NVFP4
HY4_MODEL=~/models/Hy4-flash-NVFP4 bash scripts/serve_hy4_flash_nvfp4_v100.sh

# Qwen3.8-Flash-Next, 4 GPUs, MTP on
hf download local-inference-lab/Qwen3.8-Flash-Next-NVFP4 --revision c7905098299b9db92f4fa6814759be6e609632f7 \
  --local-dir ~/models/Qwen3.8-Flash-Next-NVFP4-QAD
FLASH_NEXT_MODEL=~/models/Qwen3.8-Flash-Next-NVFP4-QAD bash scripts/serve_qwen38_flash_next_nvfp4_v100.sh mtp

# DeepSeek-V4.1-Flash-1214, 8 GPUs (reserve 1 GiB hugepages and turn MGLRU off first, see its page)
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
  --exclude "*.py" --local-dir ~/models/DeepSeek-V4.1-Flash-1214
MODEL_PATH=~/models/DeepSeek-V4.1-Flash-1214 bash scripts/serve_dsv41_v100.sh

# MiniMax-H3 video, 4 GPUs, port 30010. Two partitions; Ref2VA links FL2VA's shared parts.
hf download MiniMaxAI/MiniMax-H3 --revision 42ed227ee7df40d41602854ae760620d6eb651fe \
  --include "FL2VA/*" --include "Ref2VA/model_index.json" --include "Ref2VA/transformer/*" \
  --local-dir ~/models/MiniMax-H3
for d in audio_vae processor text_encoder tokenizer video_vae; do ln -s ../FL2VA/$d ~/models/MiniMax-H3/Ref2VA/$d; done
H3_MODEL=~/models/MiniMax-H3 bash scripts/serve_minimax_h3_v100.sh

# SenseNova-Loop-9B (experimental), 4 GPUs
hf download sensenova/SenseNova-Loop-9B --revision 3e1ba6e8ac98090f9f7c03a55f26269eb3850fb6 \
  --exclude "assets/*" --exclude "mtp.safetensors" --local-dir ~/models/SenseNova-Loop-9B
SENSENOVA_MODEL=~/models/SenseNova-Loop-9B bash scripts/serve_sensenova_loop_v100.sh

# Sophon-Realtime-v2-29B's thinker, 4 GPUs, 4-bit with its DFlash2 draft, port 8001
hf download adventists-ai/Sophon-Realtime-v2-29B-4bit --revision fbcda37c9e1fb5be93c45122bbda61adf7ef2e00 \
  --exclude "*.py" --local-dir ~/models/Sophon-Realtime-v2-29B-4bit
hf download z-lab/Qwen3.8-27B-DFlash2 --revision 50307d4c4cde6860d4eee73e2547cd786fe8e8a4 \
  --exclude "*.py" --local-dir ~/models/Qwen3.8-27B-DFlash2
SOPHON_ROOT=~/models/Sophon-Realtime-v2-29B-4bit bash scripts/serve_sophon_realtime_v100.sh
# The whole voice assistant (8 GPUs, or 4 without the Qwen4 back office): docs/v100/Sophon-Realtime-v2-29B.md
```

Instead of `hf download`, put `SGLANG_V100_FETCH_WEIGHTS=1` in front of a serve command: when the model directory does not exist, the script downloads the same revision into it and checks every file's size and safetensors header first. DeepSeek-V4.1-Flash then stops, so you can drop the page cache before its first load.

The server is ready when the log says `The server is fired up and ready to roll!`.

## Upgrading from an earlier release

Read these before you update an existing setup.

- **Qwen4 NVFP4: new checkpoint.** local-inference-lab replaced its Hugging Face repository, so the revision we pinned until now can no longer be downloaded. The script and Docker now use their current quantization-aware distilled export (revision `d4288c411c`, 32 GiB) in a **new directory**, `Qwen4-35B-A3B-NVFP4-QAD` (download under [Run](#run)). It passes the same tests as the old one; GSM8K is 97.5% (200 questions). With the DFlash2 draft it is about 6% slower on code than the old checkpoint, and not slower on mixed text. An existing `Qwen4-35B-A3B-NVFP4` keeps working (Docker: `QWEN4_CHECKPOINT=Qwen4-35B-A3B-NVFP4`).
- **Qwen3.8: new revision.** Its repository was replaced too. The pinned revision is now `c790509829`; the files are identical, so a checkpoint you already have needs no new download.
- **New Python package:** the server now needs `meteorjson`. In an existing environment, activate it and run `uv pip install meteorjson==3.13.0` (`pip install` in a conda environment), or run the installer again.
- **Install:** `install_v100.sh` now builds into a venv in `~/sglang-v100-venv` (made with uv) instead of the conda env `sglang-v100`; a fresh Miniconda stops at Anaconda's terms-of-service check. An existing conda install keeps working while it is activated. To rebuild into it, run the installer with `SGLANG_V100_VENV=~/miniconda3/envs/sglang-v100`.
- **Run:** the server now refuses to start while a removed environment variable is set, and names the replacement. Old DeepSeek-V4.1 setups hit this with `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE`, `SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT` or `SGLANG_OPT_DSV41_ENGRAM_PEER_SHARDS` (now `--engram-config`, which the script passes) and `SGLANG_ENABLE_DSV41_REQUEST_WINDOW` (now `--enable-encoder-swa-bounded-replay`). Unset them, also in a systemd env file or your own launch script.
- **Docker:** a missing checkpoint is now downloaded into `MODELS_DIR`, which is mounted writable for that. `SGLANG_V100_FETCH_WEIGHTS=0` turns the download off.
- **Qwen3.8:** we switched to [local-inference-lab's QAD checkpoint](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4) (download under [Run](#run)), and Docker's `qwen38` service now loads `Qwen3.8-Flash-Next-NVFP4-QAD` from `MODELS_DIR`. [RadixArk's checkpoint](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) should still work (Docker: `QWEN38_CHECKPOINT=Qwen3.8-Flash-Next-NVFP4`; download it yourself, the automatic download fetches the QAD checkpoint), but we no longer test it. The QAD weights stay closer to the 16-bit model: RadixArk's now and then emit an odd token where 4-bit rounding leaves two tokens nearly tied.
- **Qwen3.8:** coming from a release before 2026-12-01, the first launch deletes the model's pages in the disk tier (`~/hicache_storage`) once, so its first long prompts prefill cold. Older scripts missed the page file names SGLang has used since 2026-11 and could keep pages written under other weights, such as RadixArk's.
- **Docker, Qwen4:** the `qwen4` service now starts in `dflash` mode and downloads RadixArk's DFlash2 draft (0.8 GiB) next to the model. With `QWEN4_CHECKPOINT=Qwen4-35B-A3B` (BF16), run it in `mtp` mode.
- **DeepSeek-V4.1-Flash:** the script and the Docker `dsv41` service now load DeepSeek's December update, [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), from `DeepSeek-V4.1-Flash-1214` (download under [Run](#run), another 475 GiB). Same architecture and quantization as the original release; DeepSeek reports much better agentic-coding scores and fewer tool-call round trips (it calls tools in parallel). On this engine it decodes at the same speed as the original and passes the same checks (gsm8k, needle at 245k tokens, tool calls, images). On GSM8K it scores 92.7% against the original's 86.8% (same test and build). `MODEL_PATH` still selects any directory, so the old checkpoint keeps working until you delete it. Docker: rebuild the image (`docker compose -f docker/v100-compose.yaml build glm53`) before `up dsv41`; an image built before this update would download the original release into the new directory.
- **Qwen4:** the host KV tier is now 1.2× the GPU KV pool. It was 8 GiB per GPU, and a prompt near 1M tokens could fail with "Prefill out of memory". Host RAM use rises with it; the model page has the numbers.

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

- **One agent session per server** for GLM, Hy4 and DeepSeek (`--max-running-requests 1`). Further requests queue. Qwen4 and Qwen3.8 take up to three streams.
- **DeepSeek-V4.1-Flash keeps one conversation resident** (the last four on disk). A new conversation prefills from scratch, and a long uncached suffix runs at about 300 tok/s.
- **Not soaked for days.** DeepSeek carried a multi-hour Claude Code session and Qwen3.8 an hour of mixed load. GLM and Hy4 have had multi-hour soaks too, Qwen4 interactive Claude Code sessions.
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
