# Sophon-Realtime-v2-29B: a voice assistant on V100s

[Sophon-Realtime v2](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B) is an open voice model: a 27B model listens, decides when the speaker has finished, thinks, and writes what the voice says. That 27B model, [DuplexJev-27B](https://huggingface.co/adventists-ai/DuplexJev-27B), runs on this fork's engine. It takes speech, images and text, and answers in text.

There are two ways to use it:

- **[The voice assistant](#the-voice-assistant)**, on 8 cards or 4: you talk to it in the browser and it talks back. With 8 cards, Qwen4-35B-A3B does the thinking behind it and can search the web.
- **The thinker alone**, on 4 cards: an OpenAI-compatible server for speech, pictures and text. The rest of this page is about that.

## The voice assistant

Speak, and it answers when you have finished. Interrupt it, and it stops. English, German and Chinese.

| part | model | port | cards |
|---|---|---|---|
| gateway and browser page | Sophon's realtime gateway, patched: turn-taking, pacing, tools | 8000 | none |
| thinker | DuplexJev-27B, 4-bit | 8001 | 4 |
| voice | Sophon-TTS-Flash on [sglang-omni](https://github.com/sgl-project/sglang-omni) | 8002 | shares one |
| speech recognizer | Qwen3-ASR-0.6B | 8004 | shares one |
| back office (optional) | Qwen4-35B-A3B NVFP4 with its DFlash2 draft: thinks about each question, searches the web, reads pages | 11435 | 4 |
| web search (optional) | [SearXNG](https://github.com/searxng/searxng), local | 8005 | none |

**Install and download, once** (after `scripts/install_v100.sh`):

```bash
bash scripts/sophon/setup_voice.sh        # sglang-omni, SearXNG and two small venvs in ~/sophon-voice (~750 MB)

for m in sophon-voice:Sophon-Realtime-v2-29B-voice sophon-4bit:Sophon-Realtime-v2-29B-4bit \
         sophon-dflash2:Qwen3.8-27B-DFlash2 sophon-asr:Qwen3-ASR-0.6B \
         qwen4-nvfp4:Qwen4-35B-A3B-NVFP4-QAD qwen4-dflash2:Qwen4-35B-A3B-Dflash2; do
  ~/sglang-v100-venv/bin/python -I scripts/fetch_weights_v100.py "${m%%:*}" ~/models/"${m##*:}"     # 62 GiB in all
done
```

**Start** (8 cards):

```bash
export SOPHON_ROOT=~/models/Sophon-Realtime-v2-29B-voice SOPHON_THINKER_ROOT=~/models/Sophon-Realtime-v2-29B-4bit
QWEN4_MODEL=~/models/Qwen4-35B-A3B-NVFP4-QAD bash scripts/serve_sophon_voice_v100.sh up
```

Then open <http://localhost:8000>, press Start and talk. Browsers give a page the microphone only on `localhost` or over HTTPS; from another computer, open a tunnel first: `ssh -L 8000:localhost:8000 <this host>`. The first `up` on a machine builds the kernels of every part, over 15 minutes with Qwen4; later starts take about 4. `... status` shows what runs, `... down` stops it. Logs are in `~/.cache/sophon-v100/logs`.

**On 4 cards**, set `SOPHON_BACKOFFICE=0`. The thinker then thinks for itself, the voice and the recognizer share its cards, and there is no web search. The thinker takes a smaller share of the memory here (0.60, 433,000 tokens), so its first start in this layout builds some kernels again and takes a few minutes longer.

**What it needs from Qwen4.** The back office keeps 55% of its cards' memory, enough for about 730,000 tokens of context, so you can also use it on port 11435 for other work while the assistant runs. Any other OpenAI-compatible server works too: run the `gateway` mode with `SOPHON_THOUGHT_URL` and `SOPHON_THOUGHT_MODEL`.

**Speed.** From the end of your question to the first sound of the answer, recorded English questions, one speaker: 8 cards 1.1 s (median of 12, 0.6–1.6 s); 4 cards 0.7–1.1 s (6 questions). When a question needs the web, the assistant says that it is looking it up and answers when it has read the page.

**Privacy.** Everything runs on your machine and listens on `127.0.0.1`. Two things to know:

- Web searches go to DuckDuckGo and Bing, and the assistant opens pages they return. `SOPHON_SEARCH=0` turns this off.
- What was said is written to `~/.cache/sophon-v100/logs/gateway_turns.log` (readable by you only; `SOPHON_GATEWAY_LOG=/dev/null` turns it off). Audio is not kept unless you set `SOPHON_AUDIO_LOG`.

There is no login. To reach it from a network, put a proxy with HTTPS and a login in front and name its address in `SOPHON_ORIGINS`; other web pages are refused.

**Make it yours.** `SOPHON_LANG=de` makes German the default. `SOPHON_PROMPTS=<dir>` replaces what it knows about itself (`about.txt`) and how it talks (`system_en.txt`, `system_de.txt`). Sophon's talker can imitate a voice from a short recording (`SOPHON_VOICES`); use only your own voice or one you have permission for. The header of `scripts/serve_sophon_voice_v100.sh` lists every setting.

Programs can talk to it as well: `ws://127.0.0.1:8000/v1/realtime` speaks the event format of OpenAI's Realtime API (16 kHz pcm16 in, 24 kHz pcm16 out).

What we changed in Sophon's gateway is listed at the top of `scripts/sophon/gateway_patch.py`; the changes to sglang-omni for Volta are in `scripts/sophon/sglang-omni-v100.patch`. The voice runs on its own pinned copy of this engine, an earlier release: sglang-omni fits one engine version only. `setup_voice.sh` fetches it.

## Get the model

This and the following sections are about the thinker on its own.

Two builds of the same model. The 4-bit one is about twice as fast and is what we recommend.

```bash
# `hf` comes with the venv (huggingface_hub is in requirements.txt).

# 4-bit thinker (19 GiB)
hf download adventists-ai/Sophon-Realtime-v2-29B-4bit \
  --revision fbcda37c9e1fb5be93c45122bbda61adf7ef2e00 \
  --exclude "*.py" --local-dir ~/models/Sophon-Realtime-v2-29B-4bit

# DFlash2 draft (3.6 GiB): speculative decoding, on by default
hf download z-lab/Qwen3.8-27B-DFlash2 \
  --revision 50307d4c4cde6860d4eee73e2547cd786fe8e8a4 \
  --exclude "*.py" --local-dir ~/models/Qwen3.8-27B-DFlash2

# Optional: the speech recognizer (1.8 GiB)
hf download Qwen/Qwen3-ASR-0.6B \
  --revision 5eb144179a02acc5e5ba31e748d22b0cf3e303b0 \
  --local-dir ~/models/Qwen3-ASR-0.6B

export SOPHON_ROOT=~/models/Sophon-Realtime-v2-29B-4bit
```

Or set `SGLANG_V100_FETCH_WEIGHTS=1` when you start the serve script: it downloads what is missing at these revisions and checks every file's size and safetensors header before the first load. With a directory name that does not contain `4bit` it fetches the fp16 build's thinker, vision and adapter files ([`adventists-ai/Sophon-Realtime-v2-29B`](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B), revision `6c41cc5423`).

| | |
|---|---|
| model | 27B dense: 64 layers, three linear-attention (Gated DeltaNet) layers to one full-attention layer, the Qwen3-ASR audio encoder, the Qwen3.5 vision tower |
| weights | 4-bit (int4 weights, groups of 128, fp16 activations), or BF16 served in fp16. The audio projector runs in fp32 |
| license | Apache 2.0 (model, both builds, draft) |
| model code | this fork; written against the vendor's vLLM plugin `duplexjev_vllm` (Apache 2.0) |

## Run

```bash
SOPHON_ROOT=~/models/Sophon-Realtime-v2-29B-4bit bash scripts/serve_sophon_realtime_v100.sh          # the thinker, port 8001
bash scripts/serve_sophon_realtime_v100.sh asr                                                       # the recognizer, port 8004
```

Both listen on `127.0.0.1` only (`SOPHON_THINKER_HOST` changes the thinker's address). The first start on a machine builds the JIT kernels and takes about 9 minutes; later starts take about 2. After the ready line a short warm-up (over 2 minutes at the first start) sends the request shapes of a real voice turn, so the first turn does not wait for a compile.

## Talking to it

```bash
# Text
curl http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"sophon-thinker","messages":[{"role":"user","content":"Hello"}],"max_tokens":512}'

# Speech in, text out: a WAV file as a data URL
python3 - <<'PY'
import base64, json, urllib.request
wav = base64.b64encode(open("question.wav", "rb").read()).decode()
body = {"model": "sophon-thinker", "max_tokens": 512, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [
            {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + wav}}]}]}
req = urllib.request.Request("http://127.0.0.1:8001/v1/chat/completions",
                             json.dumps(body).encode(), {"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(req))["choices"][0]["message"]["content"])
PY

# Transcription
curl http://127.0.0.1:8004/v1/audio/transcriptions -F model=qwen3-asr -F language=en -F file=@question.wav
```

Images go in as `image_url`, as in any OpenAI chat request. `"chat_template_kwargs": {"enable_thinking": true}` turns thinking on or, with `false`, off.

**vLLM's request format.** The script sets `SGLANG_VLLM_CHAT_COMPAT=1`, because Sophon's clients are written for vLLM: `add_generation_prompt` is read from the request, an assistant message may carry `reasoning`, and a list of content parts is joined the way vLLM joins it. Other engines in this repo leave the switch off.

## Measured performance

2026-12-22, `scripts/serve_sophon_realtime_v100.sh`: 4× V100-SXM2-32GB, NVLink, TP=4, `--mem-fraction-static 0.70`, context 16,384, up to 16 requests at once.

**Thinking speed.** The model hears 18 recorded questions (12 German, 6 English) and thinks up to 400 tokens about each, temperature 0:

| build | speculative decoding | tok/s |
|---|---|---:|
| 4-bit | DFlash2 (default) | 160.8 |
| 4-bit | off (`SOPHON_SPEC=none`) | 91.4 |
| fp16 | DFlash2 | 81.8 |
| fp16 | off | 43.1 |

The draft proposes 8 tokens per step, of which about 3.1 are kept. It hardly changes the text: 17 of the 18 greedy texts equal the ones without it, and one takes another wording where two tokens were nearly tied.

**Time to first token**, 4-bit build with the draft, a new text prompt (nothing cached):

| prompt | TTFT |
|---|---:|
| 40–300 tokens | 0.16 s |
| 600 tokens | 0.22 s |
| 1,300 tokens | 0.34 s |
| 2,000 tokens | 0.42 s |
| 3,000 tokens | 0.58 s |

The gateway's "has the speaker finished?" question (one token with logprobs) takes about 0.2 s for a 3-second clip. A picture question takes about 0.3 s for a small picture, 1.9 s at 2048×1536 and 6.0 s at 3840×2160 (8,200 tokens). A picture must fit the 16k context: 4096×4096 needs more and is refused.

**4-bit against fp16.** On that question both builds give the same top answer for all 17 clips we compared, with nearly equal probabilities on the German ones. In thoughts, the wording differs: the 4-bit build's are about a fifth longer, and it starts some thoughts about German questions in English. We have not run a benchmark on either build here; the vendor's scores are on the model card.

**Memory.** The 4-bit build's weights take 5.4 GB per GPU, the fp16 build's 13.5 GB. At `--mem-fraction-static 0.70` the 4-bit build with its draft has room for 588,288 tokens of KV cache, far more than 16 requests of 16k need, and ~8 GB per GPU stays free for a talker and the recognizer. The thinker needs about 14 GiB of host memory. The recognizer takes about 3 GB on one card and 4 GiB of host memory, and transcribes a short clip in about 0.15 s.

## The voice identity adapter

The fp16 checkout has a small LoRA (`adapters/identity`) that Sophon's speaker uses. `SOPHON_IDENTITY=1` loads it as `sophon-thinker:sophon-identity`; requests that name it use it, others run on the base weights. To combine it with the 4-bit weights:

```bash
SOPHON_ROOT=~/models/Sophon-Realtime-v2-29B \
SOPHON_THINKER_ROOT=~/models/Sophon-Realtime-v2-29B-4bit \
SOPHON_IDENTITY=1 bash scripts/serve_sophon_realtime_v100.sh
```

On Volta, with the draft, the adapter costs about 0.5 ms per token (7.15 → 7.66 ms). (Before its own kernel it cost 76 ms: a loop of fused multiply-adds instead of the tensor cores.)

## Reference recipe

The script's header lists every setting. The ones that matter:

| knob | ship value | why |
|---|---|---|
| `--tensor-parallel-size` | 4 | The model has four KV heads, one per GPU |
| `--dtype` | `float16` | V100 has no BF16 tensor cores. A product inside the audio projector can exceed the fp16 range, so the projector runs in fp32 |
| `SOPHON_SPEC` | `dflash` | DFlash2 draft for Qwen3.8-27B, the model DuplexJev was trained from. Block of 8 (`SOPHON_DFLASH_BLOCK`) |
| `SOPHON_THINKER_MEM_FRACTION` | 0.70 | Leaves room for a talker and the recognizer on the same cards. Raise it when the thinker runs alone |
| `SOPHON_CONTEXT` | 16384 | As in Sophon's own start script |
| `SOPHON_MAX_RUNNING` | 16 | A voice turn sends several short requests at once |
| `SGLANG_VLLM_CHAT_COMPAT` | 1 | Reads requests as vLLM does (above) |
| `SOPHON_WARMUP` | 1 | Sends typical requests once after start |
| `SGLANG_ENABLE_SM70_LORA_SHRINK` | on by default | The adapter kernel for Volta |

## Limitations

- The thinker's own server has no voice output and no realtime API; those are the voice assistant's other parts.
- The voice assistant is checked with recorded questions and one user at a time, not with several people talking to it at once. It is not in the Docker image.
- Greedy thoughts sometimes repeat themselves until `max_tokens`. The fp16 build does it too.
- Speech input is checked with short clips (2–10 s) in German and English, images with drawn test pictures up to 3840×2160. No video, no long recordings.
- Needs four cards of one NVLink domain. Untested on PCIe V100s.
