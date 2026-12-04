# Qwen4-35B-A3B on 4× V100 (day-0)

Day-0 support for Qwen's official checkpoint, served unquantized: the BF16 weights run in fp16 on four V100s with the model's full 1,048,576-token context. Text only for now (see [Limitations](#limitations)). Quantized checkpoints are not tested here yet.

## Get the model

```bash
# `hf` comes with the venv (huggingface_hub is in requirements.txt).
hf download Qwen/Qwen4-35B-A3B \
  --revision 849378c8db0d4537b7c6731738147378729d8920 \
  --local-dir ~/models/Qwen4-35B-A3B

export QWEN4_MODEL=~/models/Qwen4-35B-A3B
```

Or set `SGLANG_V100_FETCH_WEIGHTS=1` when you start the serve script: it downloads this revision into the model directory if that does not exist yet, and checks every file's size and safetensors header before the first load.

| | |
|---|---|
| checkpoint | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), revision `849378c8db` |
| model | 35B MoE, 3B active: 40 layers (30 Gated DeltaNet, 10 sparse full attention), 256 experts, top-8, hyper-connections, n-gram (PLE) table |
| weights | BF16, 106 GiB with the 38 GiB PLE table; served in fp16 (`--dtype float16`, Volta has no BF16), fp16 KV cache |

The checkpoint's own tokenizer and processor are remote code (`tokenization_qwen4.py`, `processing_qwen4.py`). The script loads none of it: it uses the Jinja tokenizer the checkpoint ships in `tokenizer-compat/`.

## Run

```bash
bash scripts/serve_qwen4_35b_a3b_v100.sh          # full 1M context
bash scripts/serve_qwen4_35b_a3b_v100.sh mtp      # built-in MTP, ~2x decode, ~898k context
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

2026-12-04, `scripts/serve_qwen4_35b_a3b_v100.sh`: 4× V100-SXM2-32GB, NVLink, TP=4, defaults.

| | target only | `mtp` |
|---|---:|---:|
| KV pool (fp16) | 1,093,824 tokens | 898,560 tokens |
| context | 1,048,576 | 898,560 (the pool) |
| GPU memory left after CUDA graphs | 2.0 GB per GPU | 2.5 GB per GPU |
| decode, one stream, code prompt, temperature 0 | 71.8 tok/s | 154.3 tok/s (3.08 tokens accepted per step) |
| decode, same prompt, temperature 1 | | 143.3 tok/s (2.94 per step) |

Decode holds its speed at long context: 70.4 tok/s with a 62k-token prompt (target only).

**Time to first token** (target only, new prompt, nothing cached): 1k tokens 0.24 s, 15.5k tokens 2.1 s, 62k tokens 8.0 s. Prefill runs at about 7,400 tokens/s, also at 500k+ tokens.

**Accuracy.** GSM8K 98.5% (sgl-eval 0.1.3, 200 examples, thinking on, temperature 1.0, top_p 0.95, top_k 20, max 32,768 tokens; target only).

**Long context.** Needle retrieval (a code hidden at 10%, 50% and 90% depth, temperature 0, thinking on, target only): 3/3 at 587k tokens (about 82 s per request) and 3/3 at 1,040k tokens (about 151 s per request, almost all of it prefill).

**Host memory.** About 86 GiB per engine: 68 GiB in 1 GiB hugepages (per rank, 10 for the PLE table, which is 38 GiB in BF16 over 4 ranks, and 7 for the host KV pool), about 15 GiB for the engine processes, and a few GiB of kernel and driver memory. The hugepages are optional: the engine uses them when the host has that pool reserved and ordinary pinned memory otherwise (`SGLANG_QWEN_HOST_HUGETLB=0` skips the pool).

## Reference recipe

The script shares the Qwen3.8-Flash-Next recipe ([its page](Qwen3.8-Flash-Next.md) explains each flag); the differences:

| Flag | Value | Why |
|---|---|---|
| `--dtype float16` | fp16 | Volta has no BF16 math. The model's K and V are rounded to FP4 values (16-value blocks, E4M3 scale) before they are cached, and fp16 holds those exactly |
| `--kv-cache-dtype auto` | fp16 | Upstream's packed FP4 KV cache needs Blackwell kernels. fp16 stores the same FP4 values exactly, at 16 bits each |
| `--context-length` | 1,048,576 | The model's maximum. Each token costs about 10 KB of KV per GPU |
| `--mem-fraction-static` | 0.93 | Fits a KV pool above 1M tokens and leaves 2.0 GB per GPU for activations (`QWEN4_MEM_FRACTION`). In `mtp` mode the draft layer's weights and KV take the difference, so the pool is 898,560 tokens |
| `--tokenizer-path` | `tokenizer-compat/` | No remote code |
| `--disable-multimodal` | on | Text only |
| `--reasoning-parser`, `--tool-call-parser` | `qwen4` | The model's thinking and tool-call formats |
| `mtp` mode | EAGLE 3 steps, top-1, 4 draft tokens | The checkpoint's own MTP layer as the draft |

## Limitations

- Text only. Image and video input need the checkpoint's remote-code processor, which the script does not load.
- Only the official BF16 checkpoint is tested. NVFP4 exports exist but are not tested here yet.
- In `mtp` mode the context is limited by the KV pool, 898,560 tokens.
- Day-0: gsm8k, needle, tool calls and repeatability are checked; it has not carried long agentic sessions yet.
- Untested on PCIe V100s.
