# Qwen3.8-Flash-Next on 4× V100

## Get the model

The checkpoint is local-inference-lab's quantization-aware distilled (QAD) NVFP4 export of Qwen3.8-Flash-Next, 99 GiB: NVFP4 routed experts and n-gram (PLE) table, MXFP8 shared experts and attention projections, trained against the BF16 model. It is the multimodal export, so the vision tower comes with it. `language_model_only: false` in `config.json` is the check. The model stays under its own license (qwen-community-1.0).

```bash
# `hf` comes with the venv (huggingface_hub is in requirements.txt).
hf download local-inference-lab/Qwen3.8-Flash-Next-NVFP4 \
  --revision 6c01ac378d22f6652c9f392c87700496eca8e5dc \
  --local-dir ~/models/Qwen3.8-Flash-Next-NVFP4-QAD

export FLASH_NEXT_MODEL=~/models/Qwen3.8-Flash-Next-NVFP4-QAD
```

Or set `SGLANG_V100_FETCH_WEIGHTS=1` when you start the serve script: it downloads this revision into the model directory if that does not exist yet, and checks every file's size and safetensors header before the first load.

| | |
|---|---|
| checkpoint | [`local-inference-lab/Qwen3.8-Flash-Next-NVFP4`](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4), revision `6c01ac378d` |
| base model | [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) |
| quantisation | NVFP4 experts and PLE table, MXFP8 dense layers (modelopt, QAD), FP16 KV cache at runtime |

The launcher comments record why each OOM-sensitive flag is what it is. Read them before changing `--mem-fraction-static`, `--max-prefill-tokens`, or `--hicache-size`. On V100 (`--dtype float16`) the script passes `--ple-offload-embedding`, so the PLE n-gram table lands in pinned host memory: 26.8 GiB, kept as NVFP4. Without that offload the table is created on GPU and OOMs at load.

## Talking to it

Both API surfaces are native.

```bash
# OpenAI-compatible
curl http://127.0.0.1:11435/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen38next-nvfp4","messages":[{"role":"user","content":"Hello"}],"max_tokens":128}'

# Anthropic Messages API — Claude Code connects to this directly
curl http://127.0.0.1:11435/v1/messages \
  -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"qwen38next-nvfp4","max_tokens":128,"messages":[{"role":"user","content":"Hello"}]}'
```

Image input works on both APIs. This model emits reasoning: an empty `content` alongside a large `completion_tokens` means the reply hit `max_tokens` while still inside a thinking block. Raise the limit.

## Measured performance

2026-11-30, `scripts/serve_qwen38_flash_next_nvfp4_v100.sh mtp` on the QAD checkpoint above: 4× V100-SXM2-32GB, TP=4, MTP 3 steps / 4 draft tokens, `--mem-fraction-static 0.86`, `--max-running-requests 3`, temperature 0. KV pool 441,536 tokens, context 262,144. The chat template leaves thinking on, and these tests do not turn it off. The prompts and the agent session are the same as on the [GLM-5.3-Flash page](GLM-5.3-Flash.md#measured-performance).

**Decode.** Six chat prompts, 512 tokens each (math stopped at 348), streamed from `/generate`; tok/s excludes TTFT. Accept length is tokens per target forward.

| prompt | tok/s | accept length |
|---|---:|---:|
| code | 201.4 | 3.03 |
| refactor | 180.4 | 2.72 |
| explain | 176.5 | 2.65 |
| math | 217.8 | 3.28 |
| agent step | 184.4 | 2.78 |
| German prose | 190.0 | 2.84 |
| **all six** | **189.4** | |

The engine runs about 66 target forwards per second at one stream, so decode speed follows the accept length. Several streams share those forwards: running the six prompts as 2 or 3 parallel streams gives 204.7 and 265.5 tok/s in total, 113.5 and 98.6 per stream.

**Agent session.** Through `/v1/chat/completions` with a `bash` tool: source files as the first user message, then three turns that each append an assistant tool call and its result (~400–900 new tokens). TTFT includes rendering and tokenizing the whole chat on the server. Each conversation starts with a unique system prompt, so the first turn is a full prefill (the disk tier of the host cache survives `/flush_cache`). The first request with a new set of tools compiles its tool-call grammar once; the rows below were measured after that.

| context | cold first turn | tool turns 1 / 2 / 3 |
|---|---:|---:|
| 32,360 tokens | 7.39 s | 344 / 340 / 334 ms |
| 128,361 tokens | 29.82 s | 404 / 386 / 389 ms |
| 190,361 tokens | 44.57 s | 447 / 418 / 417 ms |

Cold prefill runs at 4,380 tok/s at 32k and 4,270 tok/s at 190k. Each tool turn resumes from the previous turn's prompt and prefills only what that turn added.

**Main session plus subagents.** A 190k main conversation, then two fresh ~19k subagent conversations of three turns each, with a main turn after each subagent. The main turns stay cached:

| turn | TTFT |
|---|---:|
| main, cold / next turn | 45.13 s / 453 ms |
| subagent 1, cold / turns 2–3 | 4.34 s / 330, 298 ms |
| main | 408 ms |
| subagent 2, cold / turns 2–3 | 4.43 s / 331, 291 ms |
| main | 381 ms |

**Host memory.** About 84 GB (78 GiB) with the recipe below, measured as the rise in the system's used memory after a 200K-token request: 56 GiB in 1 GiB hugepages (per rank, 7 for the PLE table and 7 for the host KV pool), 18 GiB for the engine processes, which include the host sparse-index and Mamba pools, and about 3 GiB of kernel and driver memory. The 1 GiB hugepages are optional: the engine uses them when the host has that pool reserved (as for DeepSeek-V4.1-Flash) and ordinary pinned memory otherwise (`SGLANG_QWEN_HOST_HUGETLB=0` skips the pool); the log says which.

## Reference recipe

The wrapper is the supported entry. `mtp` is the recipe the numbers above were measured on.

```bash
export FLASH_NEXT_MODEL=~/models/Qwen3.8-Flash-Next-NVFP4-QAD
bash scripts/serve_qwen38_flash_next_nvfp4_v100.sh mtp
```

Expanded (what that script runs for `mtp`). The env block is not implied by the CLI flags. `SGLANG_NUMA_BIND_V2=0` keeps the host cache interleaved; the file tier must sit on a real disk, not a tmpfs `/tmp`.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TORCH_CUDA_ARCH_LIST=7.0
export FLASHINFER_DISABLE_VERSION_CHECK=1
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export SGLANG_CUSTOM_ALLREDUCE_ALGO=1stage
export SGLANG_MAMBA_CONV_DTYPE=float16
export SGLANG_MAMBA_SSM_DTYPE=float16
export SGLANG_SM70_FORCE_FP16=1
export SGLANG_DSV41_MXFP8_W8A16=1
export SGLANG_SM70_DENSE_GEMV=1
export SGLANG_SM70_QWEN_FUSIONS=1
export SGLANG_SM70_QSA_DENSE_PREFILL_MAX_TOKENS=8192
export SGLANG_NUMA_BIND_V2=0
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
export SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=$HOME/hicache_storage
export SGLANG_HICACHE_FILE_BACKEND_ENABLE_METADATA_CACHE=1
export SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE=37.5G
export SGLANG_HICACHE_FILE_BACKEND_MIN_FREE_SPACE=64G

python -m sglang.launch_server \
  --model-path "${FLASH_NEXT_MODEL}" \
  --served-model-name qwen38next-nvfp4 \
  --trust-remote-code \
  --dtype float16 \
  --quantization modelopt_fp4 \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --attention-backend tilelang_fa_v100 \
  --linear-attn-prefill-backend tilelang \
  --linear-attn-decode-backend triton \
  --kv-cache-dtype auto \
  --tensor-parallel-size 4 \
  --context-length 262144 \
  --mem-fraction-static 0.86 \
  --max-running-requests 3 \
  --max-mamba-cache-size 20 \
  --chunked-prefill-size 4096 \
  --max-prefill-tokens 4096 \
  --enable-hierarchical-cache \
  --hicache-size 8 \
  --hicache-mem-layout page_first \
  --hicache-storage-backend file \
  --hicache-write-policy write_back \
  --sleep-on-idle \
  --cuda-graph-max-bs-decode 3 \
  --cuda-graph-bs-decode 1 2 3 \
  --disable-prefill-cuda-graph \
  --mamba-radix-cache-strategy extra_buffer \
  --mamba-full-memory-ratio 0.2 \
  --enable-cache-report \
  --enable-metrics \
  --ple-offload-embedding \
  --warmups sampling \
  --speculative-algorithm EAGLE \
  --speculative-draft-model-path "${FLASH_NEXT_MODEL}" \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --host 0.0.0.0 \
  --port 11435
```

| knob | ship value | why |
|---|---|---|
| MTP | on, 3 steps / 4 draft tokens | The measured recipe. `target` is the same server with no draft head |
| `--kv-cache-dtype` | `auto` (FP16 on V100) | The fast sm70 decode kernel reads only the selected top-k, so FP16 costs no decode speed and accepts better than `fp8_e5m2`. The 1-byte cache is `FLASH_NEXT_EXTRA_ARGS='--kv-cache-dtype fp8_e5m2'` plus a lower mem-fraction |
| `--mem-fraction-static` | 0.86 | 0.88 OOMed prefill under a beyond-spec 32k / np 8 load. 0.86 costs about 48,000 tokens of KV pool (about 11%, computed from the pool's bytes per token) and still holds long agent contexts at 3 streams |
| `--max-running-requests` | 3 | Aggregate decode peaks here. A fourth stream adds no throughput and stretches TTFT. CUDA graphs are captured for batch 1–3 only |
| prefill chunk | 4096 | An 8k GDN chunk OOMed in the headroom left after the KV pool. Long prompts still run, in 4k chunks |
| `--hicache-size` | 8 per rank | Host memory per rank for the host cache tier, split between the host KV pool, the sparse-index pool and the host Mamba cache in proportion to their GPU pools (6.8 + 0.4 + 0.7 GB), so `N × 4` ranks = 32 GB. The host KV pool then holds 511,552 tokens, more than the GPU pool, as it should. `page_first` is required for the Mamba host pool |
| disk-tier metadata cache | on | Without it every disk-tier lookup lists the whole storage directory, so requests wait longer as it fills: a 600-token tool result waited 92–119 ms before prefill at 50–68k files, 20 ms with the cache |
| disk-tier page epoch | 3 | The file tier outlives the engine and takes any stored page of the right size as valid. The serve script removes this model's pages once when its page epoch or its weights change. Epoch 2 (2026-11) is the QSA pending-ring fix: with MTP on, earlier trees could store wrong index keys for decoded tokens. Epoch 3 (2026-12): earlier scripts missed the page file names SGLang has used since 2026-11, so pages written under other weights could stay. If you launch by hand, empty the storage directory once after upgrading |
| disk-tier size | 37.5G per rank, 64G free | The file tier has no size limit of its own; a 245k-token session adds tens of GB. `SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE` caps each TP rank's pages (every rank keeps its own), so the directory holds up to 150 GB at TP 4; a rank that reaches it trims to 90%. `SGLANG_HICACHE_FILE_BACKEND_MIN_FREE_SPACE` deletes the least recently used pages before a write would leave less than 64G free on the filesystem. With only the free-space limit, the tier filled a 2 TB disk down to it (277 GB) |
| write policy | `write_back` | `write_through` saturated the disk and made prefix readback collapse. Disk writes happen on eviction and shutdown |
| `SGLANG_DSV41_MXFP8_W8A16` | 1 | The checkpoint's MXFP8 dense layers stay 8-bit and run on the SM70 tensor-core kernel up to 32 rows, which leaves the KV pool 17% larger than unpacking them to fp16 (`0`) |
| `--ple-offload-embedding` | on | The n-gram table stays in host RAM (26.8 GiB). On GPU it OOMs at load |
| `--disable-prefill-cuda-graph` | on | Upstream turns breakable prefill graphs on for this model. Their capture does not fit next to the KV pool sized above (the draft's capture ran out of memory) |
| `--sleep-on-idle` | on | Without it each rank busy-spins a core while idle |
| `--warmups sampling` | on | Builds FlashInfer's sampling kernels at startup. Otherwise the first sampled request waits for the build (about 90 s when the cache is cold) |
| `--enable-cache-report` | on | Surfaces prefix-cache hits to Claude Code. The cache already hits without the flag; the flag only reports them |

`target` drops the four `--speculative-*` lines.

## PCIe V100s

Four PCIe-only V100s with P2P (no NVLink): export `SGLANG_CUSTOM_AR_ALLOW_PCIE=1` before the script. NCCL already uses PCIe P2P between cards behind one switch, so leave `NCCL_P2P_LEVEL` unset; `NVL` would send its traffic through host memory. Leave both unset on an NVLink mesh.

## Limitations

- Stability: on the previous checkpoint, about an hour of agentic load at 1, 2 and 4 streams plus a beyond-spec 32k-token / 8-stream phase, no crash and no wrong output at `--mem-fraction-static 0.86`. The QAD checkpoint has carried a multi-hour manual Claude Code session, the release gates and the measurements above. No multi-day soak.
- Greedy output is not bit-identical across cache states. The radix cache replays an approximate linear-attention state for a cached prefix, so a prompt on a token decision boundary can come out differently cold and warm. Every output is a valid completion.
- The dense NVFP4 linear path is unverified. This checkpoint does not use it: its dense layers are MXFP8, and NVFP4 covers only the experts and the PLE table.
