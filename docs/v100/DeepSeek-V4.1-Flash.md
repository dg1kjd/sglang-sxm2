# DeepSeek-V4.1-Flash on 8× V100

The most capable model this engine serves, for reasoning and world knowledge. As far as we know, no other engine runs it on V100s for local agentic coding. It is slow; it runs.

Official `deepseek-ai/DeepSeek-V4.1-Flash-1214` on 8× V100-SXM2-32GB. This build has carried a multi-hour Claude Code session on a single conversation. Continuations that match a recorded chunk or request stop are not re-prefilled (a few dozen new tokens reach the first token in about 1 s). A suffix of several thousand tokens that was never computed runs at about 300 tok/s: each rank holds 30 of its 48 experts on the GPU, and prefill copies the spilled experts a chunk uses from host memory over PCIe, which is most of the prefill time. Expect about 7 to 11 minutes from launch to ready (four launches on 2026-11-30 and 12-01: 2× Xeon Gold 6130, 352 GB RAM, checkpoint on a PCIe NVMe SSD), and longer when the SSD slows down during the long read (17 minutes once, 2026-10-05). Set up host memory before the first launch ([below](#host-memory)).

## Get the model

Use the official DeepSeek mixed-quant checkpoint. Dense weights are block FP8 (`quant_method: fp8`, 32×32 `ue8m0`); routed experts are native FP4 (`expert_dtype: fp4`, MXFP4). The DSpark draft lives in the same repo. Runtime on this port is FP16 activations and an FP8-E4M3 KV cache. Leave the dense MXFP8 packed; unpacking it to FP16 does not fit in 32 GB. Skip third-party NVFP4 / GPTQ / AWQ re-quants, and skip DeepSeek-V4-Flash: that is a different architecture.

Weights: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214

```bash
# `hf` comes with the venv (huggingface_hub is in requirements.txt).
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
  --exclude "*.py" --local-dir ~/models/DeepSeek-V4.1-Flash-1214

export MODEL_PATH=~/models/DeepSeek-V4.1-Flash-1214
```

Or set `SGLANG_V100_FETCH_WEIGHTS=1` when you start the serve script: it downloads this revision into `MODEL_PATH` if that does not exist yet, checks every file's size and safetensors header, and stops. Drop the page cache before the first start ([below](#host-memory)).

475 GiB (48 shards). 1214 is DeepSeek's December update of DeepSeek-V4.1-Flash (after the original release and 1017): new weights in the same format, with the same config, tokenizer and tensor layout, so the server loads either. The Python files in the repository are DeepSeek's reference code; the server does not use them, so the download skips them. This server encodes prompts with its own port of DeepSeek's encoder. The export is multimodal. The vision tower is one fp32 copy on rank 0; each GEMM streams through that GPU as fp16 and is dropped. The model is MIT-licensed.

| | |
|---|---|
| checkpoint | https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214 , revision `1589ebaa` |
| quantisation | native mixed: MXFP8 dense (e4m3 + UE8M0, 32×32) + MXFP4 routed experts |
| do not use | https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash , https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731 , https://huggingface.co/nvidia/DeepSeek-V4-Flash-nvfp4-DSpark (V4-Flash NVFP4, not V4.1) |

## Host memory

Two large host-side pieces, both on the NUMA node(s) next to the GPUs. Find that node in the `NUMA Affinity` column of `nvidia-smi topo -m`.

- **Engram tables, ~189 GiB**, mapped from a boot-reserved 1 GiB hugetlb pool on the GPU-local node. Each GPU holds its own share of both Engram layers, 16 shards of 11.8 GiB, and each shard rounds up to 12 pages, so reserve **192 pages**. The launch fails loudly if the pool is short instead of falling back to 4 KiB pages. With all eight GPUs on node 1, on the kernel command line:

  ```
  default_hugepagesz=1G hugepagesz=1G hugepages=1:192
  ```

  `hugepages=<node>:<count>` reserves on one node. The server finds the GPUs' node at startup; `SGLANG_DSV41_ENGRAM_NUMA_NODE=<node>` overrides it. With only 190 pages on that node, the last shard cannot be mapped there (checked 2026-12-01). The measured box reserves 190 on node 1 and 2 on node 0, and the engine starts with that.

  When the GPUs' node has less RAM than the two tables together (under about 189 GiB, e.g. a two-socket host with 192 GB per socket), the server keeps the first Engram layer on the GPUs' node and puts the second on the other node (`SGLANG_DSV41_ENGRAM_NUMA_SPLIT=1`, set by the serve script). Then reserve 96 pages on each node, `hugepages=0:96,1:96`. With GPUs on both sockets, the first visible GPU's node counts. This follows the server's placement code; it has not been run on such a host.
- **Pinned expert spill, 13 GiB per GPU** (~104 GiB), on transparent huge pages, not from the hugetlb pool. It is striped layer by layer over the GPU-local node first, then the other nodes (both sockets on a two-socket host, one node on a single-socket host). `SGLANG_DSV41_EXPERT_SPILL_NUMA_NODES=1,0` sets the list by hand.

Before each launch:

- Drop the page cache, especially right after another model: `sync; echo 1 | sudo tee /proc/sys/vm/drop_caches`. Another checkpoint's cached pages compete with this load for memory.
- Turn MGLRU off if `/sys/kernel/mm/lru_gen/enabled` is not `0x0000`: `echo n | sudo tee /sys/kernel/mm/lru_gen/enabled`. With it on, the kernel swaps out the server's own memory ahead of the checkpoint's page cache during the load. On the measured box (Ubuntu 26.04, where it is on by default) the same code swapped out 102 GiB and filled the 64 GiB swap with MGLRU on, and swapped nothing with it off. The serve script warns when it is on. The setting does not survive a reboot.

## Measured performance

Rows dated 2026-12-15 are DeepSeek-V4.1-Flash-1214, streamed chat requests on `scripts/serve_dsv41_v100.sh` as committed, with the expert cold set and the SM70 MXFP8 tensor-core kernel for the dense layers. "Per step" is decoded tokens per verify step, at most 6 with DSpark's 5 draft tokens. The three undated rows are the original release on 2026-09-24, `llm-decode-bench` 0.6.2, temperature 0. All use the 8-card recipe (DSpark on, sticky last-seq, radix cache off, context 262,144, `np=1`). The ship script pins `--max-running-requests 1`.

| check | result |
|---|---|
| Coding, `merge_sorted`, natural stop at ~101 tokens, 3 runs each (2026-12-15): temperature 0 | **14.3** tok/s, 5.6 per step |
| Same, temperature 1, top_p 1.0 (DeepSeek's setting for 1214) | **14.1** tok/s, 5.7 per step |
| Same, temperature 1, top_p 0.95 | **14.1** tok/s, 5.7 per step |
| Same, temperature 0.7, top_p 0.95 | **13.9** tok/s, 5.7 per step |
| Review of a 2,961-token source file, 160 tokens out, temperature 1, top_p 0.95, 3 seeds (2026-12-15) | **9.3** tok/s decode, 3.0 per step; 22.9 s end to end (median) |
| The six chat prompts of the [GLM-5.3-Flash page](GLM-5.3-Flash.md#measured-performance), up to 512 tokens, temperature 0 (2026-12-15) | **8.1** tok/s over all six: code 12.1, refactor 10.4, agent step 9.9, German prose 7.3, math 6.8, explain 5.5 |
| Follow-up turn that appends 50 / 300 / 700 tokens to a resident ~3-6k conversation, 3 each (2026-12-15) | first token after **0.85 / 2.0 / 2.9 s** (median) |
| Headless Claude Code session, read-only code exploration, 40 minutes (2026-12-15) | 29 model turns, 60 tool calls (2 or 3 in parallel in 27 turns), context up to ~116k tokens, 95% of prompt tokens served from the resident conversation |
| Sustained padding decode, 20 s, `ignore_eos` | **2.8** tok/s (ITL 322 ms) |
| Cold prefill scout, server counted 5,286 prompt tokens | TTFT **45.3 s**, **117** tok/s |
| Warmer one-token prefill, 8,004 tokens, spill already touched | TTFT **14.3 s**, **558** tok/s |

The original release measured the same on the 2026-11-30 build: `merge_sorted` 14.4 / 13.4 / 14.1 tok/s, review 8.8, follow-up turns 0.87 / 2.1 / 3.1 s. Only the six-prompt mix moved (8.8 then), single greedy runs whose answers differ between the two checkpoints. Acceptance depends on the text: code and tool calls accept 4 to 6 tokens per step, free prose (reviews, explanations, reasoning) 2 to 3.5, so prose decodes at roughly two thirds of the coding rate. The 2.8 tok/s cell is greedy padding, the case this model loops on. It is a different number from the 14.3 tok/s coding rate and from the ~300 tok/s uncached suffix above. The 117 tok/s scout is the cold first touch; 558 tok/s is the same box after that spill was already warm. Temperature 0 is right for short code and wrong for long prose. Use `temperature=1`, `top_p=1.0` for chat, DeepSeek's recommendation for 1214. The ship script leaves `/health` as a liveness probe (no generation), so a load balancer GET does not drop the sticky pin. `/health_generate` on an idle server does generate: the pin is kept, its CSA2 image goes to the session store, and the next turn loads it back and resumes. With the session store off, a `/health_generate` drops the pin.

**Accuracy.** GSM8K test questions 5 to 223 (219 questions; 0 to 4 are the five worked examples in the prompt), SGLang's 5-shot GSM8K prompt sent as plain text to `/generate`, temperature 0, up to 512 tokens, one request pair at a time (2026-12-15):

| checkpoint | build | correct |
|---|---|---|
| 1214 | 2026-12-15 | **92.7%** (203/219) |
| original release | 2026-12-15 | 86.8% (190/219) |
| original release | 2026-10-07 | 86.8% (190/219) |

Question by question, 1214 fixed 22 of the original's wrong answers and got 9 of its right ones wrong (exact McNemar test, p = 0.03). The original release scored the same on both builds (4 answers changed each way), so the engine changes since October did not cost accuracy. No request failed; one 1214 answer hit the 512-token limit. This is a plain-text few-shot test, not the sgl-eval chat test on the other model pages, so its numbers do not compare with theirs.

## Reference recipe

The wrapper is the supported entry. It exports the env knobs that are not CLI flags, then launches the server.

```bash
export MODEL_PATH=~/models/DeepSeek-V4.1-Flash-1214
export SGLANG_DSV41_DSPARK=1
export SGLANG_DSV41_STICKY_LAST_SEQ=1
export SGLANG_DSV41_CONTEXT_LEN=262144
bash scripts/serve_dsv41_v100.sh
```

Expanded (what the script actually runs when DSpark is on). Spill and sticky are set by the env block, not implied by the CLI flags; Engram placement is `--engram-config`.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TORCH_CUDA_ARCH_LIST=7.0
export FLASHINFER_DISABLE_VERSION_CHECK=1
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
export SGLANG_DSV41_ENGRAM_NUMA_SPLIT=1
export SGLANG_NUMA_BIND_V2=0
export SGLANG_OPT_FP8_WO_A_GEMM=0
export SGLANG_DSV41_DSPARK=1
export SGLANG_DSPARK_OPT_MARKOV_W2_BF16=0
export SGLANG_DSV41_EXPERT_SPILL_APPLY=1
export SGLANG_DSV41_EXPERT_SPILL_GB=13
export SGLANG_DSV41_SPILL_LANDING=36
export SGLANG_DSV41_PREFILL_LANDING=1
export SGLANG_DSV41_EXPERT_SPILL_COLD_SET=scripts/dsv41_flash_cold_set_ep8.json
export SGLANG_DSV41_STICKY_LAST_SEQ=1
export SGLANG_DSV41_CSA2_SESSION_DIR=~/.cache/sglang/csa2-sessions
export SGLANG_DSV41_CSA2_SESSION_KEEP=4
export NCCL_ALGO=allreduce:tree
export NCCL_BUFFSIZE=2097152
export NCCL_MIN_NCHANNELS=1
export NCCL_MAX_NCHANNELS=4

python -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --tp 8 --ep-size 8 \
  --dtype float16 \
  --moe-runner-backend marlin \
  --attention-backend dsv4 \
  --context-length 262144 \
  --chunked-prefill-size 2048 \
  --mem-fraction-static 0.871 \
  --engram-config '{"placement": "cpu", "replication": "none"}' \
  --max-running-requests 1 \
  --max-total-tokens 262144 \
  --max-prefill-tokens 262144 \
  --pre-warm-nccl \
  --warmups dsv41_chunk,sampling \
  --disable-prefill-cuda-graph \
  --cuda-graph-max-bs-decode 1 \
  --disable-radix-cache \
  --reasoning-parser deepseek-v41 \
  --tool-call-parser deepseekv41 \
  --trust-remote-code \
  --disable-custom-all-reduce \
  --sleep-on-idle \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path "${MODEL_PATH}" \
  --disable-overlap-schedule \
  --host 0.0.0.0 \
  --port 11435
```

| knob | ship value | why |
|---|---|---|
| DSpark | on (`γ=5` from the checkpoint) | Best measured TG on this box. `SGLANG_DSV41_DSPARK=0` is greedy Tree |
| sticky last-seq | on | One resident conversation. Exact continuation, or a shorter prefix saved at a chunk or request stop. Anything else drops the pin and prefills from 0, unless it continues a stored conversation (next row). Radix stays off (a radix hit desyncs CSA2 pending state) |
| conversation store | on, last 4 kept | When a request starts a different conversation, the resident one's sparse-attention state is written to disk (`SGLANG_DSV41_CSA2_SESSION_DIR`, default `~/.cache/sglang/csa2-sessions`, empty turns the store off; `SGLANG_DSV41_CSA2_SESSION_KEEP`). A later request that continues a stored conversation from a recorded stop loads it back instead of prefilling from 0. Switching away and back, a 300-token continuation of a 3k-token conversation reached its first token in 3.1 s, against 9.5 s to prefill the 3k tokens cold (2026-10-07) |
| context / max tokens | 262144 | Advertised window. 8k, 32k and 250k prefills are smoked (a 245k-token prompt takes about 24 minutes, 2026-12-15); 512k has not left ~300 MiB for the Engram MXFP8 unpack |
| `--mem-fraction-static` | 0.871 | 0.99 OOMs the Engram unpack on T=6 verify capture. 0.88 OOMed the same 300 MiB unpack on a 461-token sticky prefill (TP7 had 284 MiB). 0.86 raises: no KV pool after draft weights. 0.87 leaves the pool 512 tokens short of 262,144 since the 0.10 GB image-cache reservation; the pool is capped at the context, so 0.871 adds only ~1 MB of KV |
| expert spill | 13 GiB/rank (landing 36) | Spill 12 left 8k ~8 MiB short of that unpack |
| prefill landing | on | Prefill copies the spilled experts a chunk uses into the landing slots, with no swap back to host. 8.3k cold prefill 25 s (42 s with the swap), 300-700-token follow-ups 2.3-3.3 s to the first token (5-6 s with the swap). `SGLANG_DSV41_PREFILL_LANDING=0` restores the GPU-slot swap |
| expert cold set | `scripts/dsv41_flash_cold_set_ep8.json` | Picks which 18 of each GPU's 48 experts per layer live in host memory: the least used on a recorded prompt set (file review, coding, agent turns, reasoning). Recorded on the original release; on 1214's routing over the same five request types (2026-12-15) it gives 11 expert reads from host per decoded token instead of 90 with no table, and a table recorded on 1214 did no better on request types it had not seen. An empty `SGLANG_DSV41_EXPERT_SPILL_COLD_SET=` keeps the last experts of each GPU on the host instead |
| overlap scheduler | off (`--disable-overlap-schedule`) | Each DSpark step waits on the host for its accepted length, so overlap hides nothing and runs one extra verify step (~0.55 s) before a request's first token and after its last. Off, follow-up turns reach the first token ~0.55 s sooner and end ~1.2 s sooner, with the same greedy output. A request that ends on its last step's bonus token has no KV for it yet; the prompt cache then stops one token short and the next turn computes that token again (2026-10-06) |
| `--max-running-requests` | 1 | DSpark would otherwise inflate this |
| `--sleep-on-idle` | on | Without it the eight idle scheduler loops keep about 6 CPU cores busy |
| `--chunked-prefill-size` | 2048 | Vestigial SWA floor is sized for this chunk |

Leave `--speculative-dspark-block-size` at the checkpoint default. Checkpoint weights stay mixed MXFP4 experts + packed MXFP8 dense.

## Limitations

- One conversation on the GPU. A new conversation prefills from zero; continuing one of the last four stored conversations loads it from disk (conversation store above). The resident image does not survive a restart.
- A long suffix that was never computed runs at about 300 tok/s (each prefill chunk copies its spilled experts from host memory over PCIe).
- A few GiB of HBM are left after load. Open-ended greedy decoding (temperature 0) can loop; use `temperature=1`, `top_p=1.0` for chat.
- Image requests stream the rank-0 vision tower through GPU GEMMs: fine for casual use, not fast.
