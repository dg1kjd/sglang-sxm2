# Building sglang-sxm2 from source

Everything here has been executed end-to-end on the reference host. Where a step
has a common failure mode, it is written down with the exact error text, because
most of these fail *quietly* — a missing sm70 kernel does not raise, it returns
"unavailable" and silently falls back to a path that produces wrong output.

`scripts/install_v100.sh` automates the whole sequence. This document explains
what it does, so you can run the steps individually when one fails. The
installer uses a CUDA 12.8 or 12.9 that is already installed, or installs 12.8
from NVIDIA's apt repository, and builds into the venv of step 2
(`SGLANG_V100_VENV` picks another path).

---

## 0. Prerequisites

### Hardware

- V100 32 GB: eight for GLM-5.3-Flash, Hy4-flash and DeepSeek-V4.1-Flash, four
  for Qwen3.8-Flash-Next, Qwen4-35B-A3B, SenseNova-Loop-9B (per copy) and MiniMax-H3. SXM2
  with NVLink is the measured setup. PCIe cards are not measured; the GLM,
  Qwen and Hy4 pages say which switches they need.
- Host RAM and disk depend on the model. The README's Requirements section
  and each model page under `docs/v100/` list them.

### System packages

What the installer installs on Ubuntu:

```bash
sudo apt-get install -y build-essential ca-certificates cmake curl ffmpeg git \
  g++-12 g++-14 jq libnuma-dev libssl-dev ninja-build pkg-config wget
```

`libssl-dev` is needed at run time as well: at its first start, Qwen's disk
cache compiles a hash extension against OpenSSL, and without the headers the
engine stops. ffmpeg is for MiniMax-H3, jq for its examples. SGLang's Rust
extensions need rustc 1.92 or newer; if the distribution's is older, install
one with rustup.

### CUDA

**CUDA 12.8 or 12.9. Not 13.x** — CUDA 13 removed support for compute
capabilities below 7.5, which includes Volta. There is no workaround.

```bash
/usr/local/cuda/bin/nvcc --version   # expect 12.8 or 12.9
```

The serve scripts use `CUDA_HOME`, else `/usr/local/cuda`. If that is another
CUDA, set `CUDA_HOME` to the 12.8 or 12.9 one (for example
`export CUDA_HOME=/usr/local/cuda-12.9`) before building and serving.

NVIDIA's apt repository has CUDA 12.8 and 12.9 for Ubuntu 24.04 but only
CUDA 13 for Ubuntu 26.04. There, install 12.9 with NVIDIA's runfile, toolkit
only (the reference host runs 12.9 installed that way on Ubuntu 26.04).

### Host compiler — the one that catches everyone

CUDA 12.9 caps host-compiler support at **GCC 14**, and its own header says so:

```c
#if __GNUC__ > 14
#error -- unsupported GNU version! gcc versions later than 14 are not supported!
```

Many current distributions default `gcc` to 15. Worse, some install `gcc-15`
without `g++-15`, so the default driver has no `cc1plus` at all and every CUDA
compile dies with:

```
gcc: fatal error: cannot execute 'cc1plus': posix_spawnp: No such file or directory
nvcc fatal   : Failed to preprocess host compiler properties.
```

Check and pin:

```bash
ls /usr/libexec/gcc/x86_64-linux-gnu/*/cc1plus     # which GCCs are complete
g++-14 --version                                   # install if absent

export CC=/usr/bin/gcc-14
export CXX=/usr/bin/g++-14
export CUDAHOSTCXX=/usr/bin/g++-14
export NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-14"
```

`NVCC_PREPEND_FLAGS` matters separately from `CUDAHOSTCXX`: the runtime JIT
kernels invoke a bare `nvcc`, which reads the former but not the latter. The
serve script exports both.

---

## 1. Clone

```bash
git clone https://github.com/dg1kjd/sglang-sxm2.git
cd sglang-sxm2
```

## 2. Python environment

Python 3.12 with its C headers (`Python.h`): the kernel builds below and the
JIT kernels at run time compile against them. The reference host and the
installer use `uv` with its own CPython build, which has them:

```bash
uv venv --python 3.12 --managed-python ~/sglang-v100-venv
source ~/sglang-v100-venv/bin/activate
```

Another venv tool works too. Built on the distribution's Python, it needs the
`-dev` package (`python3.12-dev` on Ubuntu 24.04); without it, step 6 stops
with `fatal error: Python.h: No such file or directory`.

Keep the venv's `bin` on `PATH` for everything below — the JIT kernels shell out
to `ninja`, which is a venv-local binary with no system copy.

## 3. Python dependencies

```bash
pip install --no-deps -r requirements.txt
```

`--no-deps` is mandatory. `python/pyproject.toml` carries upstream's pins, which
target the CUDA 13 stack; letting pip resolve freely pulls cu13 wheels and
breaks Volta support. `requirements.txt` pins the exact validated cu12 set.

Then install SGLang itself, still without dependency resolution. This builds
SGLang's Rust extensions, so it needs Rust 1.92 or newer (`rustup` if the
distro's `cargo` is older). The Rust radix tree requires torch 2.11 or newer
and is optional (the Python tree is the default), so leave it out:

```bash
SGLANG_BUILD_RUST_EXTS=multimodal,server \
  pip install --no-deps --no-build-isolation -e python/
```

## 4. FlashInfer for sm70

Upstream FlashInfer does not build for Volta. The port carries a patch:

```bash
export SGLANG_V100_DEPS_DIR=~/.cache/sglang-v100-sources
# clone at the pinned revision, apply patches/flashinfer-sm70.patch and
# patches/flashinfer-sm70-cutile-optional.patch (the cuTile guard), then:
pip install --no-deps --no-build-isolation -e "$SGLANG_V100_DEPS_DIR/flashinfer-sm70"
```

Pinned revision: `c3c40a7b90b792fc59f90f8f55c9e2de9c1b6833`.
`scripts/install_v100.sh` does the clone-and-patch for you.

## 5. sglang-kernel, sm70 only

```bash
export TORCH_CUDA_ARCH_LIST=7.0
export CMAKE_ARGS="-DSGL_KERNEL_V100_ONLY=ON -DSGL_KERNEL_COMPILE_THREADS=2"
pip install --no-deps --no-build-isolation python/sglang/kernels/aot
```

Two things to know:

- **`--no-build-isolation` is required, not an optimisation.** The AOT
  `pyproject.toml` declares `torch==2.14.1` as a *build* requirement. An
  isolated build would fetch that and produce an extension whose ABI does not
  match the runtime's torch 2.9.1.
- **`SGL_KERNEL_V100_ONLY=ON` matters a lot.** With it, the build is 38 objects
  and about 11 minutes. Without it, the Hopper FlashAttention-3 target is also
  compiled — 374 more objects of sm90a kernels that cannot run on Volta,
  turning an 11-minute build into an hour.

Confirm the arch in the configure output:

```
-- Added CUDA NVCC flags for: -gencode;arch=compute_70,code=sm_70
```

(The CMake target is named `common_ops_sm100_build` regardless — that is a
label, not the architecture.)

## 6. TurboMind sm70 and Marlin V100

```bash
python scripts/build_sm70_turbomind.py     # block-FP8 + FP16 MoE backend
bash   scripts/setup_v100_marlin.sh        # GPTQ/AWQ repack + NVFP4 MoE
```

Both install their `.so` into `python/sglang/kernels/prebuilt/`, which is where
`sglang.kernels.sm70_paths` looks. That module is the single place that knows
the location; if you relocate the artifacts, change it there and nowhere else.

**This step is not optional.** The stock upstream Marlin MoE kernel is an empty
stub below sm80: it writes nothing. If the V100 kernels are missing, the server
starts, answers, and returns **zero-valued expert output** — plausible-looking
garbage rather than an error. You will see this warning at startup:

```
SM70 (V100) detected but the marlin_v100 MoE kernel was not found.
... routed-expert output will be ZERO (incorrect).
```

Treat it as fatal.

## 7. Restore the CUDA 12 NCCL

Some wheels pull the cu13 NCCL, which torch 2.9.1 cannot use:

```bash
pip uninstall -y nvidia-nccl-cu13
pip install --force-reinstall --no-deps nvidia-nccl-cu12==2.27.5
```

## 8. Model weights

Each model page has its download command and checkpoint notes:
[GLM-5.3-Flash](GLM-5.3-Flash.md), [Qwen3.8-Flash-Next](Qwen3.8-Flash-Next.md),
[DeepSeek-V4.1-Flash](DeepSeek-V4.1-Flash.md), [Hy4-flash](Hy4-flash.md),
[Qwen4-35B-A3B](Qwen4-35B-A3B.md), [SenseNova-Loop-9B](SenseNova-Loop-9B.md), [MiniMax-H3](MiniMax-H3.md).
The commands pin the revision the serve scripts are tested with; all of them
are listed in `scripts/v100_weights.json`.

```bash
# `hf` comes with the venv (huggingface_hub is in requirements.txt).
hf download RadixArk/GLM-5.3-Flash-NVFP4 --revision f46cf340d35a22d0d83d0c1dac8957cf2b1bcd35 \
  --local-dir ~/models/GLM-5.3-Flash-NVFP4
```

The same can be done by the helper, which also checks every file's size and
safetensors header against that revision before it moves the directory into
place:

```bash
python -I scripts/fetch_weights_v100.py --list                      # models, repos, sizes
python -I scripts/fetch_weights_v100.py glm53 ~/models/GLM-5.3-Flash-NVFP4
python -I scripts/fetch_weights_v100.py --check glm53 ~/models/GLM-5.3-Flash-NVFP4
```

Or set `SGLANG_V100_FETCH_WEIGHTS=1` when you start a serve script: it runs that
download when the model directory does not exist yet. It downloads into
`<dir>.partial` (a rerun resumes there) and refuses to start when the disk has
too little room.

## 9. Verify

```bash
bash scripts/smoke_v100.sh
```

Expect every line to report a registration:

```
SGLang V100 environment is ready: 2.9.1+cu128
FlashInfer SM70 sampling: ...
Attention: SGLang TileLang SM70 package
SM70 kernel: .../sgl_kernel/sm70/common_ops.abi3.so
SM70 Marlin repack: registered
SM70 TurboMind FP8: registered
SM70 TurboMind FP16 MoE: registered
SM70 TurboMind exact AWQ dequantizer: registered
NCCL: 2.27.5
```

The check runs the Python the serve scripts use: `SGLANG_V100_VENV` (default
`~/sglang-v100-venv`), else the active venv. `SGLANG_V100_PYTHON` names one
directly:

```bash
SGLANG_V100_PYTHON=$(which python) bash scripts/smoke_v100.sh
```

A first line `Skipping import of cpp extensions due to incompatible torch
version` comes from torchao and is expected with torch 2.9.1.

## 10. Serve

```bash
GLM53_MODEL=~/models/GLM-5.3-Flash-NVFP4 bash scripts/serve_glm53_flash_nvfp4_v100.sh
```

Each launcher carries the tuned serving config for its model, with the
*reasons* for each memory-sensitive value in its comments. Read them before
changing `--mem-fraction-static`, the prefill chunk size, or the KV dtype. The
scripts take Python from `SGLANG_V100_VENV` (default `~/sglang-v100-venv`); if
that has none, from the active venv or conda env.

Raise the locked-memory limit before serving Qwen3.8-Flash-Next or Qwen4-35B-A3B. Their host KV
tier (about 12 GiB per GPU) is pinned and then locked with `mlock`, and the
default limit of 8 MiB refuses the lock. The engine still runs (it logs
`mlock of a ... pinned host buffer failed`), but the kernel then keeps scanning
those pages when memory gets tight. Once, as root, then log in again:

```bash
printf '%s soft memlock unlimited\n%s hard memlock unlimited\n' "$USER" "$USER" \
  | sudo tee /etc/security/limits.d/90-sglang-memlock.conf
ulimit -l      # in the new login: unlimited
```

The systemd unit and the Docker services set this themselves.

The first launch of each model compiles its sm70 JIT kernels; expect up to 16
minutes. Later launches reuse the builds under `~/.cache/sglang`. The first
long prompts compile a few more kernels, about 10 s for each new size:
Qwen3.8's first 245k-token prompt took 138 s instead of 58 s.

Ready when the log says:

```
The server is fired up and ready to roll!
```

## 11. Run it as a service (recommended)

The serve script derives its repo root from its own location and takes the venv
from `SGLANG_V100_VENV`. That is convenient interactively and a trap over time:
run a stale checkout's copy of the script, or leave a different venv active, and
you silently serve the wrong tree. A unit file pins both.

```bash
sudo cp scripts/sglang-v100.service.example /etc/systemd/system/sglang-v100.service
sudo cp scripts/sglang-v100.env.example     /etc/sglang-v100.env
$EDITOR /etc/sglang-v100.env      # venv, model path, port, GPUs
$EDITOR /etc/systemd/system/sglang-v100.service   # User=, WorkingDirectory=, ExecStart= paths

sudo systemctl daemon-reload
sudo systemctl enable --now sglang-v100
journalctl -u sglang-v100 -f
```

`TimeoutStartSec=infinity` is deliberate: a cold JIT cache compiles on every
rank at once, the cache is only written on success, and a start timeout would
kill it mid-compile every time, so it would never converge.

---

## Docker

The container runs the same steps as this document. It is built from source on
your machine; no pre-built image is published.

### Host requirements

- An NVIDIA driver from the R570 series or newer (the image uses CUDA 12.8.1).
- Docker with Compose v2 and Buildx, and the NVIDIA Container Toolkit
  registered as a Docker runtime:

  ```bash
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
  docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi
  ```

- About 100 GB of disk while building: the image is 32 GB, and
  `docker builder prune` frees the ~55 GB build cache afterwards.
- For DeepSeek-V4.1-Flash, the 1 GiB hugepages reserved on the host, as in its
  model page. A container cannot reserve them.

### How it is built

`docker/v100.Dockerfile` has three stages:

| stage | contents |
|---|---|
| `base` | CUDA 12.8.1 devel on Ubuntu 24.04, g++-12 and g++-14, Python 3.12 venv in `/opt/venv` |
| `builder` | step 3's `requirements.txt` with `--no-deps`, then FlashInfer sm70, TurboMind sm70, sglang-kernel, Marlin V100 and SGLang with its Rust extensions, each its own layer |
| `runtime` | `libssl-dev` (for the hash extension Qwen compiles at its first start), the venv, FlashInfer and the `python/` tree from `builder`, the serve scripts and the entrypoint |

The native kernels come before the application code, so a change under
`python/` rebuilds only the last layers. The last builder step checks that
every kernel library contains sm70 code and the expected entry points. A cold
build takes about an hour; `MAX_JOBS` caps the compiler parallelism.

### How it is composed

`docker/v100-compose.yaml` defines one service per model on the same image:

| service | model | GPUs | port | checkpoint under `MODELS_DIR` |
|---|---|---|---|---|
| `glm53` | GLM-5.3-Flash | 8 | 11435 | `GLM-5.3-Flash-NVFP4` |
| `hy4` | Hy4-flash, DFly | 8 | 11435 | `Hy4-flash-NVFP4` |
| `qwen38` | Qwen3.8-Flash-Next, MTP | 4 | 11435 | `Qwen3.8-Flash-Next-NVFP4-QAD` (`QWEN38_CHECKPOINT` picks another, which you download yourself) |
| `dsv41` | DeepSeek-V4.1-Flash-1214 | 8 | 11435 | `DeepSeek-V4.1-Flash-1214` |
| `sensenova` | SenseNova-Loop-9B (experimental) | 4 per copy (`SENSENOVA_DP`) | 11435 | `SenseNova-Loop-9B` |
| `h3` | MiniMax-H3 video | 4 | 30010 | `MiniMax-H3` |

Every service sits behind a profile of its own name, so nothing starts by
accident; naming the service on the command line selects it. All services use
host networking and host IPC (NCCL and the custom all-reduce need both), an
unlimited `memlock` for pinned host memory, and all GPUs. `qwen38` and `dsv41`
also get `CAP_SYS_NICE`: they place host buffers on NUMA nodes
(`set_mempolicy`/`mbind`), which Docker's default seccomp profile allows only
with that capability. DeepSeek-V4.1 stops at startup without it.

| mount | in the container | holds |
|---|---|---|
| `${MODELS_DIR:-~/models}` | `/models`, writable | checkpoints; a missing one is downloaded here |
| volume `sglang-sxm2-cache` | `/root/.cache` | Hugging Face cache, Qwen's host KV tier, DeepSeek's session store, the SM70 kernels built on first use (`sglang/`) |
| volume `sglang-sxm2-jit` | `/root/sglang-v100-jit` | FlashInfer, TileLang, Triton and Inductor JIT kernels |

### Using it

From the repository root:

```bash
docker compose -f docker/v100-compose.yaml build glm53     # builds the one shared image
MODELS_DIR=/data/models docker compose -f docker/v100-compose.yaml up glm53
```

A bare `docker compose build` builds nothing, because every service is behind
a profile. Start one language model at a time; they share port 11435. The first
launch of each model compiles its JIT kernels into the `sglang-sxm2-jit`
volume: about 10 minutes for GLM, 12 for Muse Glimmer, 16 for Qwen4; later
launches start from the cache. The first long prompts after that compile a few
more, about 10 s for each new size.

A service whose checkpoint directory does not exist under `MODELS_DIR`
downloads it first, at the revision in `scripts/v100_weights.json`, and checks
every file before the server loads it. Create `MODELS_DIR` yourself before the
first start: the container runs as root, and the download hands its files to the
owner of `MODELS_DIR` (a directory Docker creates is owned by root). With
`sudo`, give variables after it (`sudo MODELS_DIR=$HOME/models docker compose
...`): sudo drops your environment, and its `~` is `/root`. The download refuses
to start when the disk has less room than the checkpoint needs; an interrupted
download resumes from `<name>.partial`. Set `HF_TOKEN` for a gated repo, and
`SGLANG_V100_FETCH_WEIGHTS=0` to turn the download off. `dsv41` stops after its
475 GiB download, so you can drop the host's page cache before the first start
(see its model page). To download without starting a server:

```bash
docker compose -f docker/v100-compose.yaml run --rm glm53 \
  python -I scripts/fetch_weights_v100.py glm53 /models/GLM-5.3-Flash-NVFP4
```

These variables pass through from the shell; an unset one keeps the serve
script's default:

| service | variables |
|---|---|
| all | `SGLANG_V100_HOST` (`127.0.0.1` keeps the server off the network), `SGLANG_V100_PORT` (language models; `h3` uses `H3_PORT`), `SGLANG_V100_SKIP_STARTUP_CHECK`, `SGLANG_V100_FETCH_WEIGHTS`, `HF_TOKEN` |
| `glm53` | `GLM53_GPUS`, `GLM53_VISION`, `GLM53_MTP_STEPS`, `GLM53_VIDEO_MAX_TOKENS`, `GLM53_EXTRA_ARGS` |
| `qwen38` | `QWEN38_CHECKPOINT`, `FLASH_NEXT_GPUS`, `SGLANG_CUSTOM_AR_ALLOW_PCIE`, `FLASH_NEXT_EXTRA_ARGS` |
| `dsv41` | `SGLANG_DSV41_DSPARK`, `SGLANG_DSV41_CONTEXT_LEN` |
| `hy4` | `HY4_GPUS`, `HY4_DFLY`, `HY4_VISION`, `HY4_VIDEO_MAX_TOKENS`, `HY4_EXTRA_ARGS` |
| `sensenova` | `SENSENOVA_DP`, `SENSENOVA_GPUS`, `SENSENOVA_MAX_RUNNING`, `SENSENOVA_TOP_K`, `SENSENOVA_EXTRA_ARGS` |
| `h3` | `H3_GPUS`, `H3_PORT` |

On PCIe cards without NVLink set `SGLANG_CUSTOM_AR_ALLOW_PCIE=1` for Qwen (see
its page).

The entrypoint, `docker/v100-entrypoint.sh`, takes the model as its first
argument and runs the kernel check from step 9 before each model unless
`SGLANG_V100_SKIP_STARTUP_CHECK=1`:

```bash
docker compose -f docker/v100-compose.yaml run --rm glm53 smoke         # kernel check only
docker compose -f docker/v100-compose.yaml run --rm qwen38 qwen38 target  # Qwen without MTP
docker compose -f docker/v100-compose.yaml run --rm h3 h3 ref2va        # H3 reference mode
docker compose -f docker/v100-compose.yaml run --rm glm53 bash          # a shell in the image
```

Arguments starting with `--` go to `python -m sglang.launch_server` directly.

---

## Troubleshooting

Failures observed during bring-up, with their causes.

| Symptom | Cause |
|---|---|
| `cannot execute 'cc1plus'` | Default `gcc` is 15 (or has no C++ backend). Set `CC`/`CXX`/`CUDAHOSTCXX`/`NVCC_PREPEND_FLAGS` to GCC 14 — see §0. |
| `No such file or directory: 'ninja'` | The venv's `bin` is not on `PATH`. The JIT shells out to `ninja`, and there is usually no system copy. |
| `cannot import name 'AnyTokensFormat' from 'xgrammar.structural_tag'` | xgrammar is older than 0.2.1. |
| `SM70 NVFP4 decode extension is unavailable` | A relocated `.cu` was not found. All sm70 sources live under `python/sglang/kernels/jit/csrc/`; consumers must resolve them via `sglang.kernels.sm70_paths.sm70_csrc()`. |
| `ModuleNotFoundError: No module named 'deep_gemm'` during graph capture | An sm90+ backend was imported behind a bare `_is_cuda` gate — and V100 *is* CUDA. Optional backends must load through `_optional_graph_backend_types()`. |
| `AssertionError: Unsupported layout: layer_first` | `--hicache-mem-layout` must be `page_first`. `MambaPoolHost` accepts only `page_first`/`page_first_direct`. |
| `slice [0, N) escapes the M-byte pull workspace` | An all-reduce larger than the workspace was forced into the custom path. Oversized reduces must fall back to NCCL. |
| Correct-looking but nonsensical answers | Almost certainly the Marlin MoE stub — see §6. Check the startup log for the ZERO-output warning. |
| ~100% CPU per rank while idle | `--sleep-on-idle` is not in effect. Healthy idle is ~4% per rank, with the scheduler blocked in `zmq.poll`. |

### Build takes an hour

You forgot `-DSGL_KERNEL_V100_ONLY=ON`, and are compiling the Hopper FA3 kernel
set. See §5.
