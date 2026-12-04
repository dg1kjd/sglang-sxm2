# Licences in the sglang-sxm2 image

This directory is `/opt/sglang/LICENSES` in the image built from
`docker/v100.Dockerfile`. This project's code is under the Apache License 2.0:
`/opt/sglang/LICENSE`, with `/opt/sglang/NOTICE` and `/opt/sglang/CREDITS.md`
next to it. The image also contains other people's software under their own
licences. This page lists where each part's licence text is.

## Native code built into the image

| What | Where in the image | Built from | Licence and texts |
|---|---|---|---|
| sglang-kernel (V100 build) | `/opt/venv/lib/python3.12/site-packages/sgl_kernel` | `python/sglang/kernels/aot` of this repository; its CMake also compiles in CUTLASS `57e3cfb4`, {fmt} `553ec11e` and FlashInfer `bc29697b` | Apache-2.0 (`/opt/sglang/LICENSE`); CUTLASS BSD-3-Clause (`cutlass/LICENSE-57e3cfb4.txt`); {fmt} MIT (`fmt/LICENSE`); FlashInfer Apache-2.0 (`flashinfer/NOTICE-bc29697b`, third-party texts in `/opt/deps/flashinfer-sm70/licenses/`) |
| FlashInfer for SM70 | `/opt/deps/flashinfer-sm70` | haohervchb/flashinfer `c3c40a7b` plus `patches/flashinfer-sm70.patch` | Apache-2.0: `LICENSE`, `NOTICE` and `licenses/` in that directory |
| TurboMind SM70 kernels | `/opt/sglang/python/sglang/kernels/prebuilt/_sm70_turbomind_v100.so` | 1Cat-vLLM `6ada86ed` `csrc/` (which contains code from InternLM lmdeploy), CUTLASS `da5e086d`, and this repository's bindings | Apache-2.0 (`1Cat-vLLM/LICENSE`, `lmdeploy/LICENSE`); CUTLASS BSD-3-Clause (`cutlass/LICENSE-da5e086d.txt`) |
| Marlin SM70 kernels | `/opt/sglang/python/sglang/kernels/prebuilt/_sm70_marlin_v100_{dense,moe}.abi3.so` | zhinianqin/marlin_v100 `6d72a499` plus `patches/marlin-v100-*.patch`, CUTLASS v4.2.1 | See "marlin_v100" below; CUTLASS BSD-3-Clause (`cutlass/LICENSE-v4.2.1.txt`) |
| Rust extensions | `/opt/sglang/python/sglang/srt/rust_extensions/*.so` | `rust/` of this repository plus crates from crates.io, linked statically | Apache-2.0 for this repository's code; each crate's licence texts in `rust-crates/`. `INDEX.tsv` lists every crate cargo downloaded for the build, so also build-time-only crates and crates for other platforms that are not in the binaries; for crates that ship no licence file it gives the declared licence only |

## marlin_v100

The Marlin kernels for SM70 come from
[zhinianqin/marlin_v100](https://github.com/zhinianqin/marlin_v100), which its
author describes as a Marlin workspace extracted from vLLM. The files it took
from vLLM keep vLLM's Apache-2.0 headers. Marlin itself
([IST-DASLab/marlin](https://github.com/IST-DASLab/marlin)) is Apache-2.0. The
repository states no licence for the author's own SM70 files: as of 2026-12-03
it has no licence file and no licence statement in its README or docs.

## Python packages

Each package in `/opt/venv` carries its licence in its `*.dist-info`
directory. `python-packages.tsv` lists every package with its declared licence
and the licence files it ships. sglang (`/opt/sglang/python`) is this
repository's code.

## Ubuntu packages, and the GPL parts

`debian-packages.tsv` lists every installed Debian package with its source
package and version. Each package's licence is in
`/usr/share/doc/<package>/copyright`.

These parts are under the GPL:

- Ubuntu's `ffmpeg` packages (the `ffmpeg` program, `libavcodec60`,
  `libpostproc57` and others) are a GPL build and pull in `libx264-164` and
  `libx265-199` (GPL-2.0-or-later). torchcodec decodes video through these
  libraries. The source of every Ubuntu package listed in
  `debian-packages.tsv` is available with `apt-get source <source>=<version>`
  (with `deb-src` enabled), or from
  `https://launchpad.net/ubuntu/+source/<source>/<version>`.
- PyAV 16.1.0 (`av`, BSD-3-Clause) bundles FFmpeg 8.0.1 (LGPL), libx264 and
  libx265 (GPL-2.0-or-later) and other codec libraries in
  `site-packages/av.libs`. They come from PyAV's pyav-ffmpeg build 8.0.1-3; its
  build scripts and the upstream source locations are at
  https://github.com/PyAV-Org/pyav-ffmpeg, and PyAV's source at
  https://github.com/PyAV-Org/PyAV/tree/v16.1.0.
- Programs of the Ubuntu base system (bash, coreutils and others) are GPL;
  they are listed in `debian-packages.tsv` like every other package.

## NVIDIA

The CUDA base image's licence is `/NGC-DL-CONTAINER-LICENSE`. The NVIDIA CUDA
packages installed with pip carry their licences in their dist-info
directories.
