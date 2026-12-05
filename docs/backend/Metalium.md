# llama.cpp for Metalium

## Table of Contents

- [Background](#background)
- [Dependencies](#dependencies)
- [Build and use](#build-and-use)
- [Hardware support](#hardware-support)
- [Tested models](#tested-models)
- [Data types](#data-types)
- [Environment variables](#environment-variables)
- [Known issues](#known-issues)
- [For developers](#for-developers)
- [Credits](#credits)

## Background

Tenstorrent makes AI processors (Wormhole, Blackhole) built to scale across many chips.

**Metalium and TTNN** are Tenstorrent's low-level programming model and operator library (analogous to CUDA and
cuDNN + ATen). They run neural network computation on Tenstorrent devices and provide primitives for scaling to
several connected chips.

This backend calls TTNN operators where they exist. Where TTNN has no matching operator, the backend runs its own
Metalium kernels, so operations and data stay on the device.

> [!NOTE]
> Tenstorrent's documentation sometimes shortens Metalium (officially TT-Metalium) to "Metal". It has nothing to do
> with Apple's Metal API. This backend always says Metalium.

## Dependencies

* A Tenstorrent card with its driver and firmware, set up with tt-metal's
  [installation guide](https://github.com/tenstorrent/tt-metal/blob/main/INSTALLING.md).
* `git`, CMake 3.24 or newer, Ninja, GCC 12 (`gcc-12`, `g++-12`), the hwloc and NUMA libraries
  (`libhwloc-dev`, `libnuma-dev`) and `python3`. tt-metal's `install_dependencies.sh` installs these on Ubuntu 22.04;
  on Ubuntu 24.04 also install `gcc-12` and `g++-12`.
* Recommended: boot with `iommu=pt` (or `intel_iommu=on iommu=pt` / `amd_iommu=on iommu=pt`). With a translating
  IOMMU, the default on many distributions, tt-metal runs a real-time profiler that uses about one host CPU core per
  device.

## Build and use

The backend is built and tested against one tt-metal commit, pinned in `ggml/src/ggml-metalium/tt-metal.lock`.

### Build

```bash
cd /path/to/llama.cpp
scripts/build-metalium.sh [/path/to/tt-metal] [/path/to/tt-metal-install]
```

The script clones tt-metal at the pinned commit (default `../tt-metal`), installs its dependencies (this asks for
sudo), builds and installs tt-metal (default install directory `../tt-metal-install`, which must not exist yet), then
builds llama.cpp into `build/`. If tt-metal's dependencies are already installed, set `METALIUM_SKIP_DEPS=1` to skip
that step. tt-metal needs CMake 4.0 or newer first in `PATH` (its dependency script installs 4.0.2).

The same steps by hand:

```bash
cd /path/to/llama.cpp
export TT_METAL_COMMIT="$(awk '$1 == "commit:" {print $2}' ggml/src/ggml-metalium/tt-metal.lock)"
export TT_METAL_HOME=/path/to/tt-metal
git clone https://github.com/tenstorrent/tt-metal.git "$TT_METAL_HOME"
git -C "$TT_METAL_HOME" checkout "$TT_METAL_COMMIT"
git -C "$TT_METAL_HOME" submodule update --init --recursive
(cd "$TT_METAL_HOME" && sudo ./install_dependencies.sh && ./create_venv.sh)
python3 ggml/src/ggml-metalium/tools/build_tt_metal_with_source_id.py build \
  --source-root "$TT_METAL_HOME" --install-root /path/to/tt-metal-install \
  --expected-commit "$TT_METAL_COMMIT" \
  --toolchain "$TT_METAL_HOME/cmake/x86_64-linux-gcc-12-toolchain.cmake" \
  --python-executable "$TT_METAL_HOME/python_env/bin/python"
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_METALIUM=ON \
  -DCMAKE_C_COMPILER=gcc-12 -DCMAKE_CXX_COMPILER=g++-12
cmake --build build
```

The build tool builds tt-metal in `$TT_METAL_HOME/build` and installs it to the install directory; neither may exist
yet.

**Reproducible build (optional).** The build tool also writes a build record (a `.json` file) in
`$TT_METAL_HOME/build/`. Pass its path to the configure step with `-DGGML_METALIUM_TT_METAL_BUILD_PROVENANCE_PATH=`
and configure stops if tt-metal is at another commit, has local changes, or its installed files do not match the
build. Without it, the commit is not checked. `scripts/build-metalium.sh` always passes it. After an OS toolchain
upgrade the check fails until tt-metal is rebuilt.

### Run

A Tenstorrent device is a GPU to llama.cpp:

```bash
export TT_METAL_RUNTIME_ROOT=/path/to/tt-metal
build/bin/llama-cli -m model.gguf -ngl all -st -p "The capital of France is"   # -st: answer once and exit
build/bin/llama-server -m model.gguf -c 32768
```

* The first run compiles kernels and starts slowly; compiled kernels are cached in `~/.cache/tt-metal-cache/`.
* Several chips as one device (experimental): set `GGML_METALIUM_MESH_SHAPE=1x4` (or `1x2`).

### Use with Ollama

Tested with Ollama v0.40.15. Build with `-DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF` (plus the
cmake flags of the manual build), then link the backend into Ollama's library directory, for example
`sudo mkdir -p /usr/local/lib/ollama/metalium && sudo ln -sf "$PWD/build/bin/libggml-metalium.so" /usr/local/lib/ollama/metalium/`.
Ollama's installer replaces `lib/ollama` on upgrade, so re-run the link after every Ollama upgrade.
Start Ollama with `TT_METAL_RUNTIME_ROOT` set and `OLLAMA_MAX_LOADED_MODELS=1` (one model per chip, until the backend
has its own chip lock).

## Hardware support

This release is tested primarily on Blackhole.

| Tenstorrent device | Status |
|:-------------------|:-------|
| Blackhole p150 (11x10 grid) | Supported |
| Wormhole n150, n300 | Experimental: not tested in this release |
| 2-4 chips as one tensor-parallel device (several p150 cards, or p300 cards) | Experimental |
| Blackhole 12x10-grid systems | Not supported |

## Tested models

"Tested on latest" means tested on this version of the backend on one Blackhole p150 (11x10 grid). "Tested earlier"
means tested on an earlier version. Many other models will run as well, but are not tested
extensively.

| Model | Chips | Status |
|:------|:------|:-------|
| GLM-4.7-Flash | 1 | Tested on latest |
| Qwen3.6-35B-A3B | 1; 2, 4 tested earlier | Tested on latest |
| Qwen3.8-27B | 1; 2, 4 tested earlier | Tested on latest |
| Gemma 4 26B-A4B | 1 | Tested on latest; below our accuracy bar, see [Known issues](#known-issues) |
| Inkling 2 | 1 | Tested on latest |
| Qwen4-35B-A3B | 1 | Tested on latest; 2-4 chips and MTP drafting are not supported yet |
| Qwen3-30B-A3B | 1, 2 | Tested earlier |
| Qwen3-8B | 1 | Tested earlier, also in Ollama with tool calling |
| Llama-3.1-8B, Llama-3.2-3B | 1 | Tested earlier |
| Gemma 3 12B | 1 | Tested earlier |
| Gemma 4 E2B | 1 | Tested earlier |
| Gemma 4 12B | 1 | Tested earlier; below our accuracy bar, see [Known issues](#known-issues) |
| gpt-oss-20b | 1 | Tested earlier |
| gpt-oss-120b | 2, 4 | Tested earlier; 2 chips with the GGUF weight store (`GGML_METALIUM_QUANT_STORAGE_DTYPE=GGUF`) |
| Qwen3-Next-80B-A3B | 4 | Tested earlier |
| Qwen3.5-122B-A10B | 4 | Tested earlier |
| Qwen3.8-Flash-Next | 4 | Tested earlier; see [Known issues](#known-issues) for GGUFs with merged tensors |

## Data types

Quantized weights are stored on the device as BFLOAT4_B or BFLOAT8_B (Tenstorrent block-float formats) by default.
On Blackhole, Q4_0 weights and dense (non-expert) Q4_K and Q5_K weights stay in their native GGUF form. If output
looks degraded, set `GGML_METALIUM_QUANT_STORAGE_DTYPE=BFLOAT8_B` (about 2x the weight memory, slower decode).
F32, F16 and BF16 tensors are stored as BFLOAT16.

q8_0/q4_0 KV cache (`-ctk`/`-ctv`) is supported on 1 Blackhole chip with `-fa on`, saving 44 %/69 % KV memory.

## Environment variables

| Variable | Values | Description |
|----------|--------|-------------|
| TT_METAL_RUNTIME_ROOT | path (required) | tt-metal checkout used at run time |
| TT_VISIBLE_DEVICES | index or PCI address | Pick the chip(s) the process sees, e.g. `0000:01:00.0` |
| GGML_METALIUM_MESH_SHAPE | `<rows>x<cols>`, e.g. `1x2`, `1x4` | Open several chips as one device (experimental) |
| GGML_METALIUM_QUANT_STORAGE_DTYPE | BFLOAT4_B, BFLOAT8_B, GGUF | Device storage of all quantized weights |
| GGML_METALIUM_`<TYPE>`_STORAGE_DTYPE | BFLOAT4_B, BFLOAT8_B, GGUF | Storage of one quantized type, e.g. `GGML_METALIUM_Q4_0_STORAGE_DTYPE=BFLOAT4_B` |

Other GGML_METALIUM_* variables are developer switches: unsupported, and they may change or go away.

## Known issues

* Quantized KV caches (`-ctk`/`-ctv` q8_0, q4_0) run on one Blackhole chip with flash attention (`-fa on`). Decode
  outside the in-place scope (sinks, sliding window, ALiBi, q_heads / kv_heads not dividing 32) reads them
  dequantized and slows with depth compared with the F16 cache (see [Data types](#data-types)). Other quantized KV types and
  quantized caches on 2-4 chips fail to load the context with a message naming the reason; in Ollama
  (`OLLAMA_KV_CACHE_TYPE`) this shows up as a memory allocation error when the model loads. A context shift over a
  quantized cache is not supported.
* Gemma 4 12B and 26B-A4B stay below our accuracy bar (same-top-1 ~85-88 % vs a CPU F16-KV reference): K/V carries
  BF16 precision on the device. Streaming prefill attention is off by default for Gemma 4.
* Falcon-H1 7B stays below our accuracy bar (same-top-1 81 % with BFLOAT4_B, 88 % with BFLOAT8_B).
* Embedding models: with the default BFLOAT4_B storage, embeddings from a quantized model differ noticeably from the
  CPU's (cosine similarity about 0.85 on Nomic Embed v1.5 Q4_K_M). Set `GGML_METALIUM_QUANT_STORAGE_DTYPE=BFLOAT8_B`
  or use an F16 GGUF; both match the CPU (cosine 0.99 or better).
* Native GGUF prefill (Q4_0, dense Q4_K / Q5_K) is slower than BFLOAT4_B storage.
* Qwen3.8-Flash-Next GGUFs converted with the current converter (merged tensors, e.g. ggml-org's) prefill at about
  60 % of the speed of files with separate tensors (e.g. unsloth's); decode is unaffected.
* Multi-device (tensor parallel) is experimental.
* 2-4 chips: each collective's first call for a new shape (on a server, each new prompt length) keeps its semaphores in
  L1 for the life of the process, about 256 B a core per new prompt length for gpt-oss at 1x4. A long-running server
  with many distinct prompt lengths slowly loses L1, and each such call recaptures the graph traces captured before it
  (`GGML_METALIUM_TRACE_L1_GUARD`).
* gpt-oss on 2-4 chips (tensor parallel): keep `-ub` at 512 (the default). A larger micro-batch either fails each
  request with "Compute error" or, with the GGUF weight store, does not fit in device memory.
* Ollama on 2-4 chips has not been tested.
* Ollama with a draft model is slow on Gemma 4.
* Qwen3.6 in Ollama: its registry tag turns MTP drafting on by default, which is slower on this backend. Turn it
  off with `"draft_num_predict": 0` in the request options, or once with a Modelfile (`FROM qwen3.6` and
  `PARAMETER draft_num_predict 0`, then `ollama create qwen3.6-tt -f Modelfile`). MTP drafting does not run on
  2-4 chips: the graph is refused and each request fails with "Compute error".
* One process per chip: two processes, or two loaded models, on the same chip are not supported (for Ollama, see
  above).
* Some stock `test-backend-ops` cases fail by design: the device computes in BF16 and block-float formats, which
  miss the CPU's FP32 tolerance on those cases.

## For developers

The backend lives in `ggml/src/ggml-metalium`. Test changes with `test-backend-ops` (built with
`-DLLAMA_BUILD_TESTS=ON`): `test-backend-ops test -b METALIUM0` compares every op against the CPU backend, and
`-o <OP>` limits it to one op. See also Known issues on cases that miss the CPU's tolerance by design.

`GGML_MUL_MAT` evaluates `mul_mat(a, b) = matmul(b, transpose(a))` because ggml stores `b` pre-transposed; the
backend runs it as `ttnn.matmul(b, a, transpose_b=true)`.

## Credits

This backend builds on the original Metalium backend by marty1885:
https://github.com/marty1885/llama.cpp (branch `metalium-support`).
