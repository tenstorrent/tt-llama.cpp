#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Build tt-metal at the commit pinned in ggml/src/ggml-metalium/tt-metal.lock, then llama.cpp with the Metalium
# backend. Same steps as the manual build in docs/backend/Metalium.md.
#
# usage: scripts/build-metalium.sh [tt-metal-dir] [tt-metal-install-dir]
#   tt-metal-dir          default ../tt-metal; cloned if missing, else must be a clean checkout of the pinned commit
#   tt-metal-install-dir  default <tt-metal-dir>-install; must not exist yet (unless tt-metal is already built)
# METALIUM_SKIP_DEPS=1 skips tt-metal's install_dependencies.sh (sudo) when its dependencies are already installed.
set -euo pipefail

LLAMA=$(cd "$(dirname "$0")/.." && pwd)
TT_METAL_HOME=${1:-$LLAMA/../tt-metal}
INSTALL=${2:-$TT_METAL_HOME-install}
TOOL_DIR="$LLAMA/ggml/src/ggml-metalium/tools"
TT_METAL_COMMIT=$(awk '$1 == "commit:" {print $2}' "$LLAMA/ggml/src/ggml-metalium/tt-metal.lock")
RECORD_NAME=$(python3 -B -c 'import sys; sys.path.insert(0, sys.argv[1]); import build_tt_metal_with_source_id as t; print(t.RECORD_NAME)' "$TOOL_DIR")

# 1. tt-metal at the pinned commit, with its dependencies
if [ ! -d "$TT_METAL_HOME" ]; then
    git clone https://github.com/tenstorrent/tt-metal.git "$TT_METAL_HOME"
    git -C "$TT_METAL_HOME" checkout "$TT_METAL_COMMIT"
    git -C "$TT_METAL_HOME" submodule update --init --recursive
    if [ "${METALIUM_SKIP_DEPS:-0}" != 1 ]; then
        (cd "$TT_METAL_HOME" && sudo ./install_dependencies.sh)
    fi
    (cd "$TT_METAL_HOME" && ./create_venv.sh)
fi
TT_METAL_HOME=$(cd "$TT_METAL_HOME" && pwd)
export TT_METAL_HOME
if [ "$(git -C "$TT_METAL_HOME" rev-parse HEAD)" != "$TT_METAL_COMMIT" ]; then
    echo "error: $TT_METAL_HOME is not at the pinned commit $TT_METAL_COMMIT" >&2
    exit 1
fi
# tt-metal's install_dependencies.sh installs CMake 4.0.2; with an older CMake (Ubuntu 24.04 ships 3.28) its build fails
CMAKE_VERSION=$(cmake --version | awk 'NR == 1 {print $3}')
if [ "${CMAKE_VERSION%%.*}" -lt 4 ]; then
    echo "error: tt-metal needs CMake 4.0 or newer (its install_dependencies.sh installs it); found $CMAKE_VERSION" >&2
    exit 1
fi

# 2. build and install tt-metal (skipped if this checkout already has a build record)
RECORD="$TT_METAL_HOME/build/$RECORD_NAME"
if [ -f "$RECORD" ]; then
    echo "tt-metal already built: $TT_METAL_HOME/build"
else
    python3 "$TOOL_DIR/build_tt_metal_with_source_id.py" build \
        --source-root "$TT_METAL_HOME" \
        --install-root "$INSTALL" \
        --expected-commit "$TT_METAL_COMMIT" \
        --toolchain "$TT_METAL_HOME/cmake/x86_64-linux-gcc-12-toolchain.cmake" \
        --python-executable "$TT_METAL_HOME/python_env/bin/python"
fi

# 3. llama.cpp; the build record makes configure check tt-metal against the pinned commit. The web UI assets are
# pinned to the upstream llama.cpp build this tree is based on (b12098); this repository's build number differs.
export HF_UI_VERSION=${HF_UI_VERSION:-b12098}
cmake -S "$LLAMA" -B "$LLAMA/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_METALIUM=ON \
    -DGGML_METALIUM_TT_METAL_BUILD_PROVENANCE_PATH="$RECORD" \
    -DCMAKE_C_COMPILER=gcc-12 -DCMAKE_CXX_COMPILER=g++-12
cmake --build "$LLAMA/build"

echo
echo "Built. To run:"
echo "  export TT_METAL_RUNTIME_ROOT=$TT_METAL_HOME"
echo "  $LLAMA/build/bin/llama-cli -m model.gguf -ngl all"
