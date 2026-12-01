#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# Builds the ttnn_wan_cpp extension against an existing tt-metal build and runs ext/test_generate.py (Wan2.2 T2V on a T3K: Python pipeline against
# the C++ Generator, same prompt and seed). Writes generate.json (times, bit-identity) and generate.log to $OUT.
# Required env: TT_METAL_HOME (built, with python_env), TT_DIT_CACHE_DIR (cached Wan2.2 weights), OUT. Optional: HF_HOME, RESET_CMD (default `tt-smi -r`;
# a galaxy needs its own reset command), WAN_RESOLUTION (WIDTHxHEIGHT, default 832x480). The mesh and fabric follow the device count (8: T3K 2x4, 32: galaxy 4x8, ring fabric).
set -euo pipefail
: "${TT_METAL_HOME:?}" "${TT_DIT_CACHE_DIR:?}" "${OUT:?}"
HERE="$(cd "$(dirname "$0")" && pwd)"
BUILD="${BUILD:-$OUT/build_ext}"
mkdir -p "$OUT"
source "$TT_METAL_HOME/python_env/bin/activate"
export TT_METAL_RUNTIME_ROOT="$TT_METAL_HOME" HF_HUB_OFFLINE=1
NB=$(ls -d "$TT_METAL_HOME"/.cpmcache/nanobind/*/cmake | head -1)
cmake -S "$HERE/ext" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -Dnanobind_DIR="$NB" \
  -DCMAKE_PREFIX_PATH="$TT_METAL_HOME/build_Release" \
  -DTT-Metalium_DIR="$TT_METAL_HOME/build_Release/lib/cmake/tt-metalium" -DTT-NN_DIR="$TT_METAL_HOME/build_Release/lib/cmake/tt-nn" \
  ${CMAKE_EXTRA:-}
ninja -C "$BUILD"
export PYTHONPATH="$TT_METAL_HOME:$BUILD:$HERE/ext"
cd "$TT_METAL_HOME"
${RESET_CMD:-tt-smi -r} >/dev/null 2>&1 || true; sleep 5
python "$HERE/ext/test_generate.py" "$OUT/generate.json" 2>&1 | tee "$OUT/generate.log" | tail -40
python - "$OUT/generate.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print("python_s", r["python_s"], "cpp_s", r["cpp_s"])
assert r["cpp1_identical"] and r["cpp2_identical"] and r["python_again_identical"], "video differs"
PY
