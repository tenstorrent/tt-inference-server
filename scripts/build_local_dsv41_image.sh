#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
#
# Build the DeepSeek-V4.1-Flash (Blackhole Galaxy) vLLM server image from LOCAL,
# possibly unpushed, checkouts of tt-metal, tt-inference-server and vllm-tt-plugin.
# Uses vllm-tt-metal/vllm.tt-metal.local.Dockerfile (COPY of git-archive exports instead
# of git clone). Needs network (PyPI, GitHub, ghcr.io, download.pytorch.org), no device.
#
# The tt-metal build layers are keyed on the tt-metal tree WITHOUT models/ (shas are not build
# args of the builder stage), so a models/-only, plugin-only or tt-inference-server-only change
# rebuilds only the cheap layers. Reuse the toolchain base with BASE_TAG=<existing tag>.
#
# Usage: scripts/build_local_dsv41_image.sh [--skip-base]
# Env overrides: TT_METAL_DIR, TTIS_DIR, PLUGIN_DIR, CTX_ROOT, BASE_TAG, IMAGE_REPO, MODEL_SPEC_JSON
#
# MODEL_SPEC_JSON: a catalog committed in the tt-inference-server checkout, path relative to its root
# (e.g. release/dsv41_flash_rel8/model_spec.json), baked as the image's model_spec.json. Unset: the
# catalog is exported from the dev model specs.
#
# Each repo is exported at the HEAD commit read at start (uncommitted changes are NOT
# included); the three shas are recorded in /home/container_app_user/BUILD_INFO.
set -euo pipefail

TT_METAL_DIR=${TT_METAL_DIR:-/mnt/tt-data/ssinghal/tests/tt-metal}
TTIS_DIR=${TTIS_DIR:-/mnt/tt-data/ssinghal/tests/tt-inference-server}
PLUGIN_DIR=${PLUGIN_DIR:-/mnt/tt-data/ssinghal/wt/plugin_sampled}
CTX_ROOT=${CTX_ROOT:-/mnt/tt-data/ssinghal/dsv4-docker-ctx}
IMAGE_REPO=${IMAGE_REPO:-dsv41-flash-local}
SKIP_BASE=0
[[ "${1:-}" == "--skip-base" ]] && SKIP_BASE=1

# Pin the commits with METAL_SHA / TTIS_SHA / PLUGIN_SHA; REUSE_CTX=1 reuses an already
# exported context of the same tag (resume after a failed base/image build).
METAL_SHA=${METAL_SHA:-$(git -C "$TT_METAL_DIR" rev-parse HEAD)}
TTIS_SHA=${TTIS_SHA:-$(git -C "$TTIS_DIR" rev-parse HEAD)}
PLUGIN_SHA=${PLUGIN_SHA:-$(git -C "$PLUGIN_DIR" rev-parse HEAD)}
TAG="${METAL_SHA:0:11}-${TTIS_SHA:0:8}-${PLUGIN_SHA:0:7}"
IMAGE="${IMAGE_REPO}:${TAG}"
BASE_TAG=${BASE_TAG:-tt-metalium-ci-build:local-${METAL_SHA:0:11}}
CTX="${CTX_ROOT}/${TAG}"
echo "tt-metal=$METAL_SHA tt-inference-server=$TTIS_SHA vllm-tt-plugin=$PLUGIN_SHA"
echo "image=$IMAGE base=$BASE_TAG ctx=$CTX"

# ---- 1. export sources (no .git, no untracked/ignored files, no build artifacts) ----
if [[ "${REUSE_CTX:-0}" == 1 && -f "$CTX/model_spec.json" ]]; then echo "reusing $CTX"; else
rm -rf "$CTX"; mkdir -p "$CTX/tt-metal" "$CTX/vllm-tt-plugin" "$CTX/tis"
git -C "$TT_METAL_DIR" archive "$METAL_SHA" | tar -x -C "$CTX/tt-metal"
# git archive skips submodules: export each at the commit recorded in the superproject
git -C "$TT_METAL_DIR" ls-tree -r "$METAL_SHA" | awk '$2=="commit"{print $3, $4}' | while read -r sha path; do
    mkdir -p "$CTX/tt-metal/$path"
    git -C "$TT_METAL_DIR/$path" archive "$sha" | tar -x -C "$CTX/tt-metal/$path"
done
git -C "$PLUGIN_DIR" archive "$PLUGIN_SHA" | tar -x -C "$CTX/vllm-tt-plugin"
git -C "$TTIS_DIR" archive "$TTIS_SHA" | tar -x -C "$CTX/tis"
# tt-inference-server pieces the image needs, plus the model catalog (dev env: the
# DeepSeek-V4.1-Flash entry lives in workflows/model_specs/dev)
mkdir -p "$CTX/vllm-tt-metal"
cp -a "$CTX/tis/vllm-tt-metal/src" "$CTX/vllm-tt-metal/src"
cp -a "$CTX/tis/vllm-tt-metal/requirements.txt" "$CTX/vllm-tt-metal/"
# git archive expands $Format:%H$ (export-subst) in cmake/version.cmake: a different file per commit, which would
# invalidate the COPY tt-metal layer and with it the C++ build. Freeze the fallback version to a constant (the real
# shas are in BUILD_INFO) so the build layers are reused across commits.
python3 - "$CTX/tt-metal/cmake/version.cmake" <<'PY'
import re, sys
p = sys.argv[1]
s = open(p).read()
s = re.sub(r'set\(fallbackVersion "[^"]*"\)', 'set(fallbackVersion "v0.80.0-dev20260930-301-g6e04eefa6b0")', s)
s = re.sub(r'set\(fallbackHash "[^"]*"\)', 'set(fallbackHash "6e04eefa6b0")', s)
s = re.sub(r'set\(fallbackSha "[^"]*"\)', 'set(fallbackSha "6e04eefa6b028dfdc7a3316dccd23fe933fd1e65")', s)
open(p, "w").write(s)
PY
cp -a "$CTX/tis/utils" "$CTX/tis/VERSION" "$CTX/tis/reference_config" "$CTX/tis/workflows" "$CTX/tis/workflow_module" "$CTX/tis/report_module" "$CTX/"
# models/ is copied after the C++ build (see the Dockerfile): keep it out of the build layers
mv "$CTX/tt-metal/models" "$CTX/tt-metal-models"
if [[ -n "${MODEL_SPEC_JSON:-}" ]]; then
    (cd "$CTX/tis" && git init -q)
    cp "$CTX/tis/$MODEL_SPEC_JSON" "$CTX/model_spec.json"
    echo "model_spec.json: $MODEL_SPEC_JSON"
else
(cd "$CTX/tis" && git init -q && MODEL_SPECS_ENV=dev python3 -c "
from pathlib import Path
from workflows.model_spec import MODEL_SPECS, export_model_specs_json
n = export_model_specs_json(MODEL_SPECS, Path('$CTX/model_spec.json'))
print('model_spec.json:', n, 'specs')")
fi
cp "$CTX/tis/vllm-tt-metal/vllm.tt-metal.local.Dockerfile" "$CTX/Dockerfile"
# the workflow clients (run.py --workflow evals/benchmarks, run_workflows.py, llm_module, test_module, launchers, requirements) run FROM THE IMAGE
# against a server (docker run --entrypoint ... python3 run.py ...): keep the tree (without the parts a client does not need) for the last layer
(cd "$CTX/tis" && rm -rf tt-media-server docs charts mooncake tt-sglang-plugin dynamo_frontend .devcontainer tests test_fixtures)
mv "$CTX/tis" "$CTX/ttis"
fi
du -sh "$CTX"

# DOCKER_HOST selects the daemon (e.g. a private dockerd with its data-root on a big disk).
# BUILD_NETWORK=host is needed when that daemon runs with --bridge=none.
BUILD_JOBS=${BUILD_JOBS:-16}
BUILD_NETWORK=${BUILD_NETWORK:-default}
NET_FILES=""
if [[ "$BUILD_NETWORK" != default ]]; then   # --set *.network does not work: use an override bake file
    for t in ccache clangbuildanalyzer cmake curl dockerfile-frontend doxygen gdb iwyu mold openmpi oras sfpi syft-scanner yq zstd ci-build-venv ci-build; do
        echo "target \"$t\" { network = \"$BUILD_NETWORK\" }"
    done > "$CTX/netover.hcl"
    NET_FILES="-f $CTX/netover.hcl --allow network.$BUILD_NETWORK"
fi
# ---- 2. base (toolchain) image from the tt-metal export's own dockerfile/docker-bake.hcl ----
if [[ $SKIP_BASE == 0 ]] && ! docker image inspect "$BASE_TAG" >/dev/null 2>&1; then
    (cd "$CTX/tt-metal" && UBUNTU_VERSION=22.04 docker buildx bake -f dockerfile/docker-bake.hcl \
        $NET_FILES --set "ci-build.tags=$BASE_TAG" --load ci-build)
fi

# ---- 3. the image ----
docker build --network "$BUILD_NETWORK" --build-arg BUILD_JOBS="$BUILD_JOBS" -t "$IMAGE" -f "$CTX/Dockerfile" \
    --build-arg TT_METAL_DOCKERFILE_URL="$BASE_TAG" \
    --build-arg TT_METAL_COMMIT_SHA_OR_TAG="$METAL_SHA" \
    --build-arg TT_INFERENCE_SERVER_COMMIT="$TTIS_SHA" \
    --build-arg VLLM_TT_PLUGIN_COMMIT="$PLUGIN_SHA" \
    "$CTX"
echo "BUILT $IMAGE"
