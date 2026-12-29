#!/bin/bash
# Builds the server image from this tt-inference-server checkout and tt-metal $METAL (cloned by sha from
# github.com/tenstorrent-metal/tt-metal, so the commit must be pushed), then checks it. About 1-1.5 h.
set -uo pipefail
source "$(dirname "$0")/env.sh"
cd "$REPO" || exit 1

# A stale ghcr.io login blocks the public base image; build with an empty docker config.
export DOCKER_CONFIG=$STATE/anon-docker
mkdir -p "$DOCKER_CONFIG" && echo '{}' > "$DOCKER_CONFIG/config.json"

say "BUILD started: tt-metal ${METAL:0:9}, server $(git rev-parse --short HEAD) -> $IMG"
if ! docker build --progress=plain --platform=linux/amd64 \
    --build-arg TT_METAL_COMMIT_SHA_OR_TAG=$METAL \
    -t $IMG -f tt-media-server/Dockerfile . > "$STATE/build.log" 2>&1; then
  say "BUILD FAILED, see $STATE/build.log"; exit 1
fi
if docker run --rm --entrypoint /bin/bash $IMG -c '
    set -e; cd $TT_METAL_HOME; source python_env/bin/activate
    test "$TT_METAL_COMMIT_SHA_OR_TAG" = '$METAL'
    grep -q _step_cache_warmup_requests server/tt_model_runners/generation_runners.py
    grep -q WAIT_SECONDS server/open_ai_api/generations.py
    grep -q "release_ping_pong_buffers()" models/tt_dit/pipelines/flux3_klein/pipeline_flux3_klein.py
    grep -q "(4096, 16384): ((6, 8, 12, (2, 2)), (2, 8, 16, (2, 2)), _WH_PROJ_OUT_LARGE)" \
      models/tt_dit/models/transformers/flux3_klein/transformer_flux3_klein.py
    python -c "import ttnn; from models.tt_dit.pipelines.flux3_klein import pipeline_flux3_klein"' \
    > "$STATE/image-check.log" 2>&1; then
  say "IMAGE OK: $IMG"
else
  say "IMAGE CHECK FAILED, see $STATE/image-check.log"; exit 1
fi
