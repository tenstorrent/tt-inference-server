#!/bin/bash
# Build the DeepSeek-V4.1-Flash rel7 image as ONE thin layer over the rel6 (0.25.0) release image.
#   BASE          rel6 image (default ghcr .../vllm-tt-metal-src-dsv4.1-flash:0.25.0-b5fecba-c82da22, id ddb441207b25)
#   TT_METAL_DIR  tt-metal checkout of ssinghal/dsv4p1-release-rel7 (its model dir differs from rel6 b5fecbaade7 only in the files copied here)
#   TTIS_DIR      tt-inference-server checkout of ssinghal/dsv4p1-release-rel7 (this script, catalog release/dsv41_flash_rel7/model_spec.json)
# The plugin is unchanged (c82da22). Python model files + one JIT kernel source (paged_kernels/row_copy_raw_v2.cpp); no C++ library change.
# prints  BUILT <tag>  (tags: dsv41-flash-local:rel7-<tt-metal sha>-c82da22-<tis sha> and ghcr...:0.26.0-<tt-metal sha7>-c82da22)
set -euo pipefail
BASE=${BASE:-ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.25.0-b5fecba-c82da22}
REL6_TM=b5fecbaade7
: "${TT_METAL_DIR:?}" "${TTIS_DIR:?}"
CTX=${CTX_ROOT:-$PWD/rel7_ctx}; rm -rf "$CTX"; mkdir -p "$CTX/files"
M=models/demos/blackhole/deepseek_v41_flash
TM_SHA=$(git -C "$TT_METAL_DIR" rev-parse --short=11 HEAD); TI_SHA=$(git -C "$TTIS_DIR" rev-parse --short=9 HEAD); PL_SHA=c82da22
TAG=${TAG:-dsv41-flash-local:rel7-$TM_SHA-$PL_SHA-$TI_SHA}
GTAG=${GTAG:-ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.26.0-${TM_SHA:0:7}-$PL_SHA}
[ -z "$(git -C "$TT_METAL_DIR" diff --name-only --diff-filter=DR $REL6_TM HEAD -- $M)" ] || { echo "deleted/renamed files: not supported"; exit 1; }
( cd "$TT_METAL_DIR" && git diff -z --name-only $REL6_TM HEAD -- $M | tar --null -T - -cf - ) | tar -xf - -C "$CTX/files"
( cd "$CTX/files" && find . -type f | sort ) > "$CTX/CHANGED_FILES"
cp "$TTIS_DIR/release/dsv41_flash_rel7/model_spec.json" "$CTX/model_spec.json"
cp "$TTIS_DIR/scripts/dsv41_agentx/run_agentx.sh" "$CTX/run_agentx.sh"   # rel7: accepts B=4 (b4_1m entry, concurrency 4)
git -C "$TTIS_DIR" rev-parse HEAD > "$CTX/GIT_SHA"
cat > "$CTX/BUILD_INFO_rel7" <<E
DeepSeek-V4.1-Flash rel7, a thin layer over $BASE (rel6 0.25.0)
tt-metal $(git -C "$TT_METAL_DIR" rev-parse HEAD) (branch ssinghal/dsv4p1-release-rel7): model files changed since $REL6_TM copied over the image
vllm-tt-plugin c82da22 (unchanged from rel6)
tt-inference-server $(git -C "$TTIS_DIR" rev-parse HEAD) (branch ssinghal/dsv4p1-release-rel7): catalog release/dsv41_flash_rel7/model_spec.json
built $(date -u +%FT%TZ)
E
cat > "$CTX/Dockerfile" <<D
FROM $BASE
COPY --chown=container_app_user:container_app_user files/ /home/container_app_user/tt-metal/
COPY --chown=container_app_user:container_app_user model_spec.json /home/container_app_user/model_specs/model_spec.json
COPY --chown=container_app_user:container_app_user GIT_SHA /home/container_app_user/tt-inference-server/GIT_SHA
COPY --chown=container_app_user:container_app_user BUILD_INFO_rel7 /home/container_app_user/BUILD_INFO
COPY --chown=container_app_user:container_app_user CHANGED_FILES /home/container_app_user/REL7_CHANGED_FILES
COPY --chown=container_app_user:container_app_user run_agentx.sh /home/container_app_user/tt-inference-server/scripts/dsv41_agentx/run_agentx.sh
D
docker build --network host -t "$TAG" "$CTX"
docker tag "$TAG" "$GTAG"
echo "BUILT $TAG $GTAG"
