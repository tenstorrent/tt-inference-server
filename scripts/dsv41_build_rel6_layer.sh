#!/bin/bash
# Build the DeepSeek-V4.1-Flash 0.25.0 (rel6) image as ONE thin layer over the 0.24.0 release image.
#   BASE      the 0.24.0 release image (default: the published ghcr tag, which must be the image with the scheduler/agentx fixes, id 9579b67b905a)
#   TT_METAL_DIR  tt-metal checkout of branch ssinghal/dsv4p1-release-0.25.0 (model dir + C++ guard sources)
#   PLUGIN_DIR    vllm-tt-plugin checkout of branch ssinghal/dsv4p1-release-0.25.0
#   TTIS_DIR      tt-inference-server checkout of branch ssinghal/dsv4p1-release-0.25.0 (this script, catalog)
#   LIBS_DIR      optional: directory with the prebuilt MoE-mux-guard libraries _ttnncpp.so and _ttnn.so (copied over the image's);
#                 leave unset when BASE was itself built from the 0.25.0 tt-metal branch (then the guard is already compiled in)
# prints  BUILT <image tag>   (tag dsv41-flash-local:rel6-<tt-metal sha>-<plugin sha>-<tis sha>)
set -euo pipefail
BASE=${BASE:-ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.24.0-7717738-480cb72}
: "${TT_METAL_DIR:?}" "${PLUGIN_DIR:?}" "${TTIS_DIR:?}"
CTX=${CTX_ROOT:-$PWD/rel6_ctx}; rm -rf "$CTX"; mkdir -p "$CTX/model" "$CTX/plugin"
M=models/demos/blackhole/deepseek_v41_flash
TM_SHA=$(git -C "$TT_METAL_DIR" rev-parse --short=11 HEAD); PL_SHA=$(git -C "$PLUGIN_DIR" rev-parse --short=7 HEAD); TI_SHA=$(git -C "$TTIS_DIR" rev-parse --short=9 HEAD)
TAG=${TAG:-dsv41-flash-local:rel6-$TM_SHA-$PL_SHA-$TI_SHA}
# tracked files only (git ls-files -z | tar): export of the committed tree, no bytecode, no untracked files
( cd "$TT_METAL_DIR" && git ls-files -z $M | tar --null -T - -cf - ) | tar -xf - -C "$CTX/model"
( cd "$PLUGIN_DIR" && git ls-files -z src/vllm_tt_plugin | tar --null -T - -cf - ) | tar -xf - -C "$CTX/plugin"
cp "$TTIS_DIR/release/dsv41_flash_rel6/model_spec.json" "$CTX/model_spec.json"
git -C "$TTIS_DIR" rev-parse HEAD > "$CTX/GIT_SHA"
if [ -n "${LIBS_DIR:-}" ]; then mkdir -p "$CTX/libs"; cp "$LIBS_DIR/_ttnncpp.so" "$LIBS_DIR/_ttnn.so" "$CTX/libs/"; LIBS_COPY="COPY --chown=container_app_user:container_app_user libs/_ttnncpp.so /home/container_app_user/tt-metal/build_Release/lib/_ttnncpp.so
COPY --chown=container_app_user:container_app_user libs/_ttnn.so /home/container_app_user/tt-metal/ttnn/ttnn/_ttnn.so"; else LIBS_COPY=""; fi
cat > "$CTX/BUILD_INFO_rel6" <<E
DeepSeek-V4.1-Flash release 0.25.0 (rel6), a thin layer over $BASE
tt-metal $(git -C "$TT_METAL_DIR" rev-parse HEAD) (branch ssinghal/dsv4p1-release-0.25.0): model dir = ssinghal/dsv4p1-dsP feaf5fff956; C++ MoE mux guard sources e836c698368 a534d5f6643 d97e92f91ab
vllm-tt-plugin $(git -C "$PLUGIN_DIR" rev-parse HEAD) (branch ssinghal/dsv4p1-release-0.25.0)
tt-inference-server $(git -C "$TTIS_DIR" rev-parse HEAD) (branch ssinghal/dsv4p1-release-0.25.0): catalog release/dsv41_flash_rel6/model_spec.json
prebuilt MoE mux guard libraries copied over the image's: ${LIBS_DIR:-none (compiled from source in BASE)}
built $(date -u +%FT%TZ)
E
cat > "$CTX/Dockerfile" <<D
FROM $BASE
USER root
RUN rm -rf /home/container_app_user/tt-metal/$M /home/container_app_user/vllm-tt-plugin/src/vllm_tt_plugin
COPY --chown=container_app_user:container_app_user model/$M /home/container_app_user/tt-metal/$M
COPY --chown=container_app_user:container_app_user plugin/src/vllm_tt_plugin /home/container_app_user/vllm-tt-plugin/src/vllm_tt_plugin
COPY --chown=container_app_user:container_app_user model_spec.json /home/container_app_user/model_specs/model_spec.json
COPY --chown=container_app_user:container_app_user GIT_SHA /home/container_app_user/tt-inference-server/GIT_SHA
COPY --chown=container_app_user:container_app_user BUILD_INFO_rel6 /home/container_app_user/BUILD_INFO
$LIBS_COPY
RUN cd /home/container_app_user/tt-metal/$M/tt/t16_kernels \\
 && mkdir -p final && cp -a sdpa/. final/ && cp -a state2/. final/ && chown -R container_app_user:container_app_user final
USER container_app_user
D
docker build --network host -t "$TAG" "$CTX"
echo "BUILT $TAG"
