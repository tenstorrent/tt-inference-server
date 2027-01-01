#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# For an existing, exclusive single-node Blackhole Galaxy allocation only.
set -euo pipefail
umask 077
if [[ ${1:-} != --exclusive-galaxy || ! ${2:-} =~ ^(image|video)$ ]]; then
    echo "Usage: galaxy.sh --exclusive-galaxy image|video [portal CLI options]" >&2
    exit 2
fi
mode=$2
shift 2
: "${SLURM_JOB_ID:?}" "${SLURM_JOB_NODELIST:?}" "${MEDIA_IMAGE:?}" "${HF_HOME:?}"
[[ ${SLURM_JOB_NUM_NODES:?} == 1 && $(hostname -s) == "$(scontrol show hostnames "$SLURM_JOB_NODELIST")" ]]
[[ -d /dev/tenstorrent && -d /dev/hugepages-1G && -d "$HF_HOME/hub" ]]
script=$(cd "$(dirname "$0")" && pwd)/run.py
REQUEST_PORTAL_MEDIA_KEY=$(python3 -c 'import secrets; print(secrets.token_hex(32))')
export REQUEST_PORTAL_MEDIA_KEY
export API_KEY="$REQUEST_PORTAL_MEDIA_KEY"
export MODEL=flux-3-image-klein MODEL_RUNNER=tt-flux-3-image-klein
extra=(-e FLUX3_PROMPT_UPSAMPLER_FROZEN=1)
if [[ $mode == video ]]; then
    export MODEL=MiniMax-H3-FL2VA-LightX2V MODEL_RUNNER=tt-minimax-h3-fl2va-lightx2v
    lora=lightx2v/minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors
    [[ -f "${H3_WEIGHTS:?}/$lora" ]]
    extra=(--mount "type=bind,src=$H3_WEIGHTS,dst=/model,readonly"
        -e MODEL_WEIGHTS_DIR=/model -e MODEL_WEIGHTS_PATH=/model
        -e MINIMAX_H3_MODEL_PATH=/model -e MINIMAX_H3_LORA_PATH="/model/$lora"
        -e MINIMAX_H3_VAE_OUTPUT=yuv420 -e MINIMAX_H3_TOPOLOGY=linear
        -e 'MESH_DEVICE=(4, 8)' -e MODEL_SERVICE=video -e TT_METAL_FABRIC_ROUTER_SYNC_TIMEOUT_MS=120000)
fi
echo "Slurm $SLURM_JOB_ID on $(hostname -s), $MODEL with $MODEL_RUNNER"
cid=$(docker run --rm -d --pull=never --user container_app_user --ipc host \
    -p 127.0.0.1:8000:8000 --device /dev/tenstorrent \
    -v /dev/hugepages-1G:/dev/hugepages-1G \
    --mount "type=bind,src=$HF_HOME,dst=/models,readonly" \
    -e HF_HOME=/models -e HF_HUB_CACHE=/models/hub -e HF_HUB_OFFLINE=1 \
    -e TT_DIT_CACHE_DIR=/tmp/dit_cache -e TT_METAL_CACHE=/tmp/ttcache \
    -e API_KEY -e NO_AUTH=false -e MODEL -e MODEL_RUNNER -e DEVICE=bh-galaxy -e ARCH_NAME=blackhole \
    "${extra[@]}" --entrypoint bash "$MEDIA_IMAGE" -ec '
        source "${PYTHON_ENV_DIR}/bin/activate"
        cd "${TT_METAL_HOME}/server"
        exec uvicorn main:app --lifespan on --host 0.0.0.0 --port 8000')
trap 'docker stop -t 30 "$cid" >/dev/null || true' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
docker inspect -f '{{.Image}}' "$cid"
for ((i=0; i<180; i++)); do
    [[ $(docker inspect -f '{{.State.Running}}' "$cid") == true ]]
    if curl -q --noproxy '*' -fs --max-time 5 http://127.0.0.1:8000/tt-liveness |
        python3 -c 'import json,sys; sys.exit(json.load(sys.stdin).get("model_ready") is not True)' 2>/dev/null
    then
        docker exec "$cid" bash -c 'readlink /proc/[0-9]*/fd/* | grep "^/dev/tenstorrent/" | sort -u | grep .'
        python3 "$script" "$mode" --run "$@"
        exit 0
    fi
    sleep 5
done
echo "Media server readiness timed out" >&2
exit 1
