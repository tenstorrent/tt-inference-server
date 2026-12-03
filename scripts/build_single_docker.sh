#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

set -euo pipefail  # Exit on error, print commands, unset variables treated as errors, and exit on pipeline failure

check_image_not_exists_remote() {
    local image_tag="$1"
    if docker manifest inspect "${image_tag}" > /dev/null 2>&1; then
        echo "✅ The image exists on GHCR: ${image_tag}"
        return 0
    else
        echo "The image does NOT exist on GHCR: ${image_tag}"
        return 1
    fi
}

check_image_not_exists_local() {
    local image_tag="$1"
    if docker inspect --type=image "${image_tag}" > /dev/null 2>&1; then
        echo "✅ The image exists locally: ${image_tag}"
        return 0
    else
        echo "The image does NOT exist locally: ${image_tag}"
        return 1
    fi
}

resolve_commit_to_full_sha() {
    local commit_ref="$1"
    local resolved

    # Try git ls-remote (works for tags and branch tips)
    resolved=$(git ls-remote https://github.com/tenstorrent/tt-metal.git 2>/dev/null | grep "${commit_ref}" | head -1 | awk '{print $1}')
    if [ -n "$resolved" ]; then
        echo "$resolved"
        return 0
    fi

    # Fallback: GitHub API (resolves short SHAs to full SHAs)
    resolved=$(curl -sf "https://api.github.com/repos/tenstorrent/tt-metal/commits/${commit_ref}" | python3 -c "import sys, json; print(json.load(sys.stdin)['sha'])" 2>/dev/null)
    if [ -n "$resolved" ]; then
        echo "$resolved"
        return 0
    fi

    # Could not resolve, return original
    echo "$commit_ref"
    return 1
}

# ==============================================================================
# Main script logic
# ==============================================================================

# Ensure script is being executed, not sourced
if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
    echo "⛔ Error: This script is being sourced. Please make execute it:"
    echo "chmod +x ./build_docker.sh && ./build_docker.sh"
    set +euo pipefail  # Unset 'set -euo pipefail' when sourcing so it doesnt exit or mess up sourcing shell
    return 1;  # 'return' works when sourced; 'exit' would terminate the shell
fi

echo "DEPRECATION NOTICE: build_single_docker.sh is deprecated, use build_docker_images.py for new development."

# defaults
force_build=false
force_push=false
build=false
push_images=false
release=false
UBUNTU_VERSION="20.04"
CONTAINER_APP_UID=1000
TT_METAL_COMMIT_SHA_OR_TAG=v0.56.0-rc6
TT_VLLM_COMMIT_SHA_OR_TAG=b9564bf364e95a3850619fc7b2ed968cc71e30b7
TT_QUETZAL_COMMIT_SHA=""
TT_QUETZAL_SOURCE_DIR=""
TT_VLLM_PLUGIN_SOURCE_DIR=""
TAG_SUFFIX=""
IMAGE_REPO="ghcr.io/tenstorrent/tt-inference-server"
# ------------------------------------------------------------------------------
# Process CLI options
# ------------------------------------------------------------------------------
while [ $# -gt 0 ]; do
    case "$1" in
        --force-build)
            force_build=true
            build=true
            ;;
        --build)
            build=true
            ;;
        --push)
            push_images=true
            ;;
         --force-push)
            force_push=true
            ;;
        --release)
            release=true
            ;;
        --tt-metal-commit)
            if [ $# -lt 2 ]; then
                echo "⛔ Error: --tt-metal-commit requires a value."
                exit 1
            fi
            TT_METAL_COMMIT_SHA_OR_TAG="$2"
            shift
            ;;
        --vllm-commit)
            if [ $# -lt 2 ]; then
                echo "⛔ Error: --vllm-commit requires a value."
                exit 1
            fi
            TT_VLLM_COMMIT_SHA_OR_TAG="$2"
            shift
            ;;
        --quetzal-commit)
            if [ $# -lt 2 ]; then
                echo "⛔ Error: --quetzal-commit requires a value."
                exit 1
            fi
            TT_QUETZAL_COMMIT_SHA="$2"
            shift
            ;;
        --quetzal-source-dir)
            if [ $# -lt 2 ]; then
                echo "⛔ Error: --quetzal-source-dir requires a value."
                exit 1
            fi
            TT_QUETZAL_SOURCE_DIR="$2"
            shift
            ;;
        --vllm-plugin-source-dir)
            # A Git checkout that has --vllm-commit, for a plugin repository the image build
            # cannot clone (an internal one): the commit's tree is passed to the build as a
            # named context instead of being cloned inside it.
            if [ $# -lt 2 ]; then
                echo "⛔ Error: --vllm-plugin-source-dir requires a value."
                exit 1
            fi
            TT_VLLM_PLUGIN_SOURCE_DIR="$2"
            shift
            ;;
        --ubuntu-version)
            if [ $# -lt 2 ]; then
                echo "⛔ Error: --ubuntu-version requires a value."
                exit 1
            fi
            UBUNTU_VERSION="$2"
            shift
            ;;
        --container-uid)
            if [ $# -lt 2 ]; then
                echo "⛔ Error: --container-uid requires a value."
                exit 1
            fi
            CONTAINER_APP_UID="$2"
            shift
            ;;
        --tag-suffix)
            if [ $# -lt 2 ]; then
                echo "⛔ Error: --tag-suffix requires a value."
                exit 1
            fi
            TAG_SUFFIX="$2"
            shift
            ;;
        --image-repo)
            if [ $# -lt 2 ]; then
                echo "⛔ Error: --image-repo requires a value."
                exit 1
            fi
            IMAGE_REPO="$2"
            shift
            ;;            
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
    shift
done

repo_root=$(git rev-parse --show-toplevel)


# validation
# Check if PWD ends with the expected suffix
expected_suffix="tt-inference-server"
if [[ "$repo_root" != *"$expected_suffix" ]]; then
    echo "⛔ Error: Script must be run tt-inference-server repo root, the found repo root is: '$repo_root'."
    exit 1
fi
if [[ "$UBUNTU_VERSION" != "22.04" && "$UBUNTU_VERSION" != "20.04" ]]; then
    echo "⛔ Error: Unsupported UBUNTU_VERSION: $UBUNTU_VERSION. Only 22.04 and 20.04 are supported."
    exit 1
fi
if [[ "$CONTAINER_APP_UID" =~ ^[0-9]+$ ]] && (( $CONTAINER_APP_UID >= 1000 && $CONTAINER_APP_UID < 60000 )); then
    echo "CONTAINER_APP_UID=${CONTAINER_APP_UID} is within expected range."
else
    echo "CONTAINER_APP_UID=${CONTAINER_APP_UID} is not a number or outside expected range of 1000 to 59999."
fi
QUETZAL_SOURCE_CONTEXT=""
cleanup_quetzal_source_context() {
    if [[ -n "$QUETZAL_SOURCE_CONTEXT" && -d "$QUETZAL_SOURCE_CONTEXT" ]]; then
        rm -rf -- "$QUETZAL_SOURCE_CONTEXT"
    fi
}
trap cleanup_quetzal_source_context EXIT
if [[ -n "$TT_QUETZAL_COMMIT_SHA" || -n "$TT_QUETZAL_SOURCE_DIR" ]]; then
    if [[ ! "$TT_QUETZAL_COMMIT_SHA" =~ ^[0-9a-f]{40}$ ]]; then
        echo "⛔ Error: --quetzal-commit must be a lowercase 40-hex commit."
        exit 1
    fi
    if [[ -z "$TT_QUETZAL_SOURCE_DIR" ]]; then
        echo "⛔ Error: --quetzal-source-dir is required with --quetzal-commit."
        exit 1
    fi
    if ! QUETZAL_SOURCE_HEAD=$(git -C "$TT_QUETZAL_SOURCE_DIR" rev-parse --verify HEAD 2>/dev/null); then
        echo "⛔ Error: --quetzal-source-dir must be a Git checkout."
        exit 1
    fi
    if [[ "$QUETZAL_SOURCE_HEAD" != "$TT_QUETZAL_COMMIT_SHA" ]]; then
        echo "⛔ Error: Quetzal source HEAD does not match --quetzal-commit."
        exit 1
    fi
    QUETZAL_SOURCE_CONTEXT=$(mktemp -d "${TMPDIR:-/tmp}/ttis-quetzal-source.XXXXXX")
    git -C "$TT_QUETZAL_SOURCE_DIR" archive --format=tar "$TT_QUETZAL_COMMIT_SHA" \
        | tar -xf - -C "$QUETZAL_SOURCE_CONTEXT"
    if ! DOCKER_BUILDKIT=1 docker build --help 2>&1 | grep -q -- '--build-context'; then
        echo "⛔ Error: Quetzal image builds require Docker BuildKit support for --build-context."
        exit 1
    fi
    export DOCKER_BUILDKIT=1
fi
VLLM_PLUGIN_SOURCE_CONTEXT=""
cleanup_source_contexts() {
    cleanup_quetzal_source_context
    if [[ -n "$VLLM_PLUGIN_SOURCE_CONTEXT" && -d "$VLLM_PLUGIN_SOURCE_CONTEXT" ]]; then
        rm -rf -- "$VLLM_PLUGIN_SOURCE_CONTEXT"
    fi
}
trap cleanup_source_contexts EXIT
if [[ -n "$TT_VLLM_PLUGIN_SOURCE_DIR" ]]; then
    if ! VLLM_PLUGIN_SOURCE_COMMIT=$(git -C "$TT_VLLM_PLUGIN_SOURCE_DIR" rev-parse --verify --quiet "${TT_VLLM_COMMIT_SHA_OR_TAG}^{commit}" 2>/dev/null); then
        echo "⛔ Error: --vllm-plugin-source-dir must be a Git checkout that has --vllm-commit (${TT_VLLM_COMMIT_SHA_OR_TAG})."
        exit 1
    fi
    VLLM_PLUGIN_SOURCE_CONTEXT=$(mktemp -d "${TMPDIR:-/tmp}/ttis-vllm-plugin-source.XXXXXX")
    git -C "$TT_VLLM_PLUGIN_SOURCE_DIR" archive --format=tar "$VLLM_PLUGIN_SOURCE_COMMIT" \
        | tar -xf - -C "$VLLM_PLUGIN_SOURCE_CONTEXT"
    if [[ ! -s "$VLLM_PLUGIN_SOURCE_CONTEXT/docs/install-vllm-tt.sh" ]]; then
        echo "⛔ Error: ${TT_VLLM_COMMIT_SHA_OR_TAG} in --vllm-plugin-source-dir has no docs/install-vllm-tt.sh: not a plugin tree."
        exit 1
    fi
    if ! DOCKER_BUILDKIT=1 docker build --help 2>&1 | grep -q -- '--build-context'; then
        echo "⛔ Error: --vllm-plugin-source-dir requires Docker BuildKit support for --build-context."
        exit 1
    fi
    export DOCKER_BUILDKIT=1
    echo "vllm plugin source: ${TT_VLLM_PLUGIN_SOURCE_DIR} at ${VLLM_PLUGIN_SOURCE_COMMIT}"
fi
cd "$repo_root"

# build image vars
UBUNTU_VERSION="${UBUNTU_VERSION}"
OS_VERSION="ubuntu-${UBUNTU_VERSION}-amd64"
TT_METAL_COMMIT_DOCKER_TAG=${TT_METAL_COMMIT_SHA_OR_TAG}
TT_VLLM_COMMIT_DOCKER_TAG=${TT_VLLM_COMMIT_SHA_OR_TAG}
QUETZAL_IMAGE_SUFFIX=""
if [[ -n "$TT_QUETZAL_COMMIT_SHA" ]]; then
    QUETZAL_IMAGE_SUFFIX="-qz-${TT_QUETZAL_COMMIT_SHA:0:12}"
fi
CONTAINER_APP_UID="${CONTAINER_APP_UID}"
IMAGE_VERSION=$(cat VERSION)
# TODO: use this local source build of tt-metal dev image until
# published images have source builds or without .whl installed
TT_METAL_DOCKERFILE_URL=local/tt-metal/tt-metalium/${OS_VERSION}:${TT_METAL_COMMIT_SHA_OR_TAG}


dev_image_tag=${IMAGE_REPO}/vllm-tt-metal-src-dev-${OS_VERSION}:${IMAGE_VERSION}-${TT_METAL_COMMIT_DOCKER_TAG}-${TT_VLLM_COMMIT_DOCKER_TAG}${QUETZAL_IMAGE_SUFFIX}${TAG_SUFFIX:+-${TAG_SUFFIX}}
release_image_tag=${IMAGE_REPO}/vllm-tt-metal-src-release-${OS_VERSION}:${IMAGE_VERSION}-${TT_METAL_COMMIT_DOCKER_TAG}-${TT_VLLM_COMMIT_DOCKER_TAG}${QUETZAL_IMAGE_SUFFIX}${TAG_SUFFIX:+-${TAG_SUFFIX}}

# Initialize flags for whether to build each image locally.
build_dev_image=true
build_release_image=true

if [[ -n "$TT_QUETZAL_COMMIT_SHA" ]]; then
    build=true
    force_push=true
    echo "Quetzal source supplied; forcing an exact image rebuild."
elif [ "$force_build" = true ]; then
    echo "Force build option provided (--force-build). Skipping remote image checks; all images will be built locally."
else
    # Check for the images independently, negating check_image_exists return
    if check_image_not_exists_remote "${dev_image_tag}" || check_image_not_exists_local "${dev_image_tag}"; then
        build_dev_image=false
    fi
    if check_image_not_exists_remote "${release_image_tag}" || check_image_not_exists_local "${release_image_tag}"; then
        build_release_image=false
    fi
fi

if [ "$build" = true ]; then

    echo "using TT_METAL_DOCKERFILE_URL: ${TT_METAL_DOCKERFILE_URL}"

    if ! check_image_not_exists_local "${TT_METAL_DOCKERFILE_URL}"; then
        echo "Image ${TT_METAL_DOCKERFILE_URL} does not exist, building it ..."

        # Resolve short SHA / tag to full commit SHA
        echo "Resolving ${TT_METAL_COMMIT_SHA_OR_TAG} to full SHA ..."
        RESOLVED_TT_METAL_COMMIT=$(resolve_commit_to_full_sha "${TT_METAL_COMMIT_SHA_OR_TAG}")
        echo "Resolved commit: ${RESOLVED_TT_METAL_COMMIT}"

        # build tt-metal base-image
        tt_metal_build_dir="temp_docker_build_dir_${TT_METAL_COMMIT_SHA_OR_TAG}"
        mkdir -p "${tt_metal_build_dir}"
        cd "${tt_metal_build_dir}"
        git clone --depth 1 https://github.com/tenstorrent/tt-metal.git
        cd tt-metal
        if git fetch --depth 1 origin tag "${RESOLVED_TT_METAL_COMMIT}" 2>/dev/null; then
            echo "Fetched as tag."
        elif git fetch --depth 1 origin "${RESOLVED_TT_METAL_COMMIT}" 2>/dev/null; then
            echo "Fetched as commit SHA."
        elif git fetch --unshallow 2>/dev/null; then
            echo "Fetched full history via --unshallow."
        else
            echo "Trying full fetch ..."
            if ! git fetch origin 2>/dev/null; then
                echo "⛔ Error: Could not fetch ${TT_METAL_COMMIT_SHA_OR_TAG} (resolved: ${RESOLVED_TT_METAL_COMMIT}) from tt-metal."
                cd "$repo_root"
                rm -rf "${tt_metal_build_dir}"
                exit 1
            fi
            echo "Fetched full repository history."
        fi
        git checkout ${RESOLVED_TT_METAL_COMMIT}
        # tt-metal's Dockerfile uses Docker Buildx Bake — plain `docker build` is not
        # supported because the cmake/zstd/openmpi tool layers are FROM scratch stubs
        # that Bake overrides with pre-built images (see dockerfile/docker-bake.hcl).
        UBUNTU_VERSION=${UBUNTU_VERSION} docker buildx bake \
            -f dockerfile/docker-bake.hcl \
            --set "ci-build.tags=local/tt-metal/tt-metalium/${OS_VERSION}:${TT_METAL_COMMIT_SHA_OR_TAG}" \
            --load \
            ci-build
        cd "$repo_root"
        rm -rf "${tt_metal_build_dir}"
    fi
    
    # build dev image
    if [ "$build_dev_image" = true ]; then
        echo "building: ${dev_image_tag}"
        cd "$repo_root"

        # Generate model_spec.json before building (COPY'd into image)
        echo "Generating model_spec.json ..."
        python3 -c "
import sys
from pathlib import Path
project_root = Path('${repo_root}')
if project_root not in sys.path:
    sys.path.insert(0, str(project_root))
from scripts.build_docker_images import generate_model_specs_json
generate_model_specs_json()
"
        if [ $? -ne 0 ]; then
            echo "⛔ Error: Failed to generate model_spec.json"
            exit 1
        fi
        echo "✅ Generated model_spec.json"

        QUETZAL_BUILD_ARGS=()
        if [[ -n "$TT_QUETZAL_COMMIT_SHA" ]]; then
            QUETZAL_BUILD_ARGS+=(
                --build-arg "TT_QUETZAL_COMMIT_SHA=${TT_QUETZAL_COMMIT_SHA}"
                --build-context "quetzal_source=${QUETZAL_SOURCE_CONTEXT}"
            )
        fi

        VLLM_PLUGIN_BUILD_ARGS=()
        if [[ -n "$VLLM_PLUGIN_SOURCE_CONTEXT" ]]; then
            VLLM_PLUGIN_BUILD_ARGS+=(
                --build-context "vllm_plugin_source=${VLLM_PLUGIN_SOURCE_CONTEXT}"
            )
        fi

        docker build \
        -t ${dev_image_tag} \
        --build-arg TT_METAL_DOCKERFILE_URL="${TT_METAL_DOCKERFILE_URL}" \
        --build-arg TT_METAL_COMMIT_SHA_OR_TAG="${TT_METAL_COMMIT_SHA_OR_TAG}" \
        --build-arg TT_VLLM_COMMIT_SHA_OR_TAG="${TT_VLLM_COMMIT_SHA_OR_TAG}" \
        "${QUETZAL_BUILD_ARGS[@]}" \
        "${VLLM_PLUGIN_BUILD_ARGS[@]}" \
        --build-arg CONTAINER_APP_UID="${CONTAINER_APP_UID}" \
        . -f vllm-tt-metal/vllm.tt-metal.src.dev.Dockerfile

        echo "✅ built image: ${dev_image_tag}"
    else
        echo "skipping, build_dev_image=${build_dev_image}"
    fi

    # tag release image (identical to dev image, just different tag)
    # NOTE: release image is only tagged during release flow
    if [ "$release" = true ] && [ "$build_release_image" = true ]; then
        echo "tagging: ${dev_image_tag} -> ${release_image_tag}"
        docker tag "${dev_image_tag}" "${release_image_tag}"
    else
        echo "skipping, build_release_image=${build_release_image} or release=${release}"
    fi
else
    echo "to build images use (--build)"
    echo "check mode completed"
fi

# ------------------------------------------------------------------------------
# Push images to Docker Hub if requested
# ------------------------------------------------------------------------------

should_push_image() {
    local image_tag="$1"
    echo "checking: should_push_image ${image_tag}"

    check_image_not_exists_local "$image_tag"
    local local_not_exists=$?

    check_image_not_exists_remote "$image_tag"
    local remote_not_exists=$?
    echo "local_not_exists=$local_not_exists, remote_not_exists=$remote_not_exists, force_push=$force_push"
    if [[ $local_not_exists -eq 0 && ( $remote_not_exists -ne 0 || "$force_push" == true ) ]]; then
        return 0
    else
        return 1
    fi
}

if [ "${push_images}" = true ]; then
    echo "Pushing images to Docker Hub..."

    for tag_var in dev_image_tag release_image_tag; do
        image_tag="${!tag_var}"

        # Skip release image unless explicitly marked as a release
        if [ "${tag_var}" = "release_image_tag" ] && [ "${release}" != true ]; then
            echo "Skipping ${image_tag}, release:=${release}"
            continue
        fi

        if should_push_image "${image_tag}"; then
            echo "Pushing ${image_tag} ..."
            docker push "${image_tag}"
        fi
    done
fi


echo "✅ build_docker.sh completed successfully!"
