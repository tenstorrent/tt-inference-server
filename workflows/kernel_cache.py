# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Container location of the tt-metal kernel cache, and what an image with one says of itself.

tt-metal reuses compiled kernels only at the same absolute cache path, so the
capture mount (run.py --kernel-cache-dir), tt-media-server/Dockerfile.kernel-cache
and every deployment of the resulting image use this one path.
"""

KERNEL_CACHE_ENV = "TT_METAL_CACHE"
KERNEL_CACHE_CONTAINER_DIR = "/home/container_app_user/tt_metal_kernel_cache"
KERNEL_CACHE_MANIFEST_CONTAINER_PATH = (
    "/home/container_app_user/kernel_cache_manifest.json"
)
# Manifest of the converted weights the image was built with, when it names them.
WEIGHTS_MANIFEST_CONTAINER_PATH = "/home/container_app_user/tt_weights_manifest.json"

# Labels of an image that names what it was built for, by field of that identity.
IMAGE_LABELS = {
    "model": "com.tenstorrent.prebuilt.model",
    "device": "com.tenstorrent.prebuilt.device",
    "tt_metal_sha": "com.tenstorrent.prebuilt.tt-metal-sha",
    "server_sha": "com.tenstorrent.prebuilt.server-sha",
}
# Set only on an image that carries a weights manifest, by field of that manifest.
WEIGHTS_IMAGE_LABELS = {
    "repo": "com.tenstorrent.prebuilt.weights-repo",
    "variant": "com.tenstorrent.prebuilt.weights-variant",
    "tag": "com.tenstorrent.prebuilt.weights-tag",
}
