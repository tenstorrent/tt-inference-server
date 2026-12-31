# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import atexit
import io
import json
import logging
import os
import shlex
import shutil
import subprocess
import tarfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

from utils.submesh_engines import (
    SUBMESH_ENGINE_HOST_ENV,
    submesh_engine_count,
    submesh_engine_port,
)
from workflows.kernel_cache import KERNEL_CACHE_CONTAINER_DIR, KERNEL_CACHE_ENV
from workflows.log_setup import clean_log_file
from workflows.multihost_orchestrator import (
    MultiHostOrchestrator,
    get_expected_num_hosts,
    is_multihost_deployment,
    setup_multihost_config,
)
from workflows.prompt_upsampler import prompt_upsampler_env_vars
from workflows.quetzal_package import (
    quetzal_package_env,
    resolve_quetzal_package_mount,
)
from workflows.utils import (
    default_dotenv_path,
    ensure_readwriteable_dir,
    get_default_workflow_root_log_dir,
    get_repo_root_path,
    run_command,
    server_log_file_name,
)
from workflows.validate_setup import run_multihost_validation_subprocess
from workflows.workflow_types import (
    DeviceTypes,
    InferenceEngine,
    ModelType,
    WorkflowType,
)

logger = logging.getLogger("run_log")


def short_uuid():
    return str(uuid.uuid4())[:8]


# cpp_server backend opt-in for selected MEDIA models.
#
# The tt-media-server image bundles both the Python uvicorn server and the C++
# binary; its CMD picks one based on SERVER_MODE (`cpp` -> run_cpp.sh).
#
# Unlike the Python server, the C++ binary doesn't derive per-model settings
# from MODEL+DEVICE — it expects each as its own env var. In particular it
# sizes its worker pool from DEVICE_IDS before any embedded Python (and thus
# ModelConfigs) exists. The tables below mirror
# tt-media-server/config/constants.py::ModelConfigs and must be kept in sync
# until the C++ binary learns to derive them itself.

_DEVICE_IDS_32 = ",".join(f"({i})" for i in range(32))

_CPP_SDXL_RUNNER_BY_MODEL_NAME = {
    "stable-diffusion-xl-base-1.0": "tt_sdxl_generate",
    "stable-diffusion-xl-base-1.0-img-2-img": "tt_sdxl_image_to_image",
    "stable-diffusion-xl-1.0-inpainting-0.1": "tt_sdxl_edit",
}

# device.name.lower() -> (device_mesh_shape_csv, is_galaxy, device_ids)
_CPP_SDXL_DEVICE_DEFAULTS = {
    "n150": ("1,1", False, "(0)"),
    "n300": ("2,1", False, "(0)"),
    "t3k": ("2,1", False, "(0),(1),(2),(3)"),
    "galaxy": ("1,1", True, _DEVICE_IDS_32),
    "p150": ("1,1", False, "(0)"),
    "p300": ("2,1", False, "(0,1)"),
    "p300x2": ("2,1", False, "(0,1),(2,3)"),
    "p150x4": ("2,1", False, "(0,1),(2,3)"),
    "p150x8": ("2,1", False, "(0,1),(2,3),(4,5),(6,7)"),
    "blackhole_galaxy": ("1,1", False, _DEVICE_IDS_32),
}

# Embedding models on the cpp_server backend. MODEL_RUNNER_TYPE values must
# match the C++ embedding catalog in
# tt-media-server/cpp_server/src/config/settings.cpp (embeddingModels()).
_CPP_EMBEDDING_RUNNER_BY_MODEL_NAME = {
    "bge-large-en-v1.5": "tt_bge_large_en",
    "bge-m3": "tt_bge_m3",
    "Qwen3-Embedding-8B": "tt_qwen_embedding_8b",
}

# device.name.lower() -> DEVICE_IDS (worker layout, one worker per group).
# Mirrors constants.py::DeviceIds usage in the embedding ModelConfigs entries;
# identical for all three embedding models.
_CPP_EMBEDDING_DEVICE_IDS = {
    "n150": "(0)",
    "n300": "(0)",
    "t3k": "(0),(1),(2),(3)",
    "galaxy": _DEVICE_IDS_32,
}


# Video models on the cpp_server backend: model name -> (MODEL_RUNNER, devices it
# runs on). The devices are those of the runner's mesh table in
# cpp_server/src/runtime/dit/dit_registry.cpp that the C++ server has been run on;
# any other device stays on the Python server.
_CPP_VIDEO_RUNNERS = {
    # 4 MPI ranks on one galaxy (TT_VIDEO_MULTIHOST_RANKS in the spec)
    "Wan2.2-T2V-A14B-Diffusers-Multihost4": (
        "tt-wan2.2",
        frozenset({"blackhole_galaxy"}),
    ),
    "Wan2.2-I2V-A14B-Diffusers-Multihost4": (
        "tt-wan2.2-i2v",
        frozenset({"blackhole_galaxy"}),
    ),
    "MiniMax-H3-FL2VA-LightX2V-Multihost4": (
        "tt-minimax-h3-fl2va-lightx2v",
        frozenset({"blackhole_galaxy"}),
    ),
    "Wan2.2-T2V-A14B-Diffusers": (
        "tt-wan2.2",
        frozenset({"blackhole_galaxy", "quad_galaxy"}),
    ),
    "Wan2.2-I2V-A14B-Diffusers": (
        "tt-wan2.2-i2v",
        frozenset({"blackhole_galaxy", "quad_galaxy"}),
    ),
    "LTX-2.3-distilled": (
        "tt-ltx-2.3-distilled",
        frozenset({"galaxy", "blackhole_galaxy"}),
    ),
    "MiniMax-H3-FL2VA-HyperFlow": (
        "tt-minimax-h3-fl2va-hyperflow",
        frozenset({"blackhole_galaxy"}),
    ),
    "MiniMax-H3-Ref2VA-HyperFlow": (
        "tt-minimax-h3-ref2va-hyperflow",
        frozenset({"blackhole_galaxy"}),
    ),
    "mochi-1-preview": ("tt-mochi-1", frozenset({"blackhole_galaxy"})),
    "Wan2.2-I2V-AniSora-V3.2": (
        "tt-wan2.2-i2v-anisora",
        frozenset({"blackhole_galaxy", "quad_galaxy"}),
    ),
    "Wan2.2-I2V-Distill-LightX2V": (
        "tt-wan2.2-i2v-distill",
        frozenset({"blackhole_galaxy", "quad_galaxy"}),
    ),
    "Wan2.2-I2V-LoRA": (
        "tt-wan2.2-i2v-lora",
        frozenset({"blackhole_galaxy", "quad_galaxy"}),
    ),
    "Wan2.2-I2V-Lightning": (
        "tt-wan2.2-i2v-lightning",
        frozenset({"blackhole_galaxy", "quad_galaxy"}),
    ),
    "MiniMax-H3-FL2VA": (
        "tt-minimax-h3-fl2va",
        frozenset({"blackhole_galaxy", "quad_galaxy"}),
    ),
    "MiniMax-H3-Ref2VA": (
        "tt-minimax-h3-ref2va",
        frozenset({"blackhole_galaxy", "quad_galaxy"}),
    ),
    "MiniMax-H3-FL2VA-LightX2V": (
        "tt-minimax-h3-fl2va-lightx2v",
        frozenset({"blackhole_galaxy", "quad_galaxy"}),
    ),
    "MiniMax-H3-Ref2VA-LightX2V": (
        "tt-minimax-h3-ref2va-lightx2v",
        frozenset({"blackhole_galaxy", "quad_galaxy"}),
    ),
    "MiniMax-H3-T2VA-FastH3": (
        "tt-minimax-h3-t2va-fasth3",
        frozenset({"blackhole_galaxy"}),
    ),
    "MiniMax-H3-Ref2VA-FastH3-Omni": (
        "tt-minimax-h3-ref2va-fasth3-omni",
        frozenset({"blackhole_galaxy"}),
    ),
}

# Where the host tt_dit cache named by HOST_TT_DIT_CACHE_DIR is mounted.
HOST_TT_DIT_CACHE_CONTAINER_DIR = "/home/container_app_user/host_tt_dit_cache"

# Where a runner finds its weights, set per host: a spec's env_vars or run.py's own
# environment (the shell or .env) reach the container; nothing else does.
_LORA_DOWNLOAD_SWITCHES = (
    "LORA_DOWNLOAD_REPO",
    "LORA_DOWNLOAD_HIGH",
    "LORA_DOWNLOAD_LOW",
)
_CPP_VIDEO_WEIGHT_SWITCHES = (
    "LORA_HIGH_PATH",
    "LORA_LOW_PATH",
    "ANISORA_LOCAL_DIR",
    "LIGHTX2V_LOCAL_DIR",
    "TT_DIT_ALLOW_HF_DOWNLOAD",
    *_LORA_DOWNLOAD_SWITCHES,
)

# Runners that start without a tt_dit weight cache. Mochi-1 on a Blackhole Galaxy
# makes noise when its weights come from the cache, and the same pipeline gives a
# different video after any reload of its weights, so the weights are converted from
# the checkpoint on every start (see "Known limitations" in cpp_server/docs/VIDEO_SERVICE.md).
_CPP_VIDEO_NO_WEIGHT_CACHE = frozenset({"tt-mochi-1"})

# device.name.lower() -> (DEVICE of the C++ server, DEVICE_IDS). The C++ binary
# runs the whole mesh as one device-id group in its own process; the groups mirror
# constants.py::ModelConfigs.
_CPP_VIDEO_DEVICE_DEFAULTS = {
    "t3k": ("t3k", "(0,1,2,3)"),
    "galaxy": ("galaxy", "(" + ",".join(str(i) for i in range(32)) + ")"),
    "blackhole_galaxy": (
        "bh-galaxy",
        "(" + ",".join(str(i) for i in range(32)) + ")",
    ),
    "p150x4": ("p150x4", "(0,1,2,3)"),
    "p150x8": ("p150x8", "(0,1,2,3,4,5,6,7)"),
    "p300x2": ("p300x2", "(0,1,2,3)"),
    # one rank per host, each with the 32 chips of its Blackhole Galaxy
    "quad_galaxy": (
        "galaxy_quad",
        "(" + ",".join(str(i) for i in range(32)) + ")",
    ),
}


# One deployment per Qwen3-TTS release; the C++ server derives it from HF_MODEL.
_CPP_TTS_RUNNER_BY_MODEL_NAME = {
    "Qwen3-TTS-12Hz-1.7B-Base": "tt_qwen3_tts",
    "Qwen3-TTS-12Hz-1.7B-CustomVoice": "tt_qwen3_tts",
    "Qwen3-TTS-12Hz-1.7B-VoiceDesign": "tt_qwen3_tts",
    "Qwen3-TTS-12Hz-0.6B-Base": "tt_qwen3_tts",
    "Qwen3-TTS-12Hz-0.6B-CustomVoice": "tt_qwen3_tts",
}

# device.name.lower() -> DEVICE_IDS (one worker per chip).
_CPP_TTS_DEVICE_IDS = {
    "n150": "(0)",
    "p150": "(0)",
}

# Reseeded before every request; the TTS evals rely on reproducible audio.
_CPP_TTS_SEED = "0"
# Kept small: the server's default queue sizes reserve ~2.5 GB of /dev/shm.
_CPP_TTS_TASK_QUEUE_CAPACITY = "16"
_CPP_TTS_AUDIO_QUEUE_CAPACITY = "64"
_CPP_TTS_CANCEL_QUEUE_CAPACITY = "64"


def _is_cpp_media_spec(model_spec) -> bool:
    """True if this MEDIA spec should run on the cpp_server backend."""
    if getattr(model_spec, "inference_engine", None) != InferenceEngine.MEDIA.value:
        return False
    device_type = getattr(model_spec, "device_type", None)
    device_name = getattr(device_type, "name", None)
    if not isinstance(device_name, str):
        return False
    device = device_name.lower()
    model_name = getattr(model_spec, "model_name", None)
    if model_name in _CPP_SDXL_RUNNER_BY_MODEL_NAME:
        return device in _CPP_SDXL_DEVICE_DEFAULTS
    if model_name in _CPP_EMBEDDING_RUNNER_BY_MODEL_NAME:
        return device in _CPP_EMBEDDING_DEVICE_IDS
    if model_name in _CPP_TTS_RUNNER_BY_MODEL_NAME:
        return device in _CPP_TTS_DEVICE_IDS
    if model_name in _CPP_VIDEO_RUNNERS:
        return device in _CPP_VIDEO_RUNNERS[model_name][1]
    return False


def _get_cpp_image_server_docker_env_vars(model_spec):
    """Build the env-var set the cpp_server image (SDXL) service needs."""
    device = model_spec.device_type.name.lower()
    model_name = model_spec.model_name
    runner = _CPP_SDXL_RUNNER_BY_MODEL_NAME[model_name]
    defaults = _CPP_SDXL_DEVICE_DEFAULTS.get(device)
    if defaults is None:
        raise ValueError(
            f"cpp_server backend requested for model={model_name!r} on "
            f"device={device!r}, but no entry in _CPP_SDXL_DEVICE_DEFAULTS."
        )
    mesh_shape, is_galaxy, device_ids = defaults

    env_vars = {
        "SERVER_MODE": "cpp",
        "MODEL_SERVICE": "image",
        "MODEL_RUNNER_TYPE": runner,
        "DEVICE": device,
        "DEVICE_MESH_SHAPE": mesh_shape,
        "IS_GALAXY": "true" if is_galaxy else "false",
        "DEVICE_IDS": device_ids,
        "MAX_BATCH_SIZE": "1",
        "SDXL_IMAGE_RESOLUTION": "1024x1024",
        "CACHE_ROOT": "/home/container_app_user/cache_root",
        "HF_HOME": "/home/container_app_user/cache_root/huggingface",
    }
    logger.info(
        f"cpp_server environment variables: MODEL_SERVICE=image, "
        f"MODEL_RUNNER_TYPE={runner}, DEVICE={device}, DEVICE_MESH_SHAPE={mesh_shape}, "
        f"IS_GALAXY={is_galaxy}, DEVICE_IDS={device_ids}"
    )
    return env_vars


def _get_cpp_embedding_server_docker_env_vars(model_spec):
    """Build the env-var set the cpp_server embedding service needs.

    Deliberately minimal: the C++ parent only needs the runner type, the
    machine class (DEVICE, which it cannot derive) and the worker layout
    (DEVICE_IDS). Everything else — device_mesh_shape, batch sizes, vllm
    settings — is resolved from constants.py::ModelConfigs by the embedded
    Python interpreter, to which the C++ worker exports MODEL/DEVICE/
    MODEL_RUNNER itself. MODEL must NOT be set here: the C++ parent's
    config::model() throws on non-LLM values.
    """
    device = model_spec.device_type.name.lower()
    runner = _CPP_EMBEDDING_RUNNER_BY_MODEL_NAME[model_spec.model_name]
    device_ids = _CPP_EMBEDDING_DEVICE_IDS[device]

    env_vars = {
        "SERVER_MODE": "cpp",
        "MODEL_SERVICE": "embedding",
        "MODEL_RUNNER_TYPE": runner,
        "DEVICE": device,
        "DEVICE_IDS": device_ids,
        # Keep HF weights on the persistent cache_root volume, same as the
        # Python (uvicorn) media server branch below.
        "CACHE_ROOT": "/home/container_app_user/cache_root",
        "HF_HOME": "/home/container_app_user/cache_root/huggingface",
    }
    logger.info(
        f"cpp_server environment variables: MODEL_SERVICE=embedding, "
        f"MODEL_RUNNER_TYPE={runner}, DEVICE={device}, DEVICE_IDS={device_ids}"
    )
    return env_vars


def _get_cpp_tts_server_docker_env_vars(model_spec):
    """Build the env-var set the cpp_server TTS (Qwen3-TTS) service needs."""
    device = model_spec.device_type.name.lower()
    runner = _CPP_TTS_RUNNER_BY_MODEL_NAME[model_spec.model_name]
    device_ids = _CPP_TTS_DEVICE_IDS[device]

    env_vars = {
        "SERVER_MODE": "cpp",
        "MODEL_SERVICE": "tts",
        "MODEL_RUNNER_TYPE": runner,
        "HF_MODEL": model_spec.hf_model_repo,
        "DEVICE_IDS": device_ids,
        "TTS_QWEN3_SEED": _CPP_TTS_SEED,
        "TTS_TASK_QUEUE_CAPACITY": _CPP_TTS_TASK_QUEUE_CAPACITY,
        "TTS_AUDIO_QUEUE_CAPACITY": _CPP_TTS_AUDIO_QUEUE_CAPACITY,
        "TTS_CANCEL_QUEUE_CAPACITY": _CPP_TTS_CANCEL_QUEUE_CAPACITY,
        "CACHE_ROOT": "/home/container_app_user/cache_root",
        "HF_HOME": "/home/container_app_user/cache_root/huggingface",
    }
    logger.info(
        f"cpp_server environment variables: MODEL_SERVICE=tts, "
        f"MODEL_RUNNER_TYPE={runner}, HF_MODEL={model_spec.hf_model_repo}, "
        f"DEVICE_IDS={device_ids}"
    )
    return env_vars


def _get_cpp_video_server_docker_env_vars(model_spec):
    """Build the env-var set the cpp_server video service needs.

    The C++ parent needs the service, the runner, the machine class (DEVICE, as the
    C++ mesh table names it) and the worker layout (DEVICE_IDS, one group with every
    chip). MODEL must NOT be set: like the other cpp_server services it does not take
    the Python server's model name. The tt_dit weight cache lives on the persistent
    cache_root volume, so the compiled weights survive a container restart, except
    for the runners in `_CPP_VIDEO_NO_WEIGHT_CACHE`.
    """
    device = model_spec.device_type.name.lower()
    runner = _CPP_VIDEO_RUNNERS[model_spec.model_name][0]
    cpp_device, device_ids = _CPP_VIDEO_DEVICE_DEFAULTS[device]
    env_vars = {
        "SERVER_MODE": "cpp",
        "MODEL_SERVICE": "video",
        "MODEL_RUNNER": runner,
        "DEVICE": cpp_device,
        "DEVICE_IDS": device_ids,
        "CACHE_ROOT": "/home/container_app_user/cache_root",
        "HF_HOME": "/home/container_app_user/cache_root/huggingface",
    }
    if runner not in _CPP_VIDEO_NO_WEIGHT_CACHE:
        env_vars["TT_DIT_CACHE_DIR"] = (
            "/home/container_app_user/cache_root/tt_dit_cache"
        )
    for name in _CPP_VIDEO_WEIGHT_SWITCHES:
        value = model_spec.env_vars.get(name) or os.environ.get(name)
        if value:
            env_vars[name] = str(value)
    if (
        runner == "tt-wan2.2-i2v-lora"
        and "LORA_HIGH_PATH" not in env_vars
        and "LORA_LOW_PATH" not in env_vars
        and not all(name in env_vars for name in _LORA_DOWNLOAD_SWITCHES)
    ):
        raise ValueError(
            f"{runner} needs LORA_HIGH_PATH or LORA_LOW_PATH or LORA_DOWNLOAD_REPO "
            "with both LORA_DOWNLOAD_HIGH and LORA_DOWNLOAD_LOW. Set them in the "
            "model spec's env_vars, in .env or in the shell that runs run.py."
        )
    logger.info(
        f"cpp_server environment variables: MODEL_SERVICE=video, "
        f"MODEL_RUNNER={runner}, DEVICE={cpp_device}, DEVICE_IDS={device_ids}"
    )
    return env_vars


def _get_cpp_server_docker_env_vars(model_spec):
    """Dispatch to the per-service env-var builder for the cpp_server backend."""
    if model_spec.model_name in _CPP_VIDEO_RUNNERS:
        return _get_cpp_video_server_docker_env_vars(model_spec)
    if model_spec.model_name in _CPP_EMBEDDING_RUNNER_BY_MODEL_NAME:
        return _get_cpp_embedding_server_docker_env_vars(model_spec)
    if model_spec.model_name in _CPP_TTS_RUNNER_BY_MODEL_NAME:
        return _get_cpp_tts_server_docker_env_vars(model_spec)
    return _get_cpp_image_server_docker_env_vars(model_spec)


def _media_server_dev_mounts(repo_root_path, user_home_path, model_spec) -> List[str]:
    src_root = Path(repo_root_path) / "tt-media-server"
    dst_root = f"{user_home_path}/tt-metal/server"
    if not _is_cpp_media_spec(model_spec):
        return [
            "--mount",
            f"type=bind,src={src_root},dst={dst_root}",
        ]

    mounts: List[str] = []
    for entry in sorted(src_root.iterdir()):
        if entry.name == "cpp_server":
            continue
        mounts += [
            "--mount",
            f"type=bind,src={entry},dst={dst_root}/{entry.name}",
        ]
    return mounts


def get_dev_mode_media_server_env_vars(runtime_config, model_spec=None):
    """Media server environment that only --dev-mode runs (local and CI) get.

    The server fetches no image URLs until a deployment allows some hosts, so
    on its defaults the spec tests never reach its fetch (422) or
    private-address (400) checks. Dev runs allow any public host; private,
    loopback and metadata addresses stay blocked. Prod runs keep the defaults.
    The C++ server has no any-public-host mode, so its dev runs allow the
    reserved .invalid names instead (RFC 2606: they never resolve), which is
    where the spec tests' unfetchable URL points.
    """
    if not runtime_config.dev_mode:
        return {}
    if model_spec is not None and _is_cpp_media_spec(model_spec):
        return {"MEDIA_URL_ALLOWED_DOMAINS": "*.invalid"}
    return {"MEDIA_URL_ALLOW_PUBLIC_HOSTS": "true"}


def get_media_server_docker_env_vars(model_spec):
    """Get media server environment variables for Docker container."""
    if _is_cpp_media_spec(model_spec):
        return _get_cpp_server_docker_env_vars(model_spec)

    env_vars = {
        "CACHE_ROOT": "/home/container_app_user/cache_root",  # TODO: remove this
        "HF_HOME": "/home/container_app_user/cache_root/huggingface",  # Keep HF weight cache on the persistent cache_root volume
        "MODEL": model_spec.model_name,
        "DEVICE": model_spec.device_type.name.lower(),
    }

    logger.info(
        f"Media server environment variables: MODEL={model_spec.model_name}, DEVICE={model_spec.device_type.name.lower()}"
    )
    return env_vars


def ensure_docker_image(image_name):
    logger.info(f"running: docker pull {image_name}")
    logger.info("this may take several minutes ...")
    cmd = ["docker", "pull", image_name]
    pull_return_code = run_command(cmd, logger=logger)
    if pull_return_code != 0:
        logger.error(
            f"⛔ Docker image pull from ghcr.io failed with return code: {pull_return_code}"
        )
        logger.info("Attempting to run image from local images ...")
    else:
        logger.info("✅ Docker Image pulled successfully.")
    return_code = run_command(
        [
            "docker",
            "inspect",
            "--format='ID: {{.Id}}, Created: {{.Created}}'",
            image_name,
        ],
        logger=logger,
    )
    if return_code != 0:
        logger.error("⛔ Docker image does not exist locally.")
        return False
    logger.info("✅ Docker Image available locally. See SHA and built timestamp above.")
    return True


def generate_docker_volume_name(model_spec) -> str:
    """Generate consistent volume name for model weights/cache persistence.

    The volume name excludes version to allow image upgrades without creating new volumes.
    """
    return f"volume_id_{model_spec.impl.impl_id}-{model_spec.model_name}"


def collect_tt_triage_logs(
    setup_config, model_spec, dest_dir: Path, since_ts: float = None
) -> int:
    """Copy tt-triage hang reports out of cache_root so CI can upload them.

    tt-metal runs ``tools/triage/triage.py`` automatically when its dispatch
    layer detects a device timeout (via the
    ``TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE`` hook) and writes the report
    to ``TT_TRIAGE_LOGS_PATH``, which :func:`generate_docker_run_command` points
    at ``<cache_root>/logs`` in CI mode. ``cache_root`` is a docker volume, so
    the reports outlive the container but sit outside ``workflow_logs/`` -- the
    only tree CI uploads as an artifact. Copying them in makes the existing
    upload step collect them with no CI-side change.

    The volume is reused across runs, so ``since_ts`` (epoch seconds, normally
    the start of this run) drops reports left behind by earlier runs rather
    than misattributing them to this one.

    Best-effort: logs and returns 0 on any failure, never raises, so a
    collection problem can never mask the workload's own result.

    Returns:
        Number of reports collected into ``dest_dir``.
    """
    if setup_config is None:
        return 0

    dest_dir = Path(dest_dir)
    try:
        if setup_config.host_model_volume_root:
            # cache_root is a host bind mount -- read it directly, no docker needed.
            host_logs = Path(setup_config.host_model_volume_root) / "logs"
            if not host_logs.is_dir():
                logger.info(f"No tt-triage log directory at {host_logs}.")
                return 0
            ensure_readwriteable_dir(dest_dir)
            for src in host_logs.iterdir():
                if src.is_file():
                    shutil.copy2(src, dest_dir / src.name)
        else:
            # cache_root is a named docker volume. Read the volume directly
            # rather than `docker cp` from the server container: that container
            # runs with --rm, so a hang that kills it also deletes it, and the
            # hang is precisely the case a report exists for. Mount the volume
            # into a throwaway container and tar to stdout, so the extracted
            # files end up owned by the host user instead of root.
            result = subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--entrypoint",
                    "tar",
                    "--volume",
                    f"{setup_config.docker_volume_name}:/cache_root:ro",
                    model_spec.docker_image,
                    "-cf",
                    "-",
                    "-C",
                    "/cache_root/logs",
                    ".",
                ],
                capture_output=True,
            )
            if result.returncode != 0:
                # A missing logs/ directory is the common case: nothing hung.
                stderr = result.stderr.decode(errors="replace").strip()
                logger.info(
                    "No tt-triage reports in docker volume "
                    f"{setup_config.docker_volume_name}: {stderr}"
                )
                return 0
            ensure_readwriteable_dir(dest_dir)
            with tarfile.open(fileobj=io.BytesIO(result.stdout)) as tar:
                try:
                    tar.extractall(dest_dir, filter="data")
                except TypeError:
                    # filter= is only available on newer Python 3.10/3.11 patches.
                    tar.extractall(dest_dir)

        collected = sorted(p for p in dest_dir.iterdir() if p.is_file())
        if since_ts is not None:
            stale = [p for p in collected if p.stat().st_mtime < since_ts]
            for path in stale:
                # Left over from an earlier run sharing this volume.
                path.unlink()
            collected = [p for p in collected if p not in stale]

        if collected:
            logger.info(
                f"Collected {len(collected)} tt-triage report(s) to {dest_dir}:"
            )
            for path in collected:
                logger.info(f"  {path.name}")
        else:
            logger.info("No tt-triage reports from this run.")
        return len(collected)
    except Exception as e:
        logger.warning(f"Failed to collect tt-triage reports: {e}")
        return 0


def format_docker_command(docker_command):
    """Format a docker command list as a multi-line string with key-value pairs on the same line."""
    lines = []
    i = 0
    if len(docker_command) >= 2 and not docker_command[1].startswith("-"):
        lines.append(
            f"{shlex.quote(docker_command[0])} {shlex.quote(docker_command[1])}"
        )
        i = 2

    sensitive_env_keys = {"API_KEY", "OPENAI_API_KEY"}

    def _redact_env_arg(env_assignment: str) -> str:
        if "=" not in env_assignment:
            return env_assignment
        key, value = env_assignment.split("=", 1)
        key_upper = key.upper()
        if (
            key_upper in sensitive_env_keys
            or "TOKEN" in key_upper
            or "SECRET" in key_upper
            or "PASSWORD" in key_upper
            or key_upper.endswith("_KEY")
        ):
            return f"{key}=***REDACTED***"
        return f"{key}={value}"

    while i < len(docker_command):
        quoted = shlex.quote(docker_command[i])
        if (
            docker_command[i].startswith("-")
            and i + 1 < len(docker_command)
            and not docker_command[i + 1].startswith("-")
        ):
            next_arg = docker_command[i + 1]
            if docker_command[i] in ("-e", "--env"):
                next_arg = _redact_env_arg(next_arg)
            next_quoted = shlex.quote(next_arg)
            lines.append(f"{quoted} {next_quoted}")
            i += 2
        else:
            lines.append(quoted)
            i += 1
    return " \\\n  ".join(lines)


# run_vllm_api_server consumes these either as its own wrapper args (parse_known_args), or as flags that the orchestrator manages (port, host). Passing them via --vllm-override-args would change wrapper behavior.
# Reject them so the override channel stays genuinely vLLM-only.
_RESERVED_WRAPPER_FLAGS = {
    "model",
    "tt-device",
    "device",
    "engine",
    "impl",
    "no-auth",
    "disable-trace-capture",
    "service-port",
    "port",
    "host",
    "quetzal-package-root",
}


def _vllm_override_cli_args(vllm_override_args) -> List[str]:
    """Render --vllm-override-args (a JSON object string) into vLLM passthrough CLI flags for the docker-server container.

    run_vllm_api_server parses known wrapper args and forwards the rest straight to ``vllm serve`` (parse_known_args).
    Keys that collide with run_vllm_api_server's own wrapper flags are rejected.

    Args:
        vllm_override_args: JSON string of vLLM overrides

    Returns:
        List of vLLM passthrough CLI flags
    """
    if not vllm_override_args:
        return []
    try:
        overrides = json.loads(vllm_override_args)
    except (TypeError, ValueError):
        logger.warning(
            f"Ignoring malformed --vllm-override-args: {vllm_override_args!r}"
        )
        return []
    if not isinstance(overrides, dict):
        logger.warning(
            f"--vllm-override-args must be a JSON object, got: {vllm_override_args!r}"
        )
        return []
    cli_args: List[str] = []
    for key, value in overrides.items():
        normalized_key = key.replace("_", "-")
        if normalized_key in _RESERVED_WRAPPER_FLAGS:
            logger.warning(
                "Ignoring reserved run_vllm_api_server wrapper flag in "
                f"--vllm-override-args: {key!r}"
            )
            continue
        flag = f"--{normalized_key}"
        if value is None or value is False:
            # No CLI flag is emitted for false/null, so the vLLM default applies.
            # There's no safe generic "--no-<flag>" form (only BooleanOptionalAction flags have one).
            logger.warning(
                f"--vllm-override-args: {key!r}={value!r} emits no flag "
                "(false/null are not forwarded); vLLM's default applies."
            )
            continue
        if value is True:
            cli_args.append(flag)
        elif isinstance(value, (dict, list)):
            # One JSON token. Whether a list must be split into one token per
            # item depends on the flag's nargs, which only vLLM knows; the
            # container entrypoint does that split (run_vllm_api_server.py).
            cli_args += [flag, json.dumps(value)]
        else:
            cli_args += [flag, str(value)]
    return cli_args


# Ephemeral in-container store, discarded with the --rm container.
_EPHEMERAL_TRAINING_STORE_ROOT = "/tmp/tt_training_store"


def _resolve_training_store_root(setup_config) -> str:
    """Container-side $TRAINING_STORE_ROOT for a TRAINING server.

    --host-volume -> writable/persistent cache_root, so keep artifacts there.
    Default named volume (e.g. CI) is not writable, so use an ephemeral dir.
    """
    if setup_config and setup_config.host_model_volume_root:
        return str(setup_config.cache_root)
    return _EPHEMERAL_TRAINING_STORE_ROOT


_DEFAULT_CPP_MEDIA_SHM_SIZE = "8g"
# The C++ media server opens every chip of the mesh in one process, and tt-metal
# keeps a seat lock file open per chip ("Too many open files" at device open on a
# 32-chip galaxy otherwise), so it gets a high open-file limit.
_CPP_MEDIA_NOFILE_ULIMIT = "1048576:1048576"


def _media_pre_downloaded_weights_path(setup_config, model_spec):
    """Container path of the weights run.py already fetched, or None.

    Without MODEL_WEIGHTS_PATH every cpp_server SDXL worker resolves the HF repo
    id itself (32 Galaxy workers racing one cold download)."""
    if setup_config is None or not setup_config.container_model_weights_path:
        return None
    if setup_config.host_model_weights_mount_dir:
        return str(setup_config.container_model_weights_path)
    if not setup_config.host_model_volume_root:
        return None
    host_weights_dir = (
        Path(setup_config.host_model_volume_root) / "weights" / model_spec.model_name
    )
    if not host_weights_dir.is_dir() or not any(host_weights_dir.iterdir()):
        return None
    return str(setup_config.container_model_weights_path)


def _docker_ipc_args(model_spec) -> List[str]:
    """IPC namespace for the container: the host's by default; a private one with its own
    /dev/shm when the device spec sets ``docker_shm_size`` (see DeviceModelSpec) or when
    running the C++ media server (whose Boost IPC queues and worker metrics live in /dev/shm)."""
    device_spec = getattr(model_spec, "device_model_spec", None)
    shm_size = getattr(device_spec, "docker_shm_size", None)
    if not shm_size and _is_cpp_media_spec(model_spec):
        shm_size = _DEFAULT_CPP_MEDIA_SHM_SIZE
    if shm_size:
        return ["--ipc", "private", "--shm-size", str(shm_size)]
    return ["--ipc", "host"]


def _docker_ulimit_args(model_spec) -> List[str]:
    """Open-file limit for the container: raised for the C++ media server (see
    ``_CPP_MEDIA_NOFILE_ULIMIT``)."""
    if _is_cpp_media_spec(model_spec):
        return ["--ulimit", f"nofile={_CPP_MEDIA_NOFILE_ULIMIT}"]
    return []


def generate_docker_run_command(
    model_spec, runtime_config, setup_config=None, json_fpath=None, str_cmd=False
):
    """Generate docker run command list.

    Args:
        model_spec: ModelSpec object
        runtime_config: RuntimeConfig object with CLI runtime state
        setup_config: Optional SetupConfig object. When None, host-dependent
            bind mounts (cache root, host weights) and their env vars are skipped.
        json_fpath: Optional path to run config JSON file. When None, the
            JSON bind mount and RUNTIME_MODEL_SPEC_JSON_PATH env var are skipped.
        str_cmd: If True, return a formatted string instead of a list.

    Returns:
        Tuple of (docker_command: List[str], container_name: str)
    """
    repo_root_path = get_repo_root_path()
    device = DeviceTypes.from_string(runtime_config.device)
    mesh_device_str = device.to_mesh_device_str()
    container_name = f"tt-inference-server-{short_uuid()}"
    quetzal_package_mount = resolve_quetzal_package_mount(model_spec, runtime_config)

    # TODO: remove this once https://github.com/tenstorrent/tt-metal/issues/23785 has been closed
    device_cache_dir = (
        DeviceTypes.to_mesh_device_str(model_spec.subdevice_type)
        if model_spec.subdevice_type
        else mesh_device_str
    )

    # create device mapping string to pass to docker run
    device_path = "/dev/tenstorrent"
    if not runtime_config.device_id:
        device_map_strs = ["--device", f"{device_path}:{device_path}"]
    else:
        device_map_strs = []
        for d in runtime_config.device_id:
            device_map_strs.extend(["--device", f"{device_path}/{d}:{device_path}/{d}"])

    # fmt: off
    # note: --env-file is just used for secrets, avoids persistent state on host
    docker_command = [
        "docker",
        "run",
        "--rm",
        "--name", container_name,
        *( ["--user", str(runtime_config.image_user)] if runtime_config.image_user and str(runtime_config.image_user) != "1000" else []),
        "--env-file", str(default_dotenv_path),
        *_docker_ipc_args(model_spec),
        *_docker_ulimit_args(model_spec),
        *device_map_strs,
        "--mount", "type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G",
    ]

    submesh_engines = 0
    if model_spec.inference_engine in (
        InferenceEngine.MEDIA.value,
        InferenceEngine.FORGE.value,
    ):
        # media/forge containers (run_uvicorn.sh and cpp_server) bind 8000.
        docker_command += [
            "--publish",
            f"{runtime_config.bind_host}:{runtime_config.service_port}:8000",
        ]
    else:
        # vLLM listens on service_port (set via vllm_args.port in apply_overrides)
        docker_command += [
            "--publish",
            f"{runtime_config.bind_host}:{runtime_config.service_port}:{runtime_config.service_port}",
        ]
        # Submesh engines (utils.submesh_engines): vllm-router on service_port does not proxy the engines' /metrics,
        # so each engine port is published on the host's loopback only, for the metric scrapes.
        submesh_engines = (
            submesh_engine_count(model_spec.device_model_spec.vllm_args) or 0
        )
        for index in range(submesh_engines):
            engine_port = submesh_engine_port(runtime_config.service_port, index)
            docker_command += ["--publish", f"127.0.0.1:{engine_port}:{engine_port}"]

    # setup_config-dependent mounts (cache_root volume)
    if setup_config:
        if setup_config.host_model_volume_root:
            docker_command.extend([
                "--mount", f"type=bind,src={setup_config.host_model_volume_root},dst={setup_config.cache_root}",
            ])
        else:
            volume_name = generate_docker_volume_name(model_spec)
            docker_command.extend([
                "--volume", f"{volume_name}:{setup_config.cache_root}",
            ])

    if setup_config and setup_config.host_model_weights_mount_dir:
        docker_command.extend([
            "--mount", f"type=bind,src={setup_config.host_model_weights_mount_dir},dst={setup_config.container_model_weights_mount_dir},readonly"
        ])
        # New Hub caches can link repo blobs to a cache-wide sibling store.
        # Keep that relative link chain valid inside the read-only mounts.
        if setup_config.host_model_weights_snapshot_dir:
            shared_blobs = setup_config.host_model_weights_mount_dir.parent / "blobs"
            if shared_blobs.is_dir():
                container_shared_blobs = setup_config.container_model_weights_mount_dir.parent / "blobs"
                docker_command.extend([
                    "--mount", f"type=bind,src={shared_blobs},dst={container_shared_blobs},readonly"
                ])

    # --host-hf-cache: each extra file of the spec is in its own repo entry of the
    # cache. Mount the file behind its links, alone and read-only.
    hf_cache_extra_files = []
    if setup_config and setup_config.hf_cache_extra_files:
        hf_cache_extra_files = [
            extra for extra in setup_config.hf_cache_extra_files if extra.host_path
        ]
    for extra in hf_cache_extra_files:
        docker_command.extend([
            "--mount", f"type=bind,src={extra.host_path.resolve()},dst={extra.container_path},readonly"
        ])

    if quetzal_package_mount:
        docker_command.extend([
            "--mount",
            "type=bind,"
            f"src={quetzal_package_mount.host_root},"
            f"dst={quetzal_package_mount.runtime_root},readonly",
        ])
        for auxiliary in quetzal_package_mount.auxiliary:
            docker_command.extend([
                "--mount",
                "type=bind,"
                f"src={auxiliary.host_root},"
                f"dst={auxiliary.runtime_root},readonly",
            ])

    if runtime_config.kernel_cache_dir:
        docker_command.extend([
            "--mount", f"type=bind,src={runtime_config.kernel_cache_dir},dst={KERNEL_CACHE_CONTAINER_DIR}",
        ])

    if runtime_config.interactive:
        docker_command.append("-itd")
    # fmt: on

    docker_env_vars = {}
    if submesh_engines:
        # A published port reaches the container's address, not its loopback: the engines bind all its interfaces.
        docker_env_vars[SUBMESH_ENGINE_HOST_ENV] = "0.0.0.0"
    if quetzal_package_mount:
        docker_env_vars.update(
            quetzal_package_env(quetzal_package_mount, local_server=False)
        )
    if setup_config:
        if (
            setup_config.container_model_weights_path
            and setup_config.host_model_weights_mount_dir
        ):
            docker_env_vars["MODEL_WEIGHTS_DIR"] = (
                setup_config.container_model_weights_path
            )
        if (
            setup_config.host_model_volume_root
            and setup_config.container_tt_metal_cache_dir
        ):
            docker_env_vars["TT_CACHE_PATH"] = (
                setup_config.container_tt_metal_cache_dir / device_cache_dir
            )
        # CI: persist tt-triage logs to the cache_root volume via a dedicated var,
        # leaving TT_METAL_LOGS_PATH (tt-metal's Inspector/watcher logs) on the
        # writable ephemeral default rather than the host-owned volume. See #4255.
        if runtime_config.ci_mode:
            docker_env_vars["TT_TRIAGE_LOGS_PATH"] = f"{setup_config.cache_root}/logs"

    if (
        model_spec.inference_engine == InferenceEngine.FORGE.value
        or model_spec.inference_engine == InferenceEngine.MEDIA.value
    ):
        # Propagate ModelSpec.env_vars (defaults + template + device-specific)
        # to the container so per-model declarations like MAX_NUM_SEQS take
        # effect. Runtime-derived values below override these.
        docker_env_vars.update({k: str(v) for k, v in model_spec.env_vars.items()})
        docker_env_vars.update(get_media_server_docker_env_vars(model_spec))
        # A spec's own env_vars win over the dev-mode defaults.
        for key, value in get_dev_mode_media_server_env_vars(
            runtime_config, model_spec
        ).items():
            docker_env_vars.setdefault(key, value)
        # The spec may name a tt_dit cache for the Python server; these runners must
        # not get one on the C++ server.
        if (
            docker_env_vars.get("SERVER_MODE") == "cpp"
            and docker_env_vars.get("MODEL_RUNNER") in _CPP_VIDEO_NO_WEIGHT_CACHE
        ):
            docker_env_vars.pop("TT_DIT_CACHE_DIR", None)
        # A host tt_dit cache (e.g. on shared storage that every host of a
        # multi-host mesh sees) spares a host with an empty cache_root volume
        # the weight conversion.
        host_tt_dit_cache = os.getenv("HOST_TT_DIT_CACHE_DIR")
        if host_tt_dit_cache and "TT_DIT_CACHE_DIR" in docker_env_vars:
            src = Path(host_tt_dit_cache).resolve()
            docker_command += [
                "--mount",
                f"type=bind,src={src},dst={HOST_TT_DIT_CACHE_CONTAINER_DIR}",
            ]
            docker_env_vars["TT_DIT_CACHE_DIR"] = HOST_TT_DIT_CACHE_CONTAINER_DIR
        # Whether prompts are upsampled: the run's choice, which its evals read
        # too (workflows/prompt_upsampler.py), so it wins over the spec.
        docker_env_vars.update(prompt_upsampler_env_vars(bool(runtime_config.dev_mode)))
        if (
            _is_cpp_media_spec(model_spec)
            and model_spec.model_name in _CPP_SDXL_RUNNER_BY_MODEL_NAME
        ):
            sdxl_weights_path = _media_pre_downloaded_weights_path(
                setup_config, model_spec
            )
            if sdxl_weights_path:
                docker_env_vars["MODEL_WEIGHTS_PATH"] = sdxl_weights_path
        api_key = os.getenv("API_KEY")
        if runtime_config.no_auth:
            docker_env_vars["NO_AUTH"] = "1"
        elif api_key:
            docker_env_vars["API_KEY"] = api_key
        if model_spec.model_type == ModelType.TRAINING:
            # A model spec can override by setting TRAINING_STORE_ROOT in its
            # env_vars; otherwise pick it from how cache_root is mounted.
            docker_env_vars.setdefault(
                "TRAINING_STORE_ROOT", _resolve_training_store_root(setup_config)
            )
        if _is_cpp_media_spec(model_spec):
            openai_api_key = os.getenv("OPENAI_API_KEY") or api_key
            if openai_api_key:
                docker_env_vars["OPENAI_API_KEY"] = openai_api_key
            else:
                logger.warning(
                    "Neither OPENAI_API_KEY nor API_KEY is set; cpp_server will "
                    "fall back to its default bearer token. Set OPENAI_API_KEY "
                    "(preferred) or API_KEY to override."
                )

    # The server reads each mounted extra file's path from the variable its spec
    # entry names. This overrides the spec's own value, the host-volume path.
    for extra in hf_cache_extra_files:
        docker_env_vars[extra.env_var] = str(extra.container_path)

    user_home_path = "/home/container_app_user"
    # Mount the runtime spec whenever run.py provides one (dev mode or
    # --custom-weights). The container prefers RUNTIME_MODEL_SPEC_JSON_PATH over
    # resolving --model, letting a spec that is absent from the catalog deploy.
    if json_fpath:
        container_model_spec_dir = Path(f"{user_home_path}/model_specs")
        runtime_json_fpath = container_model_spec_dir / json_fpath.name
        docker_command += [
            "--mount",
            f"type=bind,src={json_fpath},dst={runtime_json_fpath},readonly",
        ]
        docker_env_vars["RUNTIME_MODEL_SPEC_JSON_PATH"] = str(runtime_json_fpath)
    elif runtime_config.dev_mode:
        logger.warning(
            "No runtime model spec JSON path provided while in dev mode, using default model spec."
        )

    if runtime_config.kernel_cache_dir:
        docker_env_vars[KERNEL_CACHE_ENV] = KERNEL_CACHE_CONTAINER_DIR

    if runtime_config.dev_mode and runtime_config.no_source_mounts:
        logger.info(
            "Dev mode without source mounts: the container runs the server code "
            "of its image."
        )
    elif runtime_config.dev_mode:
        # fmt: off
        docker_command += [
            "--mount", f"type=bind,src={repo_root_path}/reference_config,dst={user_home_path}/app/reference_config",
            "--mount", f"type=bind,src={repo_root_path}/utils,dst={user_home_path}/app/utils",
            "--mount", f"type=bind,src={repo_root_path}/tests,dst={user_home_path}/app/tests",
        ]
        if (
            model_spec.model_type in (
                ModelType.CNN,
                ModelType.IMAGE,
                ModelType.EMBEDDING,
                ModelType.VIDEO,
                ModelType.TEXT_TO_SPEECH,
                ModelType.AUDIO,
                ModelType.TRAINING,
            )
        ):
            docker_command += _media_server_dev_mounts(
                repo_root_path, user_home_path, model_spec
            )
        else:
            docker_command += [
                "--mount", f"type=bind,src={repo_root_path}/vllm-tt-metal/src,dst={user_home_path}/app/src",
            ]
        # fmt: on

    for key, value in docker_env_vars.items():
        if value:
            docker_command.extend(["-e", f"{key}={str(value)}"])
        else:
            logger.info(f"Skipping {key} in docker run command (value not set)")

    if runtime_config.disable_metal_timeout:
        docker_command.extend(["-e", "DISABLE_METAL_OP_TIMEOUT=1"])

    docker_command.append(model_spec.docker_image)
    # TODO: add --model and --tt-device for media server, Dockerfile refactor needed
    if model_spec.inference_engine == InferenceEngine.VLLM.value:
        docker_command.extend(["--model", model_spec.hf_model_repo])
        docker_command.extend(["--tt-device", runtime_config.device])
        if quetzal_package_mount:
            docker_command.extend(["--impl", model_spec.impl.impl_name])
        if runtime_config.no_auth:
            docker_command.append("--no-auth")
        if runtime_config.disable_trace_capture:
            docker_command.append("--disable-trace-capture")
        if runtime_config.service_port and str(runtime_config.service_port) != "8000":
            docker_command.extend(["--service-port", str(runtime_config.service_port)])
        # Forward explicit vLLM overrides (e.g. --enable-auto-tool-choice /
        # --tool-call-parser) as passthrough args. run_vllm_api_server forwards
        # unrecognized args straight to `vllm serve`, so this honors overrides in
        # normal (non-dev) deployments without mounting the whole runtime spec.
        docker_command += _vllm_override_cli_args(runtime_config.vllm_override_args)
    if runtime_config.interactive:
        docker_command.extend(["bash", "-c", "sleep infinity"])

    if str_cmd:
        return format_docker_command(docker_command), None

    return docker_command, container_name


def run_docker_command(
    docker_command, container_name, runtime_config, model_spec, docker_log_file_path
):
    """Run a docker command and manage its lifecycle.

    Args:
        docker_command: List of strings forming the docker run command
        container_name: Name assigned to the docker container
        runtime_config: RuntimeConfig object
        model_spec: ModelSpec object
        docker_log_file_path: Path to the docker log file

    Returns:
        Dict with container identity, foreground process, log path, and service port.
    """
    docker_log_file = open(docker_log_file_path, "w", buffering=1)
    logger.info(f"Running docker container with log file: {docker_log_file_path}")
    docker_process = subprocess.Popen(
        docker_command, stdout=docker_log_file, stderr=docker_log_file, text=True
    )

    TIMEOUT = 30  # seconds
    POLL_INTERVAL = 0.5  # seconds
    start_time = time.time()
    container_id = ""

    while (time.time() - start_time) < TIMEOUT:
        container_id = subprocess.check_output(
            ["docker", "ps", "-f", f"name={container_name}", "--format", "{{.ID}}"],
            text=True,
        ).strip()
        if container_id:
            break
        time.sleep(POLL_INTERVAL)

    if not container_id:
        logger.error(
            f"TIMEOUT={TIMEOUT} seconds has passed. (docker pull has already run)"
        )
        logger.error(f"Docker container {container_name} failed to start.")
        logger.error(f"Docker image: {model_spec.docker_image}")
        logger.error("Check logs for more information.")
        logger.error(f"Docker logs are streamed to: {docker_log_file_path}")
        raise RuntimeError("Docker container failed to start.")

    skip_workflows = {WorkflowType.SERVER}
    if WorkflowType.from_string(runtime_config.workflow) not in skip_workflows:

        def teardown_docker():
            logger.info("atexit: Stopping inference server Docker container ...")
            subprocess.run(["docker", "stop", container_name])
            docker_log_file.close()
            clean_log_file(docker_log_file_path)
            logger.info("run_docker cleanup finished.")

        atexit.register(teardown_docker)
    else:

        def exit_log_messages():
            docker_log_file.close()
            logger.info(f"Created Docker container ID: {container_id}")
            logger.info(f"Access container logs via: docker logs -f {container_id}")
            logger.info(
                f"Docker logs are also streamed to log file: {docker_log_file_path}"
            )
            logger.info(
                f"To stop the running container run: docker stop {container_id}"
            )

        atexit.register(exit_log_messages)

    return {
        "container_name": container_name,
        "container_id": container_id,
        "process": docker_process,
        "docker_log_file_path": str(docker_log_file_path),
        "service_port": runtime_config.service_port,
    }


def run_docker_server(model_spec, runtime_config, setup_config, json_fpath):
    """Orchestrate docker server: ensure image, generate command, run container.

    Args:
        model_spec: ModelSpec object
        runtime_config: RuntimeConfig object
        setup_config: SetupConfig object from setup_host()
        json_fpath: Path to run config JSON file
    """
    # Check if this is a multi-host deployment
    if is_multihost_deployment(runtime_config):
        return run_multihost_server(
            model_spec, runtime_config, setup_config, json_fpath
        )

    logger.info("Starting Docker inference server ...")
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    docker_log_file_dir = get_default_workflow_root_log_dir() / "docker_server"
    ensure_readwriteable_dir(docker_log_file_dir)
    server_prefix = (
        "vllm" if model_spec.model_type in (ModelType.LLM, ModelType.VLM) else "media"
    )
    docker_log_file_path = docker_log_file_dir / server_log_file_name(
        server_prefix,
        timestamp,
        runtime_config.model,
        runtime_config.device,
        runtime_config.workflow,
    )

    assert ensure_docker_image(model_spec.docker_image), (
        f"Docker image: {model_spec.docker_image} not found on GHCR or locally."
    )

    docker_command, container_name = generate_docker_run_command(
        model_spec, runtime_config, setup_config, json_fpath
    )
    logger.info(f"Docker run command:\n{format_docker_command(docker_command)}\n")

    return run_docker_command(
        docker_command, container_name, runtime_config, model_spec, docker_log_file_path
    )


def _wait_for_container_id(container_name: str, timeout: int = 30) -> str:
    """Wait for a container to appear and return its ID.

    Args:
        container_name: Name of the container to wait for
        timeout: Maximum time to wait in seconds

    Returns:
        Container ID if found, empty string otherwise
    """
    poll_interval = 0.5
    start_time = time.time()

    while (time.time() - start_time) < timeout:
        try:
            container_id = subprocess.check_output(
                ["docker", "ps", "-f", f"name={container_name}", "--format", "{{.ID}}"],
                text=True,
            ).strip()
            if container_id:
                return container_id
        except subprocess.CalledProcessError:
            pass
        time.sleep(poll_interval)

    return ""


def _check_controller_status(container_name: str) -> Tuple[bool, str]:
    """Check if Controller container is still running.

    Args:
        container_name: Name of the Controller container

    Returns:
        Tuple of (is_running, status_or_error)
    """
    try:
        result = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Status}}", container_name],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return False, f"Container not found: {result.stderr.strip()}"

        status = result.stdout.strip()
        if status != "running":
            # Get logs from exited container
            logs_result = subprocess.run(
                ["docker", "logs", "--tail", "100", container_name],
                capture_output=True,
                text=True,
                timeout=30,
            )
            logs = logs_result.stdout + logs_result.stderr
            return False, f"Container status: '{status}'. Logs:\n{logs}"
        return True, status
    except subprocess.TimeoutExpired:
        return False, "Timeout checking container status"
    except Exception as e:
        return False, str(e)


def _monitor_multihost_containers(
    orchestrator,
    controller_name: str,
    docker_log_file_path: Path,
    check_interval: int = 5,
):
    """Monitor Controller and Worker containers, stop all on any failure.

    This function blocks until either:
    - Controller container exits (normal or error)
    - A Worker container exits/fails
    - KeyboardInterrupt (Ctrl+C)

    In all cases, it stops all containers and reports the status.

    TODO: Integrate with SingleNode monitoring (PromptClient.wait_for_healthy + CacheMonitor)
    to provide vLLM health checks and cache generation progress during startup.

    Args:
        orchestrator: MultiHostOrchestrator instance
        controller_name: Name of the Controller container
        docker_log_file_path: Path to the log file for error reporting
        check_interval: Seconds between status checks
    """
    stop_event = threading.Event()
    error_info = {"source": None, "message": None}

    def monitor_workers():
        """Background thread to monitor Worker containers."""
        while not stop_event.is_set():
            running, error = orchestrator.check_all_workers_status()
            if not running:
                error_info["source"] = "worker"
                error_info["message"] = error
                stop_event.set()
                return
            # Use wait instead of sleep to respond quickly to stop_event
            stop_event.wait(timeout=check_interval)

    worker_thread = threading.Thread(target=monitor_workers, daemon=True)
    worker_thread.start()

    logger.info(f"View logs: tail -f {docker_log_file_path}")
    logger.info("Monitoring containers (Ctrl+C to stop)...")

    try:
        # Monitor Controller container status
        while not stop_event.is_set():
            running, status = _check_controller_status(controller_name)
            if not running:
                error_info["source"] = "controller"
                error_info["message"] = status
                stop_event.set()
                break
            stop_event.wait(timeout=check_interval)

    except KeyboardInterrupt:
        logger.info("\nReceived Ctrl+C, stopping all containers...")
        error_info["source"] = "user"
        error_info["message"] = "User interrupted"
        stop_event.set()

    finally:
        stop_event.set()
        worker_thread.join(timeout=5)

        # Report what happened
        if error_info["source"] == "controller":
            logger.error(f"Controller container failed:\n{error_info['message']}")
            logger.error(f"Full logs available at: {docker_log_file_path}")
        elif error_info["source"] == "worker":
            logger.error(f"Worker container failed:\n{error_info['message']}")
        elif error_info["source"] == "user":
            logger.info("User requested shutdown")

        orchestrator.stop_all_workers()

        logger.info("All multihost containers stopped")


def run_multihost_with_monitoring(
    orchestrator,
    controller_cmd: List[str],
    controller_name: str,
    runtime_config,
    model_spec,
    docker_log_file_path: Path,
) -> dict:
    """Run Controller container with Worker monitoring.

    Starts Controller container and monitors both Controller and Workers.
    On any failure, stops all containers and reports error.

    Args:
        orchestrator: MultiHostOrchestrator instance
        controller_cmd: Docker command to start Controller
        controller_name: Name for the Controller container
        runtime_config: RuntimeConfig object
        model_spec: ModelSpec object
        docker_log_file_path: Path to log file

    Returns:
        Dict with container info
    """
    docker_log_file = open(docker_log_file_path, "w", buffering=1)
    logger.info(f"Running multihost server with log file: {docker_log_file_path}")

    # Start Controller (output to log file)
    subprocess.Popen(
        controller_cmd,
        stdout=docker_log_file,
        stderr=docker_log_file,
        text=True,
    )

    orchestrator.controller_name = controller_name

    # Wait for container to appear
    container_id = _wait_for_container_id(controller_name, timeout=30)
    if not container_id:
        docker_log_file.close()
        logger.error(f"Controller container {controller_name} failed to start.")
        logger.error(f"Docker image: {model_spec.docker_image}")
        logger.error(f"Check logs at: {docker_log_file_path}")
        orchestrator.stop_all_workers()
        raise RuntimeError("Controller container failed to start")

    logger.info(f"Controller container started: {container_id}")

    # Show worker status
    worker_status = []
    for host in orchestrator.hosts:
        running, _ = orchestrator.check_worker_status(host)
        status_icon = "✓" if running else "✗"
        worker_status.append(f"{host} {status_icon}")
    logger.info(f"Workers: {'  '.join(worker_status)}")

    # Handle workflow-specific behavior (similar to single-node run_docker_command)
    skip_workflows = {WorkflowType.SERVER}
    if WorkflowType.from_string(runtime_config.workflow) not in skip_workflows:
        # For release/benchmarks/evals/tests: register cleanup and return immediately

        def teardown_multihost():
            logger.info("atexit: Stopping multihost inference server containers...")
            orchestrator.stop_all_workers()
            docker_log_file.close()
            clean_log_file(docker_log_file_path)
            logger.info("multihost cleanup finished.")

        atexit.register(teardown_multihost)
    else:
        # For SERVER workflow: block until containers exit or user interrupts
        _monitor_multihost_containers(
            orchestrator=orchestrator,
            controller_name=controller_name,
            docker_log_file_path=docker_log_file_path,
        )
        docker_log_file.close()

    return {
        "container_name": controller_name,
        "container_id": container_id,
        "docker_log_file_path": str(docker_log_file_path),
        "service_port": runtime_config.service_port,
    }


def run_multihost_server(model_spec, runtime_config, setup_config, json_fpath):
    """Run multi-host distributed vLLM server.

    Starts Worker containers on remote hosts, then starts Controller container
    that runs the vLLM API server and coordinates MPI processes.

    Args:
        model_spec: ModelSpec object
        runtime_config: RuntimeConfig object
        setup_config: SetupConfig object from setup_host()
        json_fpath: Path to run config JSON file

    Returns:
        Dict with container info
    """
    # Setup multi-host configuration (reads from .env or prompts interactively)
    expected_hosts = get_expected_num_hosts(runtime_config)
    multihost_config = setup_multihost_config(model_spec, expected_hosts)

    # Validate multi-host configuration (including system software versions)
    hosts = run_multihost_validation_subprocess(
        multihost_config,
        model_spec=model_spec,
        json_fpath=json_fpath,
    )
    logger.info(f"Starting multi-host deployment with {len(hosts)} hosts: {hosts}")

    # Create DEEPSEEK_V3_CACHE directory if it doesn't exist
    deepseek_cache = multihost_config.deepseek_cache
    if deepseek_cache:
        cache_path = Path(deepseek_cache)
        if not cache_path.exists():
            logger.info(f"Creating DEEPSEEK_V3_CACHE directory: {cache_path}")
            cache_path.mkdir(parents=True, exist_ok=True)
            os.chmod(cache_path, 0o1777)  # Sticky bit + world-writable for UID 1000

    # Ensure Docker image is available
    assert ensure_docker_image(model_spec.docker_image), (
        f"Docker image: {model_spec.docker_image} not found on GHCR or locally."
    )

    # Create orchestrator
    orchestrator = MultiHostOrchestrator(
        hosts=hosts,
        mpi_interface=multihost_config.mpi_interface,
        shared_storage_root=multihost_config.shared_storage_root,
        config_pkl_dir=multihost_config.config_pkl_dir,
        docker_image=model_spec.docker_image,
        runtime_config=runtime_config,
        model_spec=model_spec,
        setup_config=setup_config,
        tt_smi_path=multihost_config.tt_smi_path,
        runtime_spec_json_path=json_fpath,
    )

    try:
        # Prepare configuration files
        setup = orchestrator.prepare()
        logger.info(f"Generated multi-host configs in: {setup.config_dir}")

        # Start Worker containers on all hosts
        logger.info("Starting Worker containers on remote hosts...")
        worker_ids = orchestrator.start_all_workers()
        logger.info(f"Started {len(worker_ids)} Worker containers")

        # Wait for Workers to be ready
        logger.info("Waiting for Worker containers to be ready...")
        if not orchestrator.wait_for_workers_ready(timeout=120):
            raise RuntimeError("Worker containers failed to become ready")
        logger.info("All Worker containers are ready")

        # Log first Worker docker command for reference
        if orchestrator.hosts:
            first_host = orchestrator.hosts[0]
            worker_cmd, _ = orchestrator.generate_worker_docker_command(
                first_host, rank=0
            )
            logger.info(
                f"Worker docker command (host: {first_host}):\n{format_docker_command(worker_cmd)}\n"
            )

        # Generate and log Controller command
        controller_cmd, controller_name = (
            orchestrator.generate_controller_docker_command()
        )
        logger.info(
            f"Controller docker command:\n{format_docker_command(controller_cmd)}\n"
        )

        # Setup logging
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        docker_log_file_dir = get_default_workflow_root_log_dir() / "docker_server"
        ensure_readwriteable_dir(docker_log_file_dir)
        docker_log_file_path = docker_log_file_dir / server_log_file_name(
            "multihost",
            timestamp,
            runtime_config.model,
            runtime_config.device,
            runtime_config.workflow,
        )

        # Run Controller container with monitoring
        # This monitors both Controller and Workers, stops all on any failure
        return run_multihost_with_monitoring(
            orchestrator=orchestrator,
            controller_cmd=controller_cmd,
            controller_name=controller_name,
            runtime_config=runtime_config,
            model_spec=model_spec,
            docker_log_file_path=docker_log_file_path,
        )
    except Exception:
        # Stop Worker containers on error during setup phase
        logger.error(
            "Error during multi-host deployment setup, stopping Worker containers..."
        )
        orchestrator.stop_all_workers()
        raise
