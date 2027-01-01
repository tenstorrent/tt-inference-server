# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import os
from functools import lru_cache
from typing import Literal, Optional

from config.constants import (
    MODEL_NAME_OVERRIDES,
    INFERENCE_MODEL_RUNNER_TO_MODEL_NAMES_MAP,
    MODEL_SERVICE_RUNNER_MAP,
    SDXL_VALID_IMAGE_RESOLUTIONS,
    AudioTasks,
    DeviceIds,
    DeviceTypes,
    ModelConfigs,
    ModelNames,
    ModelRunners,
    ModelServices,
    QueueType,
    SupportedModels,
)
from config.vllm_settings import VLLMSettings
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from utils.device_manager import DeviceManager
from utils.logger import TTLogger

logger = TTLogger()


class Settings(BaseSettings):
    # General settings
    environment: str = "development"
    device: Optional[str] = "n150"

    # Device settings
    device_ids: str = DeviceIds.DEVICE_IDS_32.value
    is_galaxy: bool = True  # used for graph device split and class init
    device_mesh_shape: tuple = (1, 1)
    reset_device_command: str = "tt-smi -r"
    reset_device_sleep_time: float = 5.0
    allow_deep_reset: bool = False
    use_greedy_based_allocation: bool = True

    # Model settings
    model_runner: str = ModelRunners.TT_SDXL_TRACE.value
    model_service: Optional[str] = (
        None  # model_service can be deduced from model_runner using MODEL_SERVICE_RUNNER_MAP
    )
    model_weights_path: str = ""
    training_model: Optional[str] = None
    # The training presets (ttml.jobs.presets) the training runner trains with,
    # comma-separated, at most one per method (lora, full). Unset, it takes the one
    # preset per method that covers training_model on the server's device type.
    training_presets: Optional[str] = None
    # How many of a full fine-tune's checkpoints the job keeps (each holds the
    # weights and the optimizer state); 0 keeps every one.
    training_full_keep_checkpoints: int = 2
    chat_template_kwargs: dict = {}  # extra kwargs passed to apply_chat_template
    tokenizer_type: str = ""  # AutoTokenizer tokenizer_type
    preprocessing_model_weights_path: str = ""
    trace_region_size: int = 34541598
    download_weights_from_service: bool = True

    # SDXL resolution (applies to text-to-image only, not img2img/inpainting)
    sdxl_image_resolution: tuple = (1024, 1024)

    # Queue and batch settings
    # Outstanding work (queued + running) before HTTP 429. Wired into
    # Scheduler.task_queue capacity and JobManager admission.
    max_queue_size: int = 5000
    max_batch_size: int = 1
    max_batch_delay_time_ms: Optional[int] = None
    use_dynamic_batcher: bool = False
    use_queue_per_worker: bool = False
    queue_for_multiprocessing: str = QueueType.TTQueue.value

    # Worker management settings
    new_device_delay_seconds: int = 0
    new_runner_delay_seconds: int = 2
    mock_devices_count: int = 5
    max_worker_restart_count: int = 5
    worker_check_sleep_timeout: float = 30.0
    default_throttle_level: str = "5"

    # Timeout settings
    request_processing_timeout_seconds: int = 1000
    weights_distribution_timeout_seconds: int = 1200
    # Startup counts as failed when no worker is ready after this long; 0 = no limit.
    startup_timeout_seconds: int = 0

    # Canary monitor settings (see health_monitoring/).
    canary_enabled: bool = True
    # When False, monitor observes only (logs/metrics); set True to gate /health with 503.
    canary_gate_readiness: bool = False
    # Seconds of idle before a probe fires.
    canary_wait_seconds: float = 5.0
    # Per-probe round-trip deadline; a timeout counts as one miss.
    canary_probe_timeout_seconds: float = 3.0
    # Monitor loop cadence.
    canary_tick_seconds: float = 1.0
    # Consecutive misses before the model is declared Dead.
    canary_dead_misses: int = 3
    # Startup grace period after is_ready before the first probe fires.
    canary_startup_grace_seconds: float = 30.0
    # When True, every Nth probe replays the compiled warmup forward to certify device liveness.
    # Off by default: consumes device cycles and requires the warmup shape to avoid recompiles.
    canary_deep_probe_enabled: bool = False
    # Run a deep probe every Nth idle probe; the rest are cheap host collectives.
    canary_deep_every_n: int = 3
    # Deadline for deep probes; must be much larger than canary_probe_timeout_seconds.
    canary_deep_probe_timeout_seconds: float = 60.0

    # Job management settings
    # In-memory job-record cap, including completed jobs. HTTP 503 when full.
    max_jobs: int = 10000
    job_cleanup_interval_seconds: int = 300
    job_retention_seconds: int = 86400
    job_max_stuck_time_seconds: int = 10800
    training_progress_heartbeat_interval_seconds: float = 10.0
    enable_job_persistence: bool = False

    vllm: VLLMSettings = VLLMSettings()

    # Audio processing settings
    allow_audio_preprocessing: bool = True
    audio_chunk_duration_seconds: Optional[int] = None
    max_audio_duration_seconds: float = 60.0
    max_audio_duration_with_preprocessing_seconds: float = (
        300.0  # 5 minutes when preprocessing enabled
    )
    max_audio_size_bytes: int = 50 * 1024 * 1024
    default_sample_rate: int = 16000
    audio_task: str = AudioTasks.TRANSCRIBE.value
    audio_language: str = "English"

    # Client-supplied media URL download settings (#4974).
    # Presigned S3/GCS GET URLs are plain https URLs: validation covers scheme
    # and hostname only, so query-string auth passes through untouched.
    media_url_download_enabled: bool = True
    # Comma-separated hostnames, exact ("bucket.s3.us-east-1.amazonaws.com")
    # or label-anchored wildcards ("*.s3.us-east-1.amazonaws.com"). Unless
    # media_url_allow_public_hosts is set, this is REQUIRED for URL downloads:
    # while empty, every URL-valued media field is refused with 400. It is
    # checked again on every redirect hop.
    media_url_allowed_domains: str = ""
    # Also accept any host outside the allowlist whose resolved addresses are
    # all public; the connection is pinned to the checked address so DNS
    # rebinding cannot reach internal networks.
    media_url_allow_public_hosts: bool = False
    # Largest MiniMax per-file cap (50 MB reference video). The tighter
    # image and audio caps are the base64 limits in domain/, checked on
    # the downloaded bytes before the job is enqueued.
    media_url_max_bytes: int = 50_000_000
    # One budget shared by every URL asset in a request, redirects and body
    # reads included. A full Ref2VA set at the caps is ~420 MB.
    media_url_timeout_seconds: float = 300.0
    media_url_max_redirects: int = 5

    # Where the generations API keeps output files. "local": the job's
    # directory only. "s3": also copied to an S3-compatible bucket, and each
    # output's `url` is a presigned GET URL to its object. The local copy stays
    # either way, so /v1/jobs/{id}/content/{index} keeps working.
    # Credentials come from the standard AWS chain (AWS_ACCESS_KEY_ID and
    # AWS_SECRET_ACCESS_KEY, a profile, or an instance role), never from here.
    output_store: Literal["local", "s3"] = "local"
    s3_bucket: str = ""
    # Objects are written to {s3_prefix}/{job_id}/{file}. The server never
    # deletes them: give the bucket a lifecycle rule of at least
    # job_retention_seconds.
    s3_prefix: str = "outputs"
    # For a store other than AWS, e.g. MinIO or RustFS.
    s3_endpoint_url: Optional[str] = None
    s3_region: Optional[str] = None
    # "path" for a store without per-bucket DNS names, as most MinIO and
    # RustFS setups are.
    s3_addressing_style: Literal["auto", "path", "virtual"] = "auto"
    # Lifetime of a presigned URL. A new one is signed on every read of the
    # job, so this only bounds how long a client may hold one. SigV4 allows at
    # most 7 days.
    s3_url_expiry_seconds: int = 3600
    # Tries per S3 call, the first included, with backoff between them.
    s3_max_attempts: int = 3

    # Prompt enhancer for Ideogram 4. "ideogram-api" sends each plain `prompt` to
    # Ideogram's hosted magic-prompt API, which needs a key, and gets back a
    # structured caption. "none" serves `structured_prompt` only; a request
    # with `prompt` is then a 422.
    ideogram_prompt_enhancer: Literal["ideogram-api", "none"] = "none"
    # Never logged or stored with a job.
    ideogram_api_key: SecretStr = SecretStr("")
    ideogram_magic_prompt_url: str = (
        "https://api.ideogram.ai/v1/ideogram-v4/magic-prompt"
    )
    # Per call. The reference client waits up to 120 s.
    prompt_enhancer_timeout_seconds: float = 30.0
    # Calls in flight per server process.
    prompt_enhancer_max_in_flight: int = 8
    # Retries of a timeout, 429 or 5xx, each after a backoff.
    prompt_enhancer_max_retries: int = 2

    # Telemetry settings
    enable_telemetry: bool = True
    prometheus_endpoint: str = "/metrics"

    # Video generation settings
    use_async_video: bool = (
        True  # If False, video is generated synchronously and returned directly
    )
    # Encode video results to MP4 on a background thread in the device worker,
    # so the device starts the next request while ffmpeg runs.
    video_async_encode: bool = False
    # Preload LoRA adapter at warmup; format "{job_id}/{checkpoint_id}"
    # Currently only supported in LoraSingleChipRunner
    lora_adapter: Optional[str] = None

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # CI / the v2 orchestrator pass DEVICE as the run.py device name
        # (device_type.name.lower()): "blackhole_galaxy" and "quad_galaxy", but the
        # media-server DeviceTypes values are "bh-galaxy" and "galaxy_quad".
        # Canonicalize once here so every consumer of settings.device (config
        # overrides, runner_utils mesh/grid setup, telemetry) sees the enum value;
        # any other device string passes through unchanged.
        if self.device:
            self.device = {
                "blackhole_galaxy": "bh-galaxy",
                "quad_galaxy": "galaxy_quad",
            }.get(self.device, self.device)

        self.sdxl_image_resolution = tuple(self.sdxl_image_resolution)
        if self.sdxl_image_resolution not in SDXL_VALID_IMAGE_RESOLUTIONS:
            raise ValueError(
                f"Invalid sdxl_image_resolution={self.sdxl_image_resolution}, "
                f"must be one of {SDXL_VALID_IMAGE_RESOLUTIONS}"
            )

        model_to_run = os.getenv("MODEL")
        explicit_runner = os.getenv("MODEL_RUNNER")
        logger.info(
            f"Settings init: MODEL={model_to_run!r}, MODEL_RUNNER={explicit_runner!r}, "
            f"DEVICE={self.device!r}, "
            f"model_runner(default)={self.model_runner!r}, "
            f"device_ids(default)={self.device_ids!r}, "
            f"is_galaxy(default)={self.is_galaxy}, "
            f"device_mesh_shape(default)={self.device_mesh_shape}"
        )
        if (model_to_run or explicit_runner) and self.device:
            self._set_config_overrides(model_to_run, self.device)
        else:
            logger.warning(
                f"Skipping config overrides: MODEL={model_to_run!r}, "
                f"MODEL_RUNNER={explicit_runner!r}, DEVICE={self.device!r}"
            )
        logger.info(
            f"After config overrides: model_runner={self.model_runner!r}, "
            f"device_ids={self.device_ids!r}, is_galaxy={self.is_galaxy}, "
            f"device_mesh_shape={self.device_mesh_shape}"
        )
        self._set_mesh_overrides()
        logger.info(f"After mesh overrides: device_mesh_shape={self.device_mesh_shape}")

        if self.model_service is None:
            found = False
            for service, runners in MODEL_SERVICE_RUNNER_MAP.items():
                if any(self.model_runner == r.value for r in runners):
                    self.model_service = service.value
                    found = True
                    break
            if not found:
                raise ValueError(
                    f"Model service could not be deduced from model runner {self.model_runner}."
                )

        # set model weights path using model name
        if self.model_weights_path is None or self.model_weights_path == "":
            # Convert string to enum first
            model_runner_enum = ModelRunners(self.model_runner)

            # Use dictionary key access
            model_names_set = INFERENCE_MODEL_RUNNER_TO_MODEL_NAMES_MAP.get(
                model_runner_enum
            )

            if model_names_set:
                # Get first model name from the set
                model_name = list(model_names_set)[0]
                if model_name:
                    supported_model = getattr(SupportedModels, model_name.name, None)
                    if supported_model:
                        self.model_weights_path = supported_model.value

        # Honor a pre-mounted weights dir (e.g. --host-hf-cache / --host-weights-dir
        # bind mount), the same way the vLLM server does, so the media runner loads
        # weights locally instead of re-downloading by repo id. (#4107)
        model_weights_dir = os.environ.get("MODEL_WEIGHTS_DIR")
        if (
            model_weights_dir
            and os.path.isdir(model_weights_dir)
            and any(os.scandir(model_weights_dir))
        ):
            self.model_weights_path = model_weights_dir
            logger.info(
                f"Using pre-mounted weights from MODEL_WEIGHTS_DIR: {model_weights_dir}"
            )

        # use throttling overrides until we confirm is no-throttling a stable approach
        self._set_throttling_overrides()
        self._set_device_pairs_overrides()

        logger.info(
            f"Settings resolved: model_runner={self.model_runner!r}, "
            f"model_service={self.model_service!r}, "
            f"device_ids={self.device_ids!r}, "
            f"is_galaxy={self.is_galaxy}, "
            f"device_mesh_shape={self.device_mesh_shape}, "
            f"model_weights_path={self.model_weights_path!r}, "
            f"max_batch_size={self.max_batch_size}"
        )
        if (
            self.model_service == ModelServices.AUDIO.value
            and self.audio_chunk_duration_seconds is None
        ):
            self._calculate_audio_chunk_duration()

        if self.max_batch_size < self.vllm.max_num_seqs:
            logger.warning(
                f"max_batch_size {self.max_batch_size} is less than max_num_seqs {self.vllm.max_num_seqs} in vllm settings, set max_batch_size to {self.vllm.max_num_seqs}"
            )
            self.max_batch_size = self.vllm.max_num_seqs

        # Without this the scheduler picks the serial device_worker even though
        # max_num_seqs > 1 advertises concurrent capacity; explicit env still wins.
        if self.vllm.max_num_seqs > 1 and os.getenv("USE_DYNAMIC_BATCHER") is None:
            logger.info(
                f"Auto-enabling use_dynamic_batcher because max_num_seqs={self.vllm.max_num_seqs} > 1 "
                f"(set USE_DYNAMIC_BATCHER=false to override)"
            )
            self.use_dynamic_batcher = True

    def _set_device_pairs_overrides(self) -> None:
        logger.info(
            f"_set_device_pairs_overrides: is_galaxy={self.is_galaxy}, "
            f"mesh={self.device_mesh_shape}, device_ids(before)={self.device_ids!r}"
        )

        if not self.is_galaxy:
            return

        dm = DeviceManager()
        devices = []
        mesh = self.device_mesh_shape

        try:
            if mesh == (1, 1) and self.use_greedy_based_allocation:
                devices = dm.get_single_devices()

            elif mesh == (2, 1):
                logger.info(
                    "Running Galaxy TP2 device discovery (test_system_health, may take 10-15s)..."
                )
                devices = dm.get_device_pairs()
                logger.info(
                    f"Galaxy TP2 discovery returned {len(devices) if devices else 0} pairs"
                )
                if not devices:
                    raise RuntimeError(
                        "Galaxy TP2 (2,1): device discovery returned no pairs. "
                        "Ensure test_system_health binary is available and "
                        "Cluster.ReportSystemHealth succeeds."
                    )

            elif mesh == (2, 4):
                devices = dm.get_device_groups_of_eight()
                if not devices:
                    raise RuntimeError(
                        "Galaxy TP8 (2,4): device discovery returned no groups. "
                        "Ensure tt-smi is available and returns at least 8 devices per tray."
                    )

        except Exception as e:
            if mesh in ((2, 1), (2, 4)):
                raise RuntimeError(
                    f"Device discovery failed for mesh {mesh}: {e}. "
                    "Cannot start without valid device pairs."
                ) from e
            logger.error(f"Device discovery failed for mesh {mesh}: {e}")
            return

        self.device_ids = ",".join(
            f"({d})" if isinstance(d, int) else f"({','.join(map(str, d))})"
            for d in devices
        )
        logger.info(
            f"_set_device_pairs_overrides: galaxy override applied, device_ids(after)={self.device_ids!r}"
        )

    def _set_throttling_overrides(self):
        if self.model_runner in [
            ModelRunners.TT_SD3_5.value,
            ModelRunners.TT_FLUX_1_SCHNELL.value,
            ModelRunners.TT_FLUX_1_DEV.value,
            ModelRunners.TT_FLUX_3_IMAGE_KLEIN.value,
            ModelRunners.TT_FLUX_2_KLEIN_4B.value,
            ModelRunners.TT_QWEN_IMAGE.value,
            ModelRunners.TT_QWEN_IMAGE_EDIT_2511.value,
            ModelRunners.TT_MOCHI_1.value,
            ModelRunners.TT_WAN_2_2.value,
            ModelRunners.TT_WAN_2_2_T2V_PRODIA.value,
            ModelRunners.TT_WAN_2_2_I2V.value,
            ModelRunners.TT_WAN_2_2_I2V_PRODIA.value,
            ModelRunners.TT_WAN_2_2_I2V_ANISORA.value,
            ModelRunners.TT_WAN_2_2_I2V_DISTILL.value,
            ModelRunners.TT_WAN_2_2_I2V_LORA.value,
            ModelRunners.TT_WAN_2_2_I2V_LIGHTNING.value,
            ModelRunners.TT_MINIMAX_H3_FL2VA.value,
            ModelRunners.TT_MINIMAX_H3_REF2VA.value,
            ModelRunners.TT_MINIMAX_H3_FL2VA_LIGHTX2V.value,
            ModelRunners.TT_MINIMAX_H3_REF2VA_LIGHTX2V.value,
            ModelRunners.TT_MINIMAX_H3_FL2VA_HYPERFLOW.value,
            ModelRunners.TT_MINIMAX_H3_REF2VA_HYPERFLOW.value,
            ModelRunners.TT_MINIMAX_H3_T2VA_FASTH3.value,
            ModelRunners.TT_MINIMAX_H3_REF2VA_FASTH3_OMNI.value,
            ModelRunners.TT_IDEOGRAM_4.value,
        ]:
            self.default_throttle_level = None

    def _set_mesh_overrides(self):
        env_mesh_map = {
            "SD_3_5_FAST": (4, 8),
            "SD_3_5_BASE": (2, 4),
            "TP2": (2, 1),
        }
        for env_var, mesh_shape in env_mesh_map.items():
            value = os.getenv(env_var)
            if value and value.lower() == "true":
                setattr(self, "device_mesh_shape", mesh_shape)
                break

    def _calculate_audio_chunk_duration(self):
        worker_count = len(self.device_ids.replace(" ", "").split("),("))
        self.audio_chunk_duration_seconds = (
            # temporary setup until we get dynamic chunking
            15 if worker_count >= 8 else 15 if worker_count >= 4 else 15
        )

    def _set_config_overrides(self, model_to_run: Optional[str], device: str):
        explicit_runner = os.getenv("MODEL_RUNNER")
        model_runner_enum = ModelRunners(explicit_runner) if explicit_runner else None

        model_name_enum = None
        if model_to_run:
            try:
                model_name_enum = ModelNames(model_to_run)
            except ValueError:
                # Training runners accept any HF ID or local directory covered by a
                # preset, so an explicit MODEL_RUNNER does not require ModelNames.
                if model_runner_enum is None:
                    raise

        if model_runner_enum is None:
            logger.warning(
                f"MODEL_RUNNER not set for MODEL={model_to_run!r}; "
                f"falling back to default runner."
            )
        else:
            logger.info(
                f"Explicit MODEL_RUNNER={explicit_runner!r} for MODEL={model_to_run!r}"
            )

        if model_name_enum is not None:
            for (
                runner,
                model_names,
            ) in INFERENCE_MODEL_RUNNER_TO_MODEL_NAMES_MAP.items():
                if model_name_enum in model_names:
                    if not model_runner_enum:
                        model_runner_enum = runner
                        break

        if model_runner_enum:
            device_type_enum = DeviceTypes(device)
            config_key = (model_runner_enum, device_type_enum)
            matching_config = ModelConfigs.get(config_key)
            logger.info(
                f"Config lookup: runner={model_runner_enum}, device_type={device_type_enum}, "
                f"key_exists={config_key in ModelConfigs}, "
                f"matching_config={matching_config}"
            )
        else:
            raise ValueError(f"No model runner found for model {model_to_run}.")

        if matching_config:
            self.model_runner = model_runner_enum.value

            if model_name_enum is not None:
                supported_model = getattr(SupportedModels, model_name_enum.name, None)
                if supported_model:
                    self.model_weights_path = supported_model.value

            # Apply all configuration values (env vars take precedence)
            for key, value in matching_config.items():
                if hasattr(self, key):
                    if key.upper() in os.environ:
                        continue
                    if key == "vllm" and isinstance(value, dict):
                        value = VLLMSettings(**value)
                    setattr(self, key, value)

            # Apply per-model overrides (e.g. chat_template_kwargs for Qwen3)
            if model_name_enum is not None:
                model_overrides = MODEL_NAME_OVERRIDES.get(model_name_enum, {})
                for key, value in model_overrides.items():
                    if hasattr(self, key):
                        setattr(self, key, value)
        if model_name_enum is not None and any(
            self.model_runner == r.value
            for r in MODEL_SERVICE_RUNNER_MAP[ModelServices.LLM]
        ):
            self.vllm.model = SupportedModels[model_name_enum.name].value


settings = Settings()


@lru_cache()
def get_settings() -> Settings:
    return settings
