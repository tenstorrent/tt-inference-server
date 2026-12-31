# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import asyncio
import base64
import io
import os
from abc import abstractmethod

import numpy as np
import ttnn
from config.constants import (
    WAN22_ANISORA_NUM_STEPS,
    WAN22_DISTILL_NUM_STEPS,
    WAN22_LIGHTNING_NUM_STEPS,
    WAN22_NUM_FRAMES,
    ModelRunners,
    ModelServices,
    Resolution,
    SupportedModels,
    is_large_mesh,
    wan22_target_resolution,
)
from config.settings import get_settings
from domain.image_generate_request import ImageGenerateRequest
from domain.video_generate_request import VideoGenerateRequest
from domain.video_i2v_generate_request import ImagePromptEntry, VideoI2VGenerateRequest
from huggingface_hub import hf_hub_download
from models.common.utility_functions import is_blackhole
from models.tt_dit.pipelines.flux1.pipeline_flux1 import Flux1Pipeline

try:
    from models.tt_dit.pipelines.flux1.pipeline_flux1_kontext import (
        Flux1KontextPipeline,
    )
except ImportError:
    # tt-metal does not ship models/tt_dit/pipelines/flux1/pipeline_flux1_kontext
    # yet (absent on main as of 2026-09-16). This module-scope import previously
    # took down every runner defined here -- Wan, Flux, SD3.5, Mochi, Motif,
    # QwenImage, MiniMax -- because one optional pipeline was missing. Degrade to
    # None so the other runners load; TTFluxKontextRunner.create_pipeline raises a
    # precise error if the Kontext runner is actually requested.
    Flux1KontextPipeline = None

try:
    from models.tt_dit.pipelines.mochi.pipeline_mochi import MochiPipeline
except ImportError:
    # tt_dit's Mochi pipeline is the only one here that imports
    # diffusers.pipelines.* (for linear_quadratic_schedule), so it is the only
    # one that breaks when diffusers and huggingface_hub are mismatched in the
    # image. Same containment as Flux1-Kontext above: keep the other runners
    # loadable and let TTMochi1Runner.create_pipeline report the real cause.
    MochiPipeline = None
from models.tt_dit.pipelines.motif.pipeline_motif import MotifPipeline
from models.tt_dit.pipelines.qwenimage.pipeline_qwenimage import (
    QwenImagePipeline,
)
from models.tt_dit.pipelines.stable_diffusion_35_large.pipeline_stable_diffusion_35_large import (
    StableDiffusion3Pipeline,
)
from models.tt_dit.pipelines.wan.pipeline_wan import WanPipeline
from models.tt_dit.pipelines.wan.pipeline_wan_i2v import (
    ImagePrompt,
    WanPipelineI2V,
)
from PIL import Image
from telemetry.image_metrics import (
    ImageStageRecorder,
    format_resolution,
    sampler_name,
)
from telemetry.telemetry_client import TelemetryEvent
from telemetry.video_stage_metrics import UNKNOWN, VideoStageRecorder
from tt_model_runners.base_metal_device_runner import BaseMetalDeviceRunner
from utils.decorators import log_execution_time
from utils.image_manager import ImageManager
from utils.logger import log_exception_chain

dit_runner_log_map = {
    ModelRunners.TT_SD3_5.value: "SD35",
    ModelRunners.TT_FLUX_1_DEV.value: "FLUX.1-dev",
    ModelRunners.TT_FLUX_1_SCHNELL.value: "FLUX.1-schnell",
    ModelRunners.TT_FLUX_1_KONTEXT_DEV.value: "FLUX.1-Kontext-dev",
    ModelRunners.TT_FLUX_3_IMAGE_KLEIN.value: "FLUX.3 Image klein",
    ModelRunners.TT_FLUX_2_KLEIN_4B.value: "FLUX.2-klein-4B",
    ModelRunners.TT_MOTIF_IMAGE_6B_PREVIEW.value: "Motif-Image-6B-Preview",
    ModelRunners.TT_IDEOGRAM_4.value: "Ideogram-4",
    ModelRunners.TT_MOCHI_1.value: "Mochi1",
    ModelRunners.TT_WAN_2_2.value: "Wan22",
    ModelRunners.TT_WAN_2_2_T2V_PRODIA.value: "Wan22-T2V-Prodia",
    ModelRunners.TT_WAN_2_2_I2V.value: "Wan22-I2V",
    ModelRunners.TT_WAN_2_2_I2V_PRODIA.value: "Wan22-I2V-Prodia",
    ModelRunners.TT_WAN_2_2_I2V_ANISORA.value: "Wan22-I2V-AniSora",
    ModelRunners.TT_WAN_2_2_I2V_DISTILL.value: "Wan22-I2V-Distill",
    ModelRunners.TT_WAN_2_2_I2V_LORA.value: "Wan22-I2V-LoRA",
    ModelRunners.TT_WAN_2_2_I2V_LIGHTNING.value: "Wan22-I2V-Lightning",
    ModelRunners.TT_LTX_2_3_DISTILLED.value: "LTX-2.3-distilled",
    ModelRunners.TT_MINIMAX_H3_FL2VA.value: "MiniMaxH3-FL2VA",
    ModelRunners.TT_MINIMAX_H3_REF2VA.value: "MiniMaxH3-Ref2VA",
    ModelRunners.TT_MINIMAX_H3_FL2VA_LIGHTX2V.value: "MiniMaxH3-FL2VA-LightX2V",
    ModelRunners.TT_MINIMAX_H3_REF2VA_LIGHTX2V.value: "MiniMaxH3-Ref2VA-LightX2V",
    ModelRunners.TT_MINIMAX_H3_FL2VA_HYPERFLOW.value: "MiniMaxH3-FL2VA-HyperFlow",
    ModelRunners.TT_MINIMAX_H3_REF2VA_HYPERFLOW.value: "MiniMaxH3-Ref2VA-HyperFlow",
    ModelRunners.TT_MINIMAX_H3_T2VA_FASTH3.value: "MiniMaxH3-T2VA-FastH3",
    ModelRunners.TT_MINIMAX_H3_REF2VA_FASTH3_OMNI.value: "MiniMaxH3-Ref2VA-FastH3-Omni",
    ModelRunners.TT_QWEN_IMAGE.value: "Qwen-Image",
    ModelRunners.TT_QWEN_IMAGE_2512.value: "Qwen-Image-2512",
    ModelRunners.TT_QWEN_IMAGE_EDIT_2511.value: "Qwen-Image-Edit-2511",
}

DIT_WEIGHTS_DISTRIBUTION_TIMEOUT_SECONDS = 6000


class TTDiTRunner(BaseMetalDeviceRunner):
    def __init__(self, device_id: str):
        super().__init__(device_id)
        self.pipeline = None
        # Warmup calls run(); recording it would skew the stage metrics.
        self._warming_up = False

    def _configure_fabric(self, updated_device_params):
        try:
            fabric_config = updated_device_params.pop(
                "fabric_config", ttnn.FabricConfig.FABRIC_1D
            )
            fabric_tensix_config = updated_device_params.pop(
                "fabric_tensix_config", ttnn.FabricTensixConfig.DISABLED
            )
            reliability_mode = updated_device_params.pop(
                "reliability_mode", ttnn.FabricReliabilityMode.STRICT_INIT
            )
            fabric_router_config = updated_device_params.pop(
                "fabric_router_config", ttnn.FabricRouterConfig()
            )
            ttnn.set_fabric_config(
                fabric_config,
                reliability_mode,
                None,
                fabric_tensix_config,
                ttnn.FabricUDMMode.DISABLED,
                ttnn.FabricManagerMode.DEFAULT,
                fabric_router_config,
            )
            return fabric_config
        except Exception as e:
            log_exception_chain(
                self.logger,
                self.device_id,
                "Fabric configuration failed",
                e,
            )
            raise RuntimeError(f"Fabric configuration failed: {str(e)}") from e

    @abstractmethod
    def create_pipeline(self):
        """Create a pipeline for the model"""

    @abstractmethod
    def get_pipeline_device_params(self):
        """Get the device parameters for the pipeline"""

    @log_execution_time(
        f"{dit_runner_log_map[get_settings().model_runner]} warmup",
        TelemetryEvent.DEVICE_WARMUP,
        os.environ.get("TT_VISIBLE_DEVICES"),
    )
    def load_weights(self):
        return True  # weights will be loaded upon pipeline creation

    async def warmup(self) -> bool:
        self.logger.info(f"Device {self.device_id}: Loading model...")

        def distribute_block():
            self.pipeline = self.create_pipeline()

        weights_distribution_timeout = max(
            self.settings.weights_distribution_timeout_seconds,
            DIT_WEIGHTS_DISTRIBUTION_TIMEOUT_SECONDS,
        )
        try:
            await asyncio.wait_for(
                asyncio.to_thread(distribute_block),
                timeout=weights_distribution_timeout,
            )
        except asyncio.TimeoutError:
            self.logger.error(
                f"Device {self.device_id}: ttnn.distribute block timed out after {weights_distribution_timeout} seconds"
            )
            raise
        except Exception as e:
            log_exception_chain(
                self.logger,
                self.device_id,
                "Exception during model loading",
                e,
            )
            raise

        self.logger.info(f"Device {self.device_id}: Model loaded successfully")

        # we use model_construct to create the request without validation
        # (warmup uses 2 inference steps which is below the normal minimum)
        self._warming_up = True
        try:
            if self.settings.model_service == ModelServices.IMAGE.value:
                self.run(
                    [
                        ImageGenerateRequest.model_construct(
                            prompt="Sunrise on a beach",
                            negative_prompt="",
                            num_inference_steps=2,
                        )
                    ],
                )
            elif self.settings.model_service == ModelServices.VIDEO.value:
                self.run([self._build_warmup_video_request()])
            elif self.settings.model_service == ModelServices.GENERATION.value:
                for request in self.warmup_requests():
                    self.run([request])
        finally:
            self._warming_up = False

        self.logger.info(f"Device {self.device_id}: Model warmup completed")

        return True

    def warmup_requests(self) -> list:
        """A generations-API runner's warmup requests, one per output size it
        serves that the pipeline does not warm up itself."""
        raise NotImplementedError

    def _build_warmup_video_request(self) -> VideoGenerateRequest:
        """
        Build the throwaway request used to trigger compile/trace on warmup.
        """
        return VideoGenerateRequest.model_construct(
            prompt="Sunrise on a beach",
            negative_prompt="",
            num_inference_steps=2,
        )

    @log_execution_time(
        f"{dit_runner_log_map[get_settings().model_runner]} inference",
        TelemetryEvent.MODEL_INFERENCE,
        os.environ.get("TT_VISIBLE_DEVICES"),
    )
    def run(self, requests: list[ImageGenerateRequest]):
        self.logger.debug(f"Device {self.device_id}: Running inference")
        request = requests[0]
        # run_single_prompt is single-prompt by construction, hence batch=1.
        recorder = (
            None
            if self._warming_up
            else ImageStageRecorder(
                model_type=self.settings.model_runner,
                device_id=self.device_id,
                sampler=sampler_name(self.pipeline),
                batch=1,
            )
        )
        image = self.pipeline.run_single_prompt(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            num_inference_steps=request.num_inference_steps,
            seed=int(request.seed or 0),
            on_event=recorder,
        )
        if recorder is not None:
            recorder.flush(image)
        self.logger.debug(f"Device {self.device_id}: Inference completed")
        return image

    def _video_stage_recorder(self, resolution=None):
        """Denoise + VAE-decode recorder for one video generation, or None during warmup.

        Callers must ``flush`` in a ``finally`` so a generation that dies inside
        the decode still reports the denoise loop that closed. ``flush`` only
        exports spans that actually closed.

        Only the tt_dit pipelines that emit a ``vae`` section can feed this: the
        Wan2.2 family (the I2V variants inherit ``WanPipeline.__call__``) and
        Mochi. The Prodia distills, LTX and MiniMax-H3 accept no ``on_event``,
        so their run sites must not pass one -- it would be a TypeError, not a
        silently ignored kwarg.
        """
        if self._warming_up:
            return None
        return VideoStageRecorder(
            model_type=self.settings.model_runner,
            device_id=self.device_id,
            resolution=_resolution_label(resolution),
        )


class TTSD35Runner(TTDiTRunner):
    def __init__(self, device_id: str):
        super().__init__(device_id)

    def create_pipeline(self):
        try:
            return StableDiffusion3Pipeline.create_pipeline(
                mesh_device=self.ttnn_device,
                checkpoint_name=SupportedModels.STABLE_DIFFUSION_3_5_LARGE.value,
            )
        except Exception as e:
            log_exception_chain(
                self.logger,
                self.device_id,
                "SD3.5 pipeline creation failed",
                e,
            )
            raise

    def get_pipeline_device_params(self):
        return {"l1_small_size": 32768, "trace_region_size": 25000000}


# Runner for Flux.1 dev and schnell. Model weights from settings.model_weights_path determine the exact model variant.
class TTFlux1Runner(TTDiTRunner):
    def __init__(self, device_id: str):
        super().__init__(device_id)

    def create_pipeline(self):
        try:
            return Flux1Pipeline.create_pipeline(
                checkpoint_name=self.settings.model_weights_path,
                mesh_device=self.ttnn_device,
            )
        except Exception as e:
            log_exception_chain(
                self.logger,
                self.device_id,
                "Flux1 pipeline creation failed",
                e,
            )
            raise

    def get_pipeline_device_params(self):
        return {
            "l1_small_size": 32768,
            "trace_region_size": self.settings.trace_region_size,
        }


# FLUX.1-Kontext-dev: instruction-based image editing (reference image + prompt).
# Shares the FLUX transformer/VAE/encoders with TTFlux1Runner but takes an input
# image, so run() is overridden to feed it into the pipeline. No mask is used
# (unlike SDXL edit/inpainting) — requests arrive as ImageToImageRequest.
class TTFluxKontextRunner(TTDiTRunner):
    _KONTEXT_GUIDANCE_SCALE = 3.5  # BFL-recommended default for Kontext-dev

    def __init__(self, device_id: str):
        super().__init__(device_id)
        self.image_manager = ImageManager("img")

    @staticmethod
    def _active_lora():
        """Read the active LoRA (path, scale) from the shared state file, if any.
        Written by the /v1/lora/apply endpoint; read here so a worker restart
        (deep_reset) rebuilds the pipeline with the LoRA fused in."""
        import json
        import os

        state = os.path.join(os.environ.get("LORA_DIR", "/loras"), "active_lora.json")
        try:
            if os.path.isfile(state):
                d = json.load(open(state))
                p = d.get("path")
                if p and os.path.isfile(p):
                    return p, float(d.get("scale", 1.0))
        except Exception:
            pass
        return None, 1.0

    def create_pipeline(self):
        if Flux1KontextPipeline is None:
            raise ImportError(
                "Flux1-Kontext requires models.tt_dit.pipelines.flux1."
                "pipeline_flux1_kontext, which this tt-metal build does not "
                "provide. Use a tt-metal revision that ships the Kontext "
                "pipeline to run this model."
            )
        try:
            lora_path, lora_scale = self._active_lora()
            if lora_path:
                self.logger.info(
                    f"Device {self.device_id}: building with LoRA {lora_path} (scale={lora_scale})"
                )
            return Flux1KontextPipeline.create_pipeline(
                checkpoint_name=self.settings.model_weights_path,
                mesh_device=self.ttnn_device,
                lora_path=lora_path,
                lora_scale=lora_scale,
            )
        except Exception as e:
            log_exception_chain(
                self.logger,
                self.device_id,
                "Flux1-Kontext pipeline creation failed",
                e,
            )
            raise

    def get_pipeline_device_params(self):
        return {
            "l1_small_size": 32768,
            "trace_region_size": self.settings.trace_region_size,
        }

    def _decode_image(self, image_b64: str, width: int, height: int) -> Image.Image:
        # Reuse the shared decoder: it strips an optional data-URL prefix AND
        # restores base64 padding that HTTP/JSON transport may have trimmed
        # (a bare b64decode raises "Invalid base64-encoded string" on those),
        # then converts to RGB and resizes.
        return self.image_manager.base64_to_pil_image(
            image_b64, target_size=(width, height), target_mode="RGB"
        )

    def run(self, requests: list[ImageGenerateRequest]):
        request = requests[0]
        # Per-request resolution. The request model enforces both-or-neither, so
        # never mix one request axis with one pipeline default — that would skew
        # the aspect ratio. The pipeline snaps to the nearest Kontext bucket.
        req_width = getattr(request, "width", None)
        req_height = getattr(request, "height", None)
        if req_width and req_height:
            width, height = req_width, req_height
        else:
            width = getattr(self.pipeline, "_width", None) or 1024
            height = getattr(self.pipeline, "_height", None) or 1024

        # Edit mode = a reference image is supplied; otherwise text-to-image.
        image_b64 = getattr(request, "image", None)
        image = self._decode_image(image_b64, width, height) if image_b64 else None
        mode = "edit" if image is not None else "generate"

        # NOTE: JP->EN translation (when translate=True) is applied in the API
        # layer (open_ai_api/image.py) before the request reaches the worker, so
        # request.prompt is already English here.
        prompt = request.prompt

        self.logger.info(
            f"Device {self.device_id}: Kontext {mode} inference "
            f"({width}x{height}, {request.num_inference_steps} steps)"
        )
        images = self.pipeline(
            image=image,
            width=width,
            height=height,
            prompts=[prompt],
            num_inference_steps=request.num_inference_steps,
            guidance_scale=self._KONTEXT_GUIDANCE_SCALE,  # Kontext default (ignore SDXL 5.0 default)
            seed=int(request.seed or 0),
            # Siblings trace for throughput; the Kontext path is validated untraced,
            # so start conservative.
            traced=False,
        )
        self.logger.debug(f"Device {self.device_id}: Kontext inference completed")
        return images


class TTMotifImage6BPreviewRunner(TTDiTRunner):
    def __init__(self, device_id: str):
        super().__init__(device_id)

    def create_pipeline(self):
        try:
            return MotifPipeline.create_pipeline(
                mesh_device=self.ttnn_device,
                checkpoint_name=SupportedModels.MOTIF_IMAGE_6B_PREVIEW.value,
            )
        except Exception as e:
            log_exception_chain(
                self.logger,
                self.device_id,
                "Motif pipeline creation failed",
                e,
            )
            raise

    def get_pipeline_device_params(self):
        return {"l1_small_size": 32768, "trace_region_size": 31000000}


# Runner for Qwen-Image and Qwen-Image-2512. Model weights from settings.model_weights_path determine the exact model variant.
class TTQwenImageRunner(TTDiTRunner):
    def __init__(self, device_id: str):
        super().__init__(device_id)

    def create_pipeline(self):
        try:
            return QwenImagePipeline.create_pipeline(
                mesh_device=self.ttnn_device,
                checkpoint_name=self.settings.model_weights_path,
            )
        except Exception as e:
            log_exception_chain(
                self.logger,
                self.device_id,
                "Qwen-Image pipeline creation failed",
                e,
            )
            raise

    def get_pipeline_device_params(self):
        return {"trace_region_size": 47000000}


class TTMochi1Runner(TTDiTRunner):
    def __init__(self, device_id: str):
        super().__init__(device_id)

    def create_pipeline(self):
        if MochiPipeline is None:
            raise ImportError(
                "Mochi-1 requires models.tt_dit.pipelines.mochi.pipeline_mochi, "
                "which failed to import in this image -- typically a diffusers / "
                "huggingface_hub version mismatch, since it is the only tt_dit "
                "pipeline that imports diffusers.pipelines."
            )
        try:
            return MochiPipeline.create_pipeline(
                mesh_device=self.ttnn_device,
                checkpoint_name=SupportedModels.MOCHI_1.value,
            )
        except Exception as e:
            log_exception_chain(
                self.logger,
                self.device_id,
                "Mochi pipeline creation failed",
                e,
            )
            raise

    @log_execution_time(
        f"{dit_runner_log_map[get_settings().model_runner]} inference",
        TelemetryEvent.MODEL_INFERENCE,
        os.environ.get("TT_VISIBLE_DEVICES"),
    )
    def run(self, requests: list[VideoGenerateRequest]):
        self.logger.debug(f"Device {self.device_id}: Running inference")
        request = requests[0]
        # MochiPipeline.__call__ takes prompts/negative_prompts lists since the
        # tt_dit pipeline refactor; num_frames/height/width/output_type moved to
        # MochiPipelineConfig defaults (168 frames, 480x848).
        recorder = self._video_stage_recorder()
        frames = None
        # One try over the call and the frame stack, flushing in the finally:
        # a generation that dies in the decode still reports its denoise loop,
        # and one that dies converting still reports the decode. Flushed after
        # the conversion because the stacked array is the shape the probe reads
        # best, but the probe reads the raw PIL list too.
        try:
            frames = self.pipeline(
                prompts=[request.prompt],
                negative_prompts=[request.negative_prompt or ""],
                num_inference_steps=request.num_inference_steps,
                guidance_scale=3.5,
                seed=int(request.seed or 0),
                on_event=recorder,
            )
            # The pipeline returns PIL frames (or a tensor); the video exporter
            # needs a (batch, frames, H, W, C) uint8 array.
            if hasattr(frames, "cpu"):
                frames = frames.cpu().numpy()
            elif isinstance(frames, list):
                frames = np.stack(
                    [np.stack([np.asarray(f) for f in video]) for video in frames]
                )
        finally:
            if recorder is not None:
                recorder.flush(frames)
        self.logger.debug(f"Device {self.device_id}: Inference completed")
        return frames

    def get_pipeline_device_params(self):
        return {}


WAN22_BH_RING_MESH_SHAPES = frozenset({(1, 4)})

WAN22_GALAXY_BH_TRACE_REGION_BYTES = 125_000_000
WAN22_GALAXY_ROUTER_MAX_PAYLOAD_BYTES = 8192

# The LightX2V 4-step distill, with the fast-VAE-encode + on-device conditioning
# optimizations enabled, captures a larger trace than the shared 125MB default
# (the fully-optimized 4x32 traced run needs ~200MB; 125MB hits the TT_FATAL
# `trace_buffers_size <= trace_region_size` during warmup). Distill-only so the
# other Wan2.2 runners keep the shared default.
WAN22_DISTILL_BH_TRACE_REGION_BYTES = 200_000_000

# Fast-image-encode optimizations for the LightX2V distill pipeline. Enabling all
# three takes the traced 4x32 pipeline from ~6-7s to ~4s with no quality loss
# (validated via per-frame PCC + visual checks against the full-encode baseline):
#   - WAN_DISTILL_FAST_VAE_ENCODER: rebuild the VAE encoder at the real resolution
#     so it keys the swept conv3d blockings (encoder compute 1.44s -> 0.21s).
#   - WAN_DISTILL_ENCODER_T_OUT_1: cap conv3d T_out_block at 1, which removes the
#     temporal-blocking "duplicate subject" artifact the swept encoder otherwise
#     introduces in the 4-step distill. MUST accompany FAST_VAE_ENCODER.
#   - WAN_DISTILL_ONDEVICE_COND: assemble the (mostly-zero) conditioning video on
#     device instead of transferring it from host (prepare_latents 2.99s -> 0.38s).
# Set via setdefault so a deployment can still pin any flag to "0" to disable.
WAN_DISTILL_FAST_ENCODE_FLAGS = {
    "WAN_DISTILL_FAST_VAE_ENCODER": "1",
    "WAN_DISTILL_ENCODER_T_OUT_1": "1",
    "WAN_DISTILL_ONDEVICE_COND": "1",
}

# AniSora V3.2 reuses the same fast-image-encode optimizations (via the shared
# FastImageEncodeMixin) behind AniSora-scoped flags. All three enabled takes the
# traced 8-step 4x32 pipeline image-encode from ~7.5s to ~0.35s (total ~16s ->
# ~9.3s) with quality matching the full-encode baseline. ENCODER_T_OUT_1 MUST
# accompany FAST_VAE_ENCODER to avoid the temporal-blocking artifact.
WAN_ANISORA_FAST_ENCODE_FLAGS = {
    "WAN_ANISORA_FAST_VAE_ENCODER": "1",
    "WAN_ANISORA_ENCODER_T_OUT_1": "1",
    "WAN_ANISORA_ONDEVICE_COND": "1",
}

# AniSora runs real CFG (guidance 3.5 on both experts) and its fully-optimized
# 8-step trace needs the same ~200MB region as the distill (the shared 125MB
# default OOMs during warmup).
WAN22_ANISORA_BH_TRACE_REGION_BYTES = 200_000_000
WAN22_ANISORA_GUIDANCE_SCALE = 3.5
# AniSora / Lightning / Distill step counts live in config.constants
# (WAN22_*_NUM_STEPS) so telemetry can use the same values.

WAN22_LIGHTNING_BOUNDARY_RATIO = 0.875
WAN22_LIGHTNING_FLOW_SHIFT = 5.0


def _wan22_needs_ring_fabric(mesh_shape: tuple) -> bool:
    """Return True when Wan2.2 must advertise FABRIC_1D_RING for ``mesh_shape``."""
    if is_large_mesh(mesh_shape):
        return True
    return is_blackhole() and tuple(mesh_shape) in WAN22_BH_RING_MESH_SHAPES


def _wan22_galaxy_router_config():
    """Build the FabricRouterConfig used by Galaxy-class BH meshes."""
    config = ttnn.FabricRouterConfig()
    config.max_packet_payload_size_bytes = WAN22_GALAXY_ROUTER_MAX_PAYLOAD_BYTES
    return config


def _wan22_dit_device_params(mesh_shape: tuple) -> dict:
    """Resolve fabric / trace-region defaults shared by Wan2.2 T2V and I2V runners."""
    fabric_config = (
        ttnn.FabricConfig.FABRIC_1D_RING
        if _wan22_needs_ring_fabric(mesh_shape)
        else ttnn.FabricConfig.FABRIC_1D
    )
    device_params: dict = {"fabric_config": fabric_config}

    if is_blackhole():
        device_params["reliability_mode"] = ttnn.FabricReliabilityMode.RELAXED_INIT

    if is_large_mesh(mesh_shape) and is_blackhole():
        device_params["trace_region_size"] = WAN22_GALAXY_BH_TRACE_REGION_BYTES
        device_params["fabric_router_config"] = _wan22_galaxy_router_config()

    return device_params


def _resolution_label(resolution=None):
    """``WxH`` for a runner's configured output size, or None if it has none.

    Only a fallback: the recorder prefers the shape of the frames the VAE
    actually produced.
    """
    if resolution is None:
        return None
    label = format_resolution(
        getattr(resolution, "width", None), getattr(resolution, "height", None)
    )
    return None if label == UNKNOWN else label


def _wan22_pipeline_args(
    request,
    resolution=None,
    image_prompt=None,
    on_event=None,
):
    """Build the kwargs dict shared by Wan2.2 T2V and I2V ``__call__`` sites."""
    seed = int(request.seed) if request.seed is not None else 0
    pipeline_args = {
        "prompts": [request.prompt],
        "num_inference_steps": request.num_inference_steps,
        "guidance_scale": 4.0,
        "guidance_scale_2": 3.0,
        "seed": seed,
        "traced": True,
    }
    if image_prompt is not None:
        pipeline_args["image_prompt"] = image_prompt
    if bool(request.negative_prompt):
        pipeline_args["negative_prompts"] = [request.negative_prompt]
    if on_event is not None:
        pipeline_args["on_event"] = on_event
    return pipeline_args


class TTWan22Runner(TTDiTRunner):
    def __init__(self, device_id: str):
        super().__init__(device_id)
        self.resolution = wan22_target_resolution(self.settings.device_mesh_shape)

    def create_pipeline(self):
        try:
            return WanPipeline.create_pipeline(
                mesh_device=self.ttnn_device,
                checkpoint_name=self.settings.model_weights_path,
                height=self.resolution.height,
                width=self.resolution.width,
                num_frames=WAN22_NUM_FRAMES,
            )
        except Exception as e:
            log_exception_chain(
                self.logger,
                self.device_id,
                "Wan pipeline creation failed",
                e,
            )
            raise

    def load_weights(self):
        return False

    @log_execution_time(
        f"{dit_runner_log_map[get_settings().model_runner]} inference",
        TelemetryEvent.MODEL_INFERENCE,
        os.environ.get("TT_VISIBLE_DEVICES"),
    )
    def run(self, requests: list[VideoGenerateRequest]):
        self.logger.debug(f"Device {self.device_id}: Running inference")
        recorder = self._video_stage_recorder(self.resolution)
        frames = None
        try:
            frames = self.pipeline(
                **_wan22_pipeline_args(requests[0], self.resolution, on_event=recorder)
            )
        finally:
            if recorder is not None:
                recorder.flush(frames)
        self.logger.debug(f"Device {self.device_id}: Inference completed")
        return frames

    def get_pipeline_device_params(self):
        return _wan22_dit_device_params(self.settings.device_mesh_shape)


def _prodia_wan_device_params(device_mesh_shape) -> dict:
    """Shared device params for Prodia Wan T2V/I2V distilled runners.

    The 4x8 LoudBox trace binary needs ~30.6MB; the default 30MB region
    rejects it and warmup OOMs. Both 4x8 (32 chips) and 4x32 (128 chips)
    Blackhole meshes get the bumped trace region.
    """
    device_params = {"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING}
    mesh_size = device_mesh_shape[0] * device_mesh_shape[1]
    if mesh_size >= 32 and is_blackhole():
        device_params["trace_region_size"] = 150_000_000
        config = ttnn.FabricRouterConfig()
        config.max_packet_payload_size_bytes = 8192
        device_params["fabric_router_config"] = config
    return device_params


class TTWan22T2VProdiaRunner(TTDiTRunner):
    """Wan2.2 T2V runner using the Prodia distilled pipeline (no image prompt)."""

    def __init__(self, device_id: str):
        super().__init__(device_id)
        # Export MP4 inside the device worker by default to avoid pickling the
        # raw frame array (~226MB at 720p×81 frames) over IPC.
        self.export_in_runner = True

    def load_weights(self):
        return False

    def get_pipeline_device_params(self):
        return _prodia_wan_device_params(self.settings.device_mesh_shape)

    def create_pipeline(self):
        try:
            from pipelines.pipeline import create_pipeline

            resolution = wan22_target_resolution(self.settings.device_mesh_shape)
            return create_pipeline(
                self.ttnn_device,
                weights_dir=self.settings.model_weights_path,
                height=resolution.height,
                width=resolution.width,
                num_frames=WAN22_NUM_FRAMES,
            )
        except Exception as e:
            log_exception_chain(
                self.logger,
                self.device_id,
                "Prodia T2V pipeline creation failed",
                e,
            )
            raise

    @log_execution_time(
        f"{dit_runner_log_map[get_settings().model_runner]} inference",
        TelemetryEvent.MODEL_INFERENCE,
        os.environ.get("TT_VISIBLE_DEVICES"),
    )
    def run(self, requests: list[VideoGenerateRequest]):
        self.logger.debug(f"Device {self.device_id}: Running inference")
        request = requests[0]
        resolution = wan22_target_resolution(self.settings.device_mesh_shape)
        frames = self.pipeline(
            prompt=request.prompt,
            height=resolution.height,
            width=resolution.width,
            num_frames=WAN22_NUM_FRAMES,
            seed=int(request.seed or 0),
            traced=True,
        )
        self.logger.debug(f"Device {self.device_id}: Inference completed")
        if self.export_in_runner:
            from utils.video_manager import VideoManager

            return [VideoManager().export_to_mp4(frames)]
        return frames


class TTWan22I2VProdiaRunner(TTDiTRunner):
    """Wan2.2 I2V runner using the Prodia distilled pipeline.
    Single-image conditioning only — when the broadcast carries
    ``image_prompts`` with multiple entries, the prompt with the lowest
    ``frame_pos`` is selected and the rest are dropped (the distilled pipeline
    does not accept multi-frame conditioning).
    """

    def __init__(self, device_id: str):
        super().__init__(device_id)
        self.image_manager = ImageManager("img")
        # Export MP4 inside the device worker by default to avoid pickling the
        # raw frame array (~226MB at 720p×81 frames) over IPC.
        self.export_in_runner = True

    def _build_warmup_video_request(self) -> VideoI2VGenerateRequest:
        """Synthetic 64x64 PIL warmup — same approach as TTWan22I2VRunner.

        The Prodia pipeline resizes to (height, width) before VAE encoding,
        so the input resolution is irrelevant; a small black frame exercises
        the same kernels as a real photo without paying the JPEG encode cost.
        """
        dummy = Image.new("RGB", (64, 64), color=0)
        buf = io.BytesIO()
        dummy.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return VideoI2VGenerateRequest.model_construct(
            prompt="Sunrise on a beach",
            negative_prompt="",
            num_inference_steps=2,
            image_prompts=[ImagePromptEntry(image=b64, frame_pos=0)],
        )

    def load_weights(self):
        return False

    def get_pipeline_device_params(self):
        return _prodia_wan_device_params(self.settings.device_mesh_shape)

    def create_pipeline(self):
        try:
            from pipelines.pipeline_i2v import (
                create_i2v_pipeline,
            )

            resolution = wan22_target_resolution(self.settings.device_mesh_shape)
            return create_i2v_pipeline(
                self.ttnn_device,
                weights_dir=self.settings.model_weights_path,
                height=resolution.height,
                width=resolution.width,
                num_frames=WAN22_NUM_FRAMES,
            )
        except Exception as e:
            log_exception_chain(
                self.logger,
                self.device_id,
                "Prodia I2V pipeline creation failed",
                e,
            )
            raise

    def _build_image_prompt(
        self, request: VideoI2VGenerateRequest, target_size: tuple[int, int]
    ) -> list:
        """Decode ``image_prompts`` into the (PIL, frame_pos) tuple list the
        Prodia pipeline expects for multi-frame conditioning.
        """
        return [
            (
                self.image_manager.base64_to_pil_image(
                    entry.image, target_size=target_size, target_mode="RGB"
                ),
                entry.frame_pos,
            )
            for entry in request.image_prompts
        ]

    @log_execution_time(
        f"{dit_runner_log_map[get_settings().model_runner]} inference",
        TelemetryEvent.MODEL_INFERENCE,
        os.environ.get("TT_VISIBLE_DEVICES"),
    )
    def run(self, requests: list[VideoI2VGenerateRequest]):
        self.logger.debug(f"Device {self.device_id}: Running inference")
        request = requests[0]
        resolution = wan22_target_resolution(self.settings.device_mesh_shape)
        image_prompt = self._build_image_prompt(
            request, target_size=(resolution.width, resolution.height)
        )
        frames = self.pipeline(
            prompt=request.prompt,
            image=image_prompt,
            height=resolution.height,
            width=resolution.width,
            num_frames=WAN22_NUM_FRAMES,
            seed=int(request.seed or 0),
            traced=True,
        )
        self.logger.debug(f"Device {self.device_id}: Inference completed")
        if self.export_in_runner:
            from utils.video_manager import VideoManager

            return [VideoManager().export_to_mp4(frames)]
        return frames


class TTWan22I2VRunner(TTDiTRunner):
    """
    Wan2.2 image-to-video runner.
    """

    def __init__(self, device_id: str):
        super().__init__(device_id)
        self.resolution = wan22_target_resolution(self.settings.device_mesh_shape)
        self.image_manager = ImageManager()

    def create_pipeline(self):
        try:
            # WAN22_I2V_DBCACHE=0: build without the pipeline's default DBCache,
            # whose residual buffers do not fit the DRAM of a T3K (the C++ server's
            # adapter reads the same variable). Unset keeps the pipeline default.
            cache_kwargs = (
                {"config_overrides": {"cache_config": None}}
                if os.environ.get("WAN22_I2V_DBCACHE") == "0"
                else {}
            )
            return WanPipelineI2V.create_pipeline(
                mesh_device=self.ttnn_device,
                height=self.resolution.height,
                width=self.resolution.width,
                num_frames=WAN22_NUM_FRAMES,
                **cache_kwargs,
            )
        except Exception as e:
            log_exception_chain(
                self.logger,
                self.device_id,
                "Wan I2V pipeline creation failed",
                e,
            )
            raise

    def load_weights(self):
        return False

    def _build_image_prompt(self, request: VideoI2VGenerateRequest) -> list:
        """Decode base64 images into ``List[ImagePrompt]`` for the pipeline."""
        return [
            ImagePrompt(
                image=self.image_manager.base64_to_pil_image(entry.image),
                frame_pos=entry.frame_pos,
            )
            for entry in request.image_prompts
        ]

    @log_execution_time(
        f"{dit_runner_log_map[get_settings().model_runner]} inference",
        TelemetryEvent.MODEL_INFERENCE,
        os.environ.get("TT_VISIBLE_DEVICES"),
    )
    def run(self, requests: list[VideoI2VGenerateRequest]):
        self.logger.debug(f"Device {self.device_id}: Running inference")
        request = requests[0]
        recorder = self._video_stage_recorder(self.resolution)
        pipeline_args = _wan22_pipeline_args(
            request,
            self.resolution,
            image_prompt=self._build_image_prompt(request),
            on_event=recorder,
        )
        frames = None
        try:
            frames = self.pipeline(**pipeline_args)
        finally:
            if recorder is not None:
                recorder.flush(frames)
        self.logger.debug(f"Device {self.device_id}: Inference completed")
        return frames

    def get_pipeline_device_params(self):
        return _wan22_dit_device_params(self.settings.device_mesh_shape)

    def _build_warmup_video_request(self) -> VideoI2VGenerateRequest:
        """Warmup request with a synthetic 64x64 PIL so the VAE encoder has
        input to process.

        The I2V pipeline resizes the image to the target (height, width)
        before VAE encoding, so the input resolution is irrelevant — a
        small black frame exercises the same kernels as a real photo.
        """
        dummy = Image.new("RGB", (64, 64), color=0)
        buf = io.BytesIO()
        dummy.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        return VideoI2VGenerateRequest.model_construct(
            prompt="Sunrise on a beach",
            negative_prompt="",
            num_inference_steps=2,
            image_prompts=[ImagePromptEntry(image=b64, frame_pos=0)],
        )


# ---------------------------------------------------------------------------
# Wan2.2 I2V experimental variants: AniSora, Distill (LightX2V), LoRA
# ---------------------------------------------------------------------------


def _wan22_i2v_warmup_request(prompt: str = "Sunrise on a beach"):
    """Shared warmup request builder for I2V experimental runners."""
    dummy = Image.new("RGB", (64, 64), color=0)
    buf = io.BytesIO()
    dummy.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return VideoI2VGenerateRequest.model_construct(
        prompt=prompt,
        negative_prompt="",
        num_inference_steps=2,
        image_prompts=[ImagePromptEntry(image=b64, frame_pos=0)],
    )


class _WanFineTuneRunner(TTDiTRunner):
    """Build the Blackhole Galaxy preset once and select the size per request."""

    def _multi_size(self):
        return is_blackhole() and tuple(self.settings.device_mesh_shape) == (4, 8)

    def _shape_options(self):
        if self._multi_size():
            # A fixed size at construction disables the other spatial buckets.
            return {}
        return {"height": self.resolution.height, "width": self.resolution.width}

    def _output_size(self, request):
        if not self._multi_size():
            return self.resolution
        if request.width is None and request.height is None:
            return self.resolution
        if (request.width, request.height) not in self.pipeline.resolutions:
            raise ValueError(f"Unsupported Wan I2V size {request.width}x{request.height}")
        return Resolution(width=request.width, height=request.height)

    def _device_params(self, per_bucket=None):
        mesh = self.settings.device_mesh_shape
        params = _wan22_dit_device_params(mesh)
        if "trace_region_size" in params:
            size = per_bucket or params["trace_region_size"]
            if self._multi_size():
                from models.tt_dit.pipelines.wan.policy import served_resolutions

                size *= len({w * h for w, h in served_resolutions(mesh)})
            params["trace_region_size"] = size
        return params


class TTWan22I2VAniSoraRunner(_WanFineTuneRunner):
    """Wan2.2 I2V with AniSora V3.2 anime fine-tune weights."""

    def __init__(self, device_id: str):
        super().__init__(device_id)
        self.resolution = wan22_target_resolution(self.settings.device_mesh_shape)
        self.image_manager = ImageManager()

    def create_pipeline(self):
        try:
            from models.tt_dit.experimental.pipelines.pipeline_anisora import (
                AniSoraPipeline,
            )

            # Enable the fast-image-encode path before the pipeline reads these
            # flags at build time. setdefault keeps any deployment-provided value.
            for flag, value in WAN_ANISORA_FAST_ENCODE_FLAGS.items():
                os.environ.setdefault(flag, value)
            self.logger.info(
                "AniSora fast-encode flags: "
                + ", ".join(
                    f"{flag}={os.environ.get(flag)}"
                    for flag in WAN_ANISORA_FAST_ENCODE_FLAGS
                )
            )

            return AniSoraPipeline.create_pipeline(
                mesh_device=self.ttnn_device,
                **self._shape_options(),
                num_frames=WAN22_NUM_FRAMES,
            )
        except Exception as e:
            log_exception_chain(
                self.logger, self.device_id, "AniSora I2V pipeline creation failed", e
            )
            raise

    def load_weights(self):
        return False

    def _build_image_prompt(self, request: VideoI2VGenerateRequest) -> list:
        return [
            ImagePrompt(
                image=self.image_manager.base64_to_pil_image(entry.image),
                frame_pos=entry.frame_pos,
            )
            for entry in request.image_prompts
        ]

    @log_execution_time(
        f"{dit_runner_log_map.get(get_settings().model_runner, 'AniSora')} inference",
        TelemetryEvent.MODEL_INFERENCE,
        os.environ.get("TT_VISIBLE_DEVICES"),
    )
    def run(self, requests: list[VideoI2VGenerateRequest]):
        self.logger.debug(f"Device {self.device_id}: Running AniSora inference")
        request = requests[0]
        size = self._output_size(request)
        recorder = self._video_stage_recorder(size)
        pipeline_args = _wan22_pipeline_args(
            request,
            size,
            image_prompt=self._build_image_prompt(request),
            on_event=recorder,
        )
        # AniSora-specific: force 8 steps (ignore the client's num_inference_steps,
        # same as the distill forces 4) and use the model's real CFG (3.5 on both
        # experts) rather than the shared 4.0/3.0 default.
        pipeline_args["num_inference_steps"] = WAN22_ANISORA_NUM_STEPS
        pipeline_args["guidance_scale"] = WAN22_ANISORA_GUIDANCE_SCALE
        pipeline_args["guidance_scale_2"] = WAN22_ANISORA_GUIDANCE_SCALE
        if self._multi_size():
            pipeline_args.update(width=size.width, height=size.height)
        frames = None
        try:
            frames = self.pipeline(**pipeline_args)
        finally:
            if recorder is not None:
                recorder.flush(frames)
        self.logger.debug(f"Device {self.device_id}: AniSora inference completed")
        return frames

    def get_pipeline_device_params(self):
        # Start from the shared Wan2.2 fabric/trace defaults, then bump the trace
        # region for AniSora's fully-optimized 8-step trace (see constant above).
        return self._device_params(WAN22_ANISORA_BH_TRACE_REGION_BYTES)

    def _build_warmup_video_request(self) -> VideoI2VGenerateRequest:
        return _wan22_i2v_warmup_request("An anime girl smiling, soft lighting")


class TTWan22I2VDistillRunner(_WanFineTuneRunner):
    """Wan2.2 I2V with LightX2V 4-step distilled weights.

    Distill bakes in classifier-free guidance, so ``guidance_scale`` is forced
    to 1.0 and ``num_inference_steps`` defaults to 4.
    """

    def __init__(self, device_id: str):
        super().__init__(device_id)
        self.resolution = wan22_target_resolution(self.settings.device_mesh_shape)
        self.image_manager = ImageManager()

    def create_pipeline(self):
        try:
            from models.tt_dit.experimental.pipelines.pipeline_wan_distill import (
                WanDistillPipelineI2V,
            )

            # Enable the fast-image-encode path before the pipeline reads these
            # flags at build time. setdefault keeps any deployment-provided value.
            for flag, value in WAN_DISTILL_FAST_ENCODE_FLAGS.items():
                os.environ.setdefault(flag, value)
            self.logger.info(
                "Distill fast-encode flags: "
                + ", ".join(
                    f"{flag}={os.environ.get(flag)}"
                    for flag in WAN_DISTILL_FAST_ENCODE_FLAGS
                )
            )

            return WanDistillPipelineI2V.create_pipeline(
                mesh_device=self.ttnn_device,
                **self._shape_options(),
                num_frames=WAN22_NUM_FRAMES,
            )
        except Exception as e:
            log_exception_chain(
                self.logger, self.device_id, "Distill I2V pipeline creation failed", e
            )
            raise

    def load_weights(self):
        return False

    def _build_image_prompt(self, request: VideoI2VGenerateRequest) -> list:
        return [
            ImagePrompt(
                image=self.image_manager.base64_to_pil_image(entry.image),
                frame_pos=entry.frame_pos,
            )
            for entry in request.image_prompts
        ]

    @log_execution_time(
        f"{dit_runner_log_map.get(get_settings().model_runner, 'Distill')} inference",
        TelemetryEvent.MODEL_INFERENCE,
        os.environ.get("TT_VISIBLE_DEVICES"),
    )
    def run(self, requests: list[VideoI2VGenerateRequest]):
        self.logger.debug(f"Device {self.device_id}: Running Distill inference")
        request = requests[0]
        seed = int(request.seed) if request.seed is not None else 0
        pipeline_args = {
            "prompts": [request.prompt],
            "num_inference_steps": WAN22_DISTILL_NUM_STEPS,
            "guidance_scale": 1.0,
            "guidance_scale_2": 1.0,
            "seed": seed,
            "traced": True,
            "image_prompt": self._build_image_prompt(request),
        }
        size = self._output_size(request)
        recorder = self._video_stage_recorder(size)
        if recorder is not None:
            pipeline_args["on_event"] = recorder
        if self._multi_size():
            pipeline_args.update(width=size.width, height=size.height)
        frames = None
        try:
            frames = self.pipeline(**pipeline_args)
        finally:
            if recorder is not None:
                recorder.flush(frames)
        self.logger.debug(f"Device {self.device_id}: Distill inference completed")
        return frames

    def get_pipeline_device_params(self):
        # Start from the shared Wan2.2 fabric/trace defaults, then bump the trace
        # region for the distill's fully-optimized trace (see constant above).
        return self._device_params(WAN22_DISTILL_BH_TRACE_REGION_BYTES)

    def _build_warmup_video_request(self) -> VideoI2VGenerateRequest:
        return _wan22_i2v_warmup_request()


class TTWan22I2VLoRARunner(_WanFineTuneRunner):
    """Wan2.2 I2V with LoRA adapter fusion (camera control, style, etc.).

    LoRA weights are resolved from ``LORA_HIGH_PATH`` / ``LORA_LOW_PATH``
    environment variables by the pipeline's ``__init__``.
    """

    def __init__(self, device_id: str):
        super().__init__(device_id)
        self.resolution = wan22_target_resolution(self.settings.device_mesh_shape)
        self.image_manager = ImageManager()

    def create_pipeline(self):
        try:
            from models.tt_dit.experimental.pipelines.pipeline_wan_lora import (
                WanPipelineI2VLora,
            )

            lora_high = os.environ.get("LORA_HIGH_PATH")
            lora_low = os.environ.get("LORA_LOW_PATH")
            repo = os.environ.get("LORA_DOWNLOAD_REPO")
            if repo:
                lora_high = lora_high or hf_hub_download(
                    repo_id=repo, filename=os.environ["LORA_DOWNLOAD_HIGH"]
                )
                lora_low = lora_low or hf_hub_download(
                    repo_id=repo, filename=os.environ["LORA_DOWNLOAD_LOW"]
                )

            # create_pipeline can't forward LoRA stacks, so build the config and
            # construct directly.
            config = WanPipelineI2VLora.default_config(
                mesh_device=self.ttnn_device,
                **self._shape_options(),
                num_frames=WAN22_NUM_FRAMES,
            )
            return WanPipelineI2VLora(
                device=self.ttnn_device,
                config=config,
                lora_high=lora_high,
                lora_low=lora_low,
            )
        except Exception as e:
            log_exception_chain(
                self.logger, self.device_id, "LoRA I2V pipeline creation failed", e
            )
            raise

    def load_weights(self):
        return False

    def _build_image_prompt(self, request: VideoI2VGenerateRequest) -> list:
        return [
            ImagePrompt(
                image=self.image_manager.base64_to_pil_image(entry.image),
                frame_pos=entry.frame_pos,
            )
            for entry in request.image_prompts
        ]

    @log_execution_time(
        f"{dit_runner_log_map.get(get_settings().model_runner, 'LoRA')} inference",
        TelemetryEvent.MODEL_INFERENCE,
        os.environ.get("TT_VISIBLE_DEVICES"),
    )
    def run(self, requests: list[VideoI2VGenerateRequest]):
        self.logger.debug(f"Device {self.device_id}: Running LoRA inference")
        request = requests[0]
        size = self._output_size(request)
        recorder = self._video_stage_recorder(size)
        pipeline_args = _wan22_pipeline_args(
            request,
            size,
            image_prompt=self._build_image_prompt(request),
            on_event=recorder,
        )
        if self._multi_size():
            pipeline_args.update(width=size.width, height=size.height)
        frames = None
        try:
            frames = self.pipeline(**pipeline_args)
        finally:
            if recorder is not None:
                recorder.flush(frames)
        self.logger.debug(f"Device {self.device_id}: LoRA inference completed")
        return frames

    def get_pipeline_device_params(self):
        return self._device_params()

    def _build_warmup_video_request(self) -> VideoI2VGenerateRequest:
        return _wan22_i2v_warmup_request("A golden retriever running on a sandy beach")


class TTWan22I2VLightningRunner(_WanFineTuneRunner):
    """Wan2.2 I2V with lightx2v/Wan2.2-Lightning distilled LoRA weights."""

    def __init__(self, device_id: str):
        super().__init__(device_id)
        self.resolution = wan22_target_resolution(self.settings.device_mesh_shape)
        self.image_manager = ImageManager()

    def create_pipeline(self):
        try:
            from models.tt_dit.experimental.pipelines.pipeline_wan_lora import (
                WanPipelineI2VLora,
            )

            lora_high = os.environ.get("LORA_HIGH_PATH") or hf_hub_download(
                repo_id="lightx2v/Wan2.2-Lightning",
                filename="Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/high_noise_model.safetensors",
            )
            lora_low = os.environ.get("LORA_LOW_PATH") or hf_hub_download(
                repo_id="lightx2v/Wan2.2-Lightning",
                filename="Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/low_noise_model.safetensors",
            )
            self.logger.info(
                f"Device {self.device_id}: Lightning adapters "
                f"high={lora_high}, low={lora_low}"
            )

            config = WanPipelineI2VLora.default_config(
                mesh_device=self.ttnn_device,
                **self._shape_options(),
                num_frames=WAN22_NUM_FRAMES,
                cfg_enabled=False,
                config_overrides={"boundary_ratio": WAN22_LIGHTNING_BOUNDARY_RATIO},
            )
            return WanPipelineI2VLora(
                device=self.ttnn_device,
                config=config,
                lora_high=lora_high,
                lora_low=lora_low,
            )
        except Exception as e:
            log_exception_chain(
                self.logger, self.device_id, "Lightning I2V pipeline creation failed", e
            )
            raise

    def load_weights(self):
        return False

    def _build_image_prompt(self, request: VideoI2VGenerateRequest) -> list:
        return [
            ImagePrompt(
                image=self.image_manager.base64_to_pil_image(entry.image),
                frame_pos=entry.frame_pos,
            )
            for entry in request.image_prompts
        ]

    @log_execution_time(
        f"{dit_runner_log_map.get(get_settings().model_runner, 'Lightning')} inference",
        TelemetryEvent.MODEL_INFERENCE,
        os.environ.get("TT_VISIBLE_DEVICES"),
    )
    def run(self, requests: list[VideoI2VGenerateRequest]):
        self.logger.debug(f"Device {self.device_id}: Running Lightning inference")
        request = requests[0]
        seed = int(request.seed) if request.seed is not None else 0
        pipeline_args = {
            "prompts": [request.prompt],
            "num_inference_steps": WAN22_LIGHTNING_NUM_STEPS,
            "guidance_scale": 1.0,
            "guidance_scale_2": 1.0,
            "seed": seed,
            "traced": True,
            "image_prompt": self._build_image_prompt(request),
        }
        size = self._output_size(request)
        recorder = self._video_stage_recorder(size)
        if recorder is not None:
            pipeline_args["on_event"] = recorder
        if self._multi_size():
            pipeline_args.update(width=size.width, height=size.height)
        frames = None
        try:
            frames = self.pipeline(**pipeline_args)
        finally:
            if recorder is not None:
                recorder.flush(frames)
        self.logger.debug(f"Device {self.device_id}: Lightning inference completed")
        return frames

    def get_pipeline_device_params(self):
        return self._device_params()

    def _build_warmup_video_request(self) -> VideoI2VGenerateRequest:
        return _wan22_i2v_warmup_request()
