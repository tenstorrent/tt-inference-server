# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple, Optional, Tuple


class SupportedModels(Enum):
    STABLE_DIFFUSION_XL_BASE = "stabilityai/stable-diffusion-xl-base-1.0"
    STABLE_DIFFUSION_XL_512 = "hotshotco/SDXL-512"
    STABLE_DIFFUSION_XL_IMG2IMG = "stabilityai/stable-diffusion-xl-base-1.0"
    STABLE_DIFFUSION_XL_INPAINTING = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
    STABLE_DIFFUSION_3_5_LARGE = "stabilityai/stable-diffusion-3.5-large"
    FLUX_1_DEV = "black-forest-labs/FLUX.1-dev"
    FLUX_1_SCHNELL = "black-forest-labs/FLUX.1-schnell"
    FLUX_1_KONTEXT_DEV = "black-forest-labs/FLUX.1-Kontext-dev"
    FLUX_3_IMAGE_KLEIN = "black-forest-labs/flux-3-image-klein"
    FLUX_2_KLEIN_4B = "black-forest-labs/FLUX.2-klein-4B"
    MOTIF_IMAGE_6B_PREVIEW = "Motif-Technologies/Motif-Image-6B-Preview"
    IDEOGRAM_4 = "ideogram-ai/ideogram-4-fp8"
    QWEN_IMAGE = "Qwen/Qwen-Image"
    QWEN_IMAGE_2512 = "Qwen/Qwen-Image-2512"
    QWEN_IMAGE_EDIT_2511 = "Qwen/Qwen-Image-Edit-2511"
    MOCHI_1 = "genmo/mochi-1-preview"
    WAN_2_2 = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
    WAN_2_2_T2V_PRODIA = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
    WAN_2_2_I2V = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
    WAN_2_2_I2V_PRODIA = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
    WAN_2_2_I2V_ANISORA = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
    WAN_2_2_I2V_DISTILL = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
    WAN_2_2_I2V_LORA = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
    WAN_2_2_I2V_LIGHTNING = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
    LTX_2_3_DISTILLED = "Lightricks/LTX-2.3:ltx-2.3-22b-distilled-1.1.safetensors"
    MINIMAX_H3_FL2VA = "MiniMaxAI/MiniMax-H3"
    MINIMAX_H3_REF2VA = "MiniMaxAI/MiniMax-H3"
    MINIMAX_H3_FL2VA_LIGHTX2V = "MiniMaxAI/MiniMax-H3"
    MINIMAX_H3_REF2VA_LIGHTX2V = "MiniMaxAI/MiniMax-H3"
    MINIMAX_H3_FL2VA_HYPERFLOW = "MiniMaxAI/MiniMax-H3"
    MINIMAX_H3_REF2VA_HYPERFLOW = "MiniMaxAI/MiniMax-H3"
    MINIMAX_H3_FL2VA_HYPERFLOW_FLASH = "MiniMaxAI/MiniMax-H3"
    MINIMAX_H3_REF2VA_HYPERFLOW_FLASH = "MiniMaxAI/MiniMax-H3"
    MINIMAX_H3_T2VA_FASTH3 = "MiniMaxAI/MiniMax-H3"
    MINIMAX_H3_REF2VA_FASTH3_OMNI = "MiniMaxAI/MiniMax-H3"
    DISTIL_WHISPER_LARGE_V3 = "distil-whisper/distil-large-v3"
    OPENAI_WHISPER_LARGE_V3 = "openai/whisper-large-v3"
    PYANNOTE_SPEAKER_DIARIZATION = "pyannote/speaker-diarization-3.0"
    QWEN_3_EMBEDDING_0_6B = "Qwen/Qwen3-Embedding-0.6B"
    QWEN_3_EMBEDDING_4B = "Qwen/Qwen3-Embedding-4B"
    QWEN_3_EMBEDDING_8B = "Qwen/Qwen3-Embedding-8B"
    BGE_LARGE_EN_V1_5 = "BAAI/bge-large-en-v1.5"
    BGE_M3 = "BAAI/bge-m3"
    LLAMA_3_2_3B = "meta-llama/Llama-3.2-3B"
    LLAMA_3_1_8B = "meta-llama/Llama-3.1-8B"
    LLAMA_3_2_3B_INSTRUCT = "meta-llama/Llama-3.2-3B-Instruct"
    LLAMA_3_1_8B_INSTRUCT = "meta-llama/Llama-3.1-8B-Instruct"
    LLAMA_3_1_70B = "meta-llama/Llama-3.1-70B"
    QWEN_3_4B = "Qwen/Qwen3-4B"
    QWEN_3_8B = "Qwen/Qwen3-8B"
    QWEN_3_32B = "Qwen/Qwen3-32B"
    SPEECHT5_TTS = "microsoft/speecht5_tts"
    GEMMA_1_1_2B_IT = "google/gemma-1.1-2b-it"
    GEMMA_4_31B_IT = "google/gemma-4-31B-it"
    MISTRAL_SMALL_3_1_24B_INSTRUCT_2503 = (
        "mistralai/Mistral-Small-3.1-24B-Instruct-2503"
    )
    FALCON3_7B_INSTRUCT = "tiiuae/Falcon3-7B-Instruct"
    Z_IMAGE_TURBO = "Tongyi-MAI/Z-Image-Turbo"
    YOLOX_NANO = "Megvii-BaseDetection/YOLOX-Nano"


# MODEL environment variable
# Model names should be unique
class ModelNames(Enum):
    STABLE_DIFFUSION_XL_BASE = "stable-diffusion-xl-base-1.0"
    STABLE_DIFFUSION_XL_512 = "SDXL-512"
    STABLE_DIFFUSION_XL_IMG2IMG = "stable-diffusion-xl-base-1.0-img-2-img"
    STABLE_DIFFUSION_XL_INPAINTING = "stable-diffusion-xl-1.0-inpainting-0.1"
    STABLE_DIFFUSION_3_5_LARGE = "stable-diffusion-3.5-large"
    FLUX_1_DEV = "FLUX.1-dev"
    FLUX_1_SCHNELL = "FLUX.1-schnell"
    FLUX_1_KONTEXT_DEV = "FLUX.1-Kontext-dev"
    FLUX_3_IMAGE_KLEIN = "flux-3-image-klein"
    FLUX_2_KLEIN_4B = "FLUX.2-klein-4B"
    MOTIF_IMAGE_6B_PREVIEW = "Motif-Image-6B-Preview"
    IDEOGRAM_4 = "ideogram-4"
    QWEN_IMAGE = "Qwen-Image"
    QWEN_IMAGE_2512 = "Qwen-Image-2512"
    QWEN_IMAGE_EDIT_2511 = "Qwen-Image-Edit-2511"
    MOCHI_1 = "mochi-1-preview"
    WAN_2_2 = "Wan2.2-T2V-A14B-Diffusers"
    WAN_2_2_T2V_PRODIA = "Wan2.2-T2V-A14B-Prodia"
    WAN_2_2_I2V = "Wan2.2-I2V-A14B-Diffusers"
    WAN_2_2_I2V_PRODIA = "Wan2.2-I2V-A14B-Prodia"
    WAN_2_2_I2V_ANISORA = "Wan2.2-I2V-AniSora-V3.2"
    WAN_2_2_I2V_DISTILL = "Wan2.2-I2V-Distill-LightX2V"
    WAN_2_2_I2V_LORA = "Wan2.2-I2V-LoRA"
    WAN_2_2_I2V_LIGHTNING = "Wan2.2-I2V-Lightning"
    LTX_2_3_DISTILLED = "LTX-2.3-distilled"
    MINIMAX_H3_FL2VA = "MiniMax-H3-FL2VA"
    MINIMAX_H3_REF2VA = "MiniMax-H3-Ref2VA"
    MINIMAX_H3_FL2VA_LIGHTX2V = "MiniMax-H3-FL2VA-LightX2V"
    MINIMAX_H3_REF2VA_LIGHTX2V = "MiniMax-H3-Ref2VA-LightX2V"
    MINIMAX_H3_FL2VA_HYPERFLOW = "MiniMax-H3-FL2VA-HyperFlow"
    MINIMAX_H3_REF2VA_HYPERFLOW = "MiniMax-H3-Ref2VA-HyperFlow"
    MINIMAX_H3_FL2VA_HYPERFLOW_FLASH = "MiniMax-H3-FL2VA-HyperFlow-Flash"
    MINIMAX_H3_REF2VA_HYPERFLOW_FLASH = "MiniMax-H3-Ref2VA-HyperFlow-Flash"
    MINIMAX_H3_T2VA_FASTH3 = "MiniMax-H3-T2VA-FastH3"
    MINIMAX_H3_REF2VA_FASTH3_OMNI = "MiniMax-H3-Ref2VA-FastH3-Omni"
    DISTIL_WHISPER_LARGE_V3 = "distil-large-v3"
    OPENAI_WHISPER_LARGE_V3 = "whisper-large-v3"
    MICROSOFT_RESNET_50 = "resnet-50"
    VOVNET = "vovnet"
    MOBILENETV2 = "mobilenetv2"
    YOLOV4 = "yolov4"
    EFFICIENTNET = "efficientnet"
    SEGFORMER = "segformer"
    UNET = "unet"
    VIT = "vit"
    QWEN_3_EMBEDDING_0_6B = "Qwen3-Embedding-0.6B"
    QWEN_3_EMBEDDING_4B = "Qwen3-Embedding-4B"
    QWEN_3_EMBEDDING_8B = "Qwen3-Embedding-8B"
    BGE_LARGE_EN_V1_5 = "bge-large-en-v1.5"
    BGE_M3 = "bge-m3"
    LLAMA_3_2_3B = "Llama-3.2-3B"
    LLAMA_3_1_8B = "Llama-3.1-8B"
    LLAMA_3_2_3B_INSTRUCT = "Llama-3.2-3B-Instruct"
    LLAMA_3_1_8B_INSTRUCT = "Llama-3.1-8B-Instruct"
    LLAMA_3_1_70B = "Llama-3.1-70B"
    QWEN_3_4B = "Qwen3-4B"
    QWEN_3_8B = "Qwen3-8B"
    QWEN_3_32B = "Qwen3-32B"
    SPEECHT5_TTS = "speecht5_tts"
    GEMMA_1_1_2B_IT = "gemma-1.1-2b-it"
    GEMMA_4_31B_IT = "gemma-4-31b-it"
    MISTRAL_SMALL_3_1_24B_INSTRUCT_2503 = "Mistral-Small-3.1-24B-Instruct-2503"
    FALCON3_7B_INSTRUCT = "Falcon3-7B-Instruct"
    YOLOX_NANO = "yolox_nano"
    Z_IMAGE_TURBO = "Z-Image-Turbo"


class ModelRunners(Enum):
    TT_SDXL_TRACE = "tt-sdxl-trace"
    TT_SDXL_IMAGE_TO_IMAGE = "tt-sdxl-image-to-image"
    TT_SDXL_EDIT = "tt-sdxl-edit"
    TT_SD3_5 = "tt-sd3.5"
    TT_FLUX_1_DEV = "tt-flux.1-dev"
    TT_FLUX_1_SCHNELL = "tt-flux.1-schnell"
    TT_FLUX_1_KONTEXT_DEV = "tt-flux.1-kontext-dev"
    TT_FLUX_3_IMAGE_KLEIN = "tt-flux-3-image-klein"
    TT_FLUX_2_KLEIN_4B = "tt-flux.2-klein-4b"
    TT_MOTIF_IMAGE_6B_PREVIEW = "tt-motif-image-6b-preview"
    TT_IDEOGRAM_4 = "tt-ideogram-4"
    TT_QWEN_IMAGE = "tt-qwen-image"
    TT_QWEN_IMAGE_2512 = "tt-qwen-image-2512"
    TT_QWEN_IMAGE_EDIT_2511 = "tt-qwen-image-edit-2511"
    TT_MOCHI_1 = "tt-mochi-1"
    TT_WAN_2_2 = "tt-wan2.2"
    TT_WAN_2_2_T2V_PRODIA = "tt-wan2.2-t2v-prodia"
    TT_WAN_2_2_I2V = "tt-wan2.2-i2v"
    TT_WAN_2_2_I2V_PRODIA = "tt-wan2.2-i2v-prodia"
    TT_WAN_2_2_I2V_ANISORA = "tt-wan2.2-i2v-anisora"
    TT_WAN_2_2_I2V_DISTILL = "tt-wan2.2-i2v-distill"
    TT_WAN_2_2_I2V_LORA = "tt-wan2.2-i2v-lora"
    TT_WAN_2_2_I2V_LIGHTNING = "tt-wan2.2-i2v-lightning"
    TT_LTX_2_3_DISTILLED = "tt-ltx-2.3-distilled"
    TT_MINIMAX_H3_FL2VA = "tt-minimax-h3-fl2va"
    TT_MINIMAX_H3_REF2VA = "tt-minimax-h3-ref2va"
    TT_MINIMAX_H3_FL2VA_LIGHTX2V = "tt-minimax-h3-fl2va-lightx2v"
    TT_MINIMAX_H3_REF2VA_LIGHTX2V = "tt-minimax-h3-ref2va-lightx2v"
    TT_MINIMAX_H3_FL2VA_HYPERFLOW = "tt-minimax-h3-fl2va-hyperflow"
    TT_MINIMAX_H3_REF2VA_HYPERFLOW = "tt-minimax-h3-ref2va-hyperflow"
    TT_MINIMAX_H3_FL2VA_HYPERFLOW_FLASH = "tt-minimax-h3-fl2va-hyperflow-flash"
    TT_MINIMAX_H3_REF2VA_HYPERFLOW_FLASH = "tt-minimax-h3-ref2va-hyperflow-flash"
    TT_MINIMAX_H3_T2VA_FASTH3 = "tt-minimax-h3-t2va-fasth3"
    TT_MINIMAX_H3_REF2VA_FASTH3_OMNI = "tt-minimax-h3-ref2va-fasth3-omni"
    TT_WHISPER = "tt-whisper"
    VLLMForge = "vllm_forge"
    TT_YOLOV4 = "tt-yolov4"
    VLLMForge_QWEN_EMBEDDING = "vllmforge_qwen_embedding"
    VLLMForge_QWEN_EMBEDDING_0_6B = "vllmforge_qwen_embedding_0_6b"
    VLLMForge_BGE_M3 = "vllmforge_bge_m3"
    VLLMForge_LLAMA_70B = "vllm_forge_llama_70b"
    VLLMForge_GEMMA4_31B = "vllm_forge_gemma4_31b"
    VLLMForge_QWEN_32B = "vllm_forge_qwen_32b"
    VLLMForge_MISTRAL_SMALL_31_24B = "vllm_forge_mistral_small_31_24b"
    QWEN_EMBEDDING_8B = "qwen_embedding_8b"
    BGELargeEN_V1_5 = "bge_large_en_v1_5"
    BGEM3 = "bge-m3"
    TT_XLA_RESNET = "tt-xla-resnet"
    TT_XLA_VOVNET = "tt-xla-vovnet"
    TT_XLA_MOBILENETV2 = "tt-xla-mobilenetv2"
    TT_XLA_EFFICIENTNET = "tt-xla-efficientnet"
    TT_XLA_SEGFORMER = "tt-xla-segformer"
    TT_XLA_UNET = "tt-xla-unet"
    TT_XLA_VIT = "tt-xla-vit"
    TT_XLA_YOLOX_NANO = "tt-xla-yolox-nano"
    TRAINING_LORA = "training-lora"
    TRAINER_TRAINING_LORA = "trainer-training-lora"
    TRAINING_GEMMA_LORA = "training-gemma-lora"
    LORA_SINGLE_CHIP = "lora-single-chip"
    MOCK = "mock"
    LLM_TEST = "llm_test"
    LLAMA_RUNNER = "llama_runner"
    TT_SPEECHT5_TTS = "tt-speecht5-tts"
    TT_XLA_SDXL = "tt-xla-sdxl"
    TT_Z_IMAGE_TURBO = "tt-z-image-turbo"


class ModelServices(Enum):
    IMAGE = "image"
    LLM = "llm"
    CNN = "cnn"
    AUDIO = "audio"
    VIDEO = "video"
    TRAINING = "training"
    TEXT_TO_SPEECH = "text_to_speech"
    EMBEDDING = "embedding"
    GENERATION = "generation"


MODEL_SERVICE_RUNNER_MAP = {
    ModelServices.GENERATION: {
        ModelRunners.TT_WAN_2_2_I2V,
        ModelRunners.TT_QWEN_IMAGE_EDIT_2511,
        ModelRunners.TT_LTX_2_3_DISTILLED,
        ModelRunners.TT_MINIMAX_H3_FL2VA,
        ModelRunners.TT_MINIMAX_H3_REF2VA,
        ModelRunners.TT_FLUX_3_IMAGE_KLEIN,
        ModelRunners.TT_FLUX_2_KLEIN_4B,
        ModelRunners.TT_MINIMAX_H3_FL2VA_LIGHTX2V,
        ModelRunners.TT_MINIMAX_H3_REF2VA_LIGHTX2V,
        ModelRunners.TT_MINIMAX_H3_FL2VA_HYPERFLOW,
        ModelRunners.TT_MINIMAX_H3_REF2VA_HYPERFLOW,
        ModelRunners.TT_MINIMAX_H3_FL2VA_HYPERFLOW_FLASH,
        ModelRunners.TT_MINIMAX_H3_REF2VA_HYPERFLOW_FLASH,
        ModelRunners.TT_MINIMAX_H3_T2VA_FASTH3,
        ModelRunners.TT_MINIMAX_H3_REF2VA_FASTH3_OMNI,
        ModelRunners.TT_IDEOGRAM_4,
    },
    ModelServices.IMAGE: {
        ModelRunners.TT_SDXL_EDIT,
        ModelRunners.TT_SDXL_IMAGE_TO_IMAGE,
        ModelRunners.TT_SDXL_TRACE,
        ModelRunners.TT_SD3_5,
        ModelRunners.TT_FLUX_1_DEV,
        ModelRunners.TT_FLUX_1_SCHNELL,
        ModelRunners.TT_FLUX_1_KONTEXT_DEV,
        ModelRunners.TT_MOTIF_IMAGE_6B_PREVIEW,
        ModelRunners.TT_QWEN_IMAGE,
        ModelRunners.TT_QWEN_IMAGE_2512,
        ModelRunners.TT_XLA_SDXL,
        ModelRunners.TT_Z_IMAGE_TURBO,
    },
    ModelServices.LLM: {
        ModelRunners.VLLMForge,
        ModelRunners.VLLMForge_LLAMA_70B,
        ModelRunners.VLLMForge_GEMMA4_31B,
        ModelRunners.VLLMForge_QWEN_32B,
        ModelRunners.VLLMForge_MISTRAL_SMALL_31_24B,
        ModelRunners.LLM_TEST,
        ModelRunners.LLAMA_RUNNER,
        ModelRunners.LORA_SINGLE_CHIP,
    },
    ModelServices.EMBEDDING: {
        ModelRunners.VLLMForge_QWEN_EMBEDDING,
        ModelRunners.VLLMForge_QWEN_EMBEDDING_0_6B,
        ModelRunners.VLLMForge_BGE_M3,
        ModelRunners.QWEN_EMBEDDING_8B,
        ModelRunners.BGELargeEN_V1_5,
        ModelRunners.BGEM3,
    },
    ModelServices.CNN: {
        ModelRunners.TT_XLA_RESNET,
        ModelRunners.TT_XLA_VOVNET,
        ModelRunners.TT_XLA_MOBILENETV2,
        ModelRunners.TT_XLA_EFFICIENTNET,
        ModelRunners.TT_XLA_SEGFORMER,
        ModelRunners.TT_XLA_UNET,
        ModelRunners.TT_XLA_VIT,
        ModelRunners.TT_YOLOV4,
        ModelRunners.TT_XLA_YOLOX_NANO,
    },
    ModelServices.AUDIO: {
        ModelRunners.TT_WHISPER,
    },
    ModelServices.VIDEO: {
        ModelRunners.TT_MOCHI_1,
        ModelRunners.TT_WAN_2_2,
        ModelRunners.TT_WAN_2_2_T2V_PRODIA,
        ModelRunners.TT_WAN_2_2_I2V_PRODIA,
        ModelRunners.TT_WAN_2_2_I2V_ANISORA,
        ModelRunners.TT_WAN_2_2_I2V_DISTILL,
        ModelRunners.TT_WAN_2_2_I2V_LORA,
        ModelRunners.TT_WAN_2_2_I2V_LIGHTNING,
    },
    ModelServices.TRAINING: {
        ModelRunners.TRAINING_GEMMA_LORA,
        ModelRunners.TRAINING_LORA,
        ModelRunners.TRAINER_TRAINING_LORA,
    },
    ModelServices.TEXT_TO_SPEECH: {
        ModelRunners.TT_SPEECHT5_TTS,
    },
}


# Wan2.2 I2V-only deployments: used by the video API to reject text-only
# ``POST /generations`` before the work reaches the device worker.
I2V_MODEL_RUNNERS = frozenset(
    {
        ModelRunners.TT_WAN_2_2_I2V_PRODIA,
        ModelRunners.TT_WAN_2_2_I2V_ANISORA,
        ModelRunners.TT_WAN_2_2_I2V_DISTILL,
        ModelRunners.TT_WAN_2_2_I2V_LORA,
        ModelRunners.TT_WAN_2_2_I2V_LIGHTNING,
    }
)

# Client-facing video API bounds
MIN_VIDEO_INFERENCE_STEPS = 4
MAX_VIDEO_INFERENCE_STEPS = 50
DEFAULT_VIDEO_INFERENCE_STEPS = 20

# Pipelines that ignore the client's num_inference_steps. Keep these as the
# values passed into the runner (dit_runners Distill / Lightning / AniSora).
WAN22_DISTILL_NUM_STEPS = 4
WAN22_LIGHTNING_NUM_STEPS = 4
WAN22_ANISORA_NUM_STEPS = 8
# The lightx2v H3 Turbo adapters are distilled for 4 forwards. The H3 pipeline
# counts sigma grid points, which is one more than the forward count.
MINIMAX_H3_LIGHTX2V_NUM_INFERENCE_STEPS = 5
# A HyperFlow adapter publishes a fixed 9-point grid (8 forwards) in its header.
MINIMAX_H3_HYPERFLOW_NUM_INFERENCE_STEPS = 9
# HyperFlow H3 Flash samples a fixed 7-point grid (6 forwards) by default.
MINIMAX_H3_HYPERFLOW_FLASH_NUM_INFERENCE_STEPS = 7
# FastH3 was distilled on a 5-point DMD ladder (4 forwards).
MINIMAX_H3_FASTH3_NUM_INFERENCE_STEPS = 5
# FastH3 OmniRef PDD-8: 8 fused forwards; the pipeline reads the count from the export.
MINIMAX_H3_FASTH3_OMNI_NUM_INFERENCE_STEPS = 9
# The generations API takes no step count: these models run their reference
# defaults.
WAN22_I2V_A14B_NUM_STEPS = 40
MINIMAX_H3_NUM_INFERENCE_STEPS = 50
# LTX-2.3 distilled fixes its own schedules: 8 forwards at half resolution,
# then 3 at full (tt_dit's DISTILLED_SIGMA_VALUES, STAGE_2_DISTILLED_SIGMA_VALUES).
LTX23_DISTILLED_NUM_FORWARDS = 8 + 3
# H3's step counts are grid points, one more than the forwards it runs.
_MINIMAX_H3_FORWARDS = MINIMAX_H3_NUM_INFERENCE_STEPS - 1
_MINIMAX_H3_LIGHTX2V_FORWARDS = MINIMAX_H3_LIGHTX2V_NUM_INFERENCE_STEPS - 1
_MINIMAX_H3_HYPERFLOW_FORWARDS = MINIMAX_H3_HYPERFLOW_NUM_INFERENCE_STEPS - 1
_MINIMAX_H3_HYPERFLOW_FLASH_FORWARDS = (
    MINIMAX_H3_HYPERFLOW_FLASH_NUM_INFERENCE_STEPS - 1
)
_MINIMAX_H3_FASTH3_FORWARDS = MINIMAX_H3_FASTH3_NUM_INFERENCE_STEPS - 1
_MINIMAX_H3_FASTH3_OMNI_FORWARDS = MINIMAX_H3_FASTH3_OMNI_NUM_INFERENCE_STEPS - 1

VIDEO_FORCED_INFERENCE_STEPS_BY_RUNNER = {
    ModelRunners.TT_WAN_2_2_I2V_DISTILL: WAN22_DISTILL_NUM_STEPS,
    ModelRunners.TT_WAN_2_2_I2V_LIGHTNING: WAN22_LIGHTNING_NUM_STEPS,
    ModelRunners.TT_WAN_2_2_I2V_ANISORA: WAN22_ANISORA_NUM_STEPS,
    ModelRunners.TT_WAN_2_2_I2V: WAN22_I2V_A14B_NUM_STEPS,
    ModelRunners.TT_LTX_2_3_DISTILLED: LTX23_DISTILLED_NUM_FORWARDS,
    ModelRunners.TT_MINIMAX_H3_FL2VA: _MINIMAX_H3_FORWARDS,
    ModelRunners.TT_MINIMAX_H3_REF2VA: _MINIMAX_H3_FORWARDS,
    ModelRunners.TT_MINIMAX_H3_FL2VA_LIGHTX2V: _MINIMAX_H3_LIGHTX2V_FORWARDS,
    ModelRunners.TT_MINIMAX_H3_REF2VA_LIGHTX2V: _MINIMAX_H3_LIGHTX2V_FORWARDS,
    ModelRunners.TT_MINIMAX_H3_FL2VA_HYPERFLOW: _MINIMAX_H3_HYPERFLOW_FORWARDS,
    ModelRunners.TT_MINIMAX_H3_REF2VA_HYPERFLOW: _MINIMAX_H3_HYPERFLOW_FORWARDS,
    ModelRunners.TT_MINIMAX_H3_FL2VA_HYPERFLOW_FLASH: _MINIMAX_H3_HYPERFLOW_FLASH_FORWARDS,
    ModelRunners.TT_MINIMAX_H3_REF2VA_HYPERFLOW_FLASH: _MINIMAX_H3_HYPERFLOW_FLASH_FORWARDS,
    ModelRunners.TT_MINIMAX_H3_T2VA_FASTH3: _MINIMAX_H3_FASTH3_FORWARDS,
    ModelRunners.TT_MINIMAX_H3_REF2VA_FASTH3_OMNI: _MINIMAX_H3_FASTH3_OMNI_FORWARDS,
}


def video_executed_inference_steps(
    requested: Optional[int],
    model_runner: Optional[str] = None,
) -> Optional[int]:
    """Return the denoise steps the pipeline actually runs.

    Distill, Lightning, and AniSora ignore ``num_inference_steps``.
    """
    if model_runner:
        try:
            forced = VIDEO_FORCED_INFERENCE_STEPS_BY_RUNNER.get(
                ModelRunners(model_runner)
            )
        except ValueError:
            forced = None
        if forced is not None:
            return forced
    return requested


INFERENCE_MODEL_RUNNER_TO_MODEL_NAMES_MAP = {
    ModelRunners.TT_SDXL_EDIT: {ModelNames.STABLE_DIFFUSION_XL_INPAINTING},
    ModelRunners.TT_SDXL_IMAGE_TO_IMAGE: {ModelNames.STABLE_DIFFUSION_XL_IMG2IMG},
    ModelRunners.TT_SDXL_TRACE: {ModelNames.STABLE_DIFFUSION_XL_BASE},
    ModelRunners.TT_SD3_5: {ModelNames.STABLE_DIFFUSION_3_5_LARGE},
    ModelRunners.TT_FLUX_1_DEV: {ModelNames.FLUX_1_DEV},
    ModelRunners.TT_FLUX_1_SCHNELL: {ModelNames.FLUX_1_SCHNELL},
    ModelRunners.TT_FLUX_1_KONTEXT_DEV: {ModelNames.FLUX_1_KONTEXT_DEV},
    ModelRunners.TT_FLUX_3_IMAGE_KLEIN: {ModelNames.FLUX_3_IMAGE_KLEIN},
    ModelRunners.TT_FLUX_2_KLEIN_4B: {ModelNames.FLUX_2_KLEIN_4B},
    ModelRunners.TT_MOTIF_IMAGE_6B_PREVIEW: {ModelNames.MOTIF_IMAGE_6B_PREVIEW},
    ModelRunners.TT_IDEOGRAM_4: {ModelNames.IDEOGRAM_4},
    ModelRunners.TT_QWEN_IMAGE: {ModelNames.QWEN_IMAGE},
    ModelRunners.TT_QWEN_IMAGE_2512: {ModelNames.QWEN_IMAGE_2512},
    ModelRunners.TT_QWEN_IMAGE_EDIT_2511: {ModelNames.QWEN_IMAGE_EDIT_2511},
    ModelRunners.TT_MOCHI_1: {ModelNames.MOCHI_1},
    ModelRunners.TT_WAN_2_2: {ModelNames.WAN_2_2},
    ModelRunners.TT_WAN_2_2_T2V_PRODIA: {ModelNames.WAN_2_2_T2V_PRODIA},
    ModelRunners.TT_WAN_2_2_I2V: {ModelNames.WAN_2_2_I2V},
    ModelRunners.TT_WAN_2_2_I2V_PRODIA: {ModelNames.WAN_2_2_I2V_PRODIA},
    ModelRunners.TT_WAN_2_2_I2V_ANISORA: {ModelNames.WAN_2_2_I2V_ANISORA},
    ModelRunners.TT_WAN_2_2_I2V_DISTILL: {ModelNames.WAN_2_2_I2V_DISTILL},
    ModelRunners.TT_WAN_2_2_I2V_LORA: {ModelNames.WAN_2_2_I2V_LORA},
    ModelRunners.TT_WAN_2_2_I2V_LIGHTNING: {ModelNames.WAN_2_2_I2V_LIGHTNING},
    ModelRunners.TT_LTX_2_3_DISTILLED: {ModelNames.LTX_2_3_DISTILLED},
    ModelRunners.TT_MINIMAX_H3_FL2VA: {ModelNames.MINIMAX_H3_FL2VA},
    ModelRunners.TT_MINIMAX_H3_REF2VA: {ModelNames.MINIMAX_H3_REF2VA},
    ModelRunners.TT_MINIMAX_H3_FL2VA_LIGHTX2V: {ModelNames.MINIMAX_H3_FL2VA_LIGHTX2V},
    ModelRunners.TT_MINIMAX_H3_REF2VA_LIGHTX2V: {ModelNames.MINIMAX_H3_REF2VA_LIGHTX2V},
    ModelRunners.TT_MINIMAX_H3_FL2VA_HYPERFLOW: {ModelNames.MINIMAX_H3_FL2VA_HYPERFLOW},
    ModelRunners.TT_MINIMAX_H3_REF2VA_HYPERFLOW: {
        ModelNames.MINIMAX_H3_REF2VA_HYPERFLOW
    },
    ModelRunners.TT_MINIMAX_H3_FL2VA_HYPERFLOW_FLASH: {
        ModelNames.MINIMAX_H3_FL2VA_HYPERFLOW_FLASH
    },
    ModelRunners.TT_MINIMAX_H3_REF2VA_HYPERFLOW_FLASH: {
        ModelNames.MINIMAX_H3_REF2VA_HYPERFLOW_FLASH
    },
    ModelRunners.TT_MINIMAX_H3_T2VA_FASTH3: {ModelNames.MINIMAX_H3_T2VA_FASTH3},
    ModelRunners.TT_MINIMAX_H3_REF2VA_FASTH3_OMNI: {
        ModelNames.MINIMAX_H3_REF2VA_FASTH3_OMNI
    },
    ModelRunners.TT_WHISPER: {
        ModelNames.OPENAI_WHISPER_LARGE_V3,
        ModelNames.DISTIL_WHISPER_LARGE_V3,
    },
    ModelRunners.TT_XLA_RESNET: {ModelNames.MICROSOFT_RESNET_50},
    ModelRunners.TT_XLA_VOVNET: {ModelNames.VOVNET},
    ModelRunners.TT_XLA_MOBILENETV2: {ModelNames.MOBILENETV2},
    ModelRunners.TT_XLA_EFFICIENTNET: {ModelNames.EFFICIENTNET},
    ModelRunners.TT_XLA_SEGFORMER: {ModelNames.SEGFORMER},
    ModelRunners.TT_XLA_UNET: {ModelNames.UNET},
    ModelRunners.TT_XLA_VIT: {ModelNames.VIT},
    ModelRunners.TT_XLA_YOLOX_NANO: {ModelNames.YOLOX_NANO},
    ModelRunners.VLLMForge_QWEN_EMBEDDING: {ModelNames.QWEN_3_EMBEDDING_4B},
    ModelRunners.VLLMForge_QWEN_EMBEDDING_0_6B: {ModelNames.QWEN_3_EMBEDDING_0_6B},
    ModelRunners.VLLMForge_LLAMA_70B: {ModelNames.LLAMA_3_1_70B},
    ModelRunners.VLLMForge_GEMMA4_31B: {ModelNames.GEMMA_4_31B_IT},
    ModelRunners.VLLMForge_QWEN_32B: {ModelNames.QWEN_3_32B},
    ModelRunners.VLLMForge_MISTRAL_SMALL_31_24B: {
        ModelNames.MISTRAL_SMALL_3_1_24B_INSTRUCT_2503
    },
    ModelRunners.QWEN_EMBEDDING_8B: {ModelNames.QWEN_3_EMBEDDING_8B},
    ModelRunners.BGELargeEN_V1_5: {ModelNames.BGE_LARGE_EN_V1_5},
    ModelRunners.BGEM3: {ModelNames.BGE_M3},
    # Shares the BGE_M3 name with the MEDIA runner above; must stay AFTER it so
    # the name-only fallback still resolves to MEDIA. MODEL_RUNNER selects this.
    ModelRunners.VLLMForge_BGE_M3: {ModelNames.BGE_M3},
    ModelRunners.VLLMForge: {
        ModelNames.LLAMA_3_2_3B,
        ModelNames.LLAMA_3_2_3B_INSTRUCT,
        ModelNames.LLAMA_3_1_8B_INSTRUCT,
        ModelNames.QWEN_3_4B,
        ModelNames.QWEN_3_8B,
        ModelNames.FALCON3_7B_INSTRUCT,
    },
    ModelRunners.TT_SPEECHT5_TTS: {ModelNames.SPEECHT5_TTS},
    ModelRunners.TT_XLA_SDXL: {
        ModelNames.STABLE_DIFFUSION_XL_BASE,
        ModelNames.STABLE_DIFFUSION_XL_512,
    },
    ModelRunners.TT_Z_IMAGE_TURBO: {ModelNames.Z_IMAGE_TURBO},
    ModelRunners.LORA_SINGLE_CHIP: {ModelNames.GEMMA_1_1_2B_IT},
}


# DEVICE environment variable
class DeviceTypes(Enum):
    N150 = "n150"
    N300 = "n300"
    GALAXY = "galaxy"
    T3K = "t3k"
    P300 = "p300"
    P150 = "p150"
    P150X4 = "p150x4"  # 4x P150 cards (1,4 mesh)
    P150X8 = "p150x8"  # BH LoudBox - 8x P150 (2,4 mesh)
    P300X2 = "p300x2"  # BH QuietBox GE - 2x P300 cards (2,2 mesh)
    BLACKHOLE_GALAXY = "bh-galaxy"
    # Four Blackhole Galaxies as one (4, 32) mesh, launched with tt-run (see
    # multihost/). Each rank sees its own host's 32 chips.
    GALAXY_QUAD = "galaxy_quad"


class QueueType(Enum):
    MemoryQueue = "MemoryQueue"
    FasterFifo = "FasterFifo"
    BatchFifo = "BatchFifo"
    TTQueue = "TTQueue"


class DeviceIds(Enum):
    DEVICE_IDS_1 = "(0)"
    DEVICE_IDS_2 = "(0),(1)"
    DEVICE_IDS_2_GROUP = "(0,1)"
    DEVICE_IDS_2X2_GROUP = "(0,1),(2,3)"
    DEVICE_IDS_4 = "(0),(1),(2),(3)"
    DEVICE_IDS_4_GROUP = "(0,1,2,3)"
    DEVICE_IDS_4x2_GROUP = "(0,1),(2,3),(4,5),(6,7)"
    DEVICE_IDS_8_GROUP = "(0,1,2,3,4,5,6,7)"
    DEVICE_IDS_16 = (
        "(0),(1),(2),(3),(4),(5),(6),(7),(8),(9),(10),(11),(12),(13),(14),(15)"
    )
    DEVICE_IDS_32 = "(0),(1),(2),(3),(4),(5),(6),(7),(8),(9),(10),(11),(12),(13),(14),(15),(16),(17),(18),(19),(20),(21),(22),(23),(24),(25),(26),(27),(28),(29),(30),(31)"
    DEVICE_IDS_32_GROUP = "(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31)"


class AudioTasks(Enum):
    TRANSCRIBE = "transcribe"
    TRANSLATE = "translate"


class ResponseFormat(Enum):
    JSON = "json"
    VERBOSE_JSON = "verbose_json"
    TEXT = "text"


class AudioResponseFormat(Enum):
    """TTS workflow: supported binary response formats."""

    WAV = "wav"
    MP3 = "mp3"
    OGG = "ogg"


class AudioInputFormat(Enum):
    """Container formats accepted on the transcription path.

    UNKNOWN matches no known header and is rejected.
    """

    WAV = "wav"
    MP3 = "mp3"
    UNKNOWN = "unknown"


SDXL_VALID_IMAGE_RESOLUTIONS = frozenset({(1024, 1024), (512, 512)})


class Resolution(NamedTuple):
    """
    Image / video frame resolution, in pixels.
    """

    height: int
    width: int


# --- Wan2.2 (T2V / I2V) inference shape policy --------------------------------
# Galaxy-class meshes (e.g. WH GLX (4, 8) = 32 chips, BH GLX (4, 32) = 128
# chips) are treated as "large" for both DiT resolution and fabric config
# selection; T3K (2, 4), P150X4 (1, 4), P300X2 (2, 2), N300/N150 are "small".
LARGE_MESH_SIZE_THRESHOLD = 32


def is_large_mesh(mesh_shape: Tuple[int, int]) -> bool:
    """Return True if a (rows, cols) mesh is Galaxy-class.

    The "large mesh" predicate drives several pipeline-time decisions
    (target resolution, fabric topology, trace region size) that would
    otherwise drift apart if duplicated as inline ``mesh_size >= 32`` checks.
    """
    return (mesh_shape[0] * mesh_shape[1]) >= LARGE_MESH_SIZE_THRESHOLD


WAN22_NUM_FRAMES = 81
WAN22_RESOLUTION_LARGE_MESH = Resolution(height=720, width=1280)
WAN22_RESOLUTION_SMALL_MESH = Resolution(height=480, width=832)


def wan22_target_resolution(mesh_shape: Tuple[int, int]) -> Resolution:
    """Resolve Wan2.2 target resolution from a (rows, cols) mesh shape."""
    if is_large_mesh(mesh_shape):
        return WAN22_RESOLUTION_LARGE_MESH
    return WAN22_RESOLUTION_SMALL_MESH


# --- LTX-2.3 distilled inference shape policy ---------------------------------
# Served shape for the (4, 8) Galaxy ring: 1080p, 153 frames (6.12s, the nearest
# 8k+1 count to 6s) at 25 fps. H/W must be %64 and (num_frames-1)%8 == 0.
# fps conditions the model (audio latent length, A/V cross-PE), so it must reach
# create_pipeline, not only generate(), or lip sync drifts.
# 153f relies on the latent T=20 conv3d blocking entries in
# models/tt_dit/utils/conv3d.py; without them decode is ~2x slower.
# The shape is baked into the captured traces, so a request may only ask for
# this one.

# Mirrors TEMPORAL_COMPRESSION in models/tt_dit/utils/ltx.py. tt-metal does not
# assert 8k+1 frame counts (others silently truncate), hence snap_num_frames.
LTX_TEMPORAL_COMPRESSION = 8

LTX_NUM_FRAMES = 153
LTX_HEIGHT = 1088
LTX_WIDTH = 1920
LTX_FPS = 25.0


def snap_num_frames(n: int) -> int:
    """Snap a frame count to the nearest legal LTX value, i.e. (n - 1) % 8 == 0."""
    if n < 1:
        return 1
    k = round((n - 1) / LTX_TEMPORAL_COMPRESSION)
    return k * LTX_TEMPORAL_COMPRESSION + 1


AUDIO_RESPONSE_FORMATS = frozenset(e.value for e in AudioResponseFormat)

# TTS formats that require ffmpeg for encoding (WAV does not)
FFMPEG_REQUIRED_FORMATS = frozenset(
    (AudioResponseFormat.MP3.value, AudioResponseFormat.OGG.value)
)

# TTS: all allowed response_format values (binary + JSON)
TTS_RESPONSE_FORMATS = AUDIO_RESPONSE_FORMATS | frozenset(
    (ResponseFormat.JSON.value, ResponseFormat.VERBOSE_JSON.value)
)


class JobTypes(Enum):
    VIDEO = "video"
    GENERATION = "generation"
    TRAINING = "training"
    ADAPTER_MERGE = "adapter_merge"


class DatasetLoaders(Enum):
    SST2 = "SST2"
    ALPACA = "Alpaca"
    CUSTOM = "Custom"


class TrainingTrainers(Enum):
    LORA = "lora"
    SFT = "sft"


class ModelDisplayNames(Enum):
    GEMMA_1_1_2B_IT = "Gemma 1.1 2B Instruct"
    LLAMA_3_2_3B = "Llama 3.2 3B"
    LLAMA_3_2_3B_INSTRUCT = "Llama 3.2 3B Instruct"
    LLAMA_3_1_8B = "Llama 3.1 8B"
    LLAMA_3_1_8B_INSTRUCT = "Llama 3.1 8B Instruct"
    QWEN_3_4B = "Qwen 3 4B"
    QWEN_3_8B = "Qwen 3 8B"


class TrainingOptimizers(Enum):
    ADAMW = "adamw"


TRAINING_STORE_ADAPTERS_DIR = "adapters/"
TRAINING_STORE_MERGED_MODELS_DIR = "merged_models/"
TRAINING_STORE_JOB_DATABASE_FILENAME = "jobs.db"


# Root for LoRA adapters / merged models. Precedence, not redundancy — keep both:
#   * $TRAINING_STORE_ROOT: set by the launcher for TRAINING servers — cache_root
#     under --host-volume, else an ephemeral dir.
#   * $CACHE_ROOT: fallback when TRAINING_STORE_ROOT is unset, e.g. inference
#     servers reading adapters back from the cache volume.
# "." is just a last resort so unconfigured callers (e.g. tests) don't crash.
def _training_store_root() -> str:
    return os.getenv("TRAINING_STORE_ROOT") or os.getenv("CACHE_ROOT", ".")


def adapters_root() -> str:
    return os.path.join(_training_store_root(), TRAINING_STORE_ADAPTERS_DIR)


def merged_models_root() -> str:
    return os.path.join(_training_store_root(), TRAINING_STORE_MERGED_MODELS_DIR)


def job_database_path() -> str:
    return os.path.join(_training_store_root(), TRAINING_STORE_JOB_DATABASE_FILENAME)


# One directory per generation job, holding its output files and their manifest.
def generations_root() -> str:
    return os.getenv("TT_GENERATIONS_DIR", "/tmp/generations")


# A generation job's directory: its result path from submit on, so whatever a
# runner leaves in it goes with the job.
def generation_job_dir(job_id: str) -> str:
    return os.path.normpath(os.path.join(generations_root(), job_id))


# Helper function to create vLLM configuration with late import to avoid circular imports
def _vllm_config(
    model: str,
    max_model_length: int,
    max_num_batched_tokens: int,
    min_context_length: int = 32,
    max_num_seqs: int = 1,
):
    from config.vllm_settings import VLLMSettings

    return VLLMSettings(
        model=model,
        max_model_length=max_model_length,
        max_num_batched_tokens=max_num_batched_tokens,
        min_context_length=min_context_length,
        max_num_seqs=max_num_seqs,
    )


# Combined model-device specific configurations
# useful when whole device is being used by a single model type
# also for CI testing

ModelConfigs = {
    (ModelRunners.TT_SDXL_EDIT, DeviceTypes.N150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_EDIT, DeviceTypes.N300): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_EDIT, DeviceTypes.GALAXY): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": True,
        "device_ids": DeviceIds.DEVICE_IDS_32.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_EDIT, DeviceTypes.T3K): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_EDIT, DeviceTypes.P150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_EDIT, DeviceTypes.P300X2): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_2X2_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_EDIT, DeviceTypes.P150X4): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_2X2_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_EDIT, DeviceTypes.P150X8): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4x2_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_EDIT, DeviceTypes.P300): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_2_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_EDIT, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_IMAGE_TO_IMAGE, DeviceTypes.N150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_IMAGE_TO_IMAGE, DeviceTypes.N300): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_IMAGE_TO_IMAGE, DeviceTypes.GALAXY): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": True,
        "device_ids": DeviceIds.DEVICE_IDS_32.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_IMAGE_TO_IMAGE, DeviceTypes.T3K): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_IMAGE_TO_IMAGE, DeviceTypes.P150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_IMAGE_TO_IMAGE, DeviceTypes.P300X2): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_2X2_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_IMAGE_TO_IMAGE, DeviceTypes.P150X4): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_2X2_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_IMAGE_TO_IMAGE, DeviceTypes.P150X8): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4x2_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_IMAGE_TO_IMAGE, DeviceTypes.P300): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_2_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_IMAGE_TO_IMAGE, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_TRACE, DeviceTypes.N150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_TRACE, DeviceTypes.N300): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 3000,
    },
    (ModelRunners.TT_SDXL_TRACE, DeviceTypes.GALAXY): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": True,
        "device_ids": DeviceIds.DEVICE_IDS_32.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_TRACE, DeviceTypes.T3K): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_TRACE, DeviceTypes.P150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_TRACE, DeviceTypes.P300): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_2_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_TRACE, DeviceTypes.P300X2): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_2X2_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_TRACE, DeviceTypes.P150X4): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_2X2_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_TRACE, DeviceTypes.P150X8): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4x2_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SDXL_TRACE, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SD3_5, DeviceTypes.T3K): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 2000,
    },
    (ModelRunners.TT_SD3_5, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 2000,
    },
    (ModelRunners.TT_FLUX_1_DEV, DeviceTypes.T3K): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 3000,
    },
    (ModelRunners.TT_FLUX_1_DEV, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_FLUX_1_DEV, DeviceTypes.P150X4): {
        "device_mesh_shape": (2, 2),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 2000,
    },
    (ModelRunners.TT_FLUX_1_DEV, DeviceTypes.P150X8): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_8_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 2000,
    },
    (ModelRunners.TT_FLUX_1_DEV, DeviceTypes.P300): {
        "device_mesh_shape": (1, 2),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_2_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 2000,
        "trace_region_size": 51000000,
    },
    (ModelRunners.TT_FLUX_1_DEV, DeviceTypes.P300X2): {
        "device_mesh_shape": (2, 2),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 2000,
        "trace_region_size": 51000000,
    },
    # FLUX.1-Kontext-dev shares the FLUX.1-dev transformer/VAE/encoders, so device
    # configs mirror TT_FLUX_1_DEV. P300 (1,2) is the layout validated end-to-end.
    (ModelRunners.TT_FLUX_1_KONTEXT_DEV, DeviceTypes.P300): {
        "device_mesh_shape": (1, 2),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_2_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 2000,
        "trace_region_size": 51000000,
    },
    (ModelRunners.TT_FLUX_1_KONTEXT_DEV, DeviceTypes.P300X2): {
        "device_mesh_shape": (2, 2),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 2000,
        "trace_region_size": 51000000,
    },
    (ModelRunners.TT_FLUX_1_KONTEXT_DEV, DeviceTypes.T3K): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 3000,
    },
    (ModelRunners.TT_FLUX_1_SCHNELL, DeviceTypes.T3K): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 3000,
    },
    (ModelRunners.TT_FLUX_1_SCHNELL, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_FLUX_1_SCHNELL, DeviceTypes.P150X4): {
        "device_mesh_shape": (2, 2),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 2000,
    },
    (ModelRunners.TT_FLUX_1_SCHNELL, DeviceTypes.P150X8): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_8_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 2000,
    },
    (ModelRunners.TT_FLUX_1_SCHNELL, DeviceTypes.P300): {
        "device_mesh_shape": (1, 2),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_2_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 2000,
        "trace_region_size": 51000000,
    },
    (ModelRunners.TT_FLUX_1_SCHNELL, DeviceTypes.P300X2): {
        "device_mesh_shape": (2, 2),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 2000,
        "trace_region_size": 51000000,
    },
    (ModelRunners.TT_FLUX_3_IMAGE_KLEIN, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_FLUX_2_KLEIN_4B, DeviceTypes.T3K): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
    },
    # No P150X8 (BH 2x4) for now. tt_dit's pipeline fails there in warmup, as an
    # odd matmul N block breaks the fused SwiGLU.
    (ModelRunners.TT_FLUX_2_KLEIN_4B, DeviceTypes.P300X2): {
        "device_mesh_shape": (2, 2),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_FLUX_2_KLEIN_4B, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_MOTIF_IMAGE_6B_PREVIEW, DeviceTypes.T3K): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 2000,
    },
    (ModelRunners.TT_MOTIF_IMAGE_6B_PREVIEW, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 2000,
    },
    (ModelRunners.TT_MOTIF_IMAGE_6B_PREVIEW, DeviceTypes.P150X8): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_8_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 2000,
    },
    (ModelRunners.TT_MOTIF_IMAGE_6B_PREVIEW, DeviceTypes.P300X2): {
        "device_mesh_shape": (2, 2),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 2000,
    },
    # The meshes Ideogram4Pipeline has parallelism presets for.
    (ModelRunners.TT_IDEOGRAM_4, DeviceTypes.P150X8): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_8_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_IDEOGRAM_4, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_QWEN_IMAGE, DeviceTypes.T3K): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_QWEN_IMAGE, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_QWEN_IMAGE_2512, DeviceTypes.T3K): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_QWEN_IMAGE_2512, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
    },
    # Qwen-Image-Edit-2511 is Blackhole only: on WH 2x4 a second edit call runs
    # out of DRAM.
    (ModelRunners.TT_QWEN_IMAGE_EDIT_2511, DeviceTypes.P300X2): {
        "device_mesh_shape": (2, 2),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_QWEN_IMAGE_EDIT_2511, DeviceTypes.P150X8): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_8_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_QWEN_IMAGE_EDIT_2511, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_MOCHI_1, DeviceTypes.T3K): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MOCHI_1, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
    },
    (ModelRunners.TT_MOCHI_1, DeviceTypes.P150X4): {
        "device_mesh_shape": (1, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
    },
    (ModelRunners.TT_MOCHI_1, DeviceTypes.P150X8): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_8_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
    },
    (ModelRunners.TT_MOCHI_1, DeviceTypes.P300X2): {
        "device_mesh_shape": (2, 2),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
    },
    (ModelRunners.TT_WAN_2_2, DeviceTypes.T3K): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    # BH Galaxy is 32 chips, same one-worker-per-mesh layout as WH Galaxy.
    (ModelRunners.TT_WAN_2_2, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    # One device-id group -> one worker -> requests serialise on the mesh.
    (ModelRunners.TT_MINIMAX_H3_FL2VA, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_REF2VA, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    # The base models under the device's own name too, as their LightX2V
    # deployments have it: run.py and Shield start a Blackhole Galaxy as
    # DEVICE=blackhole_galaxy.
    (ModelRunners.TT_MINIMAX_H3_FL2VA, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_REF2VA, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_FL2VA_LIGHTX2V, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_FL2VA_LIGHTX2V, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_REF2VA_LIGHTX2V, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_REF2VA_LIGHTX2V, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_FL2VA_HYPERFLOW, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_FL2VA_HYPERFLOW, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_REF2VA_HYPERFLOW, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_REF2VA_HYPERFLOW, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_FL2VA_HYPERFLOW_FLASH, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_REF2VA_HYPERFLOW_FLASH, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_T2VA_FASTH3, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_T2VA_FASTH3, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_REF2VA_FASTH3_OMNI, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_REF2VA_FASTH3_OMNI, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2, DeviceTypes.P150X4): {
        "device_mesh_shape": (1, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
    },
    (ModelRunners.TT_WAN_2_2, DeviceTypes.P150X8): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_8_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
    },
    (ModelRunners.TT_WAN_2_2, DeviceTypes.P300X2): {
        "device_mesh_shape": (2, 2),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
    },
    (ModelRunners.TT_WAN_2_2_I2V, DeviceTypes.T3K): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2_I2V, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2_I2V, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2_I2V, DeviceTypes.P150X4): {
        "device_mesh_shape": (1, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2_I2V, DeviceTypes.P150X8): {
        "device_mesh_shape": (2, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_8_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2_I2V, DeviceTypes.P300X2): {
        "device_mesh_shape": (2, 2),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2_T2V_PRODIA, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2_I2V_PRODIA, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2_I2V_ANISORA, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2_I2V_DISTILL, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2_I2V_LORA, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2_I2V_LIGHTNING, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_LTX_2_3_DISTILLED, DeviceTypes.GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        # LTX 1080p ~6s AV generation (153 frames @ 25 fps) plus first-request
        # trace capture during warmup; give it a generous ceiling.
        "request_processing_timeout_seconds": 7200,
    },
    # The same (4, 8) ring under the device's own name: run.py and Shield start
    # a Blackhole Galaxy as DEVICE=blackhole_galaxy, and without an entry the
    # server falls back to its default runner.
    (ModelRunners.TT_LTX_2_3_DISTILLED, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (4, 8),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 7200,
    },
    # Galaxy quad: the 4x8 Galaxy configs above with the full (4, 32) mesh. One
    # device-id group -> one worker on rank 0; tt-run assigns each rank's chips.
    (ModelRunners.TT_MINIMAX_H3_FL2VA, DeviceTypes.GALAXY_QUAD): {
        "device_mesh_shape": (4, 32),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_REF2VA, DeviceTypes.GALAXY_QUAD): {
        "device_mesh_shape": (4, 32),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_FL2VA_LIGHTX2V, DeviceTypes.GALAXY_QUAD): {
        "device_mesh_shape": (4, 32),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_REF2VA_LIGHTX2V, DeviceTypes.GALAXY_QUAD): {
        "device_mesh_shape": (4, 32),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_FL2VA_HYPERFLOW, DeviceTypes.GALAXY_QUAD): {
        "device_mesh_shape": (4, 32),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_REF2VA_HYPERFLOW, DeviceTypes.GALAXY_QUAD): {
        "device_mesh_shape": (4, 32),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_T2VA_FASTH3, DeviceTypes.GALAXY_QUAD): {
        "device_mesh_shape": (4, 32),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MINIMAX_H3_REF2VA_FASTH3_OMNI, DeviceTypes.GALAXY_QUAD): {
        "device_mesh_shape": (4, 32),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2, DeviceTypes.GALAXY_QUAD): {
        "device_mesh_shape": (4, 32),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2_T2V_PRODIA, DeviceTypes.GALAXY_QUAD): {
        "device_mesh_shape": (4, 32),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2_I2V, DeviceTypes.GALAXY_QUAD): {
        "device_mesh_shape": (4, 32),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2_I2V_PRODIA, DeviceTypes.GALAXY_QUAD): {
        "device_mesh_shape": (4, 32),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2_I2V_ANISORA, DeviceTypes.GALAXY_QUAD): {
        "device_mesh_shape": (4, 32),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2_I2V_DISTILL, DeviceTypes.GALAXY_QUAD): {
        "device_mesh_shape": (4, 32),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2_I2V_LORA, DeviceTypes.GALAXY_QUAD): {
        "device_mesh_shape": (4, 32),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WAN_2_2_I2V_LIGHTNING, DeviceTypes.GALAXY_QUAD): {
        "device_mesh_shape": (4, 32),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_MOCHI_1, DeviceTypes.GALAXY_QUAD): {
        "device_mesh_shape": (4, 32),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
    },
    (ModelRunners.TT_WAN_2_2, DeviceTypes.N150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,  # "(0)"
        "max_batch_size": 1,
        "download_weights_from_service": False,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WHISPER, DeviceTypes.N150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SPEECHT5_TTS, DeviceTypes.N150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SPEECHT5_TTS, DeviceTypes.N300): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SPEECHT5_TTS, DeviceTypes.P150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SPEECHT5_TTS, DeviceTypes.P300): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_2.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_SPEECHT5_TTS, DeviceTypes.P300X2): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_WHISPER, DeviceTypes.N300): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_WHISPER, DeviceTypes.GALAXY): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": True,
        "device_ids": DeviceIds.DEVICE_IDS_32.value,
        "max_batch_size": 2,
        "queue_for_multiprocessing": QueueType.BatchFifo.value,
        "request_processing_timeout_seconds": 5000,
    },
    (ModelRunners.TT_WHISPER, DeviceTypes.T3K): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4.value,
        "max_batch_size": 2,
        "queue_for_multiprocessing": QueueType.BatchFifo.value,
    },
    (ModelRunners.TT_WHISPER, DeviceTypes.P150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_WHISPER, DeviceTypes.P300): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_2.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_WHISPER, DeviceTypes.P300X2): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4.value,
        "max_batch_size": 1,
    },
    (ModelRunners.VLLMForge_QWEN_EMBEDDING, DeviceTypes.N150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
        "vllm": {
            "model": SupportedModels.QWEN_3_EMBEDDING_4B.value,
            "max_model_length": 1024,
            "max_num_batched_tokens": 1024,
            "min_context_length": 32,
            "max_num_seqs": 1,
        },
        "queue_for_multiprocessing": QueueType.FasterFifo.value,
    },
    (ModelRunners.VLLMForge_QWEN_EMBEDDING, DeviceTypes.N300): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
        "vllm": {
            "model": SupportedModels.QWEN_3_EMBEDDING_4B.value,
            "max_model_length": 1024,
            "max_num_batched_tokens": 1024,
            "min_context_length": 32,
            "max_num_seqs": 1,
        },
        "queue_for_multiprocessing": QueueType.FasterFifo.value,
    },
    (ModelRunners.VLLMForge_QWEN_EMBEDDING, DeviceTypes.T3K): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4.value,
        "max_batch_size": 1,
        "vllm": {
            "model": SupportedModels.QWEN_3_EMBEDDING_4B.value,
            "max_model_length": 1024,
            "max_num_batched_tokens": 1024,
            "min_context_length": 32,
            "max_num_seqs": 1,
        },
        "queue_for_multiprocessing": QueueType.FasterFifo.value,
    },
    (ModelRunners.VLLMForge_QWEN_EMBEDDING, DeviceTypes.GALAXY): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": True,
        "device_ids": DeviceIds.DEVICE_IDS_32.value,
        "max_batch_size": 1,
        "vllm": {
            "model": SupportedModels.QWEN_3_EMBEDDING_4B.value,
            "max_model_length": 1024,
            "max_num_batched_tokens": 1024,
            "min_context_length": 32,
            "max_num_seqs": 1,
        },
    },
    (ModelRunners.VLLMForge_QWEN_EMBEDDING, DeviceTypes.P300X2): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4.value,
        "max_batch_size": 8,
        "vllm": {
            "model": SupportedModels.QWEN_3_EMBEDDING_4B.value,
            "max_model_length": 128,
            "max_num_batched_tokens": 1024,
            "min_context_length": 32,
            "max_num_seqs": 8,
        },
    },
    (ModelRunners.VLLMForge_QWEN_EMBEDDING_0_6B, DeviceTypes.P300X2): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4.value,
        "max_batch_size": 8,
        "vllm": {
            "model": SupportedModels.QWEN_3_EMBEDDING_0_6B.value,
            "max_model_length": 128,
            "max_num_batched_tokens": 1024,
            "min_context_length": 32,
            "max_num_seqs": 8,
        },
    },
    (ModelRunners.VLLMForge_BGE_M3, DeviceTypes.P300X2): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4.value,
        "max_batch_size": 8,
        "vllm": {
            "model": SupportedModels.BGE_M3.value,
            "max_model_length": 128,
            "max_num_batched_tokens": 1024,
            "min_context_length": 32,
            "max_num_seqs": 8,
        },
    },
    (ModelRunners.VLLMForge_LLAMA_70B, DeviceTypes.T3K): {
        "device_mesh_shape": (4, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4.value,
        "max_batch_size": 1,
        "vllm": {
            "model": SupportedModels.LLAMA_3_1_70B.value,
            "max_model_length": 1024,
            "max_num_batched_tokens": 1024,
            "min_context_length": 32,
            "max_num_seqs": 1,
        },
        "queue_for_multiprocessing": QueueType.FasterFifo.value,
    },
    (ModelRunners.VLLMForge_GEMMA4_31B, DeviceTypes.P300X2): {
        "device_mesh_shape": (1, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        # Dims are env-driven via dev/cnn.yaml env_vars (mimics the single-chip
        # forge LLMs): VLLMSettings reads MAX_MODEL_LENGTH / MAX_NUM_SEQS /
        # GPU_MEMORY_UTILIZATION from env and auto-computes max_num_batched_tokens
        # = max_model_length * max_num_seqs. model is set from the MODEL env
        # (settings.py); max_batch_size auto-raises to max_num_seqs. This entry
        # only carries the TP mesh topology (batch-16/4K lives in cnn.yaml).
        "max_batch_size": 1,
        "queue_for_multiprocessing": QueueType.FasterFifo.value,
    },
    (ModelRunners.VLLMForge_QWEN_32B, DeviceTypes.P300X2): {
        "device_mesh_shape": (1, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        # Dims env-driven via dev/cnn.yaml env_vars (see gemma entry above).
        "max_batch_size": 1,
        "queue_for_multiprocessing": QueueType.FasterFifo.value,
    },
    (ModelRunners.VLLMForge_MISTRAL_SMALL_31_24B, DeviceTypes.BLACKHOLE_GALAXY): {
        "device_mesh_shape": (8, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_32_GROUP.value,
        # Dims env-driven via dev/llm.yaml env_vars (see gemma entry above); this
        # entry only carries the TP mesh topology.
        "max_batch_size": 1,
        "queue_for_multiprocessing": QueueType.FasterFifo.value,
    },
    (ModelRunners.QWEN_EMBEDDING_8B, DeviceTypes.N150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
        "use_queue_per_worker": True,
        "default_throttle_level": 0,
        "request_processing_timeout_seconds": 2000,
        "vllm": _vllm_config(
            model=SupportedModels.QWEN_3_EMBEDDING_8B.value,
            max_model_length=1024,
            max_num_batched_tokens=1024,
            max_num_seqs=1,
        ),
        "queue_for_multiprocessing": QueueType.FasterFifo.value,
    },
    (ModelRunners.QWEN_EMBEDDING_8B, DeviceTypes.N300): {
        "device_mesh_shape": (1, 2),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 2,
        "default_throttle_level": 0,
        "use_queue_per_worker": True,
        "request_processing_timeout_seconds": 2000,
        "vllm": _vllm_config(
            model=SupportedModels.QWEN_3_EMBEDDING_8B.value,
            max_model_length=4096,
            max_num_batched_tokens=8192,
            max_num_seqs=2,
        ),
        "queue_for_multiprocessing": QueueType.FasterFifo.value,
    },
    (ModelRunners.QWEN_EMBEDDING_8B, DeviceTypes.T3K): {
        "device_mesh_shape": (1, 2),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4.value,
        "max_batch_size": 2,
        "default_throttle_level": 0,
        "use_queue_per_worker": True,
        "request_processing_timeout_seconds": 2000,
        "vllm": _vllm_config(
            model=SupportedModels.QWEN_3_EMBEDDING_8B.value,
            max_model_length=4096,
            max_num_batched_tokens=8192,
            max_num_seqs=2,
        ),
        "queue_for_multiprocessing": QueueType.FasterFifo.value,
    },
    (ModelRunners.QWEN_EMBEDDING_8B, DeviceTypes.GALAXY): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": True,
        "device_ids": DeviceIds.DEVICE_IDS_32.value,
        "default_throttle_level": 0,
        "use_queue_per_worker": True,
        "request_processing_timeout_seconds": 2000,
        "vllm": _vllm_config(
            model=SupportedModels.QWEN_3_EMBEDDING_8B.value,
            max_model_length=1024,
            max_num_batched_tokens=1024,
            max_num_seqs=1,
        ),
        "queue_for_multiprocessing": QueueType.FasterFifo.value,
    },
    (ModelRunners.BGELargeEN_V1_5, DeviceTypes.N150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 8,
        "vllm": {
            "model": SupportedModels.BGE_LARGE_EN_V1_5.value,
            "max_model_length": 384,
            "max_num_batched_tokens": 384 * 8,
            "min_context_length": 32,
            "max_num_seqs": 8,
        },
        "queue_for_multiprocessing": QueueType.FasterFifo.value,
        "default_throttle_level": 0,
        "use_queue_per_worker": True,
    },
    (ModelRunners.BGELargeEN_V1_5, DeviceTypes.N300): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 16,
        "vllm": {
            "model": SupportedModels.BGE_LARGE_EN_V1_5.value,
            "max_model_length": 384,
            "max_num_batched_tokens": 384 * 8,
            "min_context_length": 32,
            "max_num_seqs": 8,
        },
        "queue_for_multiprocessing": QueueType.FasterFifo.value,
        "default_throttle_level": 0,
        "use_queue_per_worker": True,
    },
    (ModelRunners.BGELargeEN_V1_5, DeviceTypes.T3K): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4.value,
        "vllm": {
            "model": SupportedModels.BGE_LARGE_EN_V1_5.value,
            "max_model_length": 384,
            "max_num_batched_tokens": 384 * 8,
            "min_context_length": 32,
            "max_num_seqs": 8,
        },
        "queue_for_multiprocessing": QueueType.FasterFifo.value,
        "max_batch_size": 16,
        "default_throttle_level": 0,
        "use_queue_per_worker": True,
    },
    (ModelRunners.BGELargeEN_V1_5, DeviceTypes.GALAXY): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": True,
        "device_ids": DeviceIds.DEVICE_IDS_32.value,
        "vllm": {
            "model": SupportedModels.BGE_LARGE_EN_V1_5.value,
            "max_model_length": 384,
            "max_num_batched_tokens": 384 * 8,
            "min_context_length": 32,
            "max_num_seqs": 8,
        },
        "queue_for_multiprocessing": QueueType.FasterFifo.value,
        "max_batch_size": 8,
        "default_throttle_level": 0,
        "use_queue_per_worker": True,
    },
    (ModelRunners.BGEM3, DeviceTypes.N150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 32,
        "vllm": {
            "model": SupportedModels.BGE_M3.value,
            "max_model_length": 8192,
            "max_num_batched_tokens": 8192 * 32,
            "min_context_length": 32,
            "max_num_seqs": 32,
        },
        "queue_for_multiprocessing": QueueType.BatchFifo.value,
        "default_throttle_level": 0,
        "use_queue_per_worker": True,
    },
    (ModelRunners.BGEM3, DeviceTypes.N300): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 32,
        "vllm": {
            "model": SupportedModels.BGE_M3.value,
            "max_model_length": 8192,
            "max_num_batched_tokens": 8192 * 32,
            "min_context_length": 32,
            "max_num_seqs": 32,
        },
        "queue_for_multiprocessing": QueueType.BatchFifo.value,
        "default_throttle_level": 0,
        "use_queue_per_worker": True,
    },
    (ModelRunners.BGEM3, DeviceTypes.T3K): {
        "device_mesh_shape": (2, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4.value,
        "vllm": {
            "model": SupportedModels.BGE_M3.value,
            "max_model_length": 8192,
            "max_num_batched_tokens": 8192 * 32,
            "min_context_length": 32,
            "max_num_seqs": 32,
        },
        "queue_for_multiprocessing": QueueType.BatchFifo.value,
        "max_batch_size": 32,
        "default_throttle_level": 0,
        "use_queue_per_worker": True,
    },
    (ModelRunners.BGEM3, DeviceTypes.GALAXY): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": True,
        "device_ids": DeviceIds.DEVICE_IDS_32.value,
        "vllm": {
            "model": SupportedModels.BGE_M3.value,
            "max_model_length": 8192,
            "max_num_batched_tokens": 8192 * 32,
            "min_context_length": 32,
            "max_num_seqs": 32,
        },
        "queue_for_multiprocessing": QueueType.BatchFifo.value,
        "max_batch_size": 32,
        "default_throttle_level": 0,
        "use_queue_per_worker": True,
    },
    (ModelRunners.VLLMForge, DeviceTypes.N150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
    },
    (ModelRunners.VLLMForge, DeviceTypes.N300): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
    },
    (ModelRunners.VLLMForge, DeviceTypes.T3K): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4.value,
        "max_batch_size": 1,
    },
    (ModelRunners.VLLMForge, DeviceTypes.GALAXY): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": True,
        "device_ids": DeviceIds.DEVICE_IDS_32.value,
        "max_batch_size": 1,
    },
    (ModelRunners.VLLMForge, DeviceTypes.P150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 3000,
    },
    (ModelRunners.VLLMForge, DeviceTypes.P300): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_2.value,
        "max_batch_size": 1,
    },
    (ModelRunners.VLLMForge, DeviceTypes.P300X2): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_XLA_SDXL, DeviceTypes.N150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 3000,
    },
    (ModelRunners.TT_XLA_SDXL, DeviceTypes.P150X4): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_XLA_SDXL, DeviceTypes.P300X2): {
        "device_mesh_shape": (1, 2),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_2X2_GROUP.value,
        "max_batch_size": 1,
    },
    (ModelRunners.TT_Z_IMAGE_TURBO, DeviceTypes.P300X2): {
        "device_mesh_shape": (1, 4),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_4_GROUP.value,
        "max_batch_size": 1,
        "request_processing_timeout_seconds": 1500,
    },
    # Training runners download their own weights: from_pretrained(repo_id) fetches into
    # $HF_HOME/hub on first load, so a startup download would only add an unused copy.
    (ModelRunners.TRAINING_LORA, DeviceTypes.P150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
    },
    (ModelRunners.TRAINING_LORA, DeviceTypes.P300): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_2.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
    },
    (ModelRunners.TRAINER_TRAINING_LORA, DeviceTypes.P150): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
    },
    (ModelRunners.TRAINER_TRAINING_LORA, DeviceTypes.P300): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
    },
    (ModelRunners.TRAINER_TRAINING_LORA, DeviceTypes.P300X2): {
        "device_mesh_shape": (1, 1),
        "is_galaxy": False,
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "max_batch_size": 1,
        "download_weights_from_service": False,
    },
}

for runner in [
    ModelRunners.TT_XLA_RESNET,
    ModelRunners.TT_XLA_VOVNET,
    ModelRunners.TT_XLA_MOBILENETV2,
    ModelRunners.TT_XLA_EFFICIENTNET,
    ModelRunners.TT_XLA_SEGFORMER,
    ModelRunners.TT_XLA_UNET,
    ModelRunners.TT_XLA_VIT,
]:
    ModelConfigs[(runner, DeviceTypes.N150)] = {
        "is_galaxy": False,
        "device_mesh_shape": (1, 1),
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
    }
    ModelConfigs[(runner, DeviceTypes.N300)] = {
        "is_galaxy": False,
        "device_mesh_shape": (1, 1),
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
    }

for runner in [
    ModelRunners.TT_XLA_YOLOX_NANO,
]:
    ModelConfigs[(runner, DeviceTypes.N150)] = {
        "is_galaxy": False,
        "device_mesh_shape": (1, 1),
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "download_weights_from_service": False,
    }
    ModelConfigs[(runner, DeviceTypes.P150)] = {
        "is_galaxy": False,
        "device_mesh_shape": (1, 1),
        "device_ids": DeviceIds.DEVICE_IDS_1.value,
        "download_weights_from_service": False,
    }


# Per-model overrides applied after device config (keyed by ModelNames enum value)
MODEL_NAME_OVERRIDES = {
    ModelNames.QWEN_3_4B: {"chat_template_kwargs": {"enable_thinking": False}},
    ModelNames.QWEN_3_8B: {"chat_template_kwargs": {"enable_thinking": False}},
    ModelNames.MISTRAL_SMALL_3_1_24B_INSTRUCT_2503: {"tokenizer_type": "mistral"},
}


# Default sampling parameters for vLLM inference
# These values are used when request parameters are not specified
_DEFAULT_SAMPLING_PARAMS = {
    "n": 1,
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
    "seed": None,
    "stop": [],
    "stop_token_ids": [],
    "bad_words": [],
    "max_tokens": 65536,
    "logprobs": None,
    "truncate_prompt_tokens": None,
    "guided_decoding": None,
    "extra_args": None,
}

# Sentinel object for worker shutdown signaling
SHUTDOWN_SIGNAL = {"__shutdown__": True}


# Reserved task_ids for canary-monitor probes (see health_monitoring/).
# Must not contain "_chunk_", must be <= 36 bytes, and must not collide with UUID4 task_ids.
CANARY_TASK_ID = "__canary__"  # shallow: bare host-collective probe
CANARY_DEEP_TASK_ID = (
    "__canary_deep__"  # deep: replays compiled warmup forward to certify silicon
)
CANARY_TASK_IDS = frozenset({CANARY_TASK_ID, CANARY_DEEP_TASK_ID})


@dataclass(frozen=True)
class CanaryProbeRequest:
    """Sentinel put on the scheduler task_queue by the canary monitor.

    Workers route it to ``runner.health_check()`` instead of ``runner.run()``.
    Frozen dataclass so it pickles cleanly across the multiprocessing queue.
    """

    _task_id: str = field(default=CANARY_TASK_ID)
    stream: bool = field(default=False)
    deep: bool = field(default=False)
