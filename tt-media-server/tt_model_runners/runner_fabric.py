# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

from config.constants import ModelRunners
from config.settings import settings
from tt_model_runners.base_device_runner import BaseDeviceRunner
from utils.logger import TTLogger

AVAILABLE_RUNNERS = {
    ModelRunners.TT_SDXL_TRACE: lambda wid: __import__(
        "tt_model_runners.sdxl_generate_runner_trace",
        fromlist=["TTSDXLGenerateRunnerTrace"],
    ).TTSDXLGenerateRunnerTrace(wid),
    ModelRunners.TT_SDXL_IMAGE_TO_IMAGE: lambda wid: __import__(
        "tt_model_runners.sdxl_image_to_image_runner_trace",
        fromlist=["TTSDXLImageToImageRunner"],
    ).TTSDXLImageToImageRunner(wid),
    ModelRunners.TT_SDXL_EDIT: lambda wid: __import__(
        "tt_model_runners.sdxl_edit_runner_trace", fromlist=["TTSDXLEditRunner"]
    ).TTSDXLEditRunner(wid),
    ModelRunners.TT_SD3_5: lambda wid: __import__(
        "tt_model_runners.dit_runners", fromlist=["TTSD35Runner"]
    ).TTSD35Runner(wid),
    ModelRunners.TT_FLUX_1_DEV: lambda wid: __import__(
        "tt_model_runners.dit_runners", fromlist=["TTFlux1Runner"]
    ).TTFlux1Runner(wid),
    ModelRunners.TT_FLUX_1_SCHNELL: lambda wid: __import__(
        "tt_model_runners.dit_runners", fromlist=["TTFlux1Runner"]
    ).TTFlux1Runner(wid),
    ModelRunners.TT_FLUX_1_KONTEXT_DEV: lambda wid: __import__(
        "tt_model_runners.dit_runners", fromlist=["TTFluxKontextRunner"]
    ).TTFluxKontextRunner(wid),
    ModelRunners.TT_FLUX_3_IMAGE_KLEIN: lambda wid: __import__(
        "tt_model_runners.generation_runners", fromlist=["TTFlux3ImageKleinRunner"]
    ).TTFlux3ImageKleinRunner(wid),
    ModelRunners.TT_FLUX_2_KLEIN_4B: lambda wid: __import__(
        "tt_model_runners.generation_runners", fromlist=["TTFlux2Klein4BRunner"]
    ).TTFlux2Klein4BRunner(wid),
    ModelRunners.TT_MOTIF_IMAGE_6B_PREVIEW: lambda wid: __import__(
        "tt_model_runners.dit_runners", fromlist=["TTMotifImage6BPreviewRunner"]
    ).TTMotifImage6BPreviewRunner(wid),
    ModelRunners.TT_IDEOGRAM_4: lambda wid: __import__(
        "tt_model_runners.generation_runners", fromlist=["TTIdeogram4Runner"]
    ).TTIdeogram4Runner(wid),
    ModelRunners.TT_QWEN_IMAGE: lambda wid: __import__(
        "tt_model_runners.dit_runners", fromlist=["TTQwenImageRunner"]
    ).TTQwenImageRunner(wid),
    ModelRunners.TT_QWEN_IMAGE_2512: lambda wid: __import__(
        "tt_model_runners.dit_runners", fromlist=["TTQwenImage2512Runner"]
    ).TTQwenImageRunner(wid),
    ModelRunners.TT_QWEN_IMAGE_EDIT_2511: lambda wid: __import__(
        "tt_model_runners.generation_runners", fromlist=["TTQwenImageEdit2511Runner"]
    ).TTQwenImageEdit2511Runner(wid),
    ModelRunners.TT_MOCHI_1: lambda wid: __import__(
        "tt_model_runners.dit_runners", fromlist=["TTMochi1Runner"]
    ).TTMochi1Runner(wid),
    ModelRunners.TT_WAN_2_2: lambda wid: __import__(
        "tt_model_runners.dit_runners", fromlist=["TTWan22Runner"]
    ).TTWan22Runner(wid),
    ModelRunners.TT_WAN_2_2_T2V_PRODIA: lambda wid: __import__(
        "tt_model_runners.dit_runners", fromlist=["TTWan22T2VProdiaRunner"]
    ).TTWan22T2VProdiaRunner(wid),
    ModelRunners.TT_WAN_2_2_I2V: lambda wid: __import__(
        "tt_model_runners.generation_runners", fromlist=["TTWan22I2VA14BRunner"]
    ).TTWan22I2VA14BRunner(wid),
    ModelRunners.TT_WAN_2_2_I2V_PRODIA: lambda wid: __import__(
        "tt_model_runners.dit_runners", fromlist=["TTWan22I2VProdiaRunner"]
    ).TTWan22I2VProdiaRunner(wid),
    ModelRunners.TT_WAN_2_2_I2V_ANISORA: lambda wid: __import__(
        "tt_model_runners.dit_runners", fromlist=["TTWan22I2VAniSoraRunner"]
    ).TTWan22I2VAniSoraRunner(wid),
    ModelRunners.TT_WAN_2_2_I2V_DISTILL: lambda wid: __import__(
        "tt_model_runners.dit_runners", fromlist=["TTWan22I2VDistillRunner"]
    ).TTWan22I2VDistillRunner(wid),
    ModelRunners.TT_WAN_2_2_I2V_LORA: lambda wid: __import__(
        "tt_model_runners.dit_runners", fromlist=["TTWan22I2VLoRARunner"]
    ).TTWan22I2VLoRARunner(wid),
    ModelRunners.TT_WAN_2_2_I2V_LIGHTNING: lambda wid: __import__(
        "tt_model_runners.dit_runners", fromlist=["TTWan22I2VLightningRunner"]
    ).TTWan22I2VLightningRunner(wid),
    ModelRunners.TT_LTX_2_3_DISTILLED: lambda wid: __import__(
        "tt_model_runners.generation_runners", fromlist=["TTLtx23DistilledRunner"]
    ).TTLtx23DistilledRunner(wid),
    ModelRunners.TT_MINIMAX_H3_FL2VA: lambda wid: __import__(
        "tt_model_runners.generation_runners", fromlist=["TTMiniMaxH3Runner"]
    ).TTMiniMaxH3Runner(wid),
    ModelRunners.TT_MINIMAX_H3_REF2VA: lambda wid: __import__(
        "tt_model_runners.generation_runners", fromlist=["TTMiniMaxH3Ref2VARunner"]
    ).TTMiniMaxH3Ref2VARunner(wid),
    ModelRunners.TT_MINIMAX_H3_FL2VA_LIGHTX2V: lambda wid: __import__(
        "tt_model_runners.generation_runners", fromlist=["TTMiniMaxH3TurboRunner"]
    ).TTMiniMaxH3TurboRunner(wid),
    ModelRunners.TT_MINIMAX_H3_REF2VA_LIGHTX2V: lambda wid: __import__(
        "tt_model_runners.generation_runners",
        fromlist=["TTMiniMaxH3TurboRef2VARunner"],
    ).TTMiniMaxH3TurboRef2VARunner(wid),
    ModelRunners.TT_MINIMAX_H3_FL2VA_HYPERFLOW: lambda wid: __import__(
        "tt_model_runners.generation_runners",
        fromlist=["TTMiniMaxH3HyperFlowRunner"],
    ).TTMiniMaxH3HyperFlowRunner(wid),
    ModelRunners.TT_MINIMAX_H3_REF2VA_HYPERFLOW: lambda wid: __import__(
        "tt_model_runners.generation_runners",
        fromlist=["TTMiniMaxH3HyperFlowRef2VARunner"],
    ).TTMiniMaxH3HyperFlowRef2VARunner(wid),
    ModelRunners.TT_MINIMAX_H3_FL2VA_HYPERFLOW_FLASH: lambda wid: __import__(
        "tt_model_runners.generation_runners",
        fromlist=["TTMiniMaxH3HyperFlowFlashRunner"],
    ).TTMiniMaxH3HyperFlowFlashRunner(wid),
    ModelRunners.TT_MINIMAX_H3_REF2VA_HYPERFLOW_FLASH: lambda wid: __import__(
        "tt_model_runners.generation_runners",
        fromlist=["TTMiniMaxH3HyperFlowFlashRef2VARunner"],
    ).TTMiniMaxH3HyperFlowFlashRef2VARunner(wid),
    ModelRunners.TT_MINIMAX_H3_T2VA_FASTH3: lambda wid: __import__(
        "tt_model_runners.generation_runners",
        fromlist=["TTMiniMaxH3FastRunner"],
    ).TTMiniMaxH3FastRunner(wid),
    ModelRunners.TT_MINIMAX_H3_REF2VA_FASTH3_OMNI: lambda wid: __import__(
        "tt_model_runners.generation_runners",
        fromlist=["TTMiniMaxH3FastOmniRef2VARunner"],
    ).TTMiniMaxH3FastOmniRef2VARunner(wid),
    ModelRunners.TT_WHISPER: lambda wid: __import__(
        "tt_model_runners.whisper_runner", fromlist=["TTWhisperRunner"]
    ).TTWhisperRunner(wid),
    ModelRunners.VLLMForge: lambda wid: __import__(
        "tt_model_runners.vllm_runner", fromlist=["VLLMForgeRunner"]
    ).VLLMForgeRunner(wid),
    ModelRunners.BGELargeEN_V1_5: lambda wid: __import__(
        "tt_model_runners.embedding_runner", fromlist=["BGELargeENRunner"]
    ).BGELargeENRunner(wid),
    ModelRunners.BGEM3: lambda wid: __import__(
        "tt_model_runners.embedding_runner", fromlist=["BGEM3Runner"]
    ).BGEM3Runner(wid),
    ModelRunners.LLM_TEST: lambda wid: __import__(
        "tt_model_runners.llm_test_runner", fromlist=["LLMTestRunner"]
    ).LLMTestRunner(wid),
    ModelRunners.QWEN_EMBEDDING_8B: lambda wid: __import__(
        "tt_model_runners.embedding_runner",
        fromlist=["Qwen3Embedding8BRunner"],
    ).Qwen3Embedding8BRunner(wid),
    ModelRunners.TT_YOLOV4: lambda wid: __import__(
        "tt_model_runners.yolov4_runner", fromlist=["TTYolov4Runner"]
    ).TTYolov4Runner(wid),
    ModelRunners.VLLMForge_QWEN_EMBEDDING: lambda wid: __import__(
        "tt_model_runners.vllm_forge_qwen_embedding_runner",
        fromlist=["VLLMForgeEmbeddingQwenRunner"],
    ).VLLMForgeEmbeddingQwenRunner(wid),
    ModelRunners.VLLMForge_QWEN_EMBEDDING_0_6B: lambda wid: __import__(
        "tt_model_runners.vllm_forge_qwen_embedding_runner",
        fromlist=["VLLMForgeEmbeddingQwenRunner"],
    ).VLLMForgeEmbeddingQwenRunner(wid),
    ModelRunners.VLLMForge_BGE_M3: lambda wid: __import__(
        "tt_model_runners.vllm_forge_qwen_embedding_runner",
        fromlist=["VLLMForgeEmbeddingQwenRunner"],
    ).VLLMForgeEmbeddingQwenRunner(wid),
    ModelRunners.VLLMForge_LLAMA_70B: lambda wid: __import__(
        "tt_model_runners.vllm_forge_llama_70b",
        fromlist=["VLLMForgeLlama70BRunner"],
    ).VLLMForgeLlama70BRunner(wid),
    ModelRunners.VLLMForge_GEMMA4_31B: lambda wid: __import__(
        "tt_model_runners.vllm_forge_gemma4_31b",
        fromlist=["VLLMForgeGemma4_31BRunner"],
    ).VLLMForgeGemma4_31BRunner(wid),
    ModelRunners.VLLMForge_QWEN_32B: lambda wid: __import__(
        "tt_model_runners.vllm_forge_qwen_32b",
        fromlist=["VLLMForgeQwen32BRunner"],
    ).VLLMForgeQwen32BRunner(wid),
    ModelRunners.VLLMForge_MISTRAL_SMALL_31_24B: lambda wid: __import__(
        "tt_model_runners.vllm_forge_mistral_small_31_24b",
        fromlist=["VLLMForgeMistralSmall31_24BRunner"],
    ).VLLMForgeMistralSmall31_24BRunner(wid),
    ModelRunners.TT_XLA_RESNET: lambda wid: __import__(
        "tt_model_runners.forge_runners.runners", fromlist=["ForgeResnetRunner"]
    ).ForgeResnetRunner(wid),
    ModelRunners.TT_XLA_VOVNET: lambda wid: __import__(
        "tt_model_runners.forge_runners.runners", fromlist=["ForgeVovnetRunner"]
    ).ForgeVovnetRunner(wid),
    ModelRunners.TT_XLA_MOBILENETV2: lambda wid: __import__(
        "tt_model_runners.forge_runners.runners", fromlist=["ForgeMobilenetv2Runner"]
    ).ForgeMobilenetv2Runner(wid),
    ModelRunners.TT_XLA_EFFICIENTNET: lambda wid: __import__(
        "tt_model_runners.forge_runners.runners", fromlist=["ForgeEfficientnetRunner"]
    ).ForgeEfficientnetRunner(wid),
    ModelRunners.TT_XLA_SEGFORMER: lambda wid: __import__(
        "tt_model_runners.forge_runners.runners", fromlist=["ForgeSegformerRunner"]
    ).ForgeSegformerRunner(wid),
    ModelRunners.TT_XLA_UNET: lambda wid: __import__(
        "tt_model_runners.forge_runners.runners", fromlist=["ForgeUnetRunner"]
    ).ForgeUnetRunner(wid),
    ModelRunners.TT_XLA_VIT: lambda wid: __import__(
        "tt_model_runners.forge_runners.runners", fromlist=["ForgeVitRunner"]
    ).ForgeVitRunner(wid),
    ModelRunners.TT_XLA_YOLOX_NANO: lambda wid: __import__(
        "tt_model_runners.forge_runners.runners", fromlist=["ForgeYoloxNanoRunner"]
    ).ForgeYoloxNanoRunner(wid),
    ModelRunners.TRAINING_GEMMA_LORA: lambda wid: __import__(
        "tt_model_runners.forge_training_runners.training_gemma_lora_runner",
        fromlist=["TrainingGemmaLoraRunner"],
    ).TrainingGemmaLoraRunner(wid),
    ModelRunners.LORA_SINGLE_CHIP: lambda wid: __import__(
        "tt_model_runners.forge_runners.lora_single_chip_runner",
        fromlist=["LoraSingleChipRunner"],
    ).LoraSingleChipRunner(wid),
    ModelRunners.TRAINING_LORA: lambda wid: __import__(
        "tt_model_runners.forge_training_runners.training_lora_runner",
        fromlist=["TrainingLoraRunner"],
    ).TrainingLoraRunner(wid),
    ModelRunners.TRAINER_TRAINING_LORA: lambda wid: __import__(
        "tt_model_runners.forge_training_runners.trainer_training_lora_runner",
        fromlist=["TrainerTrainingLoraRunner"],
    ).TrainerTrainingLoraRunner(wid),
    ModelRunners.MOCK: lambda wid: __import__(
        "tt_model_runners.mock_runner", fromlist=["MockRunner"]
    ).MockRunner(wid),
    ModelRunners.TT_SPEECHT5_TTS: lambda wid: __import__(
        "tt_model_runners.speecht5_runner", fromlist=["TTSpeechT5Runner"]
    ).TTSpeechT5Runner(wid),
    ModelRunners.TT_XLA_SDXL: lambda wid: __import__(
        "tt_model_runners.forge_runners.sdxl_forge_runner",
        fromlist=["SDXLForgeRunner"],
    ).SDXLForgeRunner(wid),
    ModelRunners.TT_Z_IMAGE_TURBO: lambda wid: __import__(
        "tt_model_runners.z_image_turbo_runner",
        fromlist=["ZImageTurboRunner"],
    ).ZImageTurboRunner(wid),
}


def get_device_runner(worker_id: str) -> BaseDeviceRunner:
    _logger = TTLogger()
    model_runner = settings.model_runner
    _logger.info(
        f"get_device_runner: worker_id={worker_id!r}, model_runner={model_runner!r}"
    )
    try:
        model_runner_enum = ModelRunners(model_runner)
        runner = AVAILABLE_RUNNERS[model_runner_enum](worker_id)
        _logger.info(
            f"get_device_runner: created {type(runner).__name__} for worker {worker_id}"
        )
        return runner
    except ValueError:
        raise ValueError(f"Unknown model runner: {model_runner}")
    except KeyError:
        raise ValueError(
            f"Unsupported model runner: {model_runner}. Available: {', '.join(AVAILABLE_RUNNERS.keys())}"
        )
    except ImportError as e:
        raise ImportError(f"Failed to load model runner {model_runner}: {e}")
    except Exception as e:
        raise RuntimeError(f"Failed to create model runner {model_runner}: {e}")
