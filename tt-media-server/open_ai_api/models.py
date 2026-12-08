# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import os

from config.constants import ModelRunners, ModelServices
from config.settings import settings
from domain.base_request import BaseRequest
from domain.generation_models import GENERATION_MODELS
from domain.ideogram46_sync_request import Ideogram46ImageRequest
from domain.image_edit_request import ImageEditRequest
from domain.image_generate_request import BaseImageRequest, ImageGenerateRequest
from domain.image_to_image_request import ImageToImageRequest
from fastapi import APIRouter

router = APIRouter()

MODEL_RUNNER_TO_REQUEST_MAP = {
    ModelRunners.TT_SDXL_TRACE.value: ImageGenerateRequest,
    ModelRunners.TT_SDXL_IMAGE_TO_IMAGE.value: ImageToImageRequest,
    ModelRunners.TT_SDXL_EDIT.value: ImageEditRequest,
    ModelRunners.TT_SD3_5.value: BaseImageRequest,
    ModelRunners.TT_FLUX_1_DEV.value: BaseImageRequest,
    ModelRunners.TT_FLUX_1_SCHNELL.value: BaseImageRequest,
    ModelRunners.TT_MOTIF_IMAGE_6B_PREVIEW.value: BaseImageRequest,
    ModelRunners.TT_QWEN_IMAGE.value: BaseImageRequest,
    ModelRunners.TT_QWEN_IMAGE_2512.value: BaseImageRequest,
}

V1_MODEL_CREATED_TIMESTAMP = 1700000000
V1_MODEL_OWNED_BY = "tenstorrent"


def _resolve_image_request_model():
    return MODEL_RUNNER_TO_REQUEST_MAP.get(settings.model_runner, BaseRequest)


@router.api_route("/v1/models", methods=["GET", "HEAD"])
def list_models():
    """
    List current model. OpenAI-compatible endpoint.
    See: https://platform.openai.com/docs/api-reference/models/list
    """
    if settings.model_service == "llm":
        model_id = settings.vllm.model
    else:
        model_id = settings.model_weights_path
    # SERVED_MODEL_NAME decouples the console/API display name from the checkpoint
    # path in settings.model_weights_path (which is also the HF download ref).
    model_id = os.environ.get("SERVED_MODEL_NAME") or model_id
    if not model_id:
        return {"object": "list", "data": []}

    model_entry = {
        "id": model_id,
        "object": "model",
        "created": V1_MODEL_CREATED_TIMESTAMP,
        "owned_by": V1_MODEL_OWNED_BY,
    }

    if settings.model_service == ModelServices.IMAGE.value:
        model_entry["id"] = settings.model_runner
        model_entry["schema"] = _resolve_image_request_model().model_json_schema()
    elif settings.model_service == ModelServices.GENERATION.value:
        model = GENERATION_MODELS[settings.model_runner]
        model_entry["id"] = model.id
        # Ideogram 4.6's clients (Console) find its features here and call the
        # synchronous /v1/images routes; /openapi.json has /v1/generations too.
        request = (
            Ideogram46ImageRequest
            if settings.model_runner == ModelRunners.TT_IDEOGRAM_4_6.value
            else model.request
        )
        model_entry["schema"] = request.model_json_schema()

    return {"object": "list", "data": [model_entry]}
