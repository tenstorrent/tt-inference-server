# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""The OpenAI Images API for FLUX.3 Image klein: /v1/images/generations takes
the JSON request client.images.generate sends, /v1/images/edits and
/v1/images/image-to-image the multipart request client.images.edit sends. Each
image is one generations-API job, awaited and returned inline as b64_json."""

import asyncio
import base64
import contextlib
import time
from pathlib import Path
from typing import Literal, Optional

from config.constants import ModelRunners
from config.settings import settings
from domain.flux3_image_klein_request import Flux3ImageKleinRequest
from domain.generation_models import GENERATION_MODELS
from domain.generation_request import MAX_SEED, MEDIA_MAX_BYTES
from fastapi import APIRouter, Depends, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from model_services.generation_service import GenerationService, read_manifest
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from resolver.service_resolver import service_resolver
from security.api_key_checker import get_api_key

router = APIRouter(dependencies=[Security(get_api_key)])

SIZE_TIERS = {"1024x1024": "1K", "2048x2048": "2K", "4096x4096": "4K"}
DEFAULT_SIZE = "1024x1024"
MAX_IMAGES = 4
_POLL_SECONDS = 0.05


class OpenAIImageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1)
    n: int = Field(default=1, ge=1, le=MAX_IMAGES)
    size: str = DEFAULT_SIZE
    response_format: Literal["b64_json"] = "b64_json"
    output_format: Literal["png", "jpeg", "webp"] = "png"
    seed: Optional[int] = Field(default=None, ge=0, le=MAX_SEED)
    # OpenAI fields this deployment accepts and ignores.
    model: Optional[str] = None
    quality: Optional[str] = None
    style: Optional[str] = None
    user: Optional[str] = None
    moderation: Optional[str] = None

    @field_validator("size", mode="before")
    @classmethod
    def _size(cls, value):
        value = DEFAULT_SIZE if value in (None, "", "auto") else str(value).lower()
        if value not in SIZE_TIERS:
            raise ValueError(f"size must be one of {', '.join(SIZE_TIERS)} or auto")
        return value

    @field_validator("response_format", mode="before")
    @classmethod
    def _response_format(cls, value):
        if value is None:
            return "b64_json"
        if value != "b64_json":
            raise ValueError("response_format must be 'b64_json' (url is not supported)")
        return value

    @field_validator("output_format", mode="before")
    @classmethod
    def _output_format(cls, value):
        if value is None:
            return "png"
        value = str(value).lower()
        return "jpeg" if value == "jpg" else value


def _body_errors(e: ValidationError, prefix=()) -> RequestValidationError:
    return RequestValidationError(
        [
            {**err, "loc": ("body", *prefix, *err["loc"])}
            for err in e.errors(include_url=False, include_context=False)
        ]
    )


async def _wait_for_image(service: GenerationService, job_id: str) -> bytes:
    status = None
    try:
        while True:
            metadata = service.get_job_metadata(job_id)
            if metadata is None:
                raise HTTPException(status_code=500, detail="the generation job is gone")
            status = metadata["status"]
            if status == "completed":
                break
            if status in ("failed", "cancelled"):
                error = metadata.get("error")
                if isinstance(error, dict):
                    error = error.get("message") or str(error)
                raise HTTPException(
                    status_code=500, detail=error or f"the generation job {status}"
                )
            await asyncio.sleep(_POLL_SECONDS)
        result_path = service.get_job_result_path(job_id)
        output = read_manifest(result_path)[0]
        return await asyncio.to_thread((Path(result_path) / output["file"]).read_bytes)
    except asyncio.CancelledError:
        service.cancel_job(job_id)
        raise
    finally:
        if status in ("completed", "failed", "cancelled"):
            with contextlib.suppress(Exception):
                await service.delete_job(job_id)


async def _generate(
    request: OpenAIImageRequest, images: list[str], service: GenerationService
) -> JSONResponse:
    model = GENERATION_MODELS[settings.model_runner]
    started = time.monotonic()
    data = []
    for index in range(request.n):
        seed = None if request.seed is None else (request.seed + index) % (MAX_SEED + 1)
        try:
            job_request = Flux3ImageKleinRequest(
                prompt=request.prompt,
                images=list(images),
                size=SIZE_TIERS[request.size],
                format=request.output_format,
                seed=seed,
            )
        except ValidationError as e:
            raise _body_errors(e)
        metadata = await service.submit(job_request, model.id)
        image = await _wait_for_image(service, metadata["id"])
        data.append({"b64_json": base64.b64encode(image).decode()})
    return JSONResponse(
        content={
            "created": int(time.time()),
            "data": data,
            "size": request.size,
            "output_format": request.output_format,
            "generation_time": round(time.monotonic() - started, 2),
        }
    )


async def generate_image(
    request: OpenAIImageRequest,
    service: GenerationService = Depends(service_resolver),
) -> JSONResponse:
    return await _generate(request, [], service)


async def _edit_request(request: Request) -> tuple[OpenAIImageRequest, str]:
    if not request.headers.get("content-type", "").startswith("multipart/form-data"):
        raise HTTPException(
            status_code=422,
            detail="send multipart/form-data with an image file, as the OpenAI "
            "Images edit API (client.images.edit) does",
        )
    form = await request.form()
    uploads = form.getlist("image") + form.getlist("image[]")
    if len(uploads) != 1 or isinstance(uploads[0], str):
        raise HTTPException(status_code=422, detail="exactly one image file is supported")
    if "mask" in form:
        raise HTTPException(
            status_code=422, detail="mask is not supported; the edit follows the prompt"
        )
    fields = {
        k: v
        for k, v in form.multi_items()
        if isinstance(v, str) and k not in ("image", "image[]")
    }
    try:
        edit = OpenAIImageRequest(**fields)
    except ValidationError as e:
        raise _body_errors(e)
    data = await uploads[0].read()
    if len(data) > MEDIA_MAX_BYTES["image"]:
        raise HTTPException(
            status_code=413,
            detail=f"An image input is over {MEDIA_MAX_BYTES['image']} bytes",
        )
    content_type = uploads[0].content_type or ""
    if not content_type.startswith("image/"):
        # The server decodes PNG, JPEG and WebP by their content, not this label.
        content_type = "image/png"
    return edit, f"data:{content_type};base64,{base64.b64encode(data).decode()}"


async def edit_image(
    request: Request,
    service: GenerationService = Depends(service_resolver),
) -> JSONResponse:
    edit, image = await _edit_request(request)
    return await _generate(edit, [image], service)


if settings.model_runner == ModelRunners.TT_FLUX_3_IMAGE_KLEIN.value:
    router.add_api_route("/generations", generate_image, methods=["POST"])
    router.add_api_route("/edits", edit_image, methods=["POST"])
    router.add_api_route("/image-to-image", edit_image, methods=["POST"])
