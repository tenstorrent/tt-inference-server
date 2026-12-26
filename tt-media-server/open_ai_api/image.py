# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

from config.constants import ModelRunners
from config.settings import settings
from domain.generation_models import GENERATION_MODELS
from domain.generation_request import GenerationModel, ImageApi, ImageApiError
from domain.image_edit_request import ImageEditRequest
from domain.image_generate_request import ImageGenerateRequest
from domain.image_to_image_request import ImageToImageRequest
import asyncio
import base64
import json
import os
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    Body,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    Security,
    UploadFile,
)
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from model_services.base_service import BaseService
from model_services.generation_service import GenerationService, read_manifest
from pydantic import BaseModel, ValidationError
from resolver.service_resolver import service_resolver
from security.api_key_checker import get_api_key

_LORA_DIR = os.environ.get("LORA_DIR", "/loras")
_LORA_STATE = os.path.join(_LORA_DIR, "active_lora.json")
# FLUX.1 LoRAs run ~20-300 MB; the cap stops a stray upload from filling the
# container disk. Raise LORA_MAX_BYTES for unusually large adapters.
_LORA_MAX_BYTES = int(os.environ.get("LORA_MAX_BYTES", 512 * 1024 * 1024))
_LORA_CHUNK_BYTES = 1024 * 1024
# Upper bound on the LoRA fusion weight, matching ImageGenerateRequest.lora_scale.
_LORA_MAX_SCALE = 2.0
# safetensors caps its JSON header at 100 MB; anything larger is not a real file.
_SAFETENSORS_MAX_HEADER_BYTES = 100 * 1024 * 1024


def _check_safetensors(path: str) -> None:
    """Confirm the upload really is a safetensors file. The format is an 8-byte
    little-endian header length followed by that many bytes of JSON metadata, so
    this reads only the header — never the tensor payload."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise ValueError("file is too small to be a safetensors file")
        header_len = int.from_bytes(raw_len, "little")
        if header_len == 0 or header_len > _SAFETENSORS_MAX_HEADER_BYTES:
            raise ValueError("safetensors header length is out of range")
        if 8 + header_len > size:
            raise ValueError("safetensors header length exceeds the file size")
        try:
            header = json.loads(f.read(header_len))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ValueError("safetensors header is not valid JSON") from e
    if not isinstance(header, dict):
        raise ValueError("safetensors header is not a JSON object")


async def _save_capped(upload: UploadFile, dest: str) -> int:
    """Stream the upload to dest, aborting once it exceeds _LORA_MAX_BYTES.
    Streaming (rather than upload.read() in one shot) keeps an oversized file
    from being buffered in full before the limit is noticed."""
    written = 0
    with open(dest, "wb") as f:
        while chunk := await upload.read(_LORA_CHUNK_BYTES):
            written += len(chunk)
            if written > _LORA_MAX_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"LoRA exceeds the {_LORA_MAX_BYTES} byte limit",
                )
            f.write(chunk)
    return written


generate_image_router = APIRouter()


@generate_image_router.post("/generations")
async def generate_image(
    image_generate_request: ImageGenerateRequest,
    service: BaseService = Depends(service_resolver),
    api_key: str = Security(get_api_key),
):
    """
    Generate an image based on the provided request.

    Returns:
        JSONResponse: The generated images as a list of base64 strings.

    Raises:
        HTTPException: If image generation fails.
    """
    try:
        import time as _time

        _t0 = _time.time()
        result = await service.process_request(image_generate_request)
        _elapsed = round(_time.time() - _t0, 2)
        return JSONResponse(content={"images": result, "generation_time": _elapsed})
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


image_to_image_router = APIRouter()


@image_to_image_router.post("/image-to-image")
async def image_to_image(
    image_to_image_request: ImageToImageRequest,
    service: BaseService = Depends(service_resolver),
    api_key: str = Security(get_api_key),
):
    """
    Generate an image based on the provided request.
    Returns:
        JSONResponse: The generated images as a list of base64 strings.
    Raises:
        HTTPException: If image generation fails.
    """
    try:
        result = await service.process_request(image_to_image_request)
        return JSONResponse(content={"images": result})
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


edit_image_router = APIRouter()


@edit_image_router.post("/edits")
async def edit_image(
    image_edit_request: ImageEditRequest,
    service: BaseService = Depends(service_resolver),
    api_key: str = Security(get_api_key),
):
    """
    Edit an image based on the provided request.
    Returns:
        JSONResponse: The edited images as a list of base64 strings.
    Raises:
        HTTPException: If image editing fails.
    """
    try:
        result = await service.process_request(image_edit_request)
        return JSONResponse(content={"images": result})
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ----------------------------- FLUX.1-Kontext-dev -----------------------------
# Kontext reuses the shared image endpoints — /generations (text->image) and
# /edits (instruction edit; mask is optional and ignored by Kontext) — so it does
# not redefine its own copies. The only Kontext-specific surface is LoRA
# management (/lora/*): upload a FLUX.1 LoRA, record it as active, and rebuild the
# worker with the LoRA fused in. (Optional JP->EN prompt translation ships as a
# web-console add-on in a separate repo, not here.)
lora_router = APIRouter()


@lora_router.post("/lora/apply")
async def lora_apply(
    file: UploadFile = File(...),
    scale: float = Form(1.0),
    name: str = Form(None),
    service: BaseService = Depends(service_resolver),
    api_key: str = Security(get_api_key),
):
    """Upload a FLUX.1 LoRA and activate it. Saves the file, records it as the
    active LoRA, and restarts the device worker so the pipeline is rebuilt with
    the LoRA fused into the transformer. Returns immediately with status
    'rebuilding'; poll /v1/images/lora/status until model_ready is true again (~2-3 min)."""
    # The client-supplied name is kept only as a display label — it never enters
    # a filesystem path. The upload is written to a fixed, server-controlled
    # filename so no user-controlled data is used in a path expression (avoids
    # path traversal; satisfies CodeQL).
    display_name = os.path.basename(name or file.filename or "lora.safetensors")

    # Reject bad metadata before touching the disk.
    if not display_name.endswith(".safetensors"):
        raise HTTPException(status_code=400, detail="LoRA must be a .safetensors file")
    if not 0.0 <= scale <= _LORA_MAX_SCALE:
        raise HTTPException(
            status_code=422,
            detail=f"scale must be between 0.0 and {_LORA_MAX_SCALE}, got {scale}",
        )

    up = os.path.join(_LORA_DIR, "uploaded")
    dest = os.path.join(up, "active_lora.safetensors")
    # Stage under .part and swap only once the file validates, so a rejected
    # upload leaves the currently active LoRA in place.
    staged = dest + ".part"
    try:
        os.makedirs(up, exist_ok=True)
        await _save_capped(file, staged)
        try:
            _check_safetensors(staged)
        except ValueError as e:
            raise HTTPException(
                status_code=400, detail=f"invalid safetensors file: {e}"
            )
        os.replace(staged, dest)
        with open(_LORA_STATE, "w") as f:
            json.dump({"path": dest, "scale": float(scale), "name": display_name}, f)
        await service.deep_reset()  # restart worker -> rebuild pipeline with LoRA
        return JSONResponse(
            content={
                "status": "rebuilding",
                "active": {"name": display_name, "scale": float(scale)},
            }
        )
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.isfile(staged):
            os.remove(staged)


@lora_router.post("/lora/clear")
async def lora_clear(
    service: BaseService = Depends(service_resolver),
    api_key: str = Security(get_api_key),
):
    """Deactivate any LoRA and rebuild the base pipeline (~2-3 min)."""
    try:
        if os.path.isfile(_LORA_STATE):
            os.remove(_LORA_STATE)
        await service.deep_reset()
        return JSONResponse(content={"status": "rebuilding"})
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@lora_router.get("/lora/status")
async def lora_status(
    service: BaseService = Depends(service_resolver),
    api_key: str = Security(get_api_key),
):
    """Current LoRA + whether the worker has finished (re)building."""
    active = None
    if os.path.isfile(_LORA_STATE):
        try:
            d = json.load(open(_LORA_STATE))
            active = {"name": d.get("name"), "scale": d.get("scale")}
        except Exception:
            active = None
    try:
        ready = bool(service.check_is_model_ready().get("model_ready"))
    except Exception:
        ready = False
    return JSONResponse(content={"active": active, "model_ready": ready})


# ----------------------- Generation models, synchronously -----------------------
# /generations, /image-to-image and /edits for a generation model that declares
# an ImageApi, for clients that wait for the image (Console). Each request is
# one ordinary job of the model, made by the model's ImageApi.to_request and
# queued with the /v1/generations jobs; it is waited for here, returned inline
# and deleted. A wait that times out, or a client that leaves, cancels the job
# only if no worker has claimed it: a render is never stopped, and stays at
# GET /v1/jobs/{id}. Which requests a model serves, sizes included, is the
# model's to say, not this module's.

# Well under Console's 120 s request timeout.
SYNC_WAIT_SECONDS = 90.0
_SYNC_POLL_SECONDS = 0.05
_FINAL = ("completed", "failed", "cancelled")


def _renamed(errors, error_fields) -> RequestValidationError:
    """The errors of the model's request, or of its submit, on the body's
    fields."""
    renamed = []
    for error in errors:
        loc = tuple(error.get("loc", ()))
        if loc[:1] == ("body",):
            loc = loc[1:]
        if loc and loc[0] in error_fields:
            loc = (error_fields[loc[0]],)
        elif not loc and "" in error_fields:
            loc = (error_fields[""],)
        renamed.append({**error, "loc": ("body", *loc)})
    return RequestValidationError(renamed)


def _to_request(image_api: ImageApi, body: BaseModel):
    try:
        return image_api.to_request(body)
    except ImageApiError as e:
        raise RequestValidationError(
            [{"loc": ("body", e.field), "msg": str(e), "type": "value_error"}]
        )
    except ValidationError as e:
        raise _renamed(
            e.errors(include_url=False, include_context=False, include_input=False),
            image_api.error_fields,
        )


async def _wait_for_job(
    service: GenerationService,
    job_id: str,
    disconnected: Callable[[], Awaitable[bool]],
) -> dict:
    """The job once it ends; 504 after SYNC_WAIT_SECONDS or when the client
    leaves, cancelling the job only if no worker has claimed it."""
    deadline = time.monotonic() + SYNC_WAIT_SECONDS
    while True:
        metadata = service.get_job_metadata(job_id)
        if metadata is None:
            raise HTTPException(status_code=500, detail=f"Job {job_id} is gone")
        if metadata["status"] in _FINAL:
            return metadata
        gone = await disconnected()
        if gone or time.monotonic() > deadline:
            cancelled = service.cancel_waiting_job(job_id)
            reason = (
                "client disconnected"
                if gone
                else f"not done within {SYNC_WAIT_SECONDS:g} s"
            )
            outcome = (
                "cancelled before it started"
                if cancelled
                else f"it is still rendering: GET /v1/jobs/{job_id}"
            )
            raise HTTPException(
                status_code=504, detail=f"Job {job_id} {reason}; {outcome}"
            )
        await asyncio.sleep(_SYNC_POLL_SECONDS)


def _read_image(result_path: str) -> str:
    (output,) = read_manifest(result_path)
    return base64.b64encode((Path(result_path) / output["file"]).read_bytes()).decode()


async def _render(
    model: GenerationModel,
    service: GenerationService,
    http_request: Request,
    body: BaseModel,
) -> JSONResponse:
    started = time.monotonic()
    request = _to_request(model.image_api, body)
    # The image API's JPEG quality, for any model.
    quality = getattr(body, "image_quality", None)
    if getattr(request, "format", None) == "jpeg" and quality is not None:
        request._image_quality = quality
    try:
        job = await service.submit(request, model.id)
    except RequestValidationError as e:
        raise _renamed(e.errors(), model.image_api.error_fields)
    metadata = await _wait_for_job(service, job["id"], http_request.is_disconnected)
    if metadata["status"] == "failed":
        raise HTTPException(status_code=500, detail=metadata["error"]["message"])
    if metadata["status"] == "cancelled":
        raise HTTPException(status_code=409, detail=f"Job {job['id']} was cancelled")
    try:
        image = await asyncio.to_thread(
            _read_image, service.get_job_result_path(job["id"])
        )
    finally:
        await service.delete_job(job["id"])
    return JSONResponse(
        content={
            "images": [image],
            "generation_time": round(time.monotonic() - started, 2),
        }
    )


class _SyncImageRoute(APIRoute):
    """Answers a 422 without each error's `input`, which FastAPI echoes: for an
    image or a mask, megabytes back to the client."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def route_handler(request: Request):
            try:
                return await handler(request)
            except RequestValidationError as e:
                errors = [
                    {key: value for key, value in error.items() if key != "input"}
                    for error in e.errors()
                ]
                return JSONResponse(
                    status_code=422, content={"detail": jsonable_encoder(errors)}
                )

        return route_handler


_SYNC_ROUTES = (
    ("generations", "/generations", "Generate an image; waits for it."),
    ("image_to_image", "/image-to-image", "Generate from `image`; waits for it."),
    ("edits", "/edits", "Edit `image`; waits for it."),
)


def _add_sync_route(
    router: APIRouter, model: GenerationModel, path: str, body_type, summary: str
) -> None:
    @router.post(path, summary=summary)
    async def render(
        http_request: Request,
        body: Annotated[body_type, Body()],
        service: GenerationService = Depends(service_resolver),
        api_key: str = Security(get_api_key),
    ):
        try:
            return await _render(model, service, http_request, body)
        except (HTTPException, RequestValidationError):
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


def sync_image_router(model: GenerationModel) -> APIRouter:
    """The routes of the model's ImageApi; none for a model without one."""
    router = APIRouter(route_class=_SyncImageRoute)
    if model.image_api is not None:
        for name, path, summary in _SYNC_ROUTES:
            body_type = getattr(model.image_api, name)
            if body_type is not None:
                _add_sync_route(router, model, path, body_type, summary)
    return router


# Mounted beside the generations API.
generation_router = APIRouter()
if settings.model_runner in GENERATION_MODELS:
    generation_router.include_router(
        sync_image_router(GENERATION_MODELS[settings.model_runner])
    )

router = APIRouter()

if settings.model_runner == ModelRunners.TT_SDXL_IMAGE_TO_IMAGE.value:
    router.include_router(image_to_image_router)
elif settings.model_runner == ModelRunners.TT_SDXL_EDIT.value:
    router.include_router(edit_image_router)
elif settings.model_runner == ModelRunners.TT_FLUX_1_KONTEXT_DEV.value:
    # Reuse the shared endpoints for text->image (/generations) and instruction
    # edit (/edits, mask optional); add only the Kontext-specific LoRA routes.
    router.include_router(generate_image_router)
    router.include_router(edit_image_router)
    router.include_router(lora_router)
else:
    router.include_router(generate_image_router)
