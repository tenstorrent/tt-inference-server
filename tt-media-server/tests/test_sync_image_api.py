# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""The synchronous /v1/images/generations, /image-to-image and /edits of a
generation model that declares an ImageApi: an ordinary job, waited for and
returned inline, with a fake device. A fake model covers the routes; Ideogram
4 is the model on main that serves them."""

import asyncio
import base64
import importlib
import importlib.util
import json
import pathlib
import threading
from io import BytesIO
from types import SimpleNamespace
from typing import Literal, Optional

import domain.ideogram4_request as ideogram_request
import httpx
import pytest
from domain.generation_request import (
    Count,
    GenerationModel,
    GenerationRequest,
    ImageApi,
    ImageApiError,
    ImageApiFields,
    ImageFormat,
    Media,
    Seed,
)
from domain.image_edit_request import ImageEditRequest
from domain.image_generate_request import BaseImageRequest
from domain.image_to_image_request import ImageToImageRequest
from fastapi import FastAPI
from PIL import Image
from pydantic import Field

from tests.test_generations_api import (
    _CAPTION,
    _ENHANCED,
    _ENHANCED_PROMPT,
    _data_uri,
    _FakeDevice,
    _FakeEnhancer,
    _use_enhancer,
)

# --- A fake generation model ----------------------------------------------------


class _FakeRequest(GenerationRequest):
    OUTPUT_TYPE = "image"
    MEDIA_FIELDS = ("images",)

    prompt: str = Field(min_length=1)
    images: list[Media] = Field(default_factory=list)
    count: Count = 1
    size: Literal["64x64", "96x64"] = "64x64"
    format: ImageFormat = "png"
    seed: Optional[Seed] = None

    def output_size(self) -> tuple[int, int]:
        width, height = self.size.split("x")
        return int(width), int(height)

    @classmethod
    def warmup_sizes(cls) -> list[tuple[int, int]]:
        return [(64, 64), (96, 64)]

    def media_errors(self):
        sizes = self._image_sizes.get("images", [])
        if any(width < 32 for width, _ in sizes):
            return [("images", 0, "too small")]
        return []


class _FakeSize(BaseImageRequest):
    # The image API's own bounds start at 256.
    width: Optional[int] = None
    height: Optional[int] = None


class _FakeGenerate(ImageApiFields, _FakeSize):
    pass


class _FakeImageToImage(ImageApiFields, _FakeSize, ImageToImageRequest):
    pass


class _FakeEdit(ImageApiFields, _FakeSize, ImageEditRequest):
    pass


def _fake_to_request(body) -> _FakeRequest:
    if getattr(body, "mask", None):
        raise ImageApiError("mask", "the fake model takes no mask")
    fields = {
        "prompt": body.prompt,
        "seed": body.seed,
        "format": (body.image_return_format or "JPEG").lower(),
    }
    if body.width is not None:
        fields["size"] = f"{body.width}x{body.height}"
    image = getattr(body, "image", None)
    if image is not None:
        fields["images"] = [
            image if image.startswith("data:") else "data:image/png;base64," + image
        ]
    return _FakeRequest(**fields)


_FAKE = GenerationModel(
    id="example/fake",
    request=_FakeRequest,
    title="Fake",
    summary="Submit a fake job",
    example={"prompt": "p"},
    image_api=ImageApi(
        to_request=_fake_to_request,
        generations=_FakeGenerate,
        image_to_image=_FakeImageToImage,
        edits=_FakeEdit,
        error_fields={"images": "image", "size": "width"},
    ),
)


# --- The app --------------------------------------------------------------------


class _ClaimingDevice(_FakeDevice):
    """Publishes its claim while it renders, as a device worker does."""

    async def process(self, request):
        start = request._start_event.set

        def claim():
            request._worker_assignment.identity = ("worker", 0)
            start()

        request._start_event.set = claim
        try:
            return await super().process(request)
        finally:
            request._worker_assignment.identity = None


def _settings():
    """The settings object image.py and models.py read now: another test module
    may have reloaded config.settings since this one was imported."""
    return importlib.import_module("config.settings").settings


def _image_module(monkeypatch, runner: str = "tt-ideogram-4"):
    monkeypatch.setattr(_settings(), "model_runner", runner)
    path = pathlib.Path(__file__).resolve().parents[1] / "open_ai_api" / "image.py"
    spec = importlib.util.spec_from_file_location("image_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
async def sync_app(monkeypatch, tmp_path):
    """build(model) -> (client, device, service, module), serving the model's
    synchronous image routes."""
    from model_services.generation_service import GenerationService
    from resolver.service_resolver import service_resolver
    from security.api_key_checker import get_api_key
    from utils.job_manager import JobManager

    monkeypatch.setenv("TT_GENERATIONS_DIR", str(tmp_path))
    monkeypatch.setattr(
        "utils.job_manager.get_settings",
        lambda: SimpleNamespace(
            enable_job_persistence=False,
            max_queue_size=10,
            max_jobs=10,
            job_cleanup_interval_seconds=3600,
            job_retention_seconds=3600,
            job_max_stuck_time_seconds=3600,
        ),
    )
    module = _image_module(monkeypatch)
    built = []

    def build(model: GenerationModel = _FAKE):
        device = _ClaimingDevice()
        service = object.__new__(GenerationService)
        service.scheduler = device
        service.logger = SimpleNamespace(
            error=lambda *_: None, info=lambda *_: None, warning=lambda *_: None
        )
        service._job_manager = JobManager()
        service._processManager = SimpleNamespace(
            Event=threading.Event, Namespace=SimpleNamespace
        )
        service._createStartEvent = lambda: asyncio.Event()
        service.process = device.process
        app = FastAPI()
        app.include_router(module.sync_image_router(model), prefix="/v1/images")
        app.dependency_overrides[service_resolver] = lambda: service
        app.dependency_overrides[get_api_key] = lambda: None
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        built.append((client, service))
        return client, device, service, module

    yield build
    for client, service in built:
        await service._job_manager.shutdown()
        await client.aclose()


def _decoded(response) -> Image.Image:
    (image,) = response.json()["images"]
    return Image.open(BytesIO(base64.b64decode(image)))


async def _wait_completed(service, job_id: str) -> None:
    for _ in range(300):
        if service.get_job_metadata(job_id)["status"] == "completed":
            return
        await asyncio.sleep(0.01)
    raise AssertionError(service.get_job_metadata(job_id))


# --- The routes, over the fake model -------------------------------------------


@pytest.mark.parametrize(
    ("size", "image_format", "expected"),
    [
        ({}, "JPEG", (64, 64)),
        ({"width": 96, "height": 64}, "PNG", (96, 64)),
    ],
)
async def test_generations_waits_for_the_image(sync_app, size, image_format, expected):
    client, device, service, _ = sync_app()
    response = await client.post(
        "/v1/images/generations",
        json={
            "prompt": "a lighthouse",
            "seed": 7,
            "image_return_format": image_format,
            **size,
        },
    )
    assert response.status_code == 200, response.text
    assert set(response.json()) == {"images", "generation_time"}
    image = _decoded(response)
    assert (image.format, image.size) == (image_format, expected)
    (request,) = device.requests
    assert (request.prompt, request._seed, request.images) == ("a lighthouse", 7, [])
    # Returned, so not kept as a job.
    assert service.get_all_jobs_metadata() == []


def _bare_base64(width: int, height: int) -> str:
    return _data_uri(width, height).split(",", 1)[1]


@pytest.mark.parametrize("route", ["image-to-image", "edits"])
@pytest.mark.parametrize("encode", [_bare_base64, _data_uri])
async def test_image_is_the_models_input(sync_app, route, encode):
    client, device, service, _ = sync_app()
    response = await client.post(
        f"/v1/images/{route}",
        json={"prompt": "make it night", "image": encode(40, 30), "strength": 0.3},
    )
    assert response.status_code == 200, response.text
    assert _decoded(response).size == (64, 64)
    (request,) = device.requests
    assert request._image_sizes == {"images": [(40, 30)]}
    assert service.get_all_jobs_metadata() == []


async def test_an_unserved_size_is_the_models_422_on_width(sync_app):
    client, device, _, _ = sync_app()
    response = await client.post(
        "/v1/images/generations",
        json={"prompt": "a lighthouse", "width": 128, "height": 128},
    )
    assert response.status_code == 422, response.text
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "width"]
    assert device.requests == []


@pytest.mark.parametrize("count", [2, 4])
async def test_one_image_per_request(sync_app, count):
    client, device, _, _ = sync_app()
    response = await client.post(
        "/v1/images/generations",
        json={"prompt": "a lighthouse", "number_of_images": count},
    )
    assert response.status_code == 422, response.text
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "number_of_images"]
    assert "1 image per request" in error["msg"]
    assert device.requests == []


async def test_the_models_own_refusal_names_its_field(sync_app):
    client, device, _, _ = sync_app()
    response = await client.post(
        "/v1/images/edits",
        json={"prompt": "x", "image": _data_uri(), "mask": _data_uri()},
    )
    assert response.status_code == 422, response.text
    assert response.json()["detail"] == [
        {
            "loc": ["body", "mask"],
            "msg": "the fake model takes no mask",
            "type": "value_error",
        }
    ]
    assert device.requests == []


@pytest.mark.parametrize(
    ("image", "message"),
    [
        (base64.b64encode(b"nope").decode(), "not a decodable"),
        (_bare_base64(16, 16), "too small"),
    ],
    ids=["undecodable", "media-error"],
)
async def test_a_refused_image_is_422_on_image(sync_app, image, message):
    client, device, _, _ = sync_app()
    response = await client.post(
        "/v1/images/image-to-image", json={"prompt": "x", "image": image}
    )
    assert response.status_code == 422, response.text
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "image"]
    assert message in error["msg"]
    assert device.requests == []


@pytest.mark.parametrize(
    ("route", "fields", "field"),
    [
        ("edits", {"strength": 5.0}, "strength"),
        ("image-to-image", {"strength": 5.0, "seed": "x" * 1_000_000}, "seed"),
    ],
)
async def test_a_422_does_not_echo_the_input(sync_app, route, fields, field):
    client, _, _, _ = sync_app()
    response = await client.post(
        f"/v1/images/{route}",
        json={"prompt": "x", "image": "i" * 1_000_000, **fields},
    )
    assert response.status_code == 422, response.text[:500]
    assert len(response.content) < 2_000
    errors = response.json()["detail"]
    assert field in {error["loc"][1] for error in errors}
    assert all("input" not in error and error["msg"] for error in errors)


async def _claimed(device) -> None:
    for _ in range(300):
        if device.requests and device.requests[-1]._worker_assignment.identity:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("no worker claimed the job")


async def test_a_wait_past_the_timeout_leaves_a_render_running(sync_app, monkeypatch):
    client, device, service, module = sync_app()
    monkeypatch.setattr(module, "SYNC_WAIT_SECONDS", 0.2)
    device.delay = 1.0
    response = await client.post(
        "/v1/images/generations", json={"prompt": "a lighthouse"}
    )
    assert response.status_code == 504, response.text
    assert "still rendering: GET /v1/jobs/" in response.text
    (job,) = service.get_all_jobs_metadata()
    await _wait_completed(service, job["id"])


async def test_a_wait_past_the_timeout_cancels_a_job_still_queued(
    sync_app, monkeypatch
):
    client, device, service, module = sync_app()
    monkeypatch.setattr(module, "SYNC_WAIT_SECONDS", 0.2)
    device.queued = 1.0
    response = await client.post(
        "/v1/images/generations", json={"prompt": "a lighthouse"}
    )
    assert response.status_code == 504, response.text
    assert "cancelled before it started" in response.text
    (job,) = service.get_all_jobs_metadata()
    assert job["status"] == "cancelled"


@pytest.mark.parametrize(("queued", "status"), [(0.0, "completed"), (1.0, "cancelled")])
async def test_a_client_that_leaves_never_stops_a_render(sync_app, queued, status):
    _, device, service, module = sync_app()
    device.queued, device.delay = queued, 0.3
    job = await service.submit(_FakeRequest(prompt="a lighthouse"), _FAKE.id)
    if not queued:
        await _claimed(device)

    async def gone():
        return True

    with pytest.raises(module.HTTPException) as error:
        await module._wait_for_job(service, job["id"], gone)
    assert error.value.status_code == 504
    assert "client disconnected" in error.value.detail
    if status == "completed":
        await _wait_completed(service, job["id"])
    else:
        assert service.get_job_metadata(job["id"])["status"] == "cancelled"


async def test_a_failed_job_is_500(sync_app):
    client, device, service, _ = sync_app()
    device.error = RuntimeError("device fell over")
    response = await client.post(
        "/v1/images/generations", json={"prompt": "a lighthouse"}
    )
    assert response.status_code == 500
    assert response.json() == {"detail": "device fell over"}
    (job,) = service.get_all_jobs_metadata()
    assert job["status"] == "failed"


async def test_a_cancelled_job_is_409(sync_app):
    client, device, service, _ = sync_app()
    device.delay = 0.5
    waiting = asyncio.ensure_future(
        client.post("/v1/images/generations", json={"prompt": "a lighthouse"})
    )
    for _ in range(300):
        if jobs := service.get_all_jobs_metadata():
            break
        await asyncio.sleep(0.01)
    (job,) = jobs
    assert service.cancel_job(job["id"]) is not None
    response = await waiting
    assert response.status_code == 409, response.text
    assert "was cancelled" in response.text


def test_a_model_without_an_image_api_serves_no_routes(monkeypatch):
    module = _image_module(monkeypatch)
    model = GenerationModel(
        id="example/none", request=_FakeRequest, title="t", summary="s", example={}
    )
    assert module.sync_image_router(model).routes == []


async def test_a_route_the_model_does_not_declare_is_404(sync_app):
    from dataclasses import replace

    generations_only = replace(
        _FAKE, image_api=replace(_FAKE.image_api, image_to_image=None, edits=None)
    )
    client, _, _, _ = sync_app(generations_only)
    for route in ("image-to-image", "edits"):
        response = await client.post(
            f"/v1/images/{route}", json={"prompt": "x", "image": _data_uri()}
        )
        assert response.status_code == 404


def _mounted_paths(module) -> set[str]:
    app = FastAPI()
    app.include_router(module.generation_router, prefix="/v1/images")
    return set(app.openapi()["paths"])


@pytest.mark.parametrize(
    ("runner", "paths"),
    [
        ("tt-ideogram-4", {"/v1/images/generations"}),
        (
            "tt-flux-3-image-klein",
            {
                "/v1/images/generations",
                "/v1/images/image-to-image",
                "/v1/images/edits",
            },
        ),
        ("tt-ltx-2.3-distilled", set()),
        ("tt-sdxl-trace", set()),
    ],
)
def test_the_served_models_image_api_is_mounted(monkeypatch, runner, paths):
    assert _mounted_paths(_image_module(monkeypatch, runner)) == paths


# --- Ideogram 4 -----------------------------------------------------------------


@pytest.fixture
async def ideogram(sync_app, monkeypatch):
    """Ideogram 4 on a 4x8 mesh, without a prompt enhancer."""
    monkeypatch.setattr(
        ideogram_request,
        "get_settings",
        lambda: SimpleNamespace(device_mesh_shape=(4, 8)),
    )
    _use_enhancer(monkeypatch, None)
    return sync_app(ideogram_request.IDEOGRAM_4)


_SIZES = [
    (tier, ratio, shape)
    for tier, ratios in ideogram_request.IDEOGRAM_SIZES.items()
    for ratio, shape in ratios.items()
]


@pytest.mark.parametrize(("tier", "ratio", "shape"), _SIZES)
async def test_ideogram_takes_each_served_size(ideogram, tier, ratio, shape):
    client, device, service, _ = ideogram
    response = await client.post(
        "/v1/images/generations",
        json={
            "prompt": json.dumps(_CAPTION),
            "width": shape[0],
            "height": shape[1],
            "image_return_format": "PNG",
        },
    )
    assert response.status_code == 200, response.text
    image = _decoded(response)
    assert (image.format, image.size) == ("PNG", shape)
    (request,) = device.requests
    assert (request.size, request.aspect_ratio) == (tier, ratio)
    assert service.get_all_jobs_metadata() == []


async def test_ideogram_ignores_what_it_does_not_take(ideogram):
    # As Console sends them.
    client, device, _, _ = ideogram
    response = await client.post(
        "/v1/images/generations",
        json={
            "prompt": json.dumps(_CAPTION),
            "negative_prompt": "dogs",
            "num_inference_steps": 4,
            "guidance_scale": 0.0,
            "number_of_images": 1,
            "image_return_format": "JPEG",
            "lora_path": "some/lora",
            "lora_scale": 0.5,
        },
    )
    assert response.status_code == 200, response.text
    (request,) = device.requests
    assert request.model_dump(exclude={"structured_prompt"}) == {
        "prompt": None,
        "count": 1,
        "aspect_ratio": "1:1",
        "size": "2K",
        "format": "jpeg",
        "seed": None,
        "rendering_speed": "default",
    }
    assert request.structured_prompt is not None


async def test_ideogram_lists_its_sizes_for_one_it_does_not_serve(ideogram):
    client, device, _, _ = ideogram
    response = await client.post(
        "/v1/images/generations",
        json={"prompt": "a lighthouse", "width": 1000, "height": 999},
    )
    assert response.status_code == 422, response.text
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "width"]
    for _, _, (width, height) in _SIZES:
        assert f"{width}x{height}" in error["msg"]
    assert device.requests == []


@pytest.mark.parametrize(
    "prompt",
    ['{"high_level_description": "A dog",', '{"high_level_description": "A dog"}'],
    ids=["not-json", "not-a-caption"],
)
async def test_ideogram_a_bad_caption_is_422_on_prompt(ideogram, prompt):
    client, device, _, _ = ideogram
    response = await client.post("/v1/images/generations", json={"prompt": prompt})
    assert response.status_code == 422, response.text
    errors = response.json()["detail"]
    assert {tuple(error["loc"][:2]) for error in errors} == {("body", "prompt")}
    assert device.requests == []


async def test_ideogram_plain_words_need_the_prompt_enhancer(ideogram):
    client, device, _, _ = ideogram
    response = await client.post(
        "/v1/images/generations", json={"prompt": "an open sign"}
    )
    assert response.status_code == 422, response.text
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "prompt"]
    assert device.requests == []


async def test_ideogram_plain_words_go_to_the_prompt_enhancer(ideogram, monkeypatch):
    client, device, _, _ = ideogram
    enhancer = _FakeEnhancer(_ENHANCED)
    _use_enhancer(monkeypatch, enhancer)
    response = await client.post(
        "/v1/images/generations", json={"prompt": "an open sign"}
    )
    assert response.status_code == 200, response.text
    ((prompt, aspect_ratio, *_),) = enhancer.calls
    assert (prompt, aspect_ratio) == ("an open sign", "1:1")
    assert device.requests[0]._prompt == _ENHANCED_PROMPT


@pytest.mark.parametrize("route", ["image-to-image", "edits"])
async def test_ideogram_serves_text_to_image_only(ideogram, route):
    client, _, _, _ = ideogram
    response = await client.post(
        f"/v1/images/{route}", json={"prompt": "x", "image": _data_uri()}
    )
    assert response.status_code == 404


def test_v1_models_lists_the_image_api_fields(monkeypatch):
    import open_ai_api.models as models

    monkeypatch.setattr(models, "settings", _settings())
    monkeypatch.setattr(_settings(), "model_service", "generation")
    monkeypatch.setattr(_settings(), "model_runner", "tt-ideogram-4")
    (entry,) = models.list_models()["data"]
    assert entry["id"] == "ideogram-ai/ideogram-4"
    properties = entry["schema"]["properties"]
    assert {"prompt", "width", "height", "rendering_speed"} <= set(properties)
    for absent in ("image", "lora_path", "guidance_scale", "structured_prompt"):
        assert absent not in properties


def test_v1_models_lists_the_request_without_an_image_api(monkeypatch):
    import open_ai_api.models as models

    monkeypatch.setattr(models, "settings", _settings())
    monkeypatch.setattr(_settings(), "model_service", "generation")
    monkeypatch.setattr(_settings(), "model_runner", "tt-ltx-2.3-distilled")
    (entry,) = models.list_models()["data"]
    from domain.ltx23_distilled_request import Ltx23DistilledRequest

    assert entry["schema"] == Ltx23DistilledRequest.model_json_schema()
