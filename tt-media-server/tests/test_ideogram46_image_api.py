# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Ideogram 4.6's synchronous /v1/images/generations, /image-to-image and
/edits: an ordinary Ideogram 4.6 job, waited for and returned inline, with a
fake device."""

import asyncio
import base64
import importlib
import importlib.util
import pathlib
import threading
from io import BytesIO
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from PIL import Image

from tests.test_generations_api import (
    IDEOGRAM46_POLICY,
    _data_uri,
    _FakeDevice,
    requires_tt_metal_policy,
)

_IDEOGRAM46 = "tt-ideogram-4.6"

pytestmark = requires_tt_metal_policy


def _settings():
    """The settings object image.py and models.py read now: another test module
    may have reloaded config.settings since this one was imported."""
    return importlib.import_module("config.settings").settings


def _image_module(monkeypatch, runner: str = _IDEOGRAM46):
    monkeypatch.setattr(_settings(), "model_runner", runner)
    path = pathlib.Path(__file__).resolve().parents[1] / "open_ai_api" / "image.py"
    spec = importlib.util.spec_from_file_location("image_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
async def ideogram_app(monkeypatch, tmp_path):
    """(client, device, service, module) serving Ideogram 4.6's image routes."""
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
    device = _FakeDevice()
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

    module = _image_module(monkeypatch)
    app = FastAPI()
    app.include_router(module.generation_router, prefix="/v1/images")
    app.dependency_overrides[service_resolver] = lambda: service
    app.dependency_overrides[get_api_key] = lambda: None
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )
    yield client, device, service, module
    await service._job_manager.shutdown()
    await client.aclose()


def _decoded(response) -> Image.Image:
    (image,) = response.json()["images"]
    return Image.open(BytesIO(base64.b64decode(image)))


def _bare_base64(width: int, height: int) -> str:
    return _data_uri(width, height).split(",", 1)[1]


def _unpadded_jpeg(width: int, height: int) -> str:
    """A JPEG data URL with its base64 padding trimmed, as JSON transport can."""
    return _data_uri(width, height, "JPEG").rstrip("=")


# As Console's worker sends them (tt-cloud-console ttservice.go imageGenRequest).
_CONSOLE_FIELDS = {
    "negative_prompt": "dogs",
    "num_inference_steps": 4,
    "guidance_scale": 0.0,
    "number_of_images": 1,
    "image_return_format": "JPEG",
    "lora_scale": 0.5,
    "lora_path": "some/lora",
}


@pytest.mark.parametrize(
    ("size", "image_format", "tier", "ratio"),
    [
        ({}, "JPEG", "1K", "1:1"),
        ({"width": None, "height": None}, "PNG", "1K", "1:1"),
        ({"width": 1024, "height": 1024}, "JPEG", "1K", "1:1"),
        ({"width": 1360, "height": 768}, "PNG", "1K", "16:9"),
        ({"width": 832, "height": 1248}, "JPEG", "1K", "2:3"),
        ({"width": 2048, "height": 2048}, "PNG", "2K", "1:1"),
        ({"width": 1152, "height": 2048}, "JPEG", "2K", "9:16"),
    ],
)
async def test_generations_waits_for_the_image(
    ideogram_app, size, image_format, tier, ratio
):
    client, device, service, _ = ideogram_app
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
    assert image.format == image_format
    from domain.ideogram46_request import IDEOGRAM46_SIZES

    assert image.size == IDEOGRAM46_SIZES[tier][ratio]
    (request,) = device.requests
    assert (request.prompt, request._seed, request.images) == ("a lighthouse", 7, [])
    assert (request.size, request.aspect_ratio) == (tier, ratio)
    # Returned, so not kept as a job.
    assert service.get_all_jobs_metadata() == []


@pytest.mark.parametrize(
    ("size", "message"),
    [
        ({"width": 1536, "height": 1536}, "1536x1536 is not served"),
        ({"width": 768, "height": 1024}, "768x1024 is not served"),
        ({"width": 4096, "height": 4096}, "less than or equal to 2048"),
        ({"width": 1024}, "width and height must be provided together"),
    ],
)
async def test_generations_refuses_sizes_ideogram_does_not_serve(
    ideogram_app, size, message
):
    client, device, _, _ = ideogram_app
    response = await client.post(
        "/v1/images/generations", json={"prompt": "a lighthouse", **size}
    )
    assert response.status_code == 422, response.text
    assert message in response.text
    assert device.requests == []


async def test_an_unserved_size_lists_the_served_ones(ideogram_app):
    client, _, _, _ = ideogram_app
    response = await client.post(
        "/v1/images/generations",
        json={"prompt": "a lighthouse", "width": 1536, "height": 1536},
    )
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "width"]
    assert "1024x1024, 1360x768" in error["msg"] and "1360x2048" in error["msg"]


@pytest.mark.parametrize("count", [2, 4])
async def test_one_image_per_request(ideogram_app, count):
    client, device, _, _ = ideogram_app
    response = await client.post(
        "/v1/images/generations",
        json={"prompt": "a lighthouse", "number_of_images": count},
    )
    assert response.status_code == 422, response.text
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "number_of_images"]
    assert "1 image per request; send one request per image" in error["msg"]
    assert device.requests == []


async def test_steps_guidance_negative_prompt_and_lora_are_ignored(ideogram_app):
    client, device, _, _ = ideogram_app
    response = await client.post(
        "/v1/images/generations", json={"prompt": "a lighthouse", **_CONSOLE_FIELDS}
    )
    assert response.status_code == 200, response.text
    (request,) = device.requests
    assert request.model_dump(exclude={"images"}) == {
        "prompt": "a lighthouse",
        "count": 1,
        "aspect_ratio": "1:1",
        "size": "1K",
        "format": "jpeg",
        "seed": None,
        "magic_prompt": "auto",
    }


@pytest.mark.parametrize("magic_prompt", ["auto", "off"])
async def test_magic_prompt_is_passed_on(ideogram_app, magic_prompt):
    # The policy engine in front sends magic_prompt off with its own caption.
    client, device, _, _ = ideogram_app
    response = await client.post(
        "/v1/images/generations",
        json={"prompt": "a lighthouse", "magic_prompt": magic_prompt},
    )
    assert response.status_code == 200, response.text
    (request,) = device.requests
    assert request.magic_prompt == magic_prompt


async def test_magic_prompt_takes_only_auto_on_off(ideogram_app):
    client, device, _, _ = ideogram_app
    response = await client.post(
        "/v1/images/generations",
        json={"prompt": "a lighthouse", "magic_prompt": "yes"},
    )
    assert response.status_code == 422, response.text
    assert device.requests == []


def test_other_runners_mount_no_image_routes(monkeypatch):
    module = _image_module(monkeypatch, "tt-wan2.2-i2v")
    assert module.generation_router.routes == []


def test_ideogram_routes_are_mounted_for_ideogram46(monkeypatch):
    module = _image_module(monkeypatch)
    app = FastAPI()
    app.include_router(module.generation_router, prefix="/v1/images")
    assert set(app.openapi()["paths"]) == {
        "/v1/images/generations",
        "/v1/images/image-to-image",
        "/v1/images/edits",
    }


@pytest.mark.parametrize("route", ["image-to-image", "edits"])
@pytest.mark.parametrize("encode", [_bare_base64, _data_uri, _unpadded_jpeg])
async def test_image_is_the_reference_and_sets_the_shape(ideogram_app, encode, route):
    client, device, _, _ = ideogram_app
    response = await client.post(
        f"/v1/images/{route}",
        json={
            "prompt": "make it night",
            "image": encode(1000, 700),
            "strength": 0.3,
            "mask": "",
            **_CONSOLE_FIELDS,
        },
    )
    assert response.status_code == 200, response.text
    snapped = importlib.import_module(IDEOGRAM46_POLICY).snap_reference_size
    assert _decoded(response).size == snapped((1000, 700))
    (request,) = device.requests
    assert request.aspect_ratio == "adaptive"
    assert request._image_sizes == {"images": [(1000, 700)]}


async def test_an_edit_takes_a_served_size(ideogram_app):
    client, device, _, _ = ideogram_app
    response = await client.post(
        "/v1/images/image-to-image",
        json={
            "prompt": "x",
            "image": _data_uri(1000, 700),
            "width": 1360,
            "height": 768,
        },
    )
    assert response.status_code == 200, response.text
    assert _decoded(response).size == (1360, 768)
    (request,) = device.requests
    assert (request.size, request.aspect_ratio) == ("1K", "16:9")


@pytest.mark.parametrize("route", ["edits", "image-to-image"])
async def test_a_mask_is_refused(ideogram_app, route):
    client, device, _, _ = ideogram_app
    response = await client.post(
        f"/v1/images/{route}",
        json={"prompt": "x", "image": _data_uri(), "mask": _data_uri(), "strength": 1},
    )
    assert response.status_code == 422, response.text
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "mask"]
    assert "send the image to /v1/images/image-to-image" in error["msg"]
    assert device.requests == []


@pytest.mark.parametrize(
    ("route", "fields", "field"),
    [
        ("edits", {"mask": "m" * 1_000_000}, "mask"),
        ("image-to-image", {"strength": 5.0, "seed": "x" * 1_000_000}, "seed"),
    ],
)
async def test_a_422_does_not_echo_the_input(ideogram_app, route, fields, field):
    client, _, _, _ = ideogram_app
    response = await client.post(
        f"/v1/images/{route}",
        json={"prompt": "x", "image": "i" * 1_000_000, **fields},
    )
    assert response.status_code == 422, response.text[:500]
    assert len(response.content) < 2_000
    errors = response.json()["detail"]
    assert field in {error["loc"][1] for error in errors}
    assert all("input" not in error and error["msg"] for error in errors)


async def test_an_image_that_is_not_one_is_refused(ideogram_app):
    client, device, _, _ = ideogram_app
    response = await client.post(
        "/v1/images/image-to-image",
        json={"prompt": "make it night", "image": base64.b64encode(b"nope").decode()},
    )
    assert response.status_code == 422, response.text
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "image"]
    assert device.requests == []


async def test_a_malformed_caption_is_422_on_prompt(ideogram_app):
    client, device, _, _ = ideogram_app
    response = await client.post(
        "/v1/images/generations",
        json={"prompt": '{"high_level_description": "A golden retriever",'},
    )
    assert response.status_code == 422, response.text
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "prompt"]
    assert device.requests == []


async def test_a_wait_past_the_timeout_leaves_the_job_running(
    ideogram_app, monkeypatch
):
    client, device, service, module = ideogram_app
    monkeypatch.setattr(module, "SYNC_WAIT_SECONDS", 0.2)
    device.delay = 1.0
    response = await client.post(
        "/v1/images/generations", json={"prompt": "a lighthouse"}
    )
    assert response.status_code == 504, response.text
    assert "it carries on: GET /v1/jobs/" in response.text
    (job,) = service.get_all_jobs_metadata()
    for _ in range(300):
        if service.get_job_metadata(job["id"])["status"] == "completed":
            break
        await asyncio.sleep(0.01)
    assert service.get_job_metadata(job["id"])["status"] == "completed"


async def test_a_client_that_leaves_never_stops_the_job(ideogram_app):
    _, device, service, module = ideogram_app
    device.delay = 0.3
    request = module._ideogram46_request(
        module.Ideogram46ImageGenerateRequest(prompt="a lighthouse"), image=None
    )
    job = await service.submit(request, "ideogram-ai/ideogram-4.6")

    async def gone():
        return True

    with pytest.raises(module.HTTPException) as error:
        await module._wait_for_job(service, job["id"], gone)
    assert error.value.status_code == 504
    for _ in range(300):
        if service.get_job_metadata(job["id"])["status"] == "completed":
            break
        await asyncio.sleep(0.01)
    assert service.get_job_metadata(job["id"])["status"] == "completed"


async def test_a_failed_render_is_500(ideogram_app):
    client, device, _, _ = ideogram_app
    device.error = RuntimeError("device fell over")
    response = await client.post(
        "/v1/images/generations", json={"prompt": "a lighthouse"}
    )
    assert response.status_code == 500
    assert response.json() == {"detail": "device fell over"}


def test_v1_models_lists_the_image_api_fields(monkeypatch):
    import open_ai_api.models as models

    monkeypatch.setattr(models, "settings", _settings())
    monkeypatch.setattr(_settings(), "model_service", "generation")
    monkeypatch.setattr(_settings(), "model_runner", _IDEOGRAM46)
    (entry,) = models.list_models()["data"]
    assert entry["id"] == "ideogram-ai/ideogram-4.6"
    properties = entry["schema"]["properties"]
    assert {"prompt", "image", "strength", "width", "height", "magic_prompt"} <= set(
        properties
    )
    assert properties["width"]["anyOf"][0]["maximum"] == 2048
    # Console offers references only when strength has a numeric default.
    assert isinstance(properties["strength"]["default"], float)
    assert properties["image"]["default"] is None
    assert entry["schema"]["required"] == ["prompt"]
    # tt-cloud-console's parseModelFeatures: image to image, no LoRA or guidance.
    assert _console_features(properties) == {
        "img2img": {"min": 0.0, "max": 1.0, "default": 0.6}
    }
    for ignored in ("lora_path", "lora_scale", "prompt_2", "sigmas", "timesteps"):
        assert ignored not in properties


def _number_bounds(prop):
    """Console's extractFeatureValues: (min, max, default) when all three are
    numbers, directly or in an anyOf's number variant; else None."""
    if not isinstance(prop, dict):
        return None
    variants = [prop] + [v for v in prop.get("anyOf", []) if v.get("type") == "number"]
    for variant in variants:
        values = (variant.get("minimum"), variant.get("maximum"), prop.get("default"))
        if all(isinstance(value, float) for value in values):
            return dict(zip(("min", "max", "default"), values))
    return None


def _console_features(properties) -> dict:
    """Console's parseModelFeatures over a /v1/models schema's properties."""
    features = {}
    lora = _number_bounds(properties.get("lora_scale"))
    if "lora_path" in properties and lora:
        features["lora"] = lora
    if guidance := _number_bounds(properties.get("guidance_scale")):
        features["guidance_scale"] = guidance
    strength = _number_bounds(properties.get("strength"))
    if "image" in properties and strength:
        features["img2img"] = strength
        if "mask" in properties:
            features["inpainting"] = {}
    return features
