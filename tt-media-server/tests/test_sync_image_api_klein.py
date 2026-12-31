# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""FLUX.3 Image klein on the synchronous /v1/images/generations,
/image-to-image and /edits, as Console calls them: its ImageApi hook, with a
fake device. The routes themselves are tests/test_sync_image_api.py's."""

import base64
from io import BytesIO

import pytest
from domain.flux3_image_klein_request import FLUX3_IMAGE_KLEIN
from PIL import Image

from tests.test_generations_api import _data_uri
from tests.test_sync_image_api import (  # noqa: F401 (sync_app is a fixture)
    _bare_base64,
    _decoded,
    _settings,
    sync_app,
)


@pytest.fixture
async def klein(sync_app, monkeypatch):  # noqa: F811
    """Klein with the prompt upsampler ahead, so 4K is served."""
    monkeypatch.setenv("FLUX3_PROMPT_UPSAMPLER_FROZEN", "1")
    return sync_app(FLUX3_IMAGE_KLEIN)


def _unpadded_jpeg(width: int, height: int) -> str:
    """A JPEG data URL with its base64 padding trimmed, as JSON transport can."""
    return _data_uri(width, height, "JPEG").rstrip("=")


# As Console's worker sends them.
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
    ("size", "image_format", "expected"),
    [
        ({}, "JPEG", (4096, 4096)),
        ({"width": None, "height": None}, "PNG", (4096, 4096)),
        ({"width": 1024, "height": 1024}, "JPEG", (1024, 1024)),
        ({"width": 2048, "height": 2048}, "PNG", (2048, 2048)),
        ({"width": 4096, "height": 4096}, "PNG", (4096, 4096)),
    ],
)
async def test_generations_waits_for_the_image(klein, size, image_format, expected):
    client, device, service, _ = klein
    response = await client.post(
        "/v1/images/generations",
        json={
            "prompt": "a cat",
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
    assert (request.prompt, request._seed, request.images) == ("a cat", 7, [])
    assert service.get_all_jobs_metadata() == []


@pytest.mark.parametrize(
    ("size", "message"),
    [
        ({"width": 1536, "height": 1536}, "1536x1536 is not served"),
        ({"width": 1024, "height": 2048}, "1024x2048 is not served"),
        ({"width": 4096, "height": 4097}, "less than or equal to 4096"),
        ({"width": 1024}, "width and height must be provided together"),
    ],
)
async def test_generations_refuses_shapes_klein_does_not_serve(klein, size, message):
    client, device, _, _ = klein
    response = await client.post(
        "/v1/images/generations", json={"prompt": "a cat", **size}
    )
    assert response.status_code == 422, response.text
    assert message in response.text
    assert device.requests == []


async def test_an_unserved_shape_lists_the_served_ones(klein):
    client, _, _, _ = klein
    response = await client.post(
        "/v1/images/generations",
        json={"prompt": "a cat", "width": 1536, "height": 1536},
    )
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "width"]
    assert "serves 1024x1024, 2048x2048, 4096x4096" in error["msg"]


async def test_without_4k_the_default_is_2048(klein, monkeypatch):
    client, _, _, _ = klein
    monkeypatch.setenv("FLUX3_PROMPT_UPSAMPLER_FROZEN", "0")
    response = await client.post("/v1/images/generations", json={"prompt": "a cat"})
    assert response.status_code == 200, response.text
    assert _decoded(response).size == (2048, 2048)


async def test_4k_is_refused_with_the_upsampler_in_the_deployment(klein, monkeypatch):
    client, device, _, _ = klein
    monkeypatch.setenv("FLUX3_PROMPT_UPSAMPLER_FROZEN", "0")
    response = await client.post(
        "/v1/images/generations",
        json={"prompt": "a cat", "width": 4096, "height": 4096},
    )
    assert response.status_code == 422, response.text
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "width"]
    assert "4K is served with the prompt upsampler ahead" in error["msg"]
    assert device.requests == []


@pytest.mark.parametrize("count", [2, 4])
async def test_one_image_per_request(klein, count):
    client, device, _, _ = klein
    response = await client.post(
        "/v1/images/generations", json={"prompt": "a cat", "number_of_images": count}
    )
    assert response.status_code == 422, response.text
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "number_of_images"]
    assert "1 image per request; send one request per image" in error["msg"]
    assert device.requests == []


async def test_steps_guidance_negative_prompt_and_lora_are_ignored(klein):
    client, device, _, _ = klein
    response = await client.post(
        "/v1/images/generations", json={"prompt": "a cat", **_CONSOLE_FIELDS}
    )
    assert response.status_code == 200, response.text
    (request,) = device.requests
    assert request.model_dump(exclude={"images"}) == {
        "prompt": "a cat",
        "count": 1,
        "aspect_ratio": "1:1",
        "size": "4K",
        "format": "jpeg",
        "seed": None,
    }


async def test_jpeg_quality_is_honoured(klein):
    client, _, _, _ = klein
    luminance_dc = []
    for quality in (50, 100):
        response = await client.post(
            "/v1/images/generations",
            json={
                "prompt": "a cat",
                "image_quality": quality,
                "width": 1024,
                "height": 1024,
            },
        )
        assert response.status_code == 200, response.text
        luminance_dc.append(_decoded(response).quantization[0][0])
    # Quality 100 quantizes by 1.
    assert luminance_dc[0] > 1 and luminance_dc[1] == 1


@pytest.mark.parametrize("route", ["image-to-image", "edits"])
@pytest.mark.parametrize("encode", [_bare_base64, _data_uri, _unpadded_jpeg])
async def test_image_is_the_reference(klein, encode, route):
    client, device, _, _ = klein
    response = await client.post(
        f"/v1/images/{route}",
        json={
            "prompt": "make it night",
            "image": encode(1600, 900),
            "strength": 0.3,
            "mask": "",
            **_CONSOLE_FIELDS,
        },
    )
    assert response.status_code == 200, response.text
    assert _decoded(response).size == (4096, 4096)
    (request,) = device.requests
    assert request._image_sizes == {"images": [(1600, 900)]}
    assert Image.open(BytesIO(request._files["images"][0])).size == (1600, 900)


async def test_image_to_image_takes_a_served_size(klein):
    client, _, _, _ = klein
    response = await client.post(
        "/v1/images/image-to-image",
        json={"prompt": "x", "image": _data_uri(), "width": 1024, "height": 1024},
    )
    assert response.status_code == 200, response.text
    assert _decoded(response).size == (1024, 1024)


@pytest.mark.parametrize("route", ["edits", "image-to-image"])
async def test_a_mask_is_refused(klein, route):
    client, device, _, _ = klein
    response = await client.post(
        f"/v1/images/{route}",
        json={"prompt": "x", "image": _data_uri(), "mask": _data_uri(), "strength": 1},
    )
    assert response.status_code == 422, response.text
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "mask"]
    assert "send the image to /v1/images/image-to-image" in error["msg"]
    assert device.requests == []


@pytest.mark.parametrize("mask", [None, ""])
async def test_no_mask_is_no_mask(klein, mask):
    client, _, _, _ = klein
    response = await client.post(
        "/v1/images/edits",
        json={
            "prompt": "x",
            "image": _data_uri(),
            "mask": mask,
            "width": 1024,
            "height": 1024,
        },
    )
    assert response.status_code == 200, response.text


async def test_an_image_that_is_not_one_is_422_on_image(klein):
    client, device, _, _ = klein
    response = await client.post(
        "/v1/images/image-to-image",
        json={"prompt": "make it night", "image": base64.b64encode(b"nope").decode()},
    )
    assert response.status_code == 422, response.text
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "image"]
    assert device.requests == []


def test_v1_models_lists_the_image_api_fields(monkeypatch):
    import open_ai_api.models as models

    monkeypatch.setattr(models, "settings", _settings())
    monkeypatch.setattr(_settings(), "model_service", "generation")
    monkeypatch.setattr(_settings(), "model_runner", "tt-flux-3-image-klein")
    (entry,) = models.list_models()["data"]
    assert entry["id"] == "black-forest-labs/flux-3-image-klein"
    properties = entry["schema"]["properties"]
    assert {"prompt", "image", "strength", "width", "height"} <= set(properties)
    assert properties["width"]["anyOf"][0]["maximum"] == 4096
    # Console offers references only when strength has a numeric default.
    assert isinstance(properties["strength"]["default"], float)
    assert properties["image"]["default"] is None
    assert entry["schema"]["required"] == ["prompt"]
    # Console offers a guidance control only for numeric bounds and default.
    assert properties["guidance_scale"]["default"] is None
    for ignored in ("lora_path", "lora_scale", "mask", "sigmas"):
        assert ignored not in properties
