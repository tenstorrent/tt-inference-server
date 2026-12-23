# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

import base64
import importlib
import io
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image


def _png(width=64, height=48) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 30, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeService:
    def __init__(self, tmp_path: Path, fail: bool = False):
        self.tmp_path = tmp_path
        self.fail = fail
        self.submitted = []
        self.deleted = []
        self.jobs = {}

    async def submit(self, request, model_id):
        job_id = f"job{len(self.submitted)}"
        self.submitted.append((request, model_id))
        directory = self.tmp_path / job_id
        directory.mkdir()
        (directory / f"0.{request.format}").write_bytes(b"IMG" + job_id.encode())
        (directory / "outputs.json").write_text(
            json.dumps([{"file": f"0.{request.format}"}])
        )
        status = "failed" if self.fail else "completed"
        self.jobs[job_id] = {"id": job_id, "status": status, "error": "boom"}
        return self.jobs[job_id]

    def get_job_metadata(self, job_id):
        return self.jobs.get(job_id)

    def get_job_result_path(self, job_id):
        return str(self.tmp_path / job_id)

    def cancel_job(self, job_id):
        return None

    async def delete_job(self, job_id):
        self.deleted.append(job_id)
        return True


@pytest.fixture
def api(monkeypatch, tmp_path):
    from config.constants import ModelRunners
    from config.settings import settings

    monkeypatch.setattr(
        settings, "model_runner", ModelRunners.TT_FLUX_3_IMAGE_KLEIN.value
    )
    monkeypatch.setenv("FLUX3_PROMPT_UPSAMPLER_FROZEN", "1")
    from open_ai_api import openai_images

    openai_images = importlib.reload(openai_images)
    from resolver.service_resolver import service_resolver
    from security.api_key_checker import get_api_key

    service = FakeService(tmp_path)
    app = FastAPI()
    app.include_router(openai_images.router, prefix="/v1/images")
    app.dependency_overrides[service_resolver] = lambda: service
    app.dependency_overrides[get_api_key] = lambda: "key"
    return TestClient(app), service


@pytest.mark.parametrize(
    "size, tier",
    [("1024x1024", "1K"), ("2048x2048", "2K"), ("4096x4096", "4K"), ("auto", "1K")],
)
def test_generations_maps_size_and_answers_openai_shape(api, size, tier):
    client, service = api
    r = client.post(
        "/v1/images/generations",
        json={"prompt": "a cat", "size": size, "model": "flux-3-image-klein"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) >= {"created", "data", "generation_time"}
    assert base64.b64decode(body["data"][0]["b64_json"]) == b"IMGjob0"
    request, model_id = service.submitted[0]
    assert model_id == "black-forest-labs/flux-3-image-klein"
    assert request.size == tier and request.images == [] and request.format == "png"
    assert service.deleted == ["job0"]


def test_generations_n_runs_one_job_per_image_with_consecutive_seeds(api):
    client, service = api
    r = client.post(
        "/v1/images/generations",
        json={"prompt": "a cat", "n": 3, "seed": 7, "output_format": "jpeg"},
    )
    assert r.status_code == 200, r.text
    assert len(r.json()["data"]) == 3
    assert [req.seed for req, _ in service.submitted] == [7, 8, 9]
    assert {req.format for req, _ in service.submitted} == {"jpeg"}


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": "a cat", "size": "512x512"},
        {"prompt": "a cat", "response_format": "url"},
        {"prompt": "a cat", "n": 5},
        {"prompt": "a cat", "bogus": 1},
        {"prompt": ""},
    ],
)
def test_generations_rejects_unsupported_requests(api, body):
    client, service = api
    assert client.post("/v1/images/generations", json=body).status_code == 422
    assert service.submitted == []


def test_4k_refused_with_upsampler_resident(api, monkeypatch):
    client, service = api
    monkeypatch.setenv("FLUX3_PROMPT_UPSAMPLER_FROZEN", "0")
    r = client.post(
        "/v1/images/generations", json={"prompt": "a cat", "size": "4096x4096"}
    )
    assert r.status_code == 422
    assert "FLUX3_PROMPT_UPSAMPLER_FROZEN" in r.text


@pytest.mark.parametrize("path", ["/v1/images/edits", "/v1/images/image-to-image"])
@pytest.mark.parametrize("field", ["image", "image[]"])
def test_edit_sends_the_upload_as_the_reference(api, path, field):
    client, service = api
    png = _png()
    r = client.post(
        path,
        files={field: ("in.png", png, "image/png")},
        data={"prompt": "add a hat", "size": "2048x2048", "seed": "3"},
    )
    assert r.status_code == 200, r.text
    request, _ = service.submitted[0]
    assert request.size == "2K" and request.seed == 3
    assert request.images == [
        "data:image/png;base64," + base64.b64encode(png).decode()
    ]


def test_edit_labels_an_untyped_upload_as_an_image(api):
    client, service = api
    r = client.post(
        "/v1/images/edits",
        files={"image": ("in", _png(), "application/octet-stream")},
        data={"prompt": "add a hat"},
    )
    assert r.status_code == 200, r.text
    assert service.submitted[0][0].images[0].startswith("data:image/png;base64,")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"json": {"prompt": "add a hat"}},
        {"data": {"prompt": "add a hat"}},
        {
            "files": [
                ("image", ("a.png", _png(), "image/png")),
                ("image", ("b.png", _png(), "image/png")),
            ],
            "data": {"prompt": "add a hat"},
        },
        {
            "files": {
                "image": ("a.png", _png(), "image/png"),
                "mask": ("m.png", _png(), "image/png"),
            },
            "data": {"prompt": "add a hat"},
        },
        {
            "files": {"image": ("a.png", _png(), "image/png")},
            "data": {"prompt": "add a hat", "size": "999x999"},
        },
    ],
)
def test_edit_rejects_unsupported_requests(api, kwargs):
    client, service = api
    assert client.post("/v1/images/edits", **kwargs).status_code == 422
    assert service.submitted == []


def test_failed_job_is_a_500_with_its_error(api):
    client, service = api
    service.fail = True
    r = client.post("/v1/images/generations", json={"prompt": "a cat"})
    assert r.status_code == 500 and "boom" in r.text
    assert service.deleted == ["job0"]


def test_openai_sdk_parses_both_responses(api):
    openai = pytest.importorskip("openai")
    client, _ = api
    sdk = openai.OpenAI(base_url="http://test/v1", api_key="key", http_client=client)
    generated = sdk.images.generate(
        model="flux-3-image-klein",
        prompt="a cat",
        size="2048x2048",
        response_format="b64_json",
    )
    assert base64.b64decode(generated.data[0].b64_json).startswith(b"IMG")
    edited = sdk.images.edit(
        model="flux-3-image-klein",
        image=("in.png", _png(), "image/png"),
        prompt="add a hat",
        response_format="b64_json",
    )
    assert base64.b64decode(edited.data[0].b64_json).startswith(b"IMG")
