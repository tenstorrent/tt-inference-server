# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""VideoGenerationSyncTest: the synchronous (?async=false) path of the C++ server."""

import asyncio
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from test_module._test_common import NotApplicable, TestConfig
from test_module.load_param_tests.video_generation_sync_test import (
    I2V_PATH,
    T2V_PATH,
    VideoGenerationSyncTest,
    is_mp4,
    sync_request,
)

FAKE_MP4 = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64


def test_is_mp4_checks_the_ftyp_box():
    assert is_mp4(FAKE_MP4)
    assert not is_mp4(b'{"id": "job", "status": "queued"}')
    assert not is_mp4(b"")


def test_t2v_request_goes_to_the_text_route_without_an_image():
    path, payload = sync_request("Wan2.2-T2V-A14B-Diffusers", 4)
    assert path == T2V_PATH
    assert payload["num_inference_steps"] == 4
    assert "image_prompts" not in payload


def test_i2v_request_goes_to_the_i2v_route_with_the_fixture_at_frame_zero():
    path, payload = sync_request("Wan2.2-I2V-A14B-Diffusers", 4)
    assert path == I2V_PATH
    (image_prompt,) = payload["image_prompts"]
    assert image_prompt["frame_pos"] == 0
    assert image_prompt["image"] and not image_prompt["image"].startswith("data:")


def _test(
    base_url: str,
    model_name: str,
    targets: dict | None = None,
    env_vars: dict | None = None,
):
    ctx = SimpleNamespace(
        service_port=8000,
        base_url=base_url,
        model_spec=SimpleNamespace(model_name=model_name, env_vars=env_vars or {}),
    )
    return VideoGenerationSyncTest(
        TestConfig({"timeout": 60}), targets or {"num_inference_steps": 2}, ctx=ctx
    )


def test_a_server_without_the_cpp_metrics_is_not_applicable(monkeypatch):
    test = _test("http://127.0.0.1:1", "Wan2.2-T2V-A14B-Diffusers")
    monkeypatch.setattr(test, "_is_cpp_server", lambda: False)
    with pytest.raises(NotApplicable):
        asyncio.run(test._run_specific_test_async())


def _server(sync_reply, metrics_text="tt_video_generation_seconds_count 0\n"):
    seen = {}

    async def generate(request):
        seen["path"] = request.path
        seen["async"] = request.query.get("async")
        seen["body"] = await request.json()
        return sync_reply()

    async def metrics(_request):
        return web.Response(text=metrics_text)

    app = web.Application()
    app.router.add_post(T2V_PATH, generate)
    app.router.add_post(I2V_PATH, generate)
    app.router.add_get("/metrics", metrics)
    return TestServer(app), seen


def _run(server, model_name):
    async def go():
        await server.start_server()
        try:
            test = _test(str(server.make_url("")).rstrip("/"), model_name)
            # requests.get in _is_cpp_server blocks: run it off the loop.
            loop = asyncio.get_running_loop()
            is_cpp = await loop.run_in_executor(None, test._is_cpp_server)
            assert is_cpp
            test._is_cpp_server = lambda: True
            return await test._run_specific_test_async()
        finally:
            await server.close()

    return asyncio.run(go())


def test_sync_reply_with_an_mp4_passes():
    server, seen = _server(
        lambda: web.Response(body=FAKE_MP4, content_type="video/mp4")
    )
    result = _run(server, "Wan2.2-I2V-A14B-Diffusers")
    assert result["success"] is True
    assert result["file_size_bytes"] == len(FAKE_MP4)
    assert seen["path"] == I2V_PATH
    assert seen["async"] == "false"
    assert seen["body"]["num_inference_steps"] == 2


def test_a_job_reply_instead_of_an_mp4_fails():
    server, _ = _server(
        lambda: web.json_response({"id": "j", "status": "queued"}, status=202)
    )
    result = _run(server, "Wan2.2-T2V-A14B-Diffusers")
    assert result["success"] is False
    assert result["reason"] == "status"
    assert result["status"] == 202


def test_a_200_that_is_not_an_mp4_fails():
    server, _ = _server(lambda: web.json_response({"status": "completed"}))
    result = _run(server, "Wan2.2-T2V-A14B-Diffusers")
    assert result["success"] is False
    assert result["reason"] == "not_mp4"


def _run_python(server, model_name, env_vars):
    """A Python server has no tt_video_* metrics: the spec's env_vars decide."""

    async def go():
        await server.start_server()
        try:
            test = _test(
                str(server.make_url("")).rstrip("/"), model_name, env_vars=env_vars
            )
            loop = asyncio.get_running_loop()
            assert not await loop.run_in_executor(None, test._is_cpp_server)
            return await test._run_specific_test_async()
        finally:
            await server.close()

    return asyncio.run(go())


def test_a_python_server_started_in_sync_mode_is_tested():
    server, seen = _server(
        lambda: web.Response(body=FAKE_MP4, content_type="video/mp4"),
        metrics_text="http_requests_total 0\n",
    )
    result = _run_python(
        server, "Wan2.2-T2V-A14B-Diffusers-PythonSync", {"USE_ASYNC_VIDEO": "False"}
    )
    assert result["success"] is True
    assert result["server"] == "python"
    assert result["steps_per_second"] > 0
    assert seen["path"] == T2V_PATH


def test_a_python_server_in_the_default_async_mode_is_not_applicable():
    server, _ = _server(
        lambda: web.json_response({"id": "j"}, status=202),
        metrics_text="http_requests_total 0\n",
    )
    with pytest.raises(NotApplicable):
        _run_python(server, "Wan2.2-T2V-A14B-Diffusers", {})


def test_the_report_names_the_server_and_the_step_rate():
    server, _ = _server(lambda: web.Response(body=FAKE_MP4, content_type="video/mp4"))
    result = _run(server, "Wan2.2-T2V-A14B-Diffusers")
    assert result["server"] == "cpp"
    assert result["num_inference_steps"] == 2
