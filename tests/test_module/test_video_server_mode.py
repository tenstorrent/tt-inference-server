# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Video routes and spec-test cases per media server (C++ or Python)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from report_module.schema import Block
from test_module import dispatch
from test_module.task_types import MediaTaskType
from workflows.workflow_types import ModelType

from test_module._test_common.video_generation_routing import (
    SERVER_MODE_ENV,
    VIDEO_GENERATION_ENDPOINT,
    VIDEO_GENERATION_I2V_SUBMIT_ENDPOINT,
    build_video_generation_payload,
    get_video_generation_submit_endpoint,
    get_video_job_endpoint,
    uses_generations_api,
)
from test_module.test_categorization_system.suite_loader import (
    load_suite_files_by_category,
)

GENERATIONS_API_MODELS = ["LTX-2.3-distilled", "Wan2.2-I2V-A14B-Diffusers"]


@pytest.mark.parametrize("model_name", GENERATIONS_API_MODELS)
def test_generations_api_is_the_python_servers(monkeypatch, model_name):
    monkeypatch.setenv(SERVER_MODE_ENV, "python")

    assert uses_generations_api(model_name)
    assert get_video_generation_submit_endpoint(model_name).startswith(
        "v1/generations/"
    )
    assert get_video_job_endpoint(model_name, "7").startswith("v1/jobs/")


@pytest.mark.parametrize("model_name", GENERATIONS_API_MODELS)
def test_the_cpp_server_gets_the_video_routes(monkeypatch, model_name):
    monkeypatch.setenv(SERVER_MODE_ENV, "cpp")

    assert not uses_generations_api(model_name)
    assert get_video_job_endpoint(model_name, "7") == f"{VIDEO_GENERATION_ENDPOINT}/7"
    expected = (
        VIDEO_GENERATION_I2V_SUBMIT_ENDPOINT
        if "-I2V-" in model_name
        else VIDEO_GENERATION_ENDPOINT
    )
    assert get_video_generation_submit_endpoint(model_name) == expected


def test_wan_i2v_base_payload_on_the_cpp_server_is_the_video_route_one(monkeypatch):
    monkeypatch.setenv(SERVER_MODE_ENV, "cpp")

    payload = build_video_generation_payload(
        prompt="p",
        num_inference_steps=4,
        model_name="Wan2.2-I2V-A14B-Diffusers",
        device=None,
    )

    assert payload["image_prompts"][0]["frame_pos"] == 0
    assert "first_frame" not in payload


def _cases_by_mode(suite_id):
    suite = next(
        s for s in load_suite_files_by_category("video") if s["id"] == suite_id
    )
    modes = {}
    for case in suite["test_cases"]:
        for mode in case.get("server_modes", ["cpp", "python"]):
            modes.setdefault(mode, []).append(case["template"])
    return modes


def test_ltx_runs_the_generation_api_tests_on_python_and_the_video_tests_on_cpp():
    modes = _cases_by_mode("ltx-distilled-blackhole_galaxy")

    assert modes["python"] == [
        "VideoGenerationAPIContractTest",
        "VideoGenerationAPITest",
        "VideoGenerationAPIParamTest",
    ]
    assert modes["cpp"] == ["VideoGenerationLoadTest", "VideoGenerationParamTest"]


def test_wan_i2v_base_runs_the_load_test_on_cpp():
    modes = _cases_by_mode("wan-i2v-blackhole_galaxy")

    assert modes["cpp"] == ["VideoGenerationLoadTest"]
    assert "VideoGenerationLoadTest" not in modes["python"]


@pytest.mark.parametrize(
    "task_type", [MediaTaskType.BENCHMARK, MediaTaskType.EVALUATION]
)
def test_benchmarks_and_evals_use_the_routes_of_the_cpp_server(monkeypatch, task_type):
    monkeypatch.delenv(SERVER_MODE_ENV, raising=False)
    monkeypatch.setattr(dispatch, "_server_mode", lambda ctx: "cpp")
    monkeypatch.setattr(dispatch, "accept_blocks", lambda *a, **k: True)
    seen = {}

    def runner(ctx):
        seen["submit"] = get_video_generation_submit_endpoint("LTX-2.3-distilled")
        return Block(kind="benchmarks", task_type="video", title="t", data={})

    monkeypatch.setattr(dispatch, "_resolve_runner", lambda tt, name: runner)
    ctx = SimpleNamespace(
        model_spec=SimpleNamespace(
            model_name="LTX-2.3-distilled", model_type=ModelType.VIDEO
        ),
        device=SimpleNamespace(name="BLACKHOLE_GALAXY"),
    )

    rc, _ = dispatch.run_media_task(ctx, task_type)

    assert rc == 0
    assert seen["submit"] == VIDEO_GENERATION_ENDPOINT
