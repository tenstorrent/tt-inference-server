# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""The Wan2.2 catalog variants that run the C++ video server's runner in a worker process."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from test_module._test_common import video_generation_routing as routing
from workflows.run_docker_server import (
    _is_cpp_media_spec,
    get_media_server_docker_env_vars,
)

ROOT = Path(__file__).resolve().parent.parent
VARIANTS = {
    "Wan-AI/Wan2.2-T2V-A14B-Diffusers-WorkerMode": ("wan", "tt-wan2.2"),
    "Wan-AI/Wan2.2-I2V-A14B-Diffusers-WorkerMode": ("wan_i2v", "tt-wan2.2-i2v"),
}


def _catalog():
    text = (ROOT / "workflows" / "model_specs" / "dev" / "video.yaml").read_text()
    return {e["weights"][0]: e for e in yaml.safe_load(text)["templates"]}


@pytest.mark.parametrize("name", VARIANTS)
def test_the_variant_asks_for_the_worker_process_and_shares_the_base_weights(name):
    variant = _catalog()[name]
    assert variant["env_vars"]["TT_VIDEO_WORKER_MODE"] == "1"
    assert variant["hf_weights_repo"] == name.removesuffix("-WorkerMode")
    assert [d["device"] for d in variant["device_model_specs"]] == ["BLACKHOLE_GALAXY"]


@pytest.mark.parametrize("name", VARIANTS)
def test_the_variant_runs_its_runner_on_the_cpp_server(name):
    family, runner = VARIANTS[name]
    spec = SimpleNamespace(
        inference_engine="media",
        model_name=name.split("/")[-1],
        device_type=SimpleNamespace(name="BLACKHOLE_GALAXY"),
        env_vars={"TT_VIDEO_WORKER_MODE": "1"},
    )
    assert _is_cpp_media_spec(spec) is True
    env = get_media_server_docker_env_vars(spec)
    assert env["MODEL_RUNNER"] == runner
    assert env["DEVICE"] == "bh-galaxy"


@pytest.mark.parametrize("name", VARIANTS)
def test_the_spec_tests_know_the_variant(name):
    config = json.loads((ROOT / "test_module" / "server_tests_config.json").read_text())
    assert name in config["model_configs"][VARIANTS[name][0]]["weights"]
    assert name in config["model_categories"]["VIDEO"]


def test_the_i2v_variant_uses_the_generations_api_of_the_base_model():
    name = "Wan-AI/Wan2.2-I2V-A14B-Diffusers-WorkerMode"
    assert routing.uses_generations_api(name)
    assert (
        routing.GENERATIONS_API_SUBMIT_ENDPOINTS["Wan2.2-I2V-A14B-Diffusers-WorkerMode"]
        == routing.GENERATIONS_API_SUBMIT_ENDPOINTS["Wan2.2-I2V-A14B-Diffusers"]
    )
