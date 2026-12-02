# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""The Wan2.2 catalog variants that start the Python media server in synchronous mode."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from workflows.run_docker_server import (
    _is_cpp_media_spec,
    get_media_server_docker_env_vars,
)

ROOT = Path(__file__).resolve().parent.parent
VARIANTS = {
    "Wan-AI/Wan2.2-T2V-A14B-Diffusers-PythonSync": "wan",
    "Wan-AI/Wan2.2-I2V-A14B-Diffusers-PythonSync": "wan_i2v",
}


def _catalog():
    text = (ROOT / "workflows" / "model_specs" / "dev" / "video.yaml").read_text()
    return {e["weights"][0]: e for e in yaml.safe_load(text)["templates"]}


@pytest.mark.parametrize("name", VARIANTS)
def test_the_variant_turns_the_async_mode_off_and_shares_the_base_weights(name):
    variant = _catalog()[name]
    assert variant["env_vars"]["USE_ASYNC_VIDEO"] == "False"
    assert variant["hf_weights_repo"] == name.removesuffix("-PythonSync")


@pytest.mark.parametrize("name", VARIANTS)
def test_the_variant_stays_on_the_python_server_with_the_base_model_name(name):
    spec = SimpleNamespace(
        inference_engine="media",
        model_name=name.split("/")[-1],
        device_type=SimpleNamespace(name="BLACKHOLE_GALAXY"),
        env_vars={"USE_ASYNC_VIDEO": "False"},
    )
    assert _is_cpp_media_spec(spec) is False
    env = get_media_server_docker_env_vars(spec)
    assert env["MODEL"] == name.split("/")[-1].removesuffix("-PythonSync")
    assert env["DEVICE"] == "blackhole_galaxy"


@pytest.mark.parametrize("name", VARIANTS)
def test_the_spec_tests_know_the_variant(name):
    config = json.loads((ROOT / "test_module" / "server_tests_config.json").read_text())
    assert name in config["model_configs"][VARIANTS[name]]["weights"]
    assert name in config["model_categories"]["VIDEO"]
