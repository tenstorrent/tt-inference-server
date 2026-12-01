# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""The Wan2.2 T2V variant that turns the deep canary probe on, and the tests that read it."""

import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from workflows.run_docker_server import (
    _is_cpp_media_spec,
    get_media_server_docker_env_vars,
)

ROOT = Path(__file__).resolve().parent.parent
VARIANT = "Wan-AI/Wan2.2-T2V-A14B-Diffusers-CanaryDeep"
BASE = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"


def _catalog():
    text = (ROOT / "workflows" / "model_specs" / "dev" / "video.yaml").read_text()
    return {e["weights"][0]: e for e in yaml.safe_load(text)["templates"]}


def test_the_variant_turns_the_deep_probe_on_and_shares_the_base_weights():
    variant = _catalog()[VARIANT]
    assert variant["env_vars"]["CANARY_DEEP_PROBE_ENABLED"] == "true"
    assert variant["env_vars"]["CANARY_DEEP_EVERY_N"] == "2"
    assert variant["hf_weights_repo"] == BASE
    assert [d["device"] for d in variant["device_model_specs"]] == ["BLACKHOLE_GALAXY"]


def test_the_variant_runs_the_t2v_runner_on_the_cpp_server():
    spec = SimpleNamespace(
        inference_engine="media",
        model_name="Wan2.2-T2V-A14B-Diffusers-CanaryDeep",
        device_type=SimpleNamespace(name="BLACKHOLE_GALAXY"),
        env_vars={"CANARY_DEEP_PROBE_ENABLED": "true"},
    )
    assert _is_cpp_media_spec(spec) is True
    env = get_media_server_docker_env_vars(spec)
    assert env["MODEL_RUNNER"] == "tt-wan2.2"
    assert env["DEVICE"] == "bh-galaxy"


def test_the_spec_tests_know_the_variant():
    config = json.loads((ROOT / "test_module" / "server_tests_config.json").read_text())
    assert VARIANT in config["model_configs"]["wan"]["weights"]
    assert VARIANT in config["model_categories"]["VIDEO"]
