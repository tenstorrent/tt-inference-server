# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Tests for run_llm_performance: the sweep timeouts come from the model spec."""

from types import SimpleNamespace

import pytest

from llm_module.config import DriverContext
from llm_module.runner import RunnerResult
from test_module.llm_tests import llm_performance_tests as lpt


def _ctx(tmp_path, **device_model_spec):
    dms = {"benchmark_run_timeout_s": None, "tensor_cache_timeout": 3600.0}
    dms.update(device_model_spec)
    return SimpleNamespace(
        remote_server=False,
        server_url="",
        server_host="http://127.0.0.1",
        server_port=8000,
        output_path=str(tmp_path),
        device="galaxy",
        model_spec=SimpleNamespace(
            hf_model_repo="org/model",
            device_model_spec=SimpleNamespace(**dms),
        ),
    )


@pytest.fixture
def captured(monkeypatch):
    seen = {}

    class _Runner:
        def __init__(self, driver, server_controller, **kwargs):
            seen["runner_kwargs"] = kwargs

        def run(self, configs, server, context):
            seen["context"] = context
            return RunnerResult(blocks=[], return_codes=[])

    monkeypatch.setattr(lpt, "LLMPerformanceRunner", _Runner)
    monkeypatch.setattr(lpt, "accept_blocks", lambda *a, **k: None)
    return seen


def test_default_run_timeout_without_spec_override(tmp_path, captured):
    lpt.run_llm_performance(
        _ctx(tmp_path), driver=object(), configs=[], server_controller=object()
    )
    default = DriverContext(output_dir=tmp_path).per_run_timeout_s
    assert captured["context"].per_run_timeout_s == default


def test_spec_sets_run_and_health_timeouts(tmp_path, captured):
    ctx = _ctx(tmp_path, benchmark_run_timeout_s=21600.0, tensor_cache_timeout=5400.0)
    lpt.run_llm_performance(ctx, driver=object(), configs=[], server_controller=object())
    assert captured["context"].per_run_timeout_s == 21600.0
    assert captured["runner_kwargs"]["wait_healthy_timeout_s"] == 5400.0
