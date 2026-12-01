# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""CanaryMonitorTest: the canary of the C++ video server, read from /health and /metrics."""

import asyncio
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from test_module._test_common import NotApplicable, TestConfig
from test_module.load_param_tests.canary_monitor_test import (
    CanaryMonitorTest,
    canary_summary,
    parse_metrics,
)

PAGE = """\
# HELP tt_canary_state Current canary-monitor state
# TYPE tt_canary_state gauge
tt_canary_state{model_type="video",state="healthy"} 1
tt_canary_state{model_type="video",state="dead"} 0
tt_canary_failures_total{model_type="video",depth="shallow"} 0
tt_canary_probe_latency_seconds_count{model_type="video",depth="shallow"} 4
tt_canary_probe_latency_seconds_count{model_type="video",depth="deep"} 1
tt_video_generation_seconds_count 0
"""


def test_parse_metrics_reads_names_labels_and_values():
    samples = parse_metrics(PAGE)
    assert ("tt_video_generation_seconds_count", {}, 0.0) in samples
    assert (
        "tt_canary_state",
        {"model_type": "video", "state": "healthy"},
        1.0,
    ) in samples


def test_canary_summary():
    assert canary_summary(PAGE) == {
        "answered": {"shallow": 4, "deep": 1},
        "misses": 0.0,
        "state": "healthy",
    }


def _test(base_url, env_vars=None, targets=None):
    ctx = SimpleNamespace(
        service_port=8000,
        base_url=base_url,
        model_spec=SimpleNamespace(env_vars=env_vars or {}),
    )
    return CanaryMonitorTest(
        TestConfig({"timeout": 60}),
        targets or {"probe_wait_seconds": 1},
        ctx=ctx,
    )


def _server(page, health_status=200, health=None):
    health = health if health is not None else {
        "status": "ok",
        "canary_alive": True,
        "canary_state": "healthy",
    }

    async def health_handler(_request):
        return web.json_response(health, status=health_status)

    async def metrics(_request):
        return web.Response(text=page)

    app = web.Application()
    app.router.add_get("/health", health_handler)
    app.router.add_get("/metrics", metrics)
    return TestServer(app)


def _run(server, env_vars=None, targets=None):
    async def go():
        await server.start_server()
        try:
            test = _test(str(server.make_url("")).rstrip("/"), env_vars, targets)
            loop = asyncio.get_running_loop()
            assert await loop.run_in_executor(None, test._is_cpp_server)
            test._is_cpp_server = lambda: True
            return await test._run_specific_test_async()
        finally:
            await server.close()

    return asyncio.run(go())


def test_a_server_without_the_cpp_metrics_is_not_applicable(monkeypatch):
    test = _test("http://127.0.0.1:1")
    monkeypatch.setattr(test, "_is_cpp_server", lambda: False)
    with pytest.raises(NotApplicable):
        asyncio.run(test._run_specific_test_async())


def test_healthy_canary_with_answered_probes_passes():
    result = _run(_server(PAGE))
    assert result["success"] is True
    assert result["answered_probes"]["shallow"] == 4
    assert result["required_deep_probe"] is False


def test_a_missed_probe_fails():
    page = PAGE.replace(
        'tt_canary_failures_total{model_type="video",depth="shallow"} 0',
        'tt_canary_failures_total{model_type="video",depth="shallow"} 2',
    )
    result = _run(_server(page))
    assert result["success"] is False
    assert "2 probe(s) missed" in result["problems"]


def test_no_probe_answered_fails_after_the_wait():
    page = "\n".join(
        line for line in PAGE.splitlines() if "latency_seconds_count" not in line
    )
    result = _run(_server(page))
    assert result["success"] is False
    assert "no shallow probe was answered" in result["problems"]


def test_a_dead_canary_fails_through_health():
    page = PAGE.replace('state="healthy"} 1', 'state="healthy"} 0').replace(
        'state="dead"} 0', 'state="dead"} 1'
    )
    server = _server(
        page,
        health_status=503,
        health={"detail": "Canary monitor: model not serving"},
    )
    result = _run(server)
    assert result["success"] is False
    assert "/health answered 503" in result["problems"]
    assert "state is 'dead'" in result["problems"]


def test_the_deep_probe_is_required_when_the_spec_turns_it_on():
    no_deep = "\n".join(line for line in PAGE.splitlines() if 'depth="deep"} 1' not in line)
    result = _run(_server(no_deep), env_vars={"CANARY_DEEP_PROBE_ENABLED": "true"})
    assert result["required_deep_probe"] is True
    assert result["success"] is False
    assert "no deep probe was answered" in result["problems"]
    # With a deep probe answered the same spec passes.
    ok = _run(_server(PAGE), env_vars={"CANARY_DEEP_PROBE_ENABLED": "true"})
    assert ok["success"] is True
