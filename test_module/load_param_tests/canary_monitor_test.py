# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""The canary monitor of the C++ video server, seen from outside.

While no request is in flight the server sends itself a probe through the task
queue and counts the answers: ``/health`` shows the monitor's state and
``/metrics`` has ``tt_canary_probe_latency_seconds`` (answered probes, by depth) and
``tt_canary_failures_total`` (misses). This test waits for the first probe, then
checks that the state is healthy and that no probe was missed. With
``require_deep_probe`` (or when the model spec sets ``CANARY_DEEP_PROBE_ENABLED``) it also waits for a deep probe (the one that computes on
every chip), which the server only sends when ``CANARY_DEEP_PROBE_ENABLED`` is on.

Only the C++ server has these metrics; on any other server the test reports NA.
"""

import asyncio
import logging
import re
import time
from typing import TYPE_CHECKING

import aiohttp
import requests
from report_module.schema import Block

from .._test_common import (
    BaseTest,
    HardwareRequirement,
    NotApplicable,
    TestConfig,
)

if TYPE_CHECKING:
    from ..context import MediaContext

logger = logging.getLogger(__name__)

CPP_SERVER_METRICS_PREFIX = "tt_video_"
HTTP_OK = 200
DEFAULT_PROBE_WAIT_SECONDS = 180
POLL_SECONDS = 5
HEALTHY_STATES = ("healthy", "probing")

_SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+(\S+)\s*$")
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def parse_metrics(text: str) -> list[tuple[str, dict[str, str], float]]:
    """The samples of a Prometheus text page as (name, labels, value)."""
    samples = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.match(line)
        if match is None:
            continue
        name, raw_labels, raw_value = match.groups()
        try:
            value = float(raw_value)
        except ValueError:
            continue
        labels = dict(_LABEL.findall(raw_labels or ""))
        samples.append((name, labels, value))
    return samples


def canary_summary(text: str) -> dict:
    """Answered probes by depth, missed probes and the active state."""
    answered = {"shallow": 0, "deep": 0}
    misses = 0.0
    state = None
    for name, labels, value in parse_metrics(text):
        if name == "tt_canary_probe_latency_seconds_count":
            depth = labels.get("depth", "")
            answered[depth] = answered.get(depth, 0) + int(value)
        elif name == "tt_canary_failures_total":
            misses += value
        elif name == "tt_canary_state" and value == 1.0:
            state = labels.get("state")
    return {"answered": answered, "misses": misses, "state": state}


class CanaryMonitorTest(BaseTest):
    KIND = "canary_monitor"
    TASK_TYPE = "video"
    HARDWARE_REQUIREMENT = HardwareRequirement.FULL_BOARD

    """The canary answers its probes and reports a healthy state."""

    def _is_cpp_server(self) -> bool:
        try:
            response = requests.get(f"{self.base_url}/metrics", timeout=10)
        except Exception as e:  # noqa: BLE001 - no /metrics means not the C++ server
            logger.info(f"No /metrics to read: {e}")
            return False
        return response.status_code == HTTP_OK and any(
            line.startswith(CPP_SERVER_METRICS_PREFIX)
            for line in response.text.splitlines()
        )

    def _deep_probe_enabled(self) -> bool:
        """The served model's spec turns the deep probe on (CANARY_DEEP_PROBE_ENABLED)."""
        spec = getattr(self.ctx, "model_spec", None)
        env_vars = getattr(spec, "env_vars", None) or {}
        return str(env_vars.get("CANARY_DEEP_PROBE_ENABLED", "")).lower() in (
            "1",
            "true",
            "yes",
            "on",
        )

    async def _read(self, session: aiohttp.ClientSession) -> tuple[dict, dict]:
        async with session.get(f"{self.base_url}/health") as response:
            health = {"http_status": response.status}
            try:
                health.update(await response.json())
            except Exception:  # noqa: BLE001 - a non-JSON body is reported as is
                pass
        async with session.get(f"{self.base_url}/metrics") as response:
            summary = canary_summary(await response.text())
        return health, summary

    async def _run_specific_test_async(self):
        if not self._is_cpp_server():
            raise NotApplicable(
                "the canary metrics are read from the C++ server; "
                "this server has no tt_video_* metrics"
            )

        wait = self.targets.get("probe_wait_seconds", DEFAULT_PROBE_WAIT_SECONDS)
        need_deep = bool(self.targets.get("require_deep_probe", False)) or (
            self._deep_probe_enabled()
        )
        started = time.perf_counter()
        health, summary = {}, {"answered": {}, "misses": 0.0, "state": None}
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30)
        ) as session:
            while True:
                health, summary = await self._read(session)
                answered = summary["answered"]
                seen = answered.get("shallow", 0) >= 1 and (
                    not need_deep or answered.get("deep", 0) >= 1
                )
                if seen or time.perf_counter() - started > wait:
                    break
                await asyncio.sleep(POLL_SECONDS)

        waited = time.perf_counter() - started
        answered = summary["answered"]
        problems = []
        if answered.get("shallow", 0) < 1:
            problems.append("no shallow probe was answered")
        if need_deep and answered.get("deep", 0) < 1:
            problems.append("no deep probe was answered")
        if summary["misses"] > 0:
            problems.append(f"{summary['misses']:.0f} probe(s) missed")
        if health.get("http_status") != HTTP_OK:
            problems.append(f"/health answered {health.get('http_status')}")
        if summary["state"] not in HEALTHY_STATES:
            problems.append(f"state is {summary['state']!r}")
        if health.get("canary_alive") is False:
            problems.append("/health says the canary is not alive")
        for problem in problems:
            logger.error(f"canary check failed: {problem}")
        return {
            "success": not problems,
            "problems": problems,
            "state": summary["state"],
            "answered_probes": answered,
            "missed_probes": summary["misses"],
            "health_status": health.get("http_status"),
            "waited_seconds": waited,
            "required_deep_probe": need_deep,
        }


def run_canary_monitor(ctx: "MediaContext", targets: dict | None = None) -> Block:
    """Run :class:`CanaryMonitorTest` under ``ctx`` and return its Block."""
    test_config = TestConfig(
        {
            "timeout": 600,
            "retry_attempts": 1,
            "retry_delay": 10,
            "break_on_failure": False,
        }
    )
    return CanaryMonitorTest(test_config, targets or {}, ctx=ctx).run_tests()
