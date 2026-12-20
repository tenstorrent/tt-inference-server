# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""No benchmark tool writes the endpoint key into the run log.

The run log is uploaded with the CI artifact, where GitHub's secret masking
does not apply. Each case runs one tool up to the point where it launches its
process, with the key set the way CI sets it, and fails if the key shows up in
any log record or on stdout/stderr. That covers commands logged by
``run_command`` and any command a tool logs on its own. A tool that prints its
own arguments must not get the key as one of them.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_module.agentic import harbor
from llm_module.agentic_traces.runs import build_runs as build_trace_runs
from llm_module.config import DriverContext, LLMRunConfig, ServerConnection
from llm_module.drivers import aiperf_spec_decode
from llm_module.drivers.aiperf import AIPerfDriver
from llm_module.drivers.aiperf_agentic_traces import AIPerfAgenticTracesDriver
from llm_module.drivers.aiperf_prefix_cache import AIPerfPrefixCacheDriver
from llm_module.drivers.aiperf_spec_decode import AIPerfSpecDecodeDriver
from llm_module.drivers.genai_perf import GenAIPerfDriver
from llm_module.drivers.guidellm import GuideLLMDriver
from llm_module.drivers.swo_bench_agentic_traces import SwoBenchAgenticTracesDriver
from llm_module.drivers.vllm import VLLMBenchDriver
from llm_module.prefix_cache.scenarios import build_runs as build_prefix_cache_runs
from llm_module.spec_decode import SpecDecodeRun
from reference_config.agentic_traces.agentic_traces_config import (
    AGENTIC_TRACES_CONFIGS,
    TraceSource,
)
from workflows.workflow_types import AgenticTracesMode

KEY = "sk-test-run-log-0123456789"
HF_KEY = "hf_test_run_log_0123456789"
ENDPOINT = "https://inference.example/v1"
# Never executed: the launched fixture stubs every launch.
VENV_PYTHON = Path("/opt/venv/bin/python")

# A real CI config that has both trace sources (AIPerf replay and swo-bench).
KIMI = SimpleNamespace(
    model_id="id_blaze_Kimi-K2.7-Code_super_cluster",
    model_name="Kimi-K2.7-Code",
    hf_model_repo="moonshotai/Kimi-K2.7-Code",
    device_model_spec=SimpleNamespace(max_context=262144),
    metadata={},
)


@pytest.fixture
def launched(monkeypatch):
    """Record each command a tool launches; start nothing, report exit code 1."""
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append(([str(c) for c in cmd], kwargs.get("env") or {}))
        return subprocess.CompletedProcess(cmd, 1)

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            commands.append(([str(c) for c in cmd], kwargs.get("env") or {}))

        def wait(self, timeout=None):
            return 1

        def poll(self):
            return 1

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    return commands


def _server() -> ServerConnection:
    return ServerConnection(
        base_url="https://inference.example",
        service_port=443,
        model="org/model",
        auth_token=KEY,
        is_remote=True,
    )


def _context(tmp_path: Path) -> DriverContext:
    return DriverContext(output_dir=tmp_path / "out")


def _sweep_point() -> LLMRunConfig:
    return LLMRunConfig(isl=128, osl=128, max_concurrency=1, num_prompts=8)


def _trace_run(source: TraceSource):
    runs = build_trace_runs(
        AGENTIC_TRACES_CONFIGS[KIMI.model_id], KIMI, mode=AgenticTracesMode.CI
    )
    return next(run for run in runs if run.trace_source is source)


def run_aiperf(tmp_path, monkeypatch):
    driver = AIPerfDriver(venv_python=VENV_PYTHON)
    driver.run(_sweep_point(), _server(), _context(tmp_path))


def run_genai_perf(tmp_path, monkeypatch):
    driver = GenAIPerfDriver(docker_image="genai-perf:test", hf_cache=tmp_path / "hf")
    driver.run(_sweep_point(), _server(), _context(tmp_path))


def run_guidellm(tmp_path, monkeypatch):
    driver = GuideLLMDriver(guidellm_binary="/opt/venv/bin/guidellm")
    driver.run(_sweep_point(), _server(), _context(tmp_path))


def run_vllm_bench(tmp_path, monkeypatch):
    driver = VLLMBenchDriver(vllm_binary="/opt/venv/bin/vllm")
    driver.run(_sweep_point(), _server(), _context(tmp_path))


def run_agentic_traces(tmp_path, monkeypatch):
    driver = AIPerfAgenticTracesDriver(
        venv_python=VENV_PYTHON,
        artifact_root=tmp_path / "artifacts",
        output_dir=tmp_path / "out",
    )
    trace_run = _trace_run(TraceSource.INFERENCEX_AGENTX)
    driver.run(trace_run, _server(), _context(tmp_path))


def run_swo_bench(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "swo-bench").touch()
    driver = SwoBenchAgenticTracesDriver(
        venv_python=bin_dir / "python",
        artifact_root=tmp_path / "artifacts",
        output_dir=tmp_path / "out",
    )
    driver.run(_trace_run(TraceSource.SWARMONE), _server(), _context(tmp_path))


def run_prefix_cache(tmp_path, monkeypatch):
    driver = AIPerfPrefixCacheDriver(
        venv_python=VENV_PYTHON,
        artifact_root=tmp_path / "artifacts",
        model_repo="org/model",
        output_dir=tmp_path / "out",
    )
    # Trace scenarios need a trace file; they pass the key the same way.
    for prefix_run in build_prefix_cache_runs("ci"):
        if not prefix_run.uses_trace:
            driver.run(prefix_run, _server(), _context(tmp_path))


def run_spec_decode(tmp_path, monkeypatch):
    monkeypatch.setattr(
        aiperf_spec_decode, "_snapshot_counters", lambda url, metrics_urls: {}
    )
    driver = AIPerfSpecDecodeDriver(
        venv_python=VENV_PYTHON,
        artifact_root=tmp_path / "artifacts",
        model_repo="org/model",
        model_id="org/model",
        output_dir=tmp_path / "out",
    )
    spec_run = SpecDecodeRun(
        public_dataset="speed_bench_coding", max_concurrency=1, num_prompts=4
    )
    driver.run(spec_run, _server(), _context(tmp_path))


def _harbor_config(tmp_path: Path, **overrides) -> harbor.HarborRunConfig:
    return harbor.HarborRunConfig(
        task_name="tb",
        dataset="terminal-bench/terminal-bench-2-1",
        agent="terminus-2",
        model_name="openai/org/model",
        jobs_dir=tmp_path / "jobs",
        api_base=ENDPOINT,
        n_concurrent_trials=1,
        n_attempts=1,
        environment_type="docker",
        agent_kwargs={},
        n_tasks=None,
        override_cpus=None,
        override_memory_mb=None,
        timeout_multiplier=None,
        agent_timeout_sec=None,
        venv_python=VENV_PYTHON,
        **overrides,
    )


def run_harbor_with_flags(tmp_path, monkeypatch):
    """Harbor's agent reads the key from the environment it inherits."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    harbor.run(_harbor_config(tmp_path))


def run_harbor_with_config_file(tmp_path, monkeypatch):
    """tau3's simulated user gets the key through the job config's env."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    environment_env = {
        "TAU2_USER_MODEL": "openai/org/model",
        "OPENAI_API_KEY": KEY,
        "OPENAI_BASE_URL": ENDPOINT,
    }
    harbor.run(_harbor_config(tmp_path, environment_env=environment_env))


TOOLS = [
    run_aiperf,
    run_genai_perf,
    run_guidellm,
    run_vllm_bench,
    run_agentic_traces,
    run_swo_bench,
    run_prefix_cache,
    run_spec_decode,
    run_harbor_with_flags,
    run_harbor_with_config_file,
]


@pytest.mark.parametrize(
    "run_tool", TOOLS, ids=lambda tool: tool.__name__.removeprefix("run_")
)
def test_the_key_stays_out_of_the_run_log(
    run_tool, launched, caplog, capsys, tmp_path, monkeypatch
):
    monkeypatch.setenv("HF_TOKEN", HF_KEY)
    caplog.set_level(logging.DEBUG)

    run_tool(tmp_path, monkeypatch)

    # Without this, a case that stopped passing the key would pass vacuously.
    reached = any(KEY in " ".join(cmd) or KEY in env.values() for cmd, env in launched)
    assert reached, "the key never reached the tool, so this case checks nothing"
    out, err = capsys.readouterr()
    for secret in (KEY, HF_KEY):
        assert secret not in caplog.text
        assert secret not in out + err


def test_vllm_bench_gets_the_key_only_from_its_environment(
    launched, tmp_path, monkeypatch
):
    """``vllm bench serve`` prints its parsed arguments at startup (``print(args)``
    in ``vllm/benchmarks/serve.py``), and that output is in the run log."""
    run_vllm_bench(tmp_path, monkeypatch)

    [(cmd, env)] = launched
    assert KEY not in " ".join(cmd)
    assert env["OPENAI_API_KEY"] == KEY
