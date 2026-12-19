# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Ripple-65B-Preview on the Blaze d-gen P/D deployment on exabox (dev catalog, SUPER_CLUSTER): benchmarks and AgentX.

The deployment is tt-orchestration charts/ttop-pmix-disaggregated-dgen/values/values.ripple-65b.yaml: the 1P3D with three
slots on each of three decodes and nine at the prefill (nine users, each with the whole window: global.model.maxSeqLen
1,044,480). tt-shield's Run tests reaches it with `run.py --model Ripple-65B-Preview --device super_cluster --dev-mode
--server-url <frontend>`: the vLLM benchmark sweep at 1 and at 9 users, and AgentX.
"""

from llm_module.agentic_traces.schema import TraceSource
from reference_config.agentic_traces.agentic_traces_config import (
    get_agentic_traces_config,
)
from reference_config.benchmarking.benchmark_config import build_benchmark_config
from workflows.model_spec import load_templates_from_yaml, resolve_model_spec
from workflows.utils import get_repo_root_path
from workflows.workflow_types import BenchmarkTaskType, DeviceTypes

RIPPLE_REPO = "ricursiveAI/Ripple-65B-Preview"
# Users the deployment serves at once: three slots on each of three decodes; the prefill holds all nine.
USERS = 9
# AgentX lanes: two thirds of the users.
AGENTX_LANES = 6
# global.model.maxSeqLen: 1M less one 5,120-token prefill chunk. The spec says 1,048,576 (the model card's window).
DEPLOYED_WINDOW = 1044480
# A random prompt asked at 1,020,000 tokens came out at 1,067,655 with Ripple's tokenizer (tt-shield perf-benchmark on
# pr65s12, 2026-12-18: the server never answered), so a sweep input is worth this many times its asked length.
TOKENIZER_OVERSHOOT = 1067655 / 1020000


def _spec():
    templates = load_templates_from_yaml(
        get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
    )
    specs = [
        spec
        for template in templates
        if template.weights == [RIPPLE_REPO]
        for spec in template.expand_to_specs()
    ]
    return resolve_model_spec(
        specs, model=RIPPLE_REPO, device="super_cluster", catalog_name="dev"
    )


def _sweep_points():
    config = build_benchmark_config(_spec())
    return [
        point
        for task in config.tasks
        if task.task_type == BenchmarkTaskType.HTTP_CLIENT_VLLM_API
        for point in task.param_map.get(DeviceTypes.SUPER_CLUSTER, [])
    ]


def test_the_spec_serves_nine_users():
    assert _spec().device_model_spec.max_concurrency == USERS


def test_the_benchmark_sweep_runs_at_one_and_at_all_its_users():
    """The text sweep covers the 8K, 32K and 128K inputs (and the standard points around them) at 1 user and at all
    USERS."""
    points = _sweep_points()
    assert {point.max_concurrency for point in points} == {1, USERS}
    assert {(8192, 128), (32768, 128), (131072, 128)} <= {
        (point.isl, point.osl) for point in points
    }


def test_the_sweep_reaches_512k_at_one_and_all_its_users():
    by_point = {}
    for point in _sweep_points():
        by_point.setdefault((point.isl, point.osl), set()).add(point.max_concurrency)
    assert by_point[(524160, 128)] == {1, USERS}


def test_no_sweep_input_overshoots_the_deployed_window_after_the_tokenizer():
    """The sweep's random prompts are re-tokenized longer than asked; the longest still fits the window with its answer.
    (The standard 1,023,872-token point of a 1M model is left out: it would come out above 1,044,480.)"""
    points = _sweep_points()
    assert max(point.isl + point.osl for point in points) <= DEPLOYED_WINDOW
    for point in points:
        assert point.isl * TOKENIZER_OVERSHOOT + point.osl <= DEPLOYED_WINDOW, point
    assert 1023872 not in {point.isl for point in points}


def test_agentx_replays_the_full_one_million_traces_in_fewer_lanes_than_the_slots(
    monkeypatch,
):
    """AgentX (inferencex_agentx) replays recorded Claude Code sessions: the full dataset, which reaches the window.
    The lanes stay below the slot pool, on both sides (nine users; the prefill holds nine): at or above it the prefix
    cache thrashes or the decode goes silent. Two thirds of the users, as Hy4's 2 lanes on 3 slots (cache read 93.5%).
    AGENTX_CONCURRENCY overrides the lanes."""
    monkeypatch.delenv("AGENTX_CONCURRENCY", raising=False)
    config = get_agentic_traces_config(_spec())
    assert config is not None
    (run,) = [r for r in config.runs if r.trace_source == TraceSource.INFERENCEX_AGENTX]
    assert run.public_dataset == "semianalysis_cc_traces_weka_062126"
    assert run.concurrency == AGENTX_LANES
    assert run.concurrency < USERS
    assert run.max_context_length is None  # derived from the spec
