# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""GLM-5.4 on the Blaze d-gen P/D deployment on exabox (dev catalog, SUPER_CLUSTER).

The deployment is tt-orchestration charts/ttop-pmix-disaggregated-dgen/values/values.glm54.yaml: two user slots per
decode ring, a 1M-token window. 1P1D has one ring and 1P3D has three.
"""

import pytest

from llm_module.agentic_traces.schema import TraceSource
from reference_config.agentic_traces.agentic_traces_config import (
    get_agentic_traces_config,
)
from reference_config.benchmarking.benchmark_config import build_benchmark_config
from reference_config.evals.eval_config import ALL_EVAL_CONFIGS
from workflows.model_spec import load_templates_from_yaml, resolve_model_spec
from workflows.utils import get_repo_root_path
from workflows.workflow_types import DeviceTypes

REPO = "zai-org/GLM-5.4"
WINDOW = 1048576
PROMPT_LIMIT = 1044480  # prefill's admission limit, below the window so a prompt at the limit can answer
SLOTS_PER_RING, RINGS = 2, 3


@pytest.fixture(scope="module")
def spec():
    templates = load_templates_from_yaml(
        get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
    )
    specs = [s for t in templates if t.weights == [REPO] for s in t.expand_to_specs()]
    return resolve_model_spec(
        specs, model=REPO, device="super_cluster", catalog_name="dev"
    )


@pytest.fixture(scope="module")
def tasks():
    return {t.task_name: t for t in ALL_EVAL_CONFIGS[REPO].tasks}


def test_the_spec_matches_one_ring(spec):
    assert spec.model_name == "GLM-5.4"  # what tt-shield passes as --model
    assert spec.model_id == "id_blaze_GLM-5.4_super_cluster"
    assert spec.device_type == DeviceTypes.SUPER_CLUSTER
    assert spec.device_model_spec.max_concurrency == SLOTS_PER_RING
    assert spec.device_model_spec.max_context == WINDOW


def test_the_qualification_tasks(tasks):
    assert set(tasks) == {
        "longbench2_generate",
        "gpqa_diamond_cot_zeroshot",
        "terminal_bench_2_1",
        "tau3_bench_banking",
        "chartqapro",  # image input: needs the encoder
    }
    for task in tasks.values():
        score = task.score
        assert score.published_score is None and score.gpu_reference_score is None


def test_every_request_fits_the_window(tasks):
    longbench = tasks["longbench2_generate"]
    prompt = longbench.custom_dataset_kwargs["maximum_isl"]
    assert prompt < PROMPT_LIMIT and prompt + longbench.gen_kwargs["max_gen_toks"] < WINDOW
    for name in ("longbench2_generate", "gpqa_diamond_cot_zeroshot"):
        assert tasks[name].model_kwargs["max_length"] <= WINDOW
        assert tasks[name].gen_kwargs["max_gen_toks"] < WINDOW
    agent = tasks["terminal_bench_2_1"].agentic_eval_config.agent_kwargs
    info = agent["model_info"]
    assert info["max_input_tokens"] + info["max_output_tokens"] <= WINDOW
    assert agent["llm_kwargs"]["max_tokens"] == info["max_output_tokens"]


def test_the_agentic_tasks_talk_to_this_model(tasks):
    cfg = tasks["tau3_bench_banking"].agentic_eval_config
    assert cfg.environment_env["TAU2_USER_MODEL"] == f"openai/{REPO}"
    assert cfg.verifier_env["TAU2_NL_ASSERTIONS_MODEL"] == f"openai/{REPO}"


def test_the_tasks_carry_the_three_ring_concurrency(tasks):
    """The spec's max_concurrency lowers the lm-eval tasks to one ring; AGENTIC_MAX_CONCURRENT_TRIALS the agentic."""
    for name in ("longbench2_generate", "gpqa_diamond_cot_zeroshot", "chartqapro"):
        assert tasks[name].max_concurrent == SLOTS_PER_RING * RINGS
    for name in ("terminal_bench_2_1", "tau3_bench_banking"):
        cfg = tasks[name].agentic_eval_config
        assert cfg.n_concurrent_trials == SLOTS_PER_RING * RINGS


def test_agentx(spec, monkeypatch):
    (run,) = get_agentic_traces_config(spec).runs
    assert run.trace_source == TraceSource.INFERENCEX_AGENTX
    assert run.max_context_length == PROMPT_LIMIT
    assert run.concurrency == SLOTS_PER_RING


def test_the_benchmark_sweep_stays_in_the_window(spec):
    config = build_benchmark_config(spec)
    # A task without an input length (e.g. structured output) sets none here.
    params = [
        p
        for task in config.tasks
        for p in task.param_map[DeviceTypes.SUPER_CLUSTER]
        if p.isl is not None
    ]
    assert params
    assert all(p.isl + p.osl <= WINDOW for p in params)
    assert {p.max_concurrency for p in params} == {1, SLOTS_PER_RING}
    assert max(p.isl for p in params) == 1023872  # the longest point that fits the window with its output
