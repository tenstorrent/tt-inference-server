# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""MiMo-V2.6-Flash-RL and -MOPD on the Blaze d-gen P/D deployment on exabox (dev catalog, SUPER_CLUSTER).

The deployments are tt-orchestration charts/ttop-pmix-disaggregated-dgen/values/values.mimo-v2.6-flash-rl.yaml
(agentic-models main 7e407152) and values.mimo-v2.6-flash-mopd.yaml (main 166a553a: the same model implementation with
the MOPD checkpoint): one slot (global.pd.maxSlots), a 1,044,480-token context (global.model.maxSeqLen) and MiMo's
qwen3 reasoning and qwen3_coder tool-call parsers. tt-shield's Run tests reaches them with
`run.py --model <name> --device super_cluster --dev-mode --server-url <frontend>`: GPQA-Diamond through the chat API,
the vLLM benchmark sweep at the one user the deployment serves, and spec tests.
"""

import pytest

from llm_module.agentic_traces.schema import TraceSource
from reference_config.agentic_traces.agentic_traces_config import (
    get_agentic_traces_config,
)
from reference_config.benchmarking.benchmark_config import build_benchmark_config
from reference_config.evals.eval_config import ALL_EVAL_CONFIGS
from test_module.test_categorization_system import TestFilter
from workflows.model_spec import load_templates_from_yaml, resolve_model_spec
from workflows.utils import get_repo_root_path
from workflows.workflow_types import BenchmarkTaskType, DeviceTypes

MIMO_REPO = "XiaomiMiMo/MiMo-V2.6-Flash-RL"
MOPD_REPO = "XiaomiMiMo/MiMo-V2.6-Flash-MOPD"
REPOS = [MIMO_REPO, MOPD_REPO]
# Users each entry serves at once. -RL is the 1P1D (one slot). On this branch -MOPD is the nine-user 1P3D (tt-shield
# pmopsd / pmopse): three decodes with three slots each (tt-orchestration vcankovic/mimo-1p3d-9users). tt-shield's Run
# tests does not pass the catalog leaf's limits, so this spec is what the tests send; vcankovic/mimo-1p3d keeps three
# users (one per decode) and the 1P1D (vcankovic/mimo-pd) one.
USERS = {MIMO_REPO: 1, MOPD_REPO: 9}
# Tokens the full-window sweep point leaves for MiMo's chat template, which adds 7 to a single user message.
CHAT_TEMPLATE_RESERVE = 128


def _spec(repo):
    templates = load_templates_from_yaml(
        get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
    )
    specs = [
        spec
        for template in templates
        if template.weights == [repo]
        for spec in template.expand_to_specs()
    ]
    return resolve_model_spec(
        specs, model=repo, device="super_cluster", catalog_name="dev"
    )


@pytest.mark.parametrize("repo", REPOS)
def test_the_spec_matches_the_deployment(repo):
    spec = _spec(repo)
    name = repo.split("/")[1]
    assert spec.model_name == name  # what tt-shield passes as --model
    assert spec.model_id == f"id_blaze_{name}_super_cluster"
    assert spec.device_type == DeviceTypes.SUPER_CLUSTER
    assert spec.device_model_spec.max_concurrency == USERS[repo]
    assert spec.device_model_spec.max_context == 1044480
    assert spec.metadata == {
        "remote_api_model": repo,  # the dgen-workers' --served-model-name
        "reasoning_parser_name": "qwen3",
        "tool_call_parser_name": "qwen3_coder",
    }


def test_gpqa_diamond_runs_through_the_chat_api_with_mimos_recommended_sampling():
    (task,) = ALL_EVAL_CONFIGS[MIMO_REPO].tasks
    assert task.task_name == "r1_gpqa_diamond"
    # The frontend applies MiMo's chat template (thinking on unless enable_thinking is false) and the reasoning
    # parser, so the answer extractor reads the final message.
    assert task.use_chat_api is True
    gen = task.gen_kwargs
    assert gen["stream"] == "false"
    assert gen["until"]  # the Dynamo frontend rejects an empty stop list
    assert (gen["temperature"], gen["top_p"]) == (1.0, 0.95)  # MiMo's model card
    assert task.model_kwargs["max_length"] == 1044480
    # MiMo-V2.6-Flash-RL has no published or GPU reference GPQA-Diamond score: the run is informational.
    assert task.score.published_score is None
    assert task.score.gpu_reference_score is None


def test_mopd_gpqa_diamond_is_graded_against_its_gpu_reference():
    """MOPD reuses its GPU eval config as it is: the GPU reference (85.35, #5416) grades the score. It streams with a
    non-empty stop list, as GLM-5.3 and Kimi-K2.7-Code do through the same Dynamo frontend."""
    tasks = {t.task_name: t for t in ALL_EVAL_CONFIGS[MOPD_REPO].tasks}
    gpqa = tasks["r1_gpqa_diamond"]
    assert gpqa.score.gpu_reference_score == 85.35
    assert gpqa.use_chat_api is True
    assert gpqa.gen_kwargs["until"] and gpqa.gen_kwargs["stream"] == "true"
    assert (gpqa.gen_kwargs["temperature"], gpqa.gen_kwargs["top_p"]) == (1.0, 0.95)


def _sweep_points(repo):
    config = build_benchmark_config(_spec(repo))
    return [
        point
        for task in config.tasks
        if task.task_type == BenchmarkTaskType.HTTP_CLIENT_VLLM_API
        for point in task.param_map.get(DeviceTypes.SUPER_CLUSTER, [])
    ]


@pytest.mark.parametrize("repo", REPOS)
def test_the_benchmark_sweep_reaches_128k_inputs_at_one_and_at_all_its_users(repo):
    """The text sweep covers the 8K, 32K and 128K inputs asked for (and the standard points around them) at
    concurrency 1 and, where the entry serves more than one user, at all of them."""
    points = _sweep_points(repo)
    assert {point.max_concurrency for point in points} == {1, USERS[repo]}
    assert {(8192, 128), (32768, 128), (131072, 128)} <= {
        (point.isl, point.osl) for point in points
    }
    assert max(point.isl + point.osl for point in points) <= 1044480


def test_mopd_sweep_reaches_512k_and_the_full_window_at_one_and_all_its_users():
    """The 512K point asked for and one that fills the 1,044,480-token window once the chat template is added, each
    at 1 user and at all 9 (9 x the window is the budget nine slots hold: three users of the whole window on each
    decode, the limit the 9users preset serves). The full-window point leaves CHAT_TEMPLATE_RESERVE tokens for the
    template, so the request still has room for its 128-token answer. -RL, the one-slot 1P1D, keeps the standard
    super_cluster sweep (up to its 1M point) without these two."""
    by_point = {}
    for point in _sweep_points(MOPD_REPO):
        by_point.setdefault((point.isl, point.osl), set()).add(point.max_concurrency)
    assert by_point[(524160, 128)] == {1, USERS[MOPD_REPO]}
    # 1,044,224 + 128 + CHAT_TEMPLATE_RESERVE = the window
    assert by_point[(1044224, 128)] == {1, USERS[MOPD_REPO]}
    assert max(isl + osl for isl, osl in by_point) <= 1044480 - CHAT_TEMPLATE_RESERVE
    rl_points = {(p.isl, p.osl) for p in _sweep_points(MIMO_REPO)}
    assert (524160, 128) not in rl_points
    assert (1044224, 128) not in rl_points


def test_mopd_agentx_replays_the_full_one_million_traces_one_lane_per_user(monkeypatch):
    """AgentX (inferencex_agentx) replays recorded Claude Code sessions: the full dataset, which reaches the
    window, with one lane per slot of the 1P3D. -RL has no AgentX entry."""
    monkeypatch.delenv("AGENTX_CONCURRENCY", raising=False)
    config = get_agentic_traces_config(_spec(MOPD_REPO))
    assert config is not None
    (run,) = [r for r in config.runs if r.trace_source == TraceSource.INFERENCEX_AGENTX]
    assert run.public_dataset == "semianalysis_cc_traces_weka_062126"
    assert run.concurrency == USERS[MOPD_REPO]
    assert run.max_context_length is None  # derived from the spec: 1,044,480
    assert get_agentic_traces_config(_spec(MIMO_REPO)) is None


@pytest.mark.parametrize("repo", REPOS)
def test_spec_tests_run_the_api_parameter_checks_with_thinking_off(repo):
    """run.py --workflow spec_tests resolves its suites by repo id and device (test_module/dispatch.py). MiMo gets the
    vLLM parameter-conformance checks; they read message.content with small token budgets, so each request turns
    thinking off with the switch MiMo's chat template reads (enable_thinking)."""
    (suite,) = (
        TestFilter()
        .filter_by_model(repo)
        .filter_by_device("super_cluster")
        .filter_by_impl("blaze")
        .get_tests()
    )
    (case,) = [
        c for c in suite["test_cases"] if c["name"] == "VLLMParamConformanceTest"
    ]
    assert case["test_config"]["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize("repo", REPOS)
def test_only_what_the_tt_d_gen_worker_refuses_is_waived(repo):
    """The worker answers logprobs, n > 1 and the three penalties with 400 "request asks for behaviour this worker does
    not implement" (tt-shield run 46395184335). Those three checks are waived one by one; there is no waiver for the
    whole spec workflow, so any of the other six checks failing still blocks."""
    issues = _spec(repo).device_model_spec.known_issues
    spec_waivers = [i for i in issues if i.workflow_type.name == "SPEC_TESTS"]
    assert sorted(i.task_name for i in spec_waivers) == [
        "test_logprobs",
        "test_n",
        "test_penalties",
    ]
    assert all("does not implement" in i.reason for i in spec_waivers)
