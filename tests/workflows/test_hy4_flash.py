# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Hy4-flash on the Blaze d-gen P/D deployment on exabox (dev catalog, SUPER_CLUSTER).

The deployment is tt-orchestration charts/ttop-pmix-disaggregated-dgen/values/values.hy4-flash.yaml, the port of
agentic-models' deploy/charts/pd/values-hy4-flash-1p1d.yaml (main f0a1e251): the 1P3D with three slots on each of three
decodes (nine users, each with the whole window: global.model.maxSeqLen 1,044,480), a prefill that keeps three slots
whatever the users, and the hy_v4 reasoning and tool-call parsers. tt-shield's Run tests reaches it with
`run.py --model Hy4-flash --device super_cluster --dev-mode --server-url <frontend>`: GPQA-Diamond through the chat API,
the vLLM benchmark sweep at 1 and at 9 users, AgentX and spec tests.
"""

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

HY4_REPO = "tencent/Hy4-flash"
# Users the entry serves at once: the nine-user 1P3D, three slots on each of three decodes. For the 1P3D with one user
# per decode set this to 3, the spec's max_concurrency and the AgentX lanes in agentic_traces_config.py to match.
# tt-shield's Run tests does not pass the catalog leaf's limits, so the spec is what the tests send.
USERS = 9
WINDOW = 1044480  # global.model.maxSeqLen: 1M less one 4096-token prefill chunk
# Hy4's end-of-turn (EOS, id 120025) is <｜hy_end:opensource｜> with FULLWIDTH vertical bars (U+FF5C). Spelled with the
# escape so that nobody "fixes" it to ASCII bars, which would stop nothing.
HY4_END_OF_TURN = "<｜hy_end:opensource｜>"
# Tokens the full-window sweep point leaves for Hy4's chat template, which adds 21 to a single user message (24 with
# reasoning_effort no_think; measured with the model's tokenizer and template).
CHAT_TEMPLATE_RESERVE = 128


def _spec():
    templates = load_templates_from_yaml(
        get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
    )
    specs = [
        spec
        for template in templates
        if template.weights == [HY4_REPO]
        for spec in template.expand_to_specs()
    ]
    return resolve_model_spec(
        specs, model=HY4_REPO, device="super_cluster", catalog_name="dev"
    )


def test_the_spec_matches_the_deployment():
    spec = _spec()
    assert spec.model_name == "Hy4-flash"  # what tt-shield passes as --model
    assert spec.model_id == "id_blaze_Hy4-flash_super_cluster"
    assert spec.device_type == DeviceTypes.SUPER_CLUSTER
    assert spec.impl.impl_name == "blaze"
    assert spec.status.name == "EXPERIMENTAL"
    assert spec.supported_modalities == ["text"]  # text-only serving: no vision sweep
    assert spec.device_model_spec.max_concurrency == USERS
    assert spec.device_model_spec.max_context == WINDOW
    assert spec.metadata == {
        "remote_api_model": HY4_REPO,  # the dgen-workers' --served-model-name
        "reasoning_parser_name": "hy_v4",
        "tool_call_parser_name": "hy_v4",
    }


def test_the_token_budget_is_every_user_with_the_whole_window():
    """max_tokens_all_users follows context x concurrency on SUPER_CLUSTER, so USERS users each fit the whole window
    (the 512K and full-window sweep points at USERS concurrent requests are not clamped)."""
    assert _spec().device_model_spec.max_tokens_all_users == WINDOW * USERS


def test_gpqa_diamond_runs_through_the_chat_api_with_hy4s_recommended_sampling():
    tasks = {t.task_name: t for t in ALL_EVAL_CONFIGS[HY4_REPO].tasks}
    task = tasks["r1_gpqa_diamond"]
    # The frontend applies Hy4's chat template and the hy_v4 reasoning parser, so the answer extractor reads the final
    # message and the reasoning arrives separately (reasoning_content).
    assert task.use_chat_api is True
    assert task.capture_reasoning is True
    gen = task.gen_kwargs
    # Streams with a non-empty stop list, as MiMo-MOPD does through the same Dynamo frontend: the frontend rejects an
    # empty stop list, and a request of hours would otherwise sit silent behind the ngrok edge.
    assert gen["stream"] == "true"
    assert gen["until"] == [HY4_END_OF_TURN]
    assert (gen["temperature"], gen["top_p"]) == (0.9, 1.0)  # Hy4-flash's model card
    assert task.model_kwargs["max_length"] == WINDOW


def test_gpqa_diamond_keeps_thinking_on():
    """reasoning_effort defaults to "high" in Hy4's chat template, so no request switches it off or on."""
    task = {t.task_name: t for t in ALL_EVAL_CONFIGS[HY4_REPO].tasks}["r1_gpqa_diamond"]
    assert task.thinking is None
    assert task.request_body == {}


def test_gpqa_diamond_has_no_reference_score():
    """The Hy4-flash card publishes no GPQA-Diamond score and there is no GPU reference run: the run is informational
    (agentic-models' own runs, 0.919 on the 198 questions, are an anchor in the PR description, not a graded one)."""
    task = {t.task_name: t for t in ALL_EVAL_CONFIGS[HY4_REPO].tasks}["r1_gpqa_diamond"]
    assert task.score.published_score is None
    assert task.score.gpu_reference_score is None


def _sweep_points():
    config = build_benchmark_config(_spec())
    return [
        point
        for task in config.tasks
        if task.task_type == BenchmarkTaskType.HTTP_CLIENT_VLLM_API
        for point in task.param_map.get(DeviceTypes.SUPER_CLUSTER, [])
    ]


def test_the_benchmark_sweep_reaches_128k_inputs_at_one_and_at_all_its_users():
    """The text sweep covers the 8K, 32K and 128K inputs asked for (and the standard points around them) at
    concurrency 1 and at all USERS."""
    points = _sweep_points()
    assert {point.max_concurrency for point in points} == {1, USERS}
    assert {(8192, 128), (32768, 128), (131072, 128)} <= {
        (point.isl, point.osl) for point in points
    }
    assert max(point.isl + point.osl for point in points) <= WINDOW


def test_the_sweep_reaches_512k_and_the_full_window_at_one_and_all_its_users():
    """The 512K point asked for and one that fills the 1,044,480-token window once the chat template is added, each
    at 1 user and at all USERS. The full-window point leaves CHAT_TEMPLATE_RESERVE tokens for the template, so the
    request still has room for its 128-token answer."""
    by_point = {}
    for point in _sweep_points():
        by_point.setdefault((point.isl, point.osl), set()).add(point.max_concurrency)
    assert by_point[(524160, 128)] == {1, USERS}
    # 1,044,224 + 128 + CHAT_TEMPLATE_RESERVE = the window
    assert by_point[(1044224, 128)] == {1, USERS}
    assert max(isl + osl for isl, osl in by_point) <= WINDOW - CHAT_TEMPLATE_RESERVE


def test_agentx_replays_the_full_one_million_traces_one_lane_per_user(monkeypatch):
    """AgentX (inferencex_agentx) replays recorded Claude Code sessions: the full dataset, which reaches the window,
    with one lane per user. AGENTX_CONCURRENCY overrides the lanes."""
    monkeypatch.delenv("AGENTX_CONCURRENCY", raising=False)
    config = get_agentic_traces_config(_spec())
    assert config is not None
    (run,) = [r for r in config.runs if r.trace_source == TraceSource.INFERENCEX_AGENTX]
    assert run.public_dataset == "semianalysis_cc_traces_weka_062126"
    assert run.concurrency == USERS
    assert run.max_context_length is None  # derived from the spec: 1,044,480


def test_spec_tests_run_the_api_parameter_checks_with_thinking_off():
    """run.py --workflow spec_tests resolves its suites by repo id and device (test_module/dispatch.py). Hy4 gets the
    vLLM parameter-conformance checks; they read message.content with small token budgets, so each request turns
    thinking off with the switch Hy4's chat template reads: reasoning_effort "no_think" (its other value is "high";
    the template raises on anything else, and ignores enable_thinking)."""
    (suite,) = (
        TestFilter()
        .filter_by_model(HY4_REPO)
        .filter_by_device("super_cluster")
        .filter_by_impl("blaze")
        .get_tests()
    )
    (case,) = [
        c for c in suite["test_cases"] if c["name"] == "VLLMParamConformanceTest"
    ]
    assert case["test_config"]["chat_template_kwargs"] == {
        "reasoning_effort": "no_think"
    }


def test_only_what_the_tt_d_gen_worker_refuses_is_waived():
    """The worker answers logprobs, n > 1 and the three penalties with 400 "request asks for behaviour this worker does
    not implement" (measured on MiMo-V2.6-Flash-RL, tt-shield run 46395184335). Hy4-flash runs the same dgen-worker
    (50af33e3) as MiMo-MOPD, so the same three checks are waived one by one; there is no waiver for the whole spec
    workflow, so any of the other six checks failing still blocks. A waiver only demotes a failing check."""
    issues = _spec().device_model_spec.known_issues
    spec_waivers = [i for i in issues if i.workflow_type.name == "SPEC_TESTS"]
    assert sorted(i.task_name for i in spec_waivers) == [
        "test_logprobs",
        "test_n",
        "test_penalties",
    ]
    assert all("does not implement" in i.reason for i in spec_waivers)
