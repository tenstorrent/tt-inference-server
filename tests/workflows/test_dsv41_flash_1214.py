# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""DeepSeek-V4.1-Flash-1214 on the d-gen P/D deployment on exabox (dev catalog, SUPER_CLUSTER).

tt-shield's Run tests reaches it with `run.py --model DeepSeek-V4.1-Flash-1214 --device super_cluster --dev-mode
--server-url <frontend>`, whichever variant of the checkpoint was dispatched.
"""

import json
import os

from llm_module.agentic_traces.schema import TraceSource
from llm_module.tool_call_schema import SuiteSettings, build_request, load_cases
from reference_config.agentic_traces.agentic_traces_config import (
    get_agentic_traces_config,
)
from reference_config.evals.eval_config import ALL_EVAL_CONFIGS
from test_module.test_categorization_system import TestFilter
from workflows.model_spec import load_templates_from_yaml, resolve_model_spec
from workflows.utils import get_repo_root_path

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"


def _spec():
    path = get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
    specs = [
        spec
        for template in load_templates_from_yaml(path)
        if template.weights == [REPO]
        for spec in template.expand_to_specs()
    ]
    return resolve_model_spec(
        specs, model=REPO, device="super_cluster", catalog_name="dev"
    )


def test_the_spec_resolves_without_an_impl():
    spec = _spec()
    assert spec.model_id == "id_blaze_DeepSeek-V4.1-Flash-1214_super_cluster"
    assert spec.device_model_spec.max_concurrency == 64
    assert spec.device_model_spec.max_context == 131072


def test_evals_fit_the_spec_and_send_a_stop_string():
    spec = _spec()
    tasks = ALL_EVAL_CONFIGS[REPO].tasks
    assert {t.task_name for t in tasks} == {
        "r1_gpqa_diamond",
        "aime25",
        "leaderboard_ifeval",
    }
    for task in tasks:
        assert task.model_kwargs["max_length"] == spec.device_model_spec.max_context
        assert task.gen_kwargs["max_gen_toks"] < spec.device_model_spec.max_context
        assert task.gen_kwargs["until"]  # Dynamo rejects an empty stop list
        assert task.max_concurrent <= spec.device_model_spec.max_concurrency


def test_agentx_replays_at_32_lanes():
    (run,) = get_agentic_traces_config(_spec()).runs
    assert run.trace_source == TraceSource.INFERENCEX_AGENTX
    # The config reads the override when it is imported.
    assert run.concurrency == int(os.environ.get("AGENTX_CONCURRENCY", "32"))


def test_spec_tests_run_the_tool_call_schemas_non_strict():
    (suite,) = (
        TestFilter()
        .filter_by_model(REPO)
        .filter_by_device("super_cluster")
        .filter_by_impl("blaze")
        .get_tests()
    )
    configs = [
        case["test_config"]
        for case in suite["test_cases"]
        if case["name"] == "ToolCallSchemaConformanceTest"
    ]
    assert [c["tool_choice"] for c in configs] == ["auto", "required"]
    assert all(c["non_strict"] and c["non_blocking"] for c in configs)


def test_the_strict_switch_reaches_the_request():
    schema = json.loads(load_cases()[0].schema_text)
    for strict in (True, False):
        body = build_request(schema, SuiteSettings(strict=strict), stream=False)
        assert body["tools"][0]["function"]["strict"] is strict
