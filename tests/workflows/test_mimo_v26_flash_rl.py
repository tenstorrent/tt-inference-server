# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""MiMo-V2.6-Flash-RL on the Blaze d-gen P/D deployment on exabox (dev catalog, SUPER_CLUSTER).

The deployment is tt-orchestration charts/ttop-pmix-disaggregated-dgen/values/values.mimo-v2.6-flash-rl.yaml
(agentic-models main 7e407152): one slot (global.pd.maxSlots), a 1,044,480-token context (global.model.maxSeqLen) and
MiMo's qwen3 reasoning and qwen3_coder tool-call parsers. tt-shield's Run tests reaches it with
`run.py --model MiMo-V2.6-Flash-RL --device super_cluster --dev-mode --server-url <frontend>`: GPQA-Diamond through the
chat API, the vLLM benchmark sweep at the one user the deployment serves, and spec tests.
"""

from reference_config.benchmarking.benchmark_config import build_benchmark_config
from reference_config.evals.eval_config import ALL_EVAL_CONFIGS
from test_module.test_categorization_system import TestFilter
from workflows.model_spec import load_templates_from_yaml, resolve_model_spec
from workflows.utils import get_repo_root_path
from workflows.workflow_types import BenchmarkTaskType, DeviceTypes

MIMO_REPO = "XiaomiMiMo/MiMo-V2.6-Flash-RL"


def _spec():
    templates = load_templates_from_yaml(
        get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
    )
    specs = [
        spec
        for template in templates
        if template.weights == [MIMO_REPO]
        for spec in template.expand_to_specs()
    ]
    return resolve_model_spec(
        specs, model=MIMO_REPO, device="super_cluster", catalog_name="dev"
    )


def test_the_spec_matches_the_deployment():
    spec = _spec()
    assert spec.model_name == "MiMo-V2.6-Flash-RL"  # what tt-shield passes as --model
    assert spec.model_id == "id_blaze_MiMo-V2.6-Flash-RL_super_cluster"
    assert spec.device_type == DeviceTypes.SUPER_CLUSTER
    assert spec.device_model_spec.max_concurrency == 1
    assert spec.device_model_spec.max_context == 1044480
    assert spec.metadata == {
        "remote_api_model": MIMO_REPO,  # the dgen-workers' --served-model-name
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
    assert (
        gen["stream"] == "false"
    )  # lm-eval's chat streaming parser fails on every response
    assert gen["until"]  # the Dynamo frontend rejects an empty stop list
    assert (gen["temperature"], gen["top_p"]) == (1.0, 0.95)  # MiMo's model card
    assert task.model_kwargs["max_length"] == 1044480
    # MiMo-V2.6-Flash has no published or GPU reference GPQA-Diamond score yet: the run is informational.
    assert task.score.published_score is None
    assert task.score.gpu_reference_score is None


def test_the_benchmark_sweep_reaches_128k_inputs_at_the_one_user_it_serves():
    """The text sweep covers the 8K, 32K and 128K inputs asked for (and the standard points around them) at
    concurrency 1. The structured-output check keeps its fixed concurrency of 4 for every model; on MiMo's one slot
    those requests queue."""
    config = build_benchmark_config(_spec())
    points = [
        point
        for task in config.tasks
        if task.task_type == BenchmarkTaskType.HTTP_CLIENT_VLLM_API
        for point in task.param_map.get(DeviceTypes.SUPER_CLUSTER, [])
    ]
    assert points and all(point.max_concurrency == 1 for point in points)
    assert {(8192, 128), (32768, 128), (131072, 128)} <= {
        (point.isl, point.osl) for point in points
    }
    assert max(point.isl + point.osl for point in points) <= 1044480


def test_spec_tests_run_the_api_parameter_checks_with_thinking_off():
    """run.py --workflow spec_tests resolves its suites by repo id and device (test_module/dispatch.py). MiMo gets the
    vLLM parameter-conformance checks; they read message.content with small token budgets, so each request turns
    thinking off with the switch MiMo's chat template reads (enable_thinking)."""
    (suite,) = (
        TestFilter()
        .filter_by_model(MIMO_REPO)
        .filter_by_device("super_cluster")
        .filter_by_impl("blaze")
        .get_tests()
    )
    (case,) = [
        c for c in suite["test_cases"] if c["name"] == "VLLMParamConformanceTest"
    ]
    assert case["test_config"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_only_what_the_tt_d_gen_worker_refuses_is_waived():
    """The worker answers logprobs, n > 1 and the three penalties with 400 "request asks for behaviour this worker does
    not implement" (tt-shield run 46395184335). Those three checks are waived one by one; there is no waiver for the
    whole spec workflow, so any of the other six checks failing still blocks."""
    issues = _spec().device_model_spec.known_issues
    spec_waivers = [i for i in issues if i.workflow_type.name == "SPEC_TESTS"]
    assert sorted(i.task_name for i in spec_waivers) == [
        "test_logprobs",
        "test_n",
        "test_penalties",
    ]
    assert all("does not implement" in i.reason for i in spec_waivers)
