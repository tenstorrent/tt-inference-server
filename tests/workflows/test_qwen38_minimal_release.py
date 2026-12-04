# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

from pathlib import Path

from llm_module.benchmark_configs import get_llm_configs
from reference_config.benchmarking.benchmark_config import get_benchmark_config
from reference_config.evals.eval_config import _eval_config_map
from workflows.model_spec import load_templates_from_yaml, resolve_model_spec
from workflows.utils import get_repo_root_path
from workflows.workflow_types import EvalLimitMode, ModelStatusTypes, WorkflowVenvType


def _qwen38_spec():
    templates = load_templates_from_yaml(
        get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
    )
    template = next(t for t in templates if t.weights == ["Qwen/Qwen3.8-27B"])
    return template.expand_to_specs()[0]


def test_qwen38_release_runs_full_benchmarks_but_grades_only_128_128():
    template_spec = _qwen38_spec()
    spec = resolve_model_spec(
        [template_spec],
        model="Qwen/Qwen3.8-27B",
        device="p300x2",
        impl="qwen38-27b-qb2",
        catalog_name="Shield",
    )
    benchmark_config = get_benchmark_config(spec)
    run_configs = get_llm_configs(spec, spec.device_type)

    assert spec.status == ModelStatusTypes.COMPLETE
    assert spec.impl.impl_name == "qwen38-27b-qb2"
    assert spec.device_model_spec.max_concurrency == 16
    assert spec.device_model_spec.max_tokens_all_users == 1_050_592
    assert spec.device_model_spec.vllm_args["max_num_seqs"] == "16"
    assert spec.device_model_spec.env_vars["EXTRA_MODELS_DIR"] == (
        "../../tt-metal/models/demos"
    )
    assert len(benchmark_config.tasks) == 3
    assert len(run_configs) == 24
    assert max(cfg.max_concurrency for cfg in run_configs) == 16
    assert max(cfg.isl for cfg in run_configs) == 131072
    graded = [cfg for cfg in run_configs if cfg.targets]
    assert [(cfg.isl, cfg.osl, cfg.max_concurrency) for cfg in graded] == [
        (128, 128, 1)
    ]


def test_qwen38_release_has_one_result_per_requested_eval_suite():
    tasks = _eval_config_map["Qwen/Qwen3.8-27B"].tasks

    assert [task.task_name for task in tasks] == [
        "r1_gpqa_diamond",
        "terminal_bench_2_1",
        "swe_bench_verified",
        "chartqapro",
        "cwe_bench",
    ]
    assert [task.workflow_venv_type for task in tasks] == [
        WorkflowVenvType.EVALS_COMMON,
        WorkflowVenvType.EVALS_AGENTIC,
        WorkflowVenvType.EVALS_AGENTIC,
        WorkflowVenvType.EVALS_VISION,
        WorkflowVenvType.EVALS_AGENTIC,
    ]
    assert tasks[0].limit_samples_map[EvalLimitMode.CI_NIGHTLY] == 10

    terminal = tasks[1].agentic_eval_config
    swe = tasks[2].agentic_eval_config
    assert len(terminal.task_names_map[EvalLimitMode.CI_NIGHTLY]) == 10
    assert len(swe.task_names_map[EvalLimitMode.CI_NIGHTLY]) == 5
    assert terminal.n_concurrent_trials == 10
    assert swe.n_concurrent_trials == 5
    assert terminal.agent_timeout_sec == swe.agent_timeout_sec == 6 * 60 * 60
    assert swe.llm_timeout_sec == 60 * 60


def test_qwen38_chartqapro_uses_the_vendored_task_and_lifts_the_output_cap():
    task = _eval_config_map["Qwen/Qwen3.8-27B"].tasks[3]

    assert task.eval_class == "openai_compatible"
    assert (Path(task.include_path) / "chartqapro.yaml").is_file()
    # Thinking stays on; lmms-eval caps max_new_tokens at 4096 and the request
    # body overrides it.
    assert task.thinking is None
    assert task.request_body["max_tokens"] == 32 * 1024
    assert task.score.score_func_kwargs["result_keys"] == ["relaxed_overall,none"]


def test_qwen38_cwe_bench_runs_the_public_set():
    cfg = _eval_config_map["Qwen/Qwen3.8-27B"].tasks[4].agentic_eval_config

    assert cfg.dataset == "collinear-ai/cwe-bench"
    assert cfg.agent == "opencode"
    # Tasks run the agent offline; opencode calls the model from inside.
    assert cfg.allow_agent_endpoint is True
    assert cfg.model_provider == "vllm"
    provider = cfg.agent_kwargs["opencode_config"]["provider"]["vllm"]
    assert provider["npm"] == "@ai-sdk/openai-compatible"
    assert "Qwen/Qwen3.8-27B" in provider["models"]
    assert cfg.agent_timeout_sec == 60 * 60
    # Score every trial from its verifier reward, not Harbor's summary.
    assert cfg.score_all_trials is True
    # CI runs the first 20 tasks in folder order, not a named list.
    task = _eval_config_map["Qwen/Qwen3.8-27B"].tasks[4]
    assert EvalLimitMode.CI_NIGHTLY not in cfg.task_names_map
    assert task.limit_samples_map[EvalLimitMode.CI_NIGHTLY] == 20
    assert task.score.gpu_reference_score == 37.0
    assert (
        task.score.mode_reference_scores[EvalLimitMode.CI_NIGHTLY].score == 45.0
    )


def test_qwen38_serves_images_on_gpu_only():
    templates = load_templates_from_yaml(
        get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
    )
    specs = [
        spec
        for t in templates
        if t.weights == ["Qwen/Qwen3.8-27B"]
        for spec in t.expand_to_specs()
    ]
    by_device = {}
    for spec in specs:
        by_device.setdefault(spec.device_type.name, []).append(spec)

    gpu = by_device["GPU"]
    assert len(gpu) == 1
    assert "image" in gpu[0].supported_modalities
    assert gpu[0].device_model_spec.vllm_args["limit_mm_per_prompt"]["image"] == 1
    for spec in by_device["P300X2"]:
        assert "image" not in spec.supported_modalities
