# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Amazon-FMR/Ergo (the MXFP4 checkpoint) as tt-shield's exabox 2P2D release serves it.

The release (tt-orchestration values.ergo.yaml) serves the checkpoint under its own name, Amazon-FMR/Ergo, to six
users of 1,044,480 tokens, three on each of two decode galaxies. lm-eval sends the EvalConfig's hf_model_repo as the
request's model, so the catalog needs a SUPER_CLUSTER entry and an EvalConfig under that name. The GPQA task is
Ergo-bf16's: its H200 reference ran these same MXFP4 weights under the name Amazon-FMR/Ergo-bf16 (issue #5686). Only
the client concurrency differs, raised to the release's six users.
"""

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from reference_config.agentic_traces.agentic_traces_config import AGENTIC_TRACES_CONFIGS
from reference_config.evals.eval_config import ALL_EVAL_CONFIGS
from workflows.model_spec import (
    get_perf_reference_map,
    load_templates_from_yaml,
    resolve_model_spec,
)
from workflows.utils import get_repo_root_path
from workflows.workflow_types import DeviceTypes, EvalLimitMode

ERGO = "Amazon-FMR/Ergo"
ERGO_BF16 = "Amazon-FMR/Ergo-bf16"
GPQA = "gpqa_diamond_cot_zeroshot"


def _specs(repo):
    templates = load_templates_from_yaml(
        get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
    )
    return [
        spec
        for template in templates
        if template.weights == [repo]
        for spec in template.expand_to_specs()
    ]


def test_ergo_has_one_super_cluster_entry_sized_for_the_2p2d_release():
    specs = _specs(ERGO)
    (spec,) = [s for s in specs if s.device_type == DeviceTypes.SUPER_CLUSTER]
    assert spec.impl.impl_id == "blaze"
    assert spec.device_model_spec.default_impl
    # three users on each of the two decode galaxies
    assert spec.device_model_spec.max_concurrency == 6
    # the context_window the release's /v1/models reports
    assert spec.device_model_spec.max_context == 1_044_480
    resolved = resolve_model_spec(
        specs, model=ERGO, device="super_cluster", catalog_name="dev"
    )
    assert resolved.model_id == spec.model_id
    assert resolved.hf_model_repo == ERGO


def _task(repo, name):
    (task,) = [t for t in ALL_EVAL_CONFIGS[repo].tasks if t.task_name == name]
    return task


def test_ergo_runs_ioannis_plan_gpqa_terminal_bench_and_tau3():
    # issue #5686's plan of record; AA-Omniscience stays Ergo-bf16's (its grader needs an OpenAI key)
    assert [t.task_name for t in ALL_EVAL_CONFIGS[ERGO].tasks] == [
        GPQA,
        "terminal_bench_4_1",
        "tau3_bench_banking",
    ]


# Terminal-Bench 4.1's tasks that ask for a GPU (task.toml environment.gpus = 1, H100; checked on every task.toml at
# harbor-framework/terminal-bench tag v4.1.0, which has 66). The Kubernetes sandbox of KIX1 has none, and Harbor raises at
# trial creation ("Task requires 1 GPU(s) but EnvironmentType.KUBERNETES ..."), which aborts the whole job: tt-shield
# smoke run 49398852913 lost its two running trials 25 minutes in.
TERMINAL_BENCH_GPU_TASKS = {
    "terminal-bench/fp8-rmsnorm-gemm",
    "terminal-bench/jax-speedrun-gpu",
    "terminal-bench/math-eval-grader",
}


def test_ergo_terminal_bench_is_ergo_bf16s_without_the_gpu_tasks():
    task, bf16_task = (
        _task(ERGO, "terminal_bench_4_1"),
        _task(ERGO_BF16, "terminal_bench_4_1"),
    )
    config, bf16_config = task.agentic_eval_config, bf16_task.agentic_eval_config
    assert TERMINAL_BENCH_GPU_TASKS <= set(bf16_config.task_names)
    assert not TERMINAL_BENCH_GPU_TASKS & set(config.task_names)
    assert (
        len(config.task_names)
        == len(bf16_config.task_names) - len(TERMINAL_BENCH_GPU_TASKS)
        == config.n_tasks
    )
    # the CI-nightly subset: Ioannis's first 20 tasks of the dataset have one GPU task (fp8-rmsnorm-gemm), which his
    # H200 run left unscored, so 19 are graded (9 of them solved = 47.37); the first 19 without the GPU tasks are those
    assert task.limit_samples_map[EvalLimitMode.CI_NIGHTLY] == 19
    # the CI-long subset (seven tasks chosen by seed) has none of them
    assert not TERMINAL_BENCH_GPU_TASKS & set(
        config.task_names_map[EvalLimitMode.CI_LONG]
    )
    # everything else is Ergo-bf16's task unchanged: the agent reaches the model through the run's own server and name
    restored = replace(
        task,
        agentic_eval_config=replace(
            config, task_names=bf16_config.task_names, n_tasks=bf16_config.n_tasks
        ),
        limit_samples_map={**task.limit_samples_map, EvalLimitMode.CI_NIGHTLY: 20},
    )
    assert restored == bf16_task
    # the order of the remaining tasks is the dataset's, as in Ergo-bf16's list
    assert list(config.task_names) == [
        t for t in bf16_config.task_names if t not in TERMINAL_BENCH_GPU_TASKS
    ]


def test_ergo_tau3_is_ergo_bf16s_with_the_user_simulator_and_verifier_on_our_name():
    task, bf16_task = (
        _task(ERGO, "tau3_bench_banking"),
        _task(ERGO_BF16, "tau3_bench_banking"),
    )
    config = task.agentic_eval_config
    # tau3's user simulator and its NL-assertion verifier call the served model by name
    assert config.environment_env == {"TAU2_USER_MODEL": f"openai/{ERGO}"}
    assert config.verifier_env == {"TAU2_NL_ASSERTIONS_MODEL": f"openai/{ERGO}"}
    unchanged = replace(
        config,
        environment_env=bf16_task.agentic_eval_config.environment_env,
        verifier_env=bf16_task.agentic_eval_config.verifier_env,
    )
    assert replace(task, agentic_eval_config=unchanged) == bf16_task


def test_ergo_names_its_parsers_for_the_parser_deployment():
    # round 2 serves agentic-models #420's patched tt-d-gen with --reasoning-parser ergo --tool-call-parser ergo
    (spec,) = [s for s in _specs(ERGO) if s.device_type == DeviceTypes.SUPER_CLUSTER]
    # an expanded spec carries its own weight's metadata block
    assert spec.metadata["remote_api_model"] == ERGO
    assert spec.metadata["reasoning_parser_name"] == "ergo"
    assert spec.metadata["tool_call_parser_name"] == "ergo"


def test_ergo_agentx_replays_the_1m_traces_at_six_users():
    (spec,) = [s for s in _specs(ERGO) if s.device_type == DeviceTypes.SUPER_CLUSTER]
    config = AGENTIC_TRACES_CONFIGS[spec.model_id]
    bf16 = AGENTIC_TRACES_CONFIGS["id_blaze_Ergo-bf16_super_cluster"]
    (run,) = config.runs
    (bf16_run,) = bf16.runs
    assert run.concurrency == 6  # AGENTX_CONCURRENCY overrides it per run
    assert replace(run, concurrency=bf16_run.concurrency) == bf16_run
    assert config.inferencex_git_ref == bf16.inferencex_git_ref


def test_ergo_speed_points_cover_one_and_six_users_up_to_the_window():
    rows = get_perf_reference_map(ERGO, {}).get(DeviceTypes.SUPER_CLUSTER, [])
    points = {(r.isl, r.osl, r.max_concurrency) for r in rows}
    isls = [1024, 8192, 32768, 102400, 1040384]
    assert points == {(isl, 128, users) for isl in isls for users in (1, 6)}
    # the SUPER_CLUSTER floor: at least two rounds of every user above one user
    assert all(
        r.num_prompts >= 2 * r.max_concurrency for r in rows if r.max_concurrency > 1
    )
    assert all(r.isl + r.osl <= 1_044_480 for r in rows)


def test_ergo_eval_config_is_ergo_bf16s_gpqa_task_at_six_users():
    task = _task(ERGO, GPQA)
    bf16_task = _task(ERGO_BF16, GPQA)
    assert task.task_name == GPQA
    assert task.max_concurrent == 6
    # everything else, the H200 reference included, is Ergo-bf16's task unchanged
    assert replace(task, max_concurrent=bf16_task.max_concurrent) == bf16_task
    assert task.score.gpu_reference_score == 90.91
    # the d-gen frontend refuses an empty stop list; Ergo ends its turn with <ctrl100>
    assert task.gen_kwargs["until"] == ["<ctrl100>"]
    assert task.use_chat_api


def test_a_dev_mode_run_on_super_cluster_finds_the_spec_and_the_gpqa_task():
    # run.py --dev-mode sets MODEL_SPECS_ENV=dev before the catalog loads, and EVAL_CONFIGS (what a run
    # dispatches from) is spec-gated on that catalog, so check it the way a run imports it.
    script = textwrap.dedent(
        f"""
        import json
        from workflows.model_spec import get_runtime_model_spec
        from reference_config.evals.eval_config import EVAL_CONFIGS, resolve_eval_config
        spec, _, _ = get_runtime_model_spec(model={ERGO!r}, device="super_cluster")
        config = resolve_eval_config(spec.hf_model_repo, spec)
        print(json.dumps({{"repo": spec.hf_model_repo, "in_eval_configs": {ERGO!r} in EVAL_CONFIGS,
                          "tasks": [t.task_name for t in config.tasks]}}))
        """
    )
    env = {**os.environ, "MODEL_SPECS_ENV": "dev", "PYTHONDONTWRITEBYTECODE": "1"}
    output = subprocess.check_output(
        [sys.executable, "-c", script], cwd=get_repo_root_path(), env=env, text=True
    )
    assert json.loads(output.strip().splitlines()[-1]) == {
        "repo": ERGO,
        "in_eval_configs": True,
        "tasks": [GPQA, "terminal_bench_4_1", "tau3_bench_banking"],
    }
