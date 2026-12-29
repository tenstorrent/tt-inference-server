# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""nvidia/Nemotron-Labs-Cascade-3-30B-A3B on QB2: the release gates fixed before any CI run
(GPQA Diamond >= 160/198, SWE-bench Pro V1 >= 10/30, Terminal-Bench 2.1 >= 3/10) and the
bring-up's agent settings."""

import json
from pathlib import Path

import pytest

from llm_module.agentic import harbor
from reference_config.evals.eval_config import (
    ALL_EVAL_CONFIGS,
    SWE_BENCH_PRO_DATASET_REF,
    EvalLimitMode,
    accept_eval_score,
    resolve_eval_reference,
)

REPO = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"


def _tasks():
    return {t.task_name: t for t in ALL_EVAL_CONFIGS[REPO].tasks}


def test_gpqa_gate_is_160_of_all_198_questions():
    gpqa = _tasks()["r1_gpqa_diamond"]
    # No subset outside smoke tests: CI grades all 198 questions.
    assert EvalLimitMode.CI_NIGHTLY not in gpqa.limit_samples_map
    assert gpqa.gen_kwargs["max_gen_toks"] == 131072
    assert gpqa.max_concurrent == 7
    ref = resolve_eval_reference(gpqa.score, EvalLimitMode.CI_NIGHTLY)
    assert ref["min_correct"] == 160
    assert accept_eval_score(ref, 100.0 * 160 / 198, n_total=198) is True
    assert accept_eval_score(ref, 100.0 * 159 / 198, n_total=198) is False
    # A question without an answer shrinks n but not the count needed.
    assert accept_eval_score(ref, 100.0 * 159 / 197, n_total=197) is False
    # Card / bring-up sampling: top_k off. The lm-eval task's own top_k 40 must not reach the server.
    assert gpqa.gen_kwargs["top_k"] == -1
    assert gpqa.gen_kwargs["temperature"] == 1.0 and gpqa.gen_kwargs["top_p"] == 0.95


def test_swe_bench_pro_names_are_the_hubs_spelling():
    # Harbor matches task names case-sensitively and the Hub spells every V1 id in lower case
    # (instance_nodebb__nodebb-...): a mixed-case id matches nothing and the task silently drops.
    task = _tasks()["swe_bench_pro"]
    names = task.agentic_eval_config.task_names
    assert all(n == n.lower() and n.startswith("scale-ai/instance_") for n in names)


@pytest.mark.parametrize(
    "name, n_tasks, min_solved",
    [("swe_bench_pro", 30, 10), ("terminal_bench_2_1", 10, 3)],
)
def test_agentic_gate_counts_solved_tasks_of_the_fixed_list(name, n_tasks, min_solved):
    task = _tasks()[name]
    ci_tasks = task.agentic_eval_config.task_names_map[EvalLimitMode.CI_NIGHTLY]
    assert len(ci_tasks) == len(set(ci_tasks)) == n_tasks
    assert task.agentic_eval_config.task_names == ci_tasks
    assert task.limit_samples_map[EvalLimitMode.CI_NIGHTLY] == n_tasks
    assert task.agentic_eval_config.n_attempts == 1
    ref = resolve_eval_reference(task.score, EvalLimitMode.CI_NIGHTLY)
    assert ref["min_correct"] == min_solved
    assert accept_eval_score(ref, 100.0 * min_solved / n_tasks, n_total=n_tasks)
    assert not accept_eval_score(
        ref, 100.0 * (min_solved - 1) / n_tasks, n_total=n_tasks
    )
    # An errored trial counts as not solved; it does not lower the count needed.
    assert not accept_eval_score(
        ref, 100.0 * (min_solved - 1) / (n_tasks - 1), n_total=n_tasks - 1
    )


def _harbor_job(task_name, cfg, tmp_path):
    run = harbor.HarborRunConfig(
        task_name=task_name,
        dataset=cfg.dataset,
        dataset_ref=cfg.dataset_ref,
        agent=cfg.agent,
        model_name=f"openai/{REPO}",
        jobs_dir=tmp_path / "jobs",
        api_base="http://localhost:8000/v1",
        n_concurrent_trials=cfg.n_concurrent_trials,
        n_attempts=cfg.n_attempts,
        environment_type="docker",
        agent_kwargs=cfg.agent_kwargs,
        n_tasks=cfg.n_tasks,
        override_cpus=None,
        override_memory_mb=None,
        timeout_multiplier=cfg.timeout_multiplier,
        agent_timeout_sec=cfg.agent_timeout_sec,
        agent_setup_timeout_multiplier=cfg.agent_setup_timeout_multiplier,
        task_names=cfg.task_names,
        llm_timeout_sec=cfg.llm_timeout_sec,
        venv_python=Path("/opt/venvs/evals_agentic/bin/python"),
    )
    path = harbor._write_harbor_config(run)
    try:
        return json.loads(Path(path).read_text())
    finally:
        Path(path).unlink()


def _check_bring_up_agent(agent, version):
    assert agent["name"] == "mini-swe-agent"
    assert agent["kwargs"]["version"] == version
    config = agent["kwargs"]["config"]
    assert config["agent"]["step_limit"] == 250
    assert config["environment"]["timeout"] == 180
    model_kwargs = config["model"]["model_kwargs"]
    assert model_kwargs["temperature"] == 1.0 and model_kwargs["top_p"] == 0.95


def test_swe_bench_pro_job_is_the_bring_up_setup(tmp_path):
    cfg = _tasks()["swe_bench_pro"].agentic_eval_config
    assert all(name.startswith("scale-ai/instance_") for name in cfg.task_names)
    assert cfg.n_concurrent_trials == 6
    job = _harbor_job("swe_bench_pro", cfg, tmp_path)
    assert job["datasets"][0]["name"] == "scale-ai/swe-bench-pro"
    assert job["datasets"][0]["ref"] == SWE_BENCH_PRO_DATASET_REF
    assert job["datasets"][0]["task_names"] == cfg.task_names
    (agent,) = job["agents"]
    assert agent["override_timeout_sec"] == 7200
    _check_bring_up_agent(agent, "2.1.0")


def test_terminal_bench_job_is_the_bring_up_setup(tmp_path):
    cfg = _tasks()["terminal_bench_2_1"].agentic_eval_config
    assert all(name.startswith("terminal-bench/") for name in cfg.task_names)
    assert cfg.n_concurrent_trials == 1
    # Each task's own limits: no flat agent limit, no multiplier.
    assert cfg.agent_timeout_sec is None and cfg.timeout_multiplier is None
    job = _harbor_job("terminal_bench_2_1", cfg, tmp_path)
    assert job["datasets"][0]["task_names"] == cfg.task_names
    (agent,) = job["agents"]
    assert agent.get("override_timeout_sec") is None
    _check_bring_up_agent(agent, "2.4.6")


def test_agentic_suites_avoid_the_alpine_litellm_crash_and_keep_the_leak_protections():
    tasks = _tasks()
    for name in ("swe_bench_pro", "terminal_bench_2_1"):
        cfg = tasks[name].agentic_eval_config
        assert cfg.agent_env["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"
    swe = tasks["swe_bench_pro"].agentic_eval_config
    assert swe.swe_bench_pro_history_cut is True
    assert swe.agent_no_network is True and swe.allow_agent_endpoint is True


def test_both_agentic_datasets_are_pinned():
    tasks = _tasks()
    assert (
        tasks["swe_bench_pro"].agentic_eval_config.dataset_ref
        == SWE_BENCH_PRO_DATASET_REF
    )
    tb = tasks["terminal_bench_2_1"].agentic_eval_config
    assert tb.dataset == "terminal-bench/terminal-bench-2-1"
    assert tb.dataset_ref.startswith("sha256:7d7bdc1c")
