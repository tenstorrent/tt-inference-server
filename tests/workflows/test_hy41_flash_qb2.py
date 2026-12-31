# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""tencent/Hy4.1-flash on QB2: the bring-up's own agentic gates on its own task lists, and
GPQA reported only."""

import json
from pathlib import Path

import pytest

from llm_module import DriverContext, ServerConnection
from llm_module.agentic import harbor
from llm_module.drivers.agentic import build_harbor_config
from reference_config.evals.eval_config import (
    ALL_EVAL_CONFIGS,
    SWE_BENCH_PRO_DATASET_REF,
    EvalLimitMode,
    accept_eval_score,
    resolve_eval_reference,
)

REPO = "tencent/Hy4.1-flash"


def _tasks():
    return {t.task_name: t for t in ALL_EVAL_CONFIGS[REPO].tasks}


@pytest.mark.parametrize("name", ["swe_bench_pro", "terminal_bench_2_1"])
def test_bring_up_gate_is_three_of_its_ten_tasks(name):
    task = _tasks()[name]
    ci_tasks = task.agentic_eval_config.task_names_map[EvalLimitMode.CI_NIGHTLY]
    assert len(ci_tasks) == len(set(ci_tasks)) == 10
    assert task.agentic_eval_config.task_names == ci_tasks
    assert task.limit_samples_map[EvalLimitMode.CI_NIGHTLY] == 10
    assert task.agentic_eval_config.n_attempts == 1
    ref = resolve_eval_reference(task.score, EvalLimitMode.CI_NIGHTLY)
    assert ref["min_correct"] == 3
    assert accept_eval_score(ref, 30.0, n_total=10) is True
    assert accept_eval_score(ref, 20.0, n_total=10) is False
    # An errored trial shrinks n but not the count needed.
    assert accept_eval_score(ref, 100.0 * 2 / 9, n_total=9) is False


def test_both_gates_count_audited_solves():
    """A verifier reward alone does not pass the gate: the solve must pass the
    automatic audit, with the run's own protections (SWE-bench Pro: agent offline,
    history cut; Terminal-Bench: agent online, no upstream history in its images)."""
    from llm_module.agentic.solve_audit import SolveAudit
    from llm_module.drivers.agentic import _solve_audit

    swe = _tasks()["swe_bench_pro"].agentic_eval_config
    tb = _tasks()["terminal_bench_2_1"].agentic_eval_config
    assert swe.audit_solves is True and tb.audit_solves is True
    assert _solve_audit(swe) == SolveAudit(agent_network=False, future_history=False)
    assert _solve_audit(tb) == SolveAudit(agent_network=True, future_history=False)


def test_gpqa_is_reported_on_all_questions_without_a_bar():
    gpqa = _tasks()["r1_gpqa_diamond"]
    assert EvalLimitMode.CI_NIGHTLY not in gpqa.limit_samples_map
    for mode in (None, EvalLimitMode.CI_NIGHTLY):
        ref = resolve_eval_reference(gpqa.score, mode)
        assert ref["reference_score"] is None
    assert gpqa.score.published_score is None
    # Reported, not a must-eval (an ungraded must-eval fails qualification); the agentic gates stay must.
    assert gpqa.priority == "should"
    assert _tasks()["terminal_bench_2_1"].priority == "must"
    assert _tasks()["swe_bench_pro"].priority == "must"


def _harbor_run_config(cfg, tmp_path):
    return harbor.HarborRunConfig(
        task_name="swe_bench_pro",
        dataset=cfg.dataset,
        dataset_ref=cfg.dataset_ref,
        agent=cfg.agent,
        model_name="openai/tencent/Hy4.1-flash",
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
        swe_bench_pro_history_cut=cfg.swe_bench_pro_history_cut,
    )


def test_swe_bench_pro_job_pins_the_hub_digest_and_the_bring_up_agent(tmp_path):
    cfg = _tasks()["swe_bench_pro"].agentic_eval_config
    assert all(name.startswith("scale-ai/instance_") for name in cfg.task_names)
    path = harbor._write_harbor_config(_harbor_run_config(cfg, tmp_path))
    try:
        job = json.loads(Path(path).read_text())
    finally:
        Path(path).unlink()
    assert job["datasets"][0]["name"] == "scale-ai/swe-bench-pro"
    assert job["datasets"][0]["ref"] == SWE_BENCH_PRO_DATASET_REF
    assert job["datasets"][0]["task_names"] == cfg.task_names
    # Each task's own 3000 s agent limit x 3, exactly; the verifier and build x 2.
    assert job["timeout_multiplier"] == 2.0
    assert job["agent_timeout_multiplier"] == 1.0
    assert job["agent_setup_timeout_multiplier"] == 3.0
    (agent,) = job["agents"]
    assert agent["name"] == "mini-swe-agent"
    assert agent["override_timeout_sec"] == 9000
    assert agent["kwargs"]["version"] == "3.1.0"
    model_kwargs = agent["kwargs"]["config"]["model"]["model_kwargs"]
    assert model_kwargs["temperature"] == 0.9 and model_kwargs["top_p"] == 1.0
    assert model_kwargs["timeout"] == 6 * 60 * 60
    assert agent["kwargs"]["config"]["agent"]["step_limit"] == 250


def test_swe_bench_pro_cuts_the_task_history_before_the_agent(tmp_path):
    task = _tasks()["swe_bench_pro"]
    assert task.agentic_eval_config.swe_bench_pro_history_cut is True
    server = ServerConnection(
        base_url="http://127.0.0.1", service_port=8000, model="tencent/Hy4.1-flash"
    )
    run_cfg = build_harbor_config(
        task, server, DriverContext(output_dir=tmp_path, device="P300X2")
    )
    assert run_cfg.swe_bench_pro_history_cut is True
    path = harbor._write_harbor_config(run_cfg)
    try:
        job = json.loads(Path(path).read_text())
    finally:
        Path(path).unlink()
    (overlay_path,) = job["environment"]["extra_docker_compose"]
    assert job["verifier"]["env"]["BASH_ENV"] == "/opt/tt-swe/gold_tests.sh"
    main = json.loads(Path(overlay_path).read_text())["services"]["main"]
    mounted = {v.split(":")[1]: Path(v.split(":")[0]) for v in main["volumes"]}
    assert mounted["/opt/tt-swe/history_cut.sh"].read_text().count("git gc --prune=now")
    assert mounted["/opt/tt-swe/gold_tests.sh"].exists()
    assert main["healthcheck"]["test"][-1] == "/tmp/tt-swe-history-cut.done"
    assert "exec sleep infinity" in main["command"][-1]


def test_swe_bench_pro_agent_runs_offline_but_reaches_the_server():
    cfg = _tasks()["swe_bench_pro"].agentic_eval_config
    assert cfg.agent_no_network is True
    assert cfg.allow_agent_endpoint is True
    assert cfg.dataset_ref == SWE_BENCH_PRO_DATASET_REF
    assert all(name.startswith("scale-ai/instance_") for name in cfg.task_names)
    # Terminal-Bench stays as it was: its audit found no leak to block.
    assert not getattr(
        _tasks()["terminal_bench_2_1"].agentic_eval_config, "agent_no_network", False
    )
