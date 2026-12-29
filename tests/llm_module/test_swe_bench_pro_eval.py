# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

import json
from pathlib import Path

import pytest

from llm_module import DriverContext, ServerConnection
from llm_module.agentic import harbor
from llm_module.drivers.agentic import build_harbor_config
from reference_config.evals.eval_config import (
    ALL_EVAL_CONFIGS,
    SWE_BENCH_PRO_AGENT_ENV,
    SWE_BENCH_PRO_DATASET_REF,
    EvalLimitMode,
    HarborEvalConfig,
    _qb2_one_of_five_score,
    _qb2_solved_score,
    _qb2_swe_bench_pro_task,
    _qb2_terminal_bench_2_1_task,
    _QB2Sampling,
)

_SAMPLING = _QB2Sampling(temperature=1.0, top_p=1.0)
_TASKS = (
    "scale-ai/instance_ansible__ansible-949c503f2ef4b2c5d668af0492a5c0db1ab86140-v0f01c69f1e2528b935359cfe578530722bca2c59",
    "scale-ai/instance_future-architect__vuls-1832b4ee3a20177ad313d806983127cb6e53f5cf",
    "scale-ai/instance_qutebrowser__qutebrowser-ed19d7f58b2664bb310c7cb6b52c5b9a06ea60b2-v059c6fdc75567943479b23ebca7c07b5e9a7f34c",
)


def _ci_gate(score):
    return score.mode_reference_scores[EvalLimitMode.CI_NIGHTLY]


@pytest.mark.parametrize("n_tasks, min_solved", [(5, 1), (10, 3), (10, 2)])
def test_solved_gate_is_the_absolute_count(n_tasks, min_solved):
    gate = _ci_gate(_qb2_solved_score(n_tasks=n_tasks, min_solved=min_solved))
    assert gate.min_correct == min_solved
    assert gate.tolerance == 0.0
    assert int(n_tasks * gate.score / 100 + 1e-9) == min_solved
    assert f"at least {min_solved} of {n_tasks}" in gate.ref


def test_one_of_five_is_unchanged():
    gate = _ci_gate(_qb2_one_of_five_score())
    assert (gate.score, gate.min_correct) == (20.0, 1)
    assert gate.ref == "CI gate: at least 1 of 5 tasks solved"


def test_terminal_bench_defaults_are_unchanged_and_gate_and_turns_are_optional():
    subset = [f"terminal-bench/t{i}" for i in range(10)]
    default = _qb2_terminal_bench_2_1_task(
        sampling=_SAMPLING,
        max_input_tokens=65536,
        max_output_tokens=8192,
        task_subset=subset,
    )
    assert _ci_gate(default.score).min_correct == 1
    assert "max_turns" not in default.agentic_eval_config.agent_kwargs
    gated = _qb2_terminal_bench_2_1_task(
        sampling=_SAMPLING,
        max_input_tokens=65536,
        max_output_tokens=8192,
        task_subset=subset,
        min_solved=3,
        max_turns=100,
    )
    assert _ci_gate(gated.score).min_correct == 3
    assert gated.agentic_eval_config.agent_kwargs["max_turns"] == 100


def test_swe_bench_pro_is_pinned_and_protected_by_default():
    task = _qb2_swe_bench_pro_task(sampling=_SAMPLING, task_subset=_TASKS, min_solved=1)
    cfg = task.agentic_eval_config
    assert task.task_name == "swe_bench_pro"
    assert cfg.dataset == "scale-ai/swe-bench-pro"
    assert cfg.dataset_ref == SWE_BENCH_PRO_DATASET_REF
    assert cfg.task_names == list(_TASKS)
    assert cfg.task_names_map[EvalLimitMode.CI_NIGHTLY] == list(_TASKS)
    assert cfg.swe_bench_pro_history_cut is True
    assert cfg.agent_no_network is True
    assert cfg.allow_agent_endpoint is True
    assert _ci_gate(task.score).min_correct == 1
    assert task.limit_samples_map[EvalLimitMode.CI_NIGHTLY] == len(_TASKS)
    assert cfg.score_requested_tasks is True
    assert cfg.agent_env == {"LITELLM_LOCAL_MODEL_COST_MAP": "True"}


def test_agent_env_adds_to_the_litellm_default(tmp_path):
    cfg = _qb2_swe_bench_pro_task(
        sampling=_SAMPLING, task_subset=_TASKS, min_solved=1, agent_env={"X": "1"}
    ).agentic_eval_config
    assert cfg.agent_env == {**SWE_BENCH_PRO_AGENT_ENV, "X": "1"}
    run_config = build_harbor_config(
        _qb2_swe_bench_pro_task(sampling=_SAMPLING, task_subset=_TASKS, min_solved=1),
        ServerConnection(base_url="http://127.0.0.1", service_port=8000, model="m"),
        DriverContext(output_dir=tmp_path, device="P300X2"),
    )
    env = harbor._harbor_config(run_config)["agents"][0]["env"]
    assert env["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"


def test_protections_can_be_turned_off_one_by_one():
    cfg = _qb2_swe_bench_pro_task(
        sampling=_SAMPLING,
        task_subset=_TASKS,
        min_solved=1,
        history_cut=False,
        agent_no_network=False,
    ).agentic_eval_config
    assert not cfg.swe_bench_pro_history_cut
    assert not cfg.agent_no_network and not cfg.allow_agent_endpoint


def test_history_cut_runs_before_the_agent_and_the_verifier_rebuilds_the_tests(
    tmp_path,
):
    task = _qb2_swe_bench_pro_task(sampling=_SAMPLING, task_subset=_TASKS, min_solved=1)
    server = ServerConnection(
        base_url="http://127.0.0.1", service_port=8000, model="org/model"
    )
    run_cfg = build_harbor_config(
        task, server, DriverContext(output_dir=tmp_path, device="P300X2")
    )
    assert run_cfg.swe_bench_pro_history_cut and run_cfg.agent_no_network
    path = harbor._write_harbor_config(run_cfg)
    try:
        job = json.loads(Path(path).read_text())
    finally:
        Path(path).unlink()
    (overlay_path,) = job["environment"]["extra_docker_compose"]
    assert job["verifier"]["env"]["BASH_ENV"] == "/opt/tt-swe/gold_tests.sh"
    main = json.loads(Path(overlay_path).read_text())["services"]["main"]
    mounted = {v.split(":")[1]: Path(v.split(":")[0]) for v in main["volumes"]}
    cut = mounted["/opt/tt-swe/history_cut.sh"].read_text()
    assert "git gc --prune=now" in cut and "update-ref --no-deref --stdin" in cut
    assert "test_patch" in mounted["/opt/tt-swe/gold_tests.sh"].read_text()
    assert all(v.endswith(":ro") for v in main["volumes"])
    assert main["command"][:2] == ["sh", "-c"]
    assert "exec sleep infinity" in main["command"][-1]
    assert main["healthcheck"]["test"][-1] == "/tmp/tt-swe-history-cut.done"


def _harbor_configs():
    for eval_config in ALL_EVAL_CONFIGS.values():
        for task in eval_config.tasks:
            if isinstance(task.agentic_eval_config, HarborEvalConfig):
                yield eval_config.hf_model_repo, task.agentic_eval_config


def test_every_swe_bench_pro_config_has_both_protections():
    leaky = [
        repo
        for repo, cfg in _harbor_configs()
        if cfg.dataset == "scale-ai/swe-bench-pro"
        and not (
            cfg.swe_bench_pro_history_cut
            and cfg.agent_no_network
            and cfg.allow_agent_endpoint
            and cfg.score_requested_tasks
            and cfg.agent_env.get("LITELLM_LOCAL_MODEL_COST_MAP") == "True"
        )
    ]
    assert leaky == []


def test_protections_are_off_for_every_other_dataset():
    on = [
        (repo, cfg.dataset)
        for repo, cfg in _harbor_configs()
        if cfg.dataset != "scale-ai/swe-bench-pro"
        and (
            cfg.swe_bench_pro_history_cut
            or cfg.agent_no_network
            or cfg.score_requested_tasks
        )
    ]
    assert on == []
