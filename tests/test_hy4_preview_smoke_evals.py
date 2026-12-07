#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""The smoke run of tencent/Hy4-preview's evals: a few items of each of the five,
for the Blackhole Galaxy entry (workflows/model_specs/dev/llm.yaml)."""

from pathlib import Path
from types import SimpleNamespace

from llm_module.drivers.agentic import resolve_n_tasks, resolve_task_names
from llm_module.eval_command import SMOKE_TEST_EVAL_LIMIT, _resolve_eval_limit
from llm_module.eval_configs import _select_tasks
from reference_config.evals import eval_config as ec
from workflow_module.engine_types import WorkflowVenvType
from workflows.model_spec import load_templates_from_yaml

DEV_LLM_SPECS_PATH = (
    Path(__file__).resolve().parent.parent / "workflows/model_specs/dev/llm.yaml"
)


def _spec():
    template = next(
        t
        for t in load_templates_from_yaml(DEV_LLM_SPECS_PATH)
        if t.impl.impl_id == "hy4_preview"
    )
    (spec,) = template.expand_to_specs()
    return spec


def _rc(mode="smoke-test", eval_tasks=None):
    return SimpleNamespace(
        limit_samples_mode=mode, eval_tasks=eval_tasks, eval_samples=None
    )


def _tasks():
    # ALL_EVAL_CONFIGS, not EVAL_CONFIGS: that one holds only the models of the
    # catalog in use, and the Hy4-preview entries are in the dev catalog.
    config = ec.ALL_EVAL_CONFIGS[_spec().hf_model_repo]
    return {t.task_name: t for t in config.tasks}


def _evals_workflow_tasks(rc):
    """The tasks --workflow evals runs: the lm-eval ones, after its selection."""
    standard = [
        t
        for t in _tasks().values()
        if t.workflow_venv_type == WorkflowVenvType.EVALS_COMMON
    ]
    return _select_tasks(standard, rc)


def test_the_galaxy_entry_gets_the_five_evals():
    assert _spec().hf_model_repo == "tencent/Hy4-preview"
    assert list(_tasks()) == [
        "r1_gpqa_diamond",
        "longbench2_generate",
        "terminal_bench_2_1",
        "tau3_bench_banking",
        "deepswe",
    ]


def test_smoke_evals_workflow_runs_three_questions_of_gpqa():
    (task,) = _evals_workflow_tasks(_rc())
    assert task.task_name == "r1_gpqa_diamond"
    assert _resolve_eval_limit(task, _rc()) == SMOKE_TEST_EVAL_LIMIT == 3


def test_smoke_longbench_is_selected_by_name_and_runs_three_questions():
    rc = _rc(eval_tasks="longbench2_generate")
    (task,) = _evals_workflow_tasks(rc)
    assert task.task_name == "longbench2_generate"
    assert _resolve_eval_limit(task, rc) == 3


def test_smoke_terminal_bench_runs_three_tasks_by_name():
    task = _tasks()["terminal_bench_2_1"]
    names = resolve_task_names(task, _rc())
    assert names == [
        "terminal-bench/fix-git",
        "terminal-bench/openssl-selfsigned-cert",
        "terminal-bench/sqlite-db-truncate",
    ]
    assert resolve_n_tasks(task, _rc()) == len(names)
    # Names the file's other Terminal-Bench 2.1 subsets already run in CI.
    assert set(names) <= set(ec._QB2_TERMINAL_BENCH_2_1_SUBSET)
    # Outside the smoke run the task set is the eval's own.
    assert resolve_task_names(task, _rc(mode=None)) == []
    assert resolve_task_names(task, _rc(mode="ci-nightly")) == []
    assert resolve_n_tasks(task, _rc(mode="ci-nightly")) == 20
    assert resolve_n_tasks(task, _rc(mode=None)) == 89


def test_smoke_tau3_and_deepswe_take_their_first_tasks():
    tasks = _tasks()
    assert resolve_n_tasks(tasks["tau3_bench_banking"], _rc()) == 3
    assert resolve_task_names(tasks["tau3_bench_banking"], _rc()) == [
        "sierra-research/tau3-bench__tau3-banking_knowledge-*"
    ]
    assert resolve_n_tasks(tasks["deepswe"], _rc()) == 2
    assert resolve_task_names(tasks["deepswe"], _rc()) == []
