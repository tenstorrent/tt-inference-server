# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Ergo's Terminal-Bench 4.1: the 66 pinned task names and the 63 it runs
without the GPU tasks."""

import json
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest

from llm_module.drivers.agentic import (
    resolve_n_attempts,
    resolve_n_tasks,
    resolve_task_names,
)
from reference_config.evals.eval_config import (
    ERGO_TERMINAL_BENCH_SUBSET,
    ERGO_TERMINAL_BENCH_TASKS,
    TERMINAL_BENCH_4_1_DATASET_REF,
    TERMINAL_BENCH_4_1_GPU_TASKS,
    TERMINAL_BENCH_4_1_TASKS,
    _eval_config_map,
)

MODEL = "Amazon-FMR/Ergo-bf16"
TASK = "terminal_bench_4_1"
DATASET = "terminal-bench/terminal-bench"
HUB_API = "https://api.harborframework.com/functions/v1/api/v1/packages"
# harbor-framework-client 0.3.0's API version (harbor 95a3fe9b's pin).
HUB_API_VERSION = "2026-09-10.preview"


def _task(name=TASK):
    (task,) = [t for t in _eval_config_map[MODEL].tasks if t.task_name == name]
    return task


def _runtime(limit_samples_mode=None):
    return SimpleNamespace(limit_samples_mode=limit_samples_mode)


def test_tasks_match_the_hub_dataset_at_the_pinned_ref():
    org, name = DATASET.split("/")
    request = urllib.request.Request(
        f"{HUB_API}/{org}/{name}/versions/{TERMINAL_BENCH_4_1_DATASET_REF}/manifest",
        headers={"Harbor-API-Version": HUB_API_VERSION},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            manifest = json.load(response)
    except urllib.error.URLError as exc:
        pytest.skip(f"Harbor Hub unreachable: {exc}")
    hub = sorted(
        f"{t['organization_name']}/{t['task_name']}" for t in manifest["tasks"]
    )
    assert list(TERMINAL_BENCH_4_1_TASKS) == hub


def test_task_list_is_66_sorted_unique_and_holds_the_subset():
    assert len(TERMINAL_BENCH_4_1_TASKS) == 66
    assert list(TERMINAL_BENCH_4_1_TASKS) == sorted(set(TERMINAL_BENCH_4_1_TASKS))
    assert set(ERGO_TERMINAL_BENCH_SUBSET) <= set(TERMINAL_BENCH_4_1_TASKS)


def test_gpu_tasks_are_left_out():
    assert set(TERMINAL_BENCH_4_1_GPU_TASKS) <= set(TERMINAL_BENCH_4_1_TASKS)
    assert len(ERGO_TERMINAL_BENCH_TASKS) == 63
    assert not set(ERGO_TERMINAL_BENCH_TASKS) & set(TERMINAL_BENCH_4_1_GPU_TASKS)
    assert not set(ERGO_TERMINAL_BENCH_SUBSET) & set(TERMINAL_BENCH_4_1_GPU_TASKS)


def test_concurrency_is_six_for_terminal_bench_and_three_for_tau3():
    assert _task().agentic_eval_config.n_concurrent_trials == 6
    tau3 = _task("tau3_bench_banking")
    assert tau3.agentic_eval_config.n_concurrent_trials == 3


def test_full_run_is_every_non_gpu_task_once():
    task = _task()
    assert resolve_task_names(task, _runtime()) == list(ERGO_TERMINAL_BENCH_TASKS)
    assert resolve_n_attempts(task, _runtime()) == 1
    assert resolve_n_tasks(task, _runtime()) == 63


def test_ci_long_stays_the_subset_at_three_attempts():
    task = _task()
    runtime = _runtime("ci-long")
    assert resolve_task_names(task, runtime) == list(ERGO_TERMINAL_BENCH_SUBSET)
    assert resolve_n_attempts(task, runtime) == 3
    assert resolve_n_tasks(task, runtime) == len(ERGO_TERMINAL_BENCH_SUBSET)


# AGENTIC_TASK_SHARD=i/N: one dispatch per shard, so a long agentic run can be spread over N deployments.
SHARD_ENV = "AGENTIC_TASK_SHARD"


def test_two_task_shards_run_every_task_exactly_once(monkeypatch):
    task = _task()
    shards = []
    for index in range(2):
        monkeypatch.setenv(SHARD_ENV, f"{index}/2")
        names = resolve_task_names(task, _runtime())
        assert resolve_n_tasks(task, _runtime()) == len(names)
        shards.append(names)
    assert [len(names) for names in shards] == [32, 31]
    assert not set(shards[0]) & set(shards[1])
    assert sorted(shards[0] + shards[1]) == sorted(ERGO_TERMINAL_BENCH_TASKS)


def test_a_task_shard_also_splits_a_limit_mode_subset(monkeypatch):
    monkeypatch.setenv(SHARD_ENV, "1/2")
    task, runtime = _task(), _runtime("ci-long")
    names = resolve_task_names(task, runtime)
    assert names == sorted(ERGO_TERMINAL_BENCH_SUBSET)[1::2]
    assert resolve_n_tasks(task, runtime) == len(names)


def test_without_a_task_shard_the_full_run_is_unchanged(monkeypatch):
    monkeypatch.delenv(SHARD_ENV, raising=False)
    test_full_run_is_every_non_gpu_task_once()


@pytest.mark.parametrize("value", ["2/2", "0/1", "1", "a/b"])
def test_a_malformed_task_shard_is_refused(monkeypatch, value):
    monkeypatch.setenv(SHARD_ENV, value)
    with pytest.raises(ValueError, match=SHARD_ENV):
        resolve_task_names(_task(), _runtime())


def test_a_task_shard_refuses_a_glob_task_list(monkeypatch):
    # tau3's list is one glob; a shard of it could not be told apart from the other shards.
    monkeypatch.setenv(SHARD_ENV, "0/2")
    with pytest.raises(ValueError, match="explicit"):
        resolve_task_names(_task("tau3_bench_banking"), _runtime())
