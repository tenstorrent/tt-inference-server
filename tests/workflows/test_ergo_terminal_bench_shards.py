# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Ergo's Terminal-Bench 4.1: the 66 pinned task names, the 63 it runs without
the GPU tasks, their --eval-shard split and the merge that grades only a
complete set of shards."""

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
from report_module import merge_eval_shards
from workflows.eval_shard import ShardError, shard_doc_ids

MODEL = "Amazon-FMR/Ergo-bf16"
TASK = "terminal_bench_4_1"
DATASET = "terminal-bench/terminal-bench"
HUB_API = "https://api.harborframework.com/functions/v1/api/v1/packages"
# harbor-framework-client 0.3.0's API version (harbor 95a3fe9b's pin).
HUB_API_VERSION = "2026-09-10.preview"


def _task(name=TASK):
    (task,) = [t for t in _eval_config_map[MODEL].tasks if t.task_name == name]
    return task


def _runtime(limit_samples_mode=None, eval_shard=None):
    return SimpleNamespace(limit_samples_mode=limit_samples_mode, eval_shard=eval_shard)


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


@pytest.mark.parametrize("count", range(1, 9))
def test_shards_partition_the_tasks(count):
    if count == 1:
        shards = [shard_doc_ids(ERGO_TERMINAL_BENCH_TASKS, 0, 1)]
    else:
        shards = [
            resolve_task_names(_task(), _runtime(eval_shard=f"{index}/{count}"))
            for index in range(count)
        ]
    flat = [name for shard in shards for name in shard]
    assert len(flat) == len(set(flat)) == 63
    assert sorted(flat) == list(ERGO_TERMINAL_BENCH_TASKS)
    assert max(map(len, shards)) - min(map(len, shards)) <= 1


def test_shard_needs_listed_task_names():
    task = _task()
    unlisted = SimpleNamespace(
        task_name=TASK,
        agentic_eval_config=SimpleNamespace(
            task_names=[], task_names_map=task.agentic_eval_config.task_names_map
        ),
    )
    with pytest.raises(ShardError):
        resolve_task_names(unlisted, _runtime(eval_shard="0/2"))


def _write_job(root, stamp, rewards, *, ref="sha256:abc", finished=True):
    """A Harbor job dir as the driver leaves it: job and per-trial result.json."""
    job = root / f"{TASK}_{stamp}"
    job.mkdir(parents=True)
    (job / "config.json").write_text(
        json.dumps({"n_attempts": 1, "datasets": [{"name": DATASET, "ref": ref}]})
    )
    (job / "result.json").write_text(
        json.dumps(
            {
                "n_total_trials": len(rewards),
                "finished_at": "2026-12-06T00:00:00" if finished else None,
            }
        )
    )
    for position, (name, reward) in enumerate(rewards.items()):
        trial = job / f"{name.split('/')[1]}__{position}"
        trial.mkdir()
        verifier = None if reward is None else {"rewards": {"reward": reward}}
        exception = None if reward is not None else {"exception_type": "Timeout"}
        (trial / "result.json").write_text(
            json.dumps(
                {
                    "task_name": name,
                    "trial_name": trial.name,
                    "verifier_result": verifier,
                    "exception_info": exception,
                }
            )
        )
    return job


def _shard_dirs(tmp_path, count, rewards):
    dirs = []
    for index in range(count):
        names = shard_doc_ids(ERGO_TERMINAL_BENCH_TASKS, index, count)
        shard = tmp_path / f"shard{index}"
        _write_job(shard, f"20261206T00000{index}", {n: rewards[n] for n in names})
        dirs.append(shard)
    return dirs


def _rewards():
    rewards = {name: 0.0 for name in ERGO_TERMINAL_BENCH_TASKS}
    rewards.update({name: 1.0 for name in ERGO_TERMINAL_BENCH_TASKS[:11]})
    rewards[ERGO_TERMINAL_BENCH_TASKS[-1]] = None
    return rewards


def test_merge_scores_a_complete_set(tmp_path):
    dirs = _shard_dirs(tmp_path, 3, _rewards())
    doc = merge_eval_shards.merge_harbor_shards(
        dirs, TASK, DATASET, ERGO_TERMINAL_BENCH_TASKS
    )
    assert (doc["n_passed"], doc["n_tasks"]) == (11, 63)
    assert doc["accuracy"] == 11 / 63
    assert doc["rewards"] == _rewards()
    assert doc["exceptions"] == {ERGO_TERMINAL_BENCH_TASKS[-1]: "Timeout"}


def test_merge_cli_writes_the_merged_result(tmp_path):
    dirs = _shard_dirs(tmp_path, 4, _rewards())
    out = tmp_path / "merged"
    argv = ["--model", MODEL, "--task", TASK, "--out", str(out), *map(str, dirs)]
    assert merge_eval_shards.main(argv) == 0
    doc = json.loads((out / merge_eval_shards.MERGED_RESULTS_NAME).read_text())
    assert doc["accuracy"] == 11 / 63


def test_merge_refuses_a_missing_shard(tmp_path):
    dirs = _shard_dirs(tmp_path, 4, _rewards())
    out = tmp_path / "merged"
    argv = ["--model", MODEL, "--task", TASK, "--out", str(out), *map(str, dirs[:3])]
    assert merge_eval_shards.main(argv) == 2
    assert not out.exists()


def test_merge_refuses_a_task_run_twice(tmp_path):
    dirs = _shard_dirs(tmp_path, 2, _rewards())
    _write_job(dirs[0], "20261206T010000", {ERGO_TERMINAL_BENCH_TASKS[0]: 1.0})
    with pytest.raises(ShardError, match="repeated"):
        merge_eval_shards.merge_harbor_shards(
            dirs, TASK, DATASET, ERGO_TERMINAL_BENCH_TASKS
        )


def test_merge_refuses_an_unfinished_job(tmp_path):
    rewards = _rewards()
    dirs = _shard_dirs(tmp_path, 1, rewards)
    other = tmp_path / "unfinished"
    _write_job(other, "20261206T020000", {}, finished=False)
    with pytest.raises(ShardError, match="did not finish"):
        merge_eval_shards.merge_harbor_shards(
            [*dirs, other], TASK, DATASET, ERGO_TERMINAL_BENCH_TASKS
        )


def test_merge_refuses_mixed_dataset_refs(tmp_path):
    rewards = _rewards()
    names = list(ERGO_TERMINAL_BENCH_TASKS)
    _write_job(tmp_path / "a", "20261206T000000", {n: rewards[n] for n in names[:32]})
    _write_job(
        tmp_path / "b",
        "20261206T000001",
        {n: rewards[n] for n in names[32:]},
        ref="sha256:def",
    )
    with pytest.raises(ShardError, match="different dataset refs"):
        merge_eval_shards.merge_harbor_shards(
            [tmp_path / "a", tmp_path / "b"], TASK, DATASET, names
        )
