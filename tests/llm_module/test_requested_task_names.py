# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""score_requested_tasks: missing task names fail the eval; score over the request."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from llm_module import DriverContext, LLMRunConfig, ServerConnection
from llm_module.agentic import dataset_task_names
from llm_module.agentic.dataset_task_names import (
    TaskNamesNotFoundError,
    check_task_names,
    missing_task_names,
)
from llm_module.drivers import agentic
from llm_module.drivers.agentic import (
    TASK_NAMES_NOT_FOUND_RC,
    HarborAgenticDriver,
    build_harbor_config,
    requested_trials,
)
from llm_module.parsers.agentic import AgenticEvalParser
from reference_config.evals.eval_config import (
    SWE_BENCH_PRO_DATASET_REF,
    EvalLimitMode,
    _qb2_solved_score,
    _qb2_swe_bench_pro_task,
    _QB2Sampling,
)
from workflow_module.engine_types import ReportCheckTypes

_REF = SWE_BENCH_PRO_DATASET_REF
_DATASET = [
    "scale-ai/instance_ansible__ansible-949c503f",
    "scale-ai/instance_nodebb__nodebb-04998908",
    "scale-ai/instance_qutebrowser__qutebrowser-ed19d7f5",
]
# Copied from the upstream instance id, mixed case; the Hub name is lower case.
_MIXED = "scale-ai/instance_NodeBB__NodeBB-04998908"


def test_names_missing_from_the_dataset_are_listed_with_their_case_match():
    missing = missing_task_names(
        [_DATASET[0], _MIXED, "scale-ai/instance_typo"], _DATASET
    )
    assert missing == {_MIXED: _DATASET[1], "scale-ai/instance_typo": ""}
    assert missing_task_names(_DATASET, _DATASET) == {}


def _fake_harbor_list(calls):
    def run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(stdout=json.dumps(_DATASET))

    return run


def test_check_lists_the_pinned_dataset_in_the_harbor_interpreter(tmp_path):
    python = tmp_path / "venv" / "bin" / "python"
    calls = []
    with patch.object(
        dataset_task_names.subprocess, "run", side_effect=_fake_harbor_list(calls)
    ):
        check_task_names("scale-ai/swe-bench-pro", _REF, _DATASET[:2], python)
        with pytest.raises(TaskNamesNotFoundError) as err:
            check_task_names(
                "scale-ai/swe-bench-pro", _REF, [_DATASET[0], _MIXED], python
            )

    assert calls[0] == [
        str(python),
        "-I",
        dataset_task_names.__file__,
        "scale-ai/swe-bench-pro",
        _REF,
    ]
    assert err.value.missing == {_MIXED: _DATASET[1]}
    assert _MIXED in str(err.value) and "case-sensitively" in str(err.value)


@pytest.mark.parametrize(
    "ref, names", [(None, _DATASET), (_REF, []), (_REF, ["scale-ai/instance_*"])]
)
def test_check_needs_a_pinned_ref_and_exact_names(tmp_path, ref, names):
    with pytest.raises(ValueError):
        check_task_names("scale-ai/swe-bench-pro", ref, names, tmp_path / "python")


def _task(subset=_DATASET, **kwargs):
    return _qb2_swe_bench_pro_task(
        sampling=_QB2Sampling(temperature=1.0, top_p=1.0),
        task_subset=subset,
        min_solved=1,
        **kwargs,
    )


_SERVER = ServerConnection(
    base_url="http://127.0.0.1", service_port=8000, model="org/model"
)


def test_requested_trials_are_the_names_capped_by_n_tasks_times_attempts(tmp_path):
    cfg = build_harbor_config(
        _task(), _SERVER, DriverContext(output_dir=tmp_path, device="P300X2")
    )
    assert requested_trials(cfg) == 3
    assert requested_trials(replace(cfg, n_tasks=1)) == 1
    assert requested_trials(replace(cfg, n_attempts=2)) == 6
    with pytest.raises(ValueError):
        requested_trials(replace(cfg, task_names=[]))
    with pytest.raises(ValueError):
        requested_trials(replace(cfg, exclude_task_names=["x"]))


def test_a_missing_name_fails_the_eval_before_harbor_runs(tmp_path):
    task = _task([_DATASET[0], _MIXED])
    driver = HarborAgenticDriver(task)
    context = DriverContext(output_dir=tmp_path, device="P300X2")
    with patch.object(
        dataset_task_names.subprocess, "run", side_effect=_fake_harbor_list([])
    ), patch.object(agentic, "run_harbor") as run_harbor, patch.object(
        agentic, "prepare_agent_no_network_dataset"
    ) as prepare:
        outcome = driver.run(LLMRunConfig(0, 0, 0, 0), _SERVER, context)

    run_harbor.assert_not_called()
    prepare.assert_not_called()
    assert outcome.return_code == TASK_NAMES_NOT_FOUND_RC
    block = driver.failure_block(return_code=outcome.return_code, device="P300X2")
    assert block.data["success"] is False
    assert block.data["accuracy_check"] == ReportCheckTypes.FAIL
    assert _MIXED in block.data["error"]


def _write_job(job_dir: Path, rewards, n_total_trials):
    """Harbor job dir: its summary scored only the trials it kept."""
    kept = [r for r in rewards if r is not None]
    raw = {
        "n_total_trials": n_total_trials,
        "stats": {
            "evals": {
                "swe_bench_pro": {
                    "metrics": [{"mean": sum(kept) / len(kept)}],
                    "n_trials": len(kept),
                }
            }
        },
    }
    job_dir.mkdir(parents=True)
    (job_dir / "result.json").write_text(json.dumps(raw))
    for i, reward in enumerate(rewards):
        trial = job_dir / f"t{i}"
        trial.mkdir()
        result = {"trial_name": trial.name}
        if reward is not None:
            result["verifier_result"] = {"rewards": {"reward": reward}}
        (trial / "result.json").write_text(json.dumps(result))
    return job_dir / "result.json"


def _parse(path, n_expected):
    return AgenticEvalParser(
        task_name="swe_bench_pro",
        score=_qb2_solved_score(n_tasks=10, min_solved=3),
        result_path=path,
        limit_mode=EvalLimitMode.CI_NIGHTLY,
        n_expected_trials=n_expected,
    ).parse(json.loads(path.read_text()), device="P300X2")


@pytest.mark.parametrize(
    "solved, check", [(3, ReportCheckTypes.PASS), (2, ReportCheckTypes.FAIL)]
)
def test_score_is_solved_over_requested(tmp_path, solved, check):
    # 10 requested; Harbor ran 8 (two names dropped), one of them crashed.
    rewards = [1] * solved + [0] * (7 - solved) + [None]
    path = _write_job(tmp_path / "job", rewards, n_total_trials=8)
    block = _parse(path, n_expected=10)

    assert block.data["score"] == pytest.approx(10.0 * solved)
    assert block.data["accuracy_check"] == check
    assert block.targets["n_trials"] == 10
    assert block.targets["n_requested_trials"] == 10
    assert block.targets["n_trials_found"] == 8
    assert block.targets["n_unrewarded"] == 10 - 7
    assert block.targets["n_resolved"] == solved


def test_without_the_request_count_harbor_scores_over_the_trials_it_kept(tmp_path):
    path = _write_job(tmp_path / "job", [1, 1, 1, 0, 0, 0, 0, None], n_total_trials=8)
    block = _parse(path, n_expected=None)
    assert block.data["score"] == pytest.approx(300 / 7)
    assert block.targets["n_trials"] == 7


def test_a_job_with_no_trial_results_scores_zero_of_requested(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    (job / "result.json").write_text(json.dumps({"n_total_trials": 0, "stats": {}}))
    block = _parse(job / "result.json", n_expected=10)
    assert block.data["score"] == 0.0
    assert block.data["accuracy_check"] == ReportCheckTypes.FAIL
    assert block.targets["n_trials"] == 10
