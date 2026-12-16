# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""Script evals (ScriptEvalConfig): driver env / exit codes, count-bar grading, --eval-tasks across eval kinds."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_module.config import DriverContext, LLMRunConfig, ServerConnection
from llm_module.drivers.agentic import make_agentic_driver
from llm_module.drivers.script_eval import ScriptEvalDriver, script_cache_dir
from llm_module.parsers.script_eval import count_bar
from reference_config.evals.eval_config import EvalTask, EvalTaskScore, ScriptEvalConfig
from workflow_module.engine_types import ReportCheckTypes
from workflows.workflow_types import EvalLimitMode, WorkflowVenvType


def _task(
    tmp_path, body, *, report_only=False, not_run_ok=False, ref=85.5, tol=0.05, smoke=10
):
    entry = tmp_path / "entry.sh"
    entry.write_text(body)
    return EvalTask(
        task_name="vid",
        workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
        score=EvalTaskScore(
            published_score=None,
            published_score_ref=None,
            score_func=None,
            gpu_reference_score=ref,
            gpu_reference_score_ref="TT measured",
            tolerance=tol,
        ),
        agentic_eval_config=ScriptEvalConfig(
            entry=str(entry), report_only=report_only, not_run_ok=not_run_ok
        ),
        limit_samples_map={EvalLimitMode.SMOKE_TEST: smoke},
    )


def _run(task, tmp_path, runtime_config=None):
    driver = make_agentic_driver(task, runtime_config=runtime_config)
    assert isinstance(driver, ScriptEvalDriver)
    server = ServerConnection(
        base_url="http://127.0.0.1", service_port=8123, model="Qwen/Qwen4-35B-A3B"
    )
    ctx = DriverContext(output_dir=tmp_path / "out", device="p300x2")
    outcome = driver.run(
        LLMRunConfig(isl=0, osl=0, max_concurrency=0, num_prompts=0), server, ctx
    )
    return driver, outcome


_WRITE = """set -e
echo "$BASE_URL|$MODEL|$LIMIT|$CACHE_DIR|$TASK_NAME" > "$OUT_DIR/env.txt"
cat > "$OUT_DIR/result.json" <<EOF
{"task": "vid", "n": %d, "correct": %d, "accuracy": 0.85, "errors": %d, "empty": 0, "truncated": 0,
 "http_5xx": 0, "started_at": "2026-12-14T00:00:00Z", "finished_at": "2026-12-14T00:10:00Z", "report_md": "r.md",
 "details": {"ref": 0.855}}
EOF
"""


@pytest.mark.parametrize(
    "correct, errors, check",
    [
        (190, 0, ReportCheckTypes.PASS),
        (189, 0, ReportCheckTypes.FAIL),
        (200, 1, ReportCheckTypes.FAIL),
    ],
)
def test_driver_runs_script_and_grades_on_the_count_bar(
    tmp_path, correct, errors, check, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "tok")
    driver, outcome = _run(
        _task(tmp_path, _WRITE % (234, correct, errors)),
        tmp_path,
        SimpleNamespace(host_volume=str(tmp_path / "vol"), limit_samples_mode=None),
    )
    assert outcome.return_code == 0
    env = (outcome.raw_path.parent / "env.txt").read_text().strip().split("|")
    assert env == [
        "http://127.0.0.1:8123/v1",
        "Qwen/Qwen4-35B-A3B",
        "",
        str(tmp_path / "vol" / "script_evals"),
        "vid",
    ]
    block = driver.parse(outcome.raw, device="p300x2")
    assert block.data["accuracy_check"] == check
    assert block.data["pass_bar"] == 190 and block.data["correct"] == correct
    assert block.targets["details"] == {"ref": 0.855}


def test_limit_mode_sets_limit_and_bar_scales(tmp_path):
    driver, outcome = _run(
        _task(tmp_path, _WRITE % (10, 8, 0)),
        tmp_path,
        SimpleNamespace(host_volume=None, limit_samples_mode="smoke-test"),
    )
    assert (outcome.raw_path.parent / "env.txt").read_text().split("|")[2] == "10"
    block = driver.parse(outcome.raw)
    assert (
        block.data["pass_bar"] == 8
        and block.data["accuracy_check"] == ReportCheckTypes.PASS
    )


@pytest.mark.parametrize(
    "not_run_ok, check", [(False, ReportCheckTypes.FAIL), (True, ReportCheckTypes.NA)]
)
def test_not_run(tmp_path, not_run_ok, check):
    body = 'echo "no harness" > "$OUT_DIR/not_run.txt"; exit 3\n'
    driver, outcome = _run(_task(tmp_path, body, not_run_ok=not_run_ok), tmp_path)
    assert (
        outcome.return_code == 0
        and outcome.raw["not_run"]
        and outcome.raw["reason"] == "no harness"
    )
    block = driver.parse(outcome.raw)
    assert block.data["accuracy_check"] == check and block.data["not_run"]


def test_infra_failure_is_a_failed_task(tmp_path):
    driver, outcome = _run(_task(tmp_path, "exit 1\n"), tmp_path)
    assert outcome.return_code == 1 and outcome.raw is None
    assert (
        driver.failure_block(return_code=1).data["accuracy_check"]
        == ReportCheckTypes.FAIL
    )


def test_report_only_is_should_priority(tmp_path):
    driver, outcome = _run(
        _task(tmp_path, _WRITE % (439, 100, 0), report_only=True, ref=43.3, tol=0.10),
        tmp_path,
    )
    block = driver.parse(outcome.raw)
    assert (
        block.data["accuracy_check"] == ReportCheckTypes.FAIL
        and block.data["priority"] == "should"
    )
    assert block.data["report_only"] and block.data["pass_bar"] == 171


def test_count_bar_is_floor():
    assert (
        count_bar(234, 85.5, 0.05) == 190
        and count_bar(439, 43.3, 0.10) == 171
        and count_bar(1, 100.0, 0.0) == 1
    )


def test_cache_dir(tmp_path):
    cfg = ScriptEvalConfig(entry="x.sh", cache_subdir="")
    assert script_cache_dir(cfg, SimpleNamespace(host_volume=str(tmp_path))) == tmp_path
    assert script_cache_dir(cfg, None).parts[-2:] == (
        "tt-inference-server",
        "script_evals",
    )


def test_eval_tasks_may_name_any_kind_but_not_unknown():
    from llm_module.eval_configs import _select_tasks

    std = [SimpleNamespace(task_name="gpqa"), SimpleNamespace(task_name="lb2")]
    rc = SimpleNamespace(
        eval_tasks="lb2,tau3", eval_samples=None, limit_samples_mode=None
    )
    assert [
        t.task_name
        for t in _select_tasks(std, rc, all_task_names=["gpqa", "lb2", "tau3"])
    ] == ["lb2"]
    assert (
        _select_tasks(
            std,
            SimpleNamespace(
                eval_tasks="tau3", eval_samples=None, limit_samples_mode=None
            ),
            all_task_names=["gpqa", "lb2", "tau3"],
        )
        == []
    )
    with pytest.raises(ValueError):
        _select_tasks(
            std,
            SimpleNamespace(
                eval_tasks="lb2,typo", eval_samples=None, limit_samples_mode=None
            ),
            all_task_names=["gpqa", "lb2", "tau3"],
        )


def test_agentic_selection_and_release_children_follow_eval_tasks():
    from test_module.llm_tests.agentic_eval_tests import _select_agentic_tasks
    from workflow_module.workflows import _has_agentic_tasks

    tasks = [
        SimpleNamespace(task_name=n, workflow_venv_type=v)
        for n, v in (
            ("gpqa", WorkflowVenvType.EVALS_COMMON),
            ("tau3", WorkflowVenvType.EVALS_AGENTIC),
            ("vid", WorkflowVenvType.EVALS_AGENTIC),
        )
    ]

    def ctx(eval_tasks):
        return SimpleNamespace(
            all_params=SimpleNamespace(tasks=tasks),
            runtime_config=SimpleNamespace(
                eval_tasks=eval_tasks, agentic_benchmark=None
            ),
        )

    assert [t.task_name for t in _select_agentic_tasks(ctx(None))] == ["tau3", "vid"]
    assert [t.task_name for t in _select_agentic_tasks(ctx("gpqa,vid"))] == ["vid"]
    assert _has_agentic_tasks(ctx(None)) and _has_agentic_tasks(ctx("vid"))
    assert not _has_agentic_tasks(ctx("gpqa"))


def test_toolcall_summary_follows_the_gate(tmp_path):
    import importlib.util

    path = (
        Path(__file__).resolve().parents[2]
        / "llm_module"
        / "script_evals"
        / "qwen4_toolcall"
        / "summarize.py"
    )
    spec = importlib.util.spec_from_file_location("tc_summarize", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = tmp_path / "openrouter_harness"
    res.mkdir()
    (res / "fuzz.json").write_text(
        json.dumps(
            {
                "benchmark": "toolcall_schema_fuzz",
                "correctAnswers": 9,
                "totalQuestions": 10,
                "sampleScores": [{"value": "C"}] * 9
                + [{"value": "I", "explanation": "wrong_value: x"}],
            }
        )
    )
    (tmp_path / "openrouter_harness.md").write_text("| t |\n\n**PASS**: ok\n")
    r = mod.summarize(str(tmp_path), 0, "2026-12-14T00:00:00Z")
    assert (r["n"], r["correct"], r["details"]["gate"]) == (1, 1, "PASS") and r[
        "accuracy"
    ] == 0.9
    (tmp_path / "openrouter_harness.md").write_text(
        "**FAIL**: fuzz.json: 2 invalid_json\n"
    )
    assert mod.summarize(str(tmp_path), 1, "")["correct"] == 0
    assert mod.summarize(str(tmp_path / "missing"), 1, "") is None
    os.environ.pop("OR_HARNESS_REF", None)


def _toolcall(tmp_path, **env):
    import subprocess

    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    script = (
        Path(__file__).resolve().parents[2]
        / "llm_module/script_evals/qwen4_toolcall/toolcall.sh"
    )
    base = {
        k: v
        for k, v in os.environ.items()
        if k not in ("OR_HARNESS_DIR", "TT_SHIELD_DIR", "GITHUB_WORKSPACE")
    }
    base.update(BASE_URL="http://127.0.0.1:9/v1", MODEL="m", OUT_DIR=str(out), **env)
    return subprocess.run(
        ["bash", str(script)], env=base, capture_output=True, text=True, timeout=120
    ), out


def test_toolcall_not_run_without_a_harness(tmp_path):
    proc, out = _toolcall(
        tmp_path, GITHUB_WORKSPACE=str(tmp_path)
    )  # a workspace without tests/exabox
    assert (
        proc.returncode == 3
        and "no OpenRouter harness" in (out / "not_run.txt").read_text()
    )


def test_toolcall_finds_the_tt_shield_workspace_harness(tmp_path):
    h = tmp_path / "tests" / "exabox" / "openrouter_harness"
    h.mkdir(parents=True)
    (h / "run.sh").write_text("exit 0\n")
    (h / "gate.py").write_text(
        ""
    )  # defaults.env missing: found, then reported incomplete
    proc, out = _toolcall(tmp_path, GITHUB_WORKSPACE=str(tmp_path))
    assert (
        proc.returncode == 3
        and f"{h}/defaults.env missing" in (out / "not_run.txt").read_text()
    )
