# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""run_audio_eval runs every openai_transcriptions task, one block each."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

from test_module.eval_tests import audio_eval_tests
from workflow_module.engine_types import EvalLimitMode


def _task(name, eval_class="openai_transcriptions", limits=None):
    return SimpleNamespace(
        task_name=name,
        eval_class=eval_class,
        max_concurrent=8,
        limit_samples_map=limits or {},
        score=SimpleNamespace(
            published_score=96.0,
            gpu_reference_score=None,
            tolerance=None,
            published_score_ref="",
        ),
    )


def _ctx(tasks, tmp_path, limit_mode=None):
    return SimpleNamespace(
        model_spec=SimpleNamespace(
            model_name="Qwen3-ASR-1.7B",
            hf_model_repo="Qwen/Qwen3-ASR-1.7B",
            impl=SimpleNamespace(impl_name="qwen3-asr-omni"),
            device_model_spec=SimpleNamespace(max_concurrency=8),
        ),
        device=SimpleNamespace(name="GALAXY"),
        all_params=SimpleNamespace(tasks=tasks),
        base_url="http://127.0.0.1:8000",
        output_path=str(tmp_path),
        runtime_config=SimpleNamespace(limit_samples_mode=limit_mode),
    )


def _fake_runner(monkeypatch, wer_by_task, commands, extra=None):
    def run(command, env=None, check=False):
        commands.append((command, env))
        args = dict(zip(command[2::2], command[3::2]))
        task = args["--task"]
        if task not in wer_by_task:
            raise subprocess.CalledProcessError(1, command)
        summary = {"task": task, "metric": "wer", "wer": wer_by_task[task]}
        with open(args["--out"], "w") as f:
            json.dump({**summary, **(extra or {})}, f)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(audio_eval_tests, "require_health", lambda *a, **k: None)
    provisioner = SimpleNamespace(venv_python=lambda venv_type: "/venv/bin/python")
    monkeypatch.setattr(
        "workflow_module.venv_provisioner.get_venv_provisioner", lambda: provisioner
    )


def test_every_task_runs_and_earlier_blocks_are_accepted(tmp_path, monkeypatch):
    commands, accepted = [], []
    _fake_runner(monkeypatch, {"librispeech_test_other": 3.5}, commands)
    monkeypatch.setattr(
        audio_eval_tests,
        "accept_blocks",
        lambda blocks, envelope: accepted.extend(blocks),
    )
    monkeypatch.setattr(audio_eval_tests, "sweep_envelope", lambda ctx: None)
    (tmp_path / "asr_evals").mkdir()
    tasks = [
        _task("librispeech_test_other"),
        _task("not_scored_here", eval_class="whisper_tt"),
        _task("librispeech_test_clean"),
    ]

    last = audio_eval_tests.run_audio_eval(_ctx(tasks, tmp_path))

    assert [c[0][c[0].index("--task") + 1] for c in commands] == [
        "librispeech_test_other",
        "librispeech_test_clean",
    ]
    assert accepted[0].data["wer"] == 3.5
    assert accepted[0].data["accuracy_check"] == audio_eval_tests.ReportCheckTypes.PASS
    # The second task's runner failed: its block fails, the first is unaffected.
    assert last.data["task_name"] == "librispeech_test_clean"
    assert last.data["accuracy_check"] == audio_eval_tests.ReportCheckTypes.FAIL


def test_limit_and_api_key_reach_the_runner(tmp_path, monkeypatch):
    commands = []
    _fake_runner(monkeypatch, {"librispeech_test_other": 3.5}, commands)
    monkeypatch.setenv("API_KEY", "secret")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    (tmp_path / "asr_evals").mkdir()
    task = _task("librispeech_test_other", limits={EvalLimitMode.SMOKE_TEST: 0.01})

    audio_eval_tests.run_audio_eval(_ctx([task], tmp_path, limit_mode="smoke-test"))

    command, env = commands[0]
    assert command[command.index("--limit") + 1] == "0.01"
    assert env["ASR_API_KEY"] == "secret"


def test_opt_in_tasks_run_only_when_listed_in_workflow_args(tmp_path, monkeypatch):
    commands = []
    _fake_runner(
        monkeypatch,
        {"librispeech_test_other": 3.5, "spoken_osworld_bias": 9.0},
        commands,
    )
    monkeypatch.setattr(
        audio_eval_tests, "accept_blocks", lambda blocks, envelope: None
    )
    monkeypatch.setattr(audio_eval_tests, "sweep_envelope", lambda ctx: None)
    (tmp_path / "asr_evals").mkdir()
    t2a = _task("spoken_osworld_bias")
    t2a.model_kwargs = {"opt_in": "talk2agent"}
    tasks = [_task("librispeech_test_other"), t2a]

    def task_names(workflow_args):
        commands.clear()
        ctx = _ctx(tasks, tmp_path)
        ctx.runtime_config.workflow_args = workflow_args
        audio_eval_tests.run_audio_eval(ctx)
        return [c[0][c[0].index("--task") + 1] for c in commands]

    assert task_names(None) == ["librispeech_test_other"]
    assert task_names("concurrency=4 eval_opt_in=other,talk2agent") == [
        "librispeech_test_other",
        "spoken_osworld_bias",
    ]
    # opt_in selects the task; it is not passed on as a runner option.
    assert "--options" not in commands[-1][0]


def test_entity_and_retention_scores_reach_the_block(tmp_path, monkeypatch):
    summary = {
        "entity_accuracy": 61.0,
        "retention": 70.0,
        "retention_upper": 72.5,
        "judge_model": "moonshotai/Kimi-K3.1-Pro",
        "retention_error": None,
        "intention_labels": {"retained": 7},
    }
    _fake_runner(monkeypatch, {"spoken_osworld": 12.0}, [], extra=summary)
    (tmp_path / "asr_evals").mkdir()

    block = audio_eval_tests.run_audio_eval(_ctx([_task("spoken_osworld")], tmp_path))

    assert block.data["entity_accuracy"] == 61.0
    assert block.data["retention"] == 70.0
    assert block.data["retention_upper"] == 72.5
    assert block.data["judge_model"] == "moonshotai/Kimi-K3.1-Pro"
    # Unset values and nested counts stay in the results file.
    assert "retention_error" not in block.data
    assert "intention_labels" not in block.data
