# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""run_audio_eval runs tau2_voice tasks through the EVALS_TAU2_VOICE venv."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

from test_module.eval_tests import audio_eval_tests
from workflow_module.engine_types import EvalLimitMode, WorkflowVenvType


def _task(name="tau2_entity", limits=None, **model_kwargs):
    return SimpleNamespace(
        task_name=name,
        eval_class="tau2_voice",
        max_concurrent=3,
        seed=300,
        limit_samples_map=limits or {},
        model_kwargs={"opt_in": "tau2", **model_kwargs},
        score=SimpleNamespace(
            published_score=None,
            gpu_reference_score=None,
            tolerance=None,
            published_score_ref="",
        ),
    )


def _ctx(tasks, tmp_path, limit_mode=None, workflow_args="eval_opt_in=tau2"):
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
        runtime_config=SimpleNamespace(
            limit_samples_mode=limit_mode, workflow_args=workflow_args
        ),
    )


class _Tau2:
    """Fakes the venv and the runner: ``pass_rates`` by mode, missing = fails."""

    def __init__(self, monkeypatch, tmp_path, pass_rates, provisioned=True):
        self.pass_rates = pass_rates
        self.provisioned = provisioned
        self.commands = []
        self.provisions = []
        self.venv = tmp_path / "venv"
        monkeypatch.setattr(subprocess, "run", self.run)
        monkeypatch.setattr(audio_eval_tests, "require_health", lambda *a, **k: None)
        monkeypatch.setattr(
            "workflow_module.venv_provisioner.get_venv_provisioner", lambda: self
        )
        monkeypatch.setenv("TAU2_TTS_BASE_URL", "http://tts:8001/v1")
        monkeypatch.setenv("TT_CONSOLE_API_KEY", "console-secret")
        monkeypatch.setenv("API_KEY", "server-secret")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("TAU2_TTS_API_KEY", raising=False)

    def provision(self, venv_type, model_spec):
        self.provisions.append(venv_type)
        return self.provisioned

    def venv_path(self, venv_type):
        return self.venv

    def venv_python(self, venv_type):
        return str(self.venv / "bin" / "python")

    def run(self, command, env=None, check=False):
        self.commands.append((command, env))
        args = dict(zip(command[2::2], command[3::2]))
        mode = args["--mode"]
        if mode not in self.pass_rates:
            raise subprocess.CalledProcessError(1, command)
        out = Path(args["--out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "mode": mode,
            "pass_rate": self.pass_rates[mode],
            "mean_reward": 0.5,
            "tasks": 10,
            "simulations": 10,
            "unscored": 0,
            "termination_reasons": {"user_stop": 10},
            "settings": {
                "agent_llm_model": "Qwen/Qwen3-32B",
                "caller_llm": "zai-org/GLM-5.3",
                "judge_llm": "moonshotai/Kimi-K3.1-Pro",
                "tts_model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            },
        }))  # fmt: skip

    def args(self, i=0):
        command = self.commands[i][0]
        return command, dict(zip(command[2::2], command[3::2]))


def test_the_voice_pass_rate_is_the_score(tmp_path, monkeypatch):
    tau2 = _Tau2(monkeypatch, tmp_path, {"voice": 40.0})
    task = _task(domain="intake", task_split_name="base")

    block = audio_eval_tests.run_audio_eval(_ctx([task], tmp_path))

    assert tau2.provisions == [WorkflowVenvType.EVALS_TAU2_VOICE]
    command, args = tau2.args()
    assert command[1].endswith("tau2_voice/run_tau2_voice.py")
    assert args["--asr-base-url"] == "http://127.0.0.1:8000/v1"
    assert args["--asr-model"] == "Qwen/Qwen3-ASR-1.7B"
    assert args["--tts-base-url"] == "http://tts:8001/v1"
    assert args["--tts-model"] == "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    assert args["--voices-dir"] == str(tau2.venv / "voices")
    assert args["--tau2-data-dir"] == str(tau2.venv / "tau2-bench" / "data")
    assert args["--domain"] == "intake" and args["--task-split-name"] == "base"
    assert args["--seed"] == "300" and args["--max-concurrency"] == "3"
    assert "--opt-in" not in command and "--sample-fraction" not in command
    # Keys go through the environment, never the command line.
    assert "secret" not in " ".join(command)
    env = tau2.commands[0][1]
    assert env["TT_ASR_API_KEY"] == env["TT_TTS_API_KEY"] == "server-secret"
    assert env["TT_CONSOLE_API_KEY"] == "console-secret"

    assert block.data["score"] == 40.0
    assert block.data["metric"] == "pass_rate"
    assert block.data["agent_llm"] == "Qwen/Qwen3-32B"
    assert block.data["judge_llm"] == "moonshotai/Kimi-K3.1-Pro"
    assert "wer" not in block.data and "text_score" not in block.data
    # No reference yet: informational.
    assert block.data["accuracy_check"] == audio_eval_tests.ReportCheckTypes.NA


def test_the_text_baseline_runs_the_same_tasks_in_text(tmp_path, monkeypatch):
    tau2 = _Tau2(monkeypatch, tmp_path, {"voice": 40.0, "text": 70.0})
    task = _task(
        "tau2_entity_scaffolded",
        domain="intake",
        elicitation_strategy="scaffolded",
        text_baseline=True,
    )

    block = audio_eval_tests.run_audio_eval(_ctx([task], tmp_path))

    (voice, voice_args), (text, text_args) = tau2.args(0), tau2.args(1)
    assert [voice_args["--mode"], text_args["--mode"]] == ["voice", "text"]
    assert voice_args["--elicitation-strategy"] == "scaffolded"
    assert voice[:-6] == text[:-6]  # only mode, save dir and summary differ
    assert "--text-baseline" not in voice
    assert block.data["score"] == 40.0 and block.data["text_score"] == 70.0


def test_a_failed_text_baseline_keeps_the_voice_score(tmp_path, monkeypatch):
    _Tau2(monkeypatch, tmp_path, {"voice": 40.0})

    block = audio_eval_tests.run_audio_eval(
        _ctx([_task(domain="intake", text_baseline=True)], tmp_path)
    )

    assert block.data["score"] == 40.0
    assert "text_error" in block.data and "text_score" not in block.data


def test_limited_runs_sample_and_voice_v1_samples_a_domain(tmp_path, monkeypatch):
    tau2 = _Tau2(monkeypatch, tmp_path, {"voice": 50.0})
    limits = {EvalLimitMode.SMOKE_TEST: 0.05}
    entity = _task(limits=limits, domain="intake", task_split_name="base")
    voice_v1 = _task(
        "tau2_voice_v1",
        limits=limits,
        benchmark="voice-v1",
        sample_domain="airline",
        sample_split="base",
    )
    monkeypatch.setattr(audio_eval_tests, "accept_blocks", lambda *a, **k: None)
    monkeypatch.setattr(audio_eval_tests, "sweep_envelope", lambda ctx: None)

    audio_eval_tests.run_audio_eval(
        _ctx([entity, voice_v1], tmp_path, limit_mode="smoke-test")
    )
    _, entity_args = tau2.args(0)
    assert entity_args["--sample-fraction"] == "0.05"
    assert entity_args["--domain"] == "intake"
    # tau2 refuses partial voice-v1 runs: the sample is a custom airline run.
    _, v1_args = tau2.args(1)
    assert v1_args["--benchmark"] == "none" and v1_args["--domain"] == "airline"
    assert v1_args["--task-split-name"] == "base"
    assert v1_args["--sample-fraction"] == "0.05"

    tau2.commands.clear()
    audio_eval_tests.run_audio_eval(_ctx([voice_v1], tmp_path))
    command, v1_args = tau2.args(0)
    assert v1_args["--benchmark"] == "voice-v1"
    assert "--domain" not in command and "--sample-fraction" not in command


def test_tau2_tasks_are_opt_in(tmp_path, monkeypatch):
    tau2 = _Tau2(monkeypatch, tmp_path, {"voice": 40.0})

    tasks = [_task(domain="intake")]

    assert (
        audio_eval_tests._server_eval_tasks(_ctx(tasks, tmp_path, workflow_args=None))
        == []
    )
    assert audio_eval_tests._server_eval_tasks(_ctx(tasks, tmp_path)) == tasks
    assert tau2.commands == [] and tau2.provisions == []


def test_missing_servers_or_keys_fail_the_block_before_any_setup(tmp_path, monkeypatch):
    for unset in ("TAU2_TTS_BASE_URL", "TT_CONSOLE_API_KEY"):
        tau2 = _Tau2(monkeypatch, tmp_path, {"voice": 40.0})
        monkeypatch.delenv(unset)

        block = audio_eval_tests.run_audio_eval(
            _ctx([_task(domain="intake")], tmp_path)
        )

        assert block.data["accuracy_check"] == audio_eval_tests.ReportCheckTypes.FAIL
        assert unset in block.data["error"]
        assert tau2.provisions == [] and tau2.commands == []


def test_a_failed_venv_or_run_fails_the_block(tmp_path, monkeypatch):
    tau2 = _Tau2(monkeypatch, tmp_path, {"voice": 40.0}, provisioned=False)
    block = audio_eval_tests.run_audio_eval(_ctx([_task(domain="intake")], tmp_path))
    assert block.data["accuracy_check"] == audio_eval_tests.ReportCheckTypes.FAIL
    assert tau2.commands == []

    _Tau2(monkeypatch, tmp_path, {})
    block = audio_eval_tests.run_audio_eval(_ctx([_task(domain="intake")], tmp_path))
    assert block.data["accuracy_check"] == audio_eval_tests.ReportCheckTypes.FAIL


def test_the_qwen3_asr_config_has_the_three_opt_in_tau2_tasks():
    from reference_config.evals.eval_config import ALL_EVAL_CONFIGS

    config = ALL_EVAL_CONFIGS["Qwen/Qwen3-ASR-1.7B"]
    tau2 = {t.task_name: t for t in config.tasks if t.eval_class == "tau2_voice"}

    assert set(tau2) == {"tau2_entity", "tau2_entity_scaffolded", "tau2_voice_v1"}
    for task in tau2.values():
        assert task.workflow_venv_type == WorkflowVenvType.EVALS_TAU2_VOICE
        assert task.model_kwargs["opt_in"] == "tau2"
        assert set(task.model_kwargs) <= {
            "opt_in",
            "text_baseline",
            "sample_domain",
            "sample_split",
            *audio_eval_tests._TAU2_OPTIONS,
        }
    assert tau2["tau2_entity_scaffolded"].model_kwargs["text_baseline"] is True
    # A 10-task smoke run: one task of each tau-Entity family.
    assert tau2["tau2_entity"].limit_samples_map[EvalLimitMode.SMOKE_TEST] * 200 == 10
