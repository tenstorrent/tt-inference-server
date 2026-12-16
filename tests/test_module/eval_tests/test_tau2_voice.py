# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The tau2 voice runner and the parts of its patch that need no tau2."""

from __future__ import annotations

import io
import json
import struct
import subprocess
import wave
from pathlib import Path

import pytest

from test_module.eval_tests.tau2_voice import patch, run_tau2_voice, speech, voices
from test_module.eval_tests.tau2_voice.settings import (
    ENABLE_ENV,
    PRESET,
    Settings,
    litellm_model,
)


def _settings(**overrides) -> Settings:
    values = dict(
        asr_base_url="http://asr/v1",
        asr_model="Qwen/Qwen3-ASR-1.7B",
        asr_api_key="asr-secret",
        tts_base_url="http://tts/v1",
        tts_model="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        voices_dir=Path("/voices"),
        agent_llm_api_key="console-secret",
        agent_llm_extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    values.update(overrides)
    return Settings(**values)


def test_settings_survive_the_environment_and_the_manifest_has_no_keys():
    settings = _settings(real_time=True, hold_seconds=12.5)

    assert Settings.from_env(settings.to_env()) == settings
    manifest = settings.manifest()
    assert "asr_api_key" not in manifest and "agent_llm_api_key" not in manifest
    assert "secret" not in json.dumps(manifest)
    assert manifest["voices_dir"] == "/voices"


def test_settings_need_the_servers_and_the_voices():
    with pytest.raises(ValueError, match="TT_ASR_BASE_URL.*TT_VOICES_DIR"):
        Settings.from_env(
            {"TT_ASR_MODEL": "m", "TT_TTS_BASE_URL": "u", "TT_TTS_MODEL": "t"}
        )
    with pytest.raises(ValueError, match="agent_voice"):
        _settings(agent_voice="loud")


def test_the_tau2_process_gets_the_patch_and_no_third_party_keys():
    settings = _settings()
    base = {
        "ELEVENLABS_API_KEY": "x",
        "DEEPGRAM_API_KEY": "x",
        "AWS_SECRET_ACCESS_KEY": "x",
        "PYTHONPATH": "/existing",
        "HF_TOKEN": "kept",
    }

    env = run_tau2_voice.child_env(settings, "console-key", Path("/data"), base=base)

    assert not {
        "ELEVENLABS_API_KEY",
        "DEEPGRAM_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
    } & set(env)
    assert env["HF_TOKEN"] == "kept"
    assert env[ENABLE_ENV] == "1"
    assert env["PYTHONPATH"].split(":") == [
        str(run_tau2_voice.BOOTSTRAP_DIR),
        "/existing",
    ]
    assert (run_tau2_voice.BOOTSTRAP_DIR / "sitecustomize.py").is_file()
    # LiteLLM roles reach the console, never api.openai.com.
    assert env["OPENAI_API_KEY"] == "console-key"
    assert env["OPENAI_BASE_URL"] == env["OPENAI_API_BASE"] == settings.llm_base_url
    assert env["TAU2_DATA_DIR"] == "/data"
    assert Settings.from_env(env) == settings


def test_voice_runs_use_the_patched_cascade_with_no_keys_on_the_command_line():
    settings = _settings()

    command = run_tau2_voice.tau2_command(
        "/venv/python",
        settings,
        mode="voice",
        domain="intake",
        save_dir=Path("/out/run"),
        task_ids=["a", "b"],
        task_split_name="base",
        extra=["--max-steps-seconds", "60"],
    )

    args = command[3:]
    assert args[:3] == ["run", "--domain", "intake"]
    assert args[args.index("--audio-native-provider") + 1] == "livekit"
    assert args[args.index("--cascaded-config") + 1] == PRESET
    assert args[args.index("--benchmark") + 1] == "none"
    assert args[args.index("--user-llm") + 1] == "openai/zai-org/GLM-5.3"
    assert args[args.index("--task-ids") + 1 : args.index("--task-ids") + 3] == [
        "a",
        "b",
    ]
    assert args[-2:] == ["--max-steps-seconds", "60"]
    assert "--agent-llm" not in args
    assert "secret" not in " ".join(command)


def test_text_runs_give_the_agent_llm_through_litellm():
    settings = _settings()

    args = run_tau2_voice.tau2_command(
        "/venv/python", settings, mode="text", domain="intake", save_dir=Path("/o")
    )

    assert "--audio-native" not in args
    assert args[args.index("--agent-llm") + 1] == "openai/Qwen/Qwen3-32B"
    agent_args = json.loads(args[args.index("--agent-llm-args") + 1])
    assert agent_args["api_base"] == settings.agent_llm_base_url
    assert agent_args["extra_body"] == settings.agent_llm_extra_body
    assert "secret" not in " ".join(args)
    with pytest.raises(ValueError):
        run_tau2_voice.tau2_command(
            "p", settings, mode="video", domain="d", save_dir=Path("/o")
        )


def test_released_benchmarks_and_strategies_reach_tau2():
    settings = _settings()

    args = run_tau2_voice.tau2_command(
        "p", settings, mode="voice", domain=None, save_dir=Path("/o"),
        benchmark="voice-v1",
    )  # fmt: skip
    assert "--domain" not in args
    assert args[args.index("--benchmark") + 1] == "voice-v1"

    args = run_tau2_voice.tau2_command(
        "p", settings, mode="text", domain="intake", save_dir=Path("/o"),
        elicitation_strategy="scaffolded",
    )  # fmt: skip
    assert args[args.index("--elicitation-strategy") + 1] == "scaffolded"
    with pytest.raises(ValueError):  # a custom run needs its domain
        run_tau2_voice.tau2_command(
            "p", settings, mode="voice", domain=None, save_dir=Path("/o")
        )


_ENTITY_FAMILIES = (
    "person_names", "codes", "phones", "dates", "times",
    "addresses", "properties", "emails", "medications", "coined",
)  # fmt: skip
_ENTITY_IDS = [
    f"intake_{family}_{tier}_{n:02d}"
    for family in _ENTITY_FAMILIES
    for tier in ("easy", "hard")
    for n in range(1, 11)
]


def test_entity_samples_cover_every_family_and_tier():
    smoke = run_tau2_voice.sample_task_ids(_ENTITY_IDS, 0.05)
    assert len(smoke) == 10
    families = [t.split("_")[1] for t in smoke]
    assert len(set(families)) == 10  # one task of each family...
    tiers = [t.rsplit("_", 2)[1] for t in smoke]
    assert tiers.count("easy") == tiers.count("hard") == 5  # ...both tiers

    nightly = run_tau2_voice.sample_task_ids(_ENTITY_IDS, 0.2)
    assert len(nightly) == len(set(nightly)) == 40
    groups = {t.rsplit("_", 1)[0] for t in nightly}
    assert len(groups) == 20  # two of each family and tier
    assert sorted(run_tau2_voice.sample_task_ids(_ENTITY_IDS, 1.0)) == sorted(
        _ENTITY_IDS
    )


def test_other_samples_are_a_prefix_of_at_least_one_task():
    ids = [str(i) for i in range(50)]
    assert run_tau2_voice.sample_task_ids(ids, 0.04) == ["0", "1"]
    assert run_tau2_voice.sample_task_ids(ids, 0.001) == ["0"]


def test_main_samples_the_split_from_the_data_dir(tmp_path, monkeypatch):
    seen = {}
    data = tmp_path / "data"
    split = data / "tau2" / "domains" / "intake" / "split_tasks.json"
    split.parent.mkdir(parents=True)
    split.write_text(json.dumps({"base": _ENTITY_IDS}))

    def run(command, env, cwd):
        seen["command"] = command
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(run_tau2_voice.subprocess, "run", run)
    monkeypatch.setenv("TT_CONSOLE_API_KEY", "console-key")
    common = [
        "--asr-base-url", "u", "--asr-model", "m", "--tts-base-url", "u",
        "--tts-model", "t", "--voices-dir", "v", "--save-dir", str(tmp_path / "r"),
        "--out", str(tmp_path / "o.json"), "--sample-fraction", "0.05",
    ]  # fmt: skip

    assert run_tau2_voice.main([
        "--domain", "intake", "--task-split-name", "base",
        "--tau2-data-dir", str(data), *common,
    ]) == 1  # fmt: skip
    command = seen["command"]
    start = command.index("--task-ids") + 1
    assert command[start : start + 10] == run_tau2_voice.sample_task_ids(
        _ENTITY_IDS, 0.05
    )
    with pytest.raises(SystemExit):  # no split to sample
        run_tau2_voice.main(["--domain", "intake", *common])


def test_qwen3_agents_answer_without_thinking():
    assert run_tau2_voice.thinking_off("Qwen/Qwen3-32B") == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    assert run_tau2_voice.thinking_off("openai/gpt-oss-120b") is None
    assert litellm_model("openai/x") == "openai/x" and litellm_model("x") == "openai/x"


def test_summaries_read_voice_indexes_and_text_results(tmp_path):
    voice = tmp_path / "voice"
    voice.mkdir()
    (voice / "results.json").write_text(json.dumps({"simulation_index": [
        {"task_id": "t1", "trial": 0, "reward": 1.0, "termination_reason": "user_stop"},
        {"task_id": "t1", "trial": 1, "reward": 0.0, "termination_reason": "max_steps"},
        {"task_id": "t2", "trial": 0, "reward": None, "termination_reason": "infrastructure_error"},
    ]}))  # fmt: skip
    text = tmp_path / "text"
    text.mkdir()
    (text / "results.json").write_text(json.dumps({"simulations": [
        {"task_id": 7, "reward_info": {"reward": 1.0}, "termination_reason": "agent_stop"},
        {"task_id": 8, "reward_info": None, "termination_reason": "too_many_errors"},
    ]}))  # fmt: skip

    s = run_tau2_voice.summarize(voice)
    assert s["tasks"] == 2 and s["simulations"] == 3
    assert s["pass_rate"] == pytest.approx(100 / 3)
    assert s["mean_reward"] == pytest.approx(1 / 3)
    assert s["unscored"] == 1
    assert s["termination_reasons"]["max_steps"] == 1
    assert s["rewards"] == {"t1": [1.0, 0.0], "t2": [None]}

    t = run_tau2_voice.summarize(text)
    assert t["pass_rate"] == 50.0 and t["unscored"] == 1 and t["rewards"]["7"] == [1.0]


def test_main_runs_tau2_and_writes_the_summary(tmp_path, monkeypatch):
    seen = {}

    def run(command, env, cwd):
        seen.update(command=command, env=env)
        save = Path(command[command.index("--save-to") + 1])
        save.mkdir(parents=True)
        (save / "results.json").write_text(json.dumps({"simulation_index": [
            {"task_id": "t", "trial": 0, "reward": 1.0, "termination_reason": "user_stop"},
        ]}))  # fmt: skip
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(run_tau2_voice.subprocess, "run", run)
    monkeypatch.setenv("TT_CONSOLE_API_KEY", "console-key")
    monkeypatch.setenv("TT_ASR_API_KEY", "asr-key")
    out = tmp_path / "summary.json"

    code = run_tau2_voice.main([
        "--domain", "intake", "--task-ids", "t",
        "--asr-base-url", "http://asr/v1", "--asr-model", "Qwen/Qwen3-ASR-1.7B",
        "--tts-base-url", "http://tts/v1", "--tts-model", "tts",
        "--voices-dir", str(tmp_path / "voices"),
        "--save-dir", str(tmp_path / "run"), "--out", str(out),
    ])  # fmt: skip

    assert code == 0
    summary = json.loads(out.read_text())
    assert summary["pass_rate"] == 100.0 and summary["tau2"] == "v2.0.0"
    assert summary["settings"]["asr_model"] == "Qwen/Qwen3-ASR-1.7B"
    assert "asr-key" not in out.read_text() and "console-key" not in out.read_text()
    assert seen["env"]["TT_ASR_API_KEY"] == "asr-key"
    assert seen["env"]["TT_AGENT_LLM_API_KEY"] == "console-key"


def test_main_needs_the_llm_key(tmp_path, monkeypatch):
    monkeypatch.delenv("TT_CONSOLE_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        run_tau2_voice.main([
            "--domain", "d", "--asr-base-url", "u", "--asr-model", "m",
            "--tts-base-url", "u", "--tts-model", "t", "--voices-dir", "v",
            "--save-dir", str(tmp_path), "--out", str(tmp_path / "o.json"),
        ])  # fmt: skip


def _wav(samples: bytes, rate: int, channels: int = 1, declared: int = None) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples)
    data = bytearray(buf.getvalue())
    if declared is not None:  # a streamed WAV's placeholder sizes
        data[4:8] = struct.pack("<I", declared)
        data[40:44] = struct.pack("<I", declared)
    return bytes(data)


def test_streamed_wavs_read_to_the_end_whatever_size_they_declare():
    samples = struct.pack("<4h", 1, -2, 3, -4)
    assert speech.pcm16_from_wav(_wav(samples, 24000, declared=0xFFFFFFFF)) == (
        samples,
        24000,
    )
    stereo = struct.pack("<4h", 1, 100, 2, 200)
    assert speech.pcm16_from_wav(_wav(stereo, 16000, channels=2))[0] == struct.pack(
        "<2h", 1, 2
    )
    with pytest.raises(ValueError):
        speech.pcm16_from_wav(b"not a wav")


def test_speech_is_resampled_to_the_rate_asked_for():
    one_second = b"\x10\x00" * 24000
    assert speech.resample_pcm16(one_second, 16000, 16000) is one_second
    pytest.importorskip("scipy")
    assert len(speech.resample_pcm16(one_second, 24000, 16000)) == 2 * 16000


def test_silence_lasts_as_long_as_the_words():
    # 0.3 s plus 5 words at 2.5 words a second.
    assert len(speech.silence_for("one two three four five", 1000)) == 2 * 2300


def test_speech_requests_clone_the_reference_by_speaker_embedding():
    request = speech.speech_request("tts-model", "Hello there", b"RIFF")
    assert request["task_type"] == "Base" and request["x_vector_only_mode"] is True
    assert request["ref_audio"] == "data:audio/wav;base64,UklGRg=="
    assert request["response_format"] == "wav"
    assert speech.headers("k") == {"Authorization": "Bearer k"}
    assert speech.headers(None) == {}


def test_the_caller_voice_reads_no_audio_tags():
    assert patch.caller_text("[sighs] Yes, it's [pause] ten.") == "Yes, it's ... ten."
    assert patch.caller_text("[cough]") == ""


def test_every_tau2_llm_role_goes_to_the_caller_or_judge_model():
    defaults = patch.role_defaults(_settings(caller_llm="c", judge_llm="j"))
    models = {k: v for k, v in defaults.items() if isinstance(v, str)}
    assert models.pop("DEFAULT_LLM_AGENT") == "openai/Qwen/Qwen3-32B"
    assert models.pop("DEFAULT_AUDIO_NATIVE_PROVIDER") == "livekit"
    assert set(models.values()) == {"openai/c", "openai/j"}
    # Reasoning-effort args are OpenAI's; every role runs at temperature 0.
    args = [v for k, v in defaults.items() if k.endswith("_ARGS")]
    assert args and all(a == {"temperature": 0.0} for a in args)


def test_each_persona_has_its_own_speaker():
    speakers = [utterance.split("_")[0] for utterance in voices.VOICES.values()]
    assert len(set(speakers)) == len(speakers)
    assert voices.DEFAULT_PERSONA in voices.VOICES and voices.AGENT in voices.VOICES


def test_voices_are_extracted_only_when_missing_or_changed(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(voices, "extract", lambda d: calls.append(d) or d)
    voices.ensure(tmp_path)
    assert calls == [tmp_path]

    (tmp_path / voices.MANIFEST).write_text(json.dumps({"voices": {
        role: {"utterance": u} for role, u in voices.VOICES.items()
    }}))  # fmt: skip
    for role in voices.VOICES:
        voices.clip_path(tmp_path, role).write_bytes(b"RIFF")
    calls.clear()
    voices.ensure(tmp_path)
    assert calls == []

    voices.clip_path(tmp_path, voices.AGENT).unlink()
    voices.ensure(tmp_path)
    assert calls == [tmp_path]
