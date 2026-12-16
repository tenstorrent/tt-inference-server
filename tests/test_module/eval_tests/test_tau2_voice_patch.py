# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The tau2 voice patch against tau2-bench v2.0.0 and LiveKit 1.5.1.

Needs the EVALS_TAU2_VOICE venv's packages; skipped elsewhere.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("tau2")
pytest.importorskip("livekit.agents")

from livekit import rtc  # noqa: E402
from livekit.agents import stt  # noqa: E402
from livekit.agents.vad import VADEvent, VADEventType  # noqa: E402

from test_module.eval_tests.tau2_voice import components, patch  # noqa: E402
from test_module.eval_tests.tau2_voice.run_tau2_voice import (  # noqa: E402
    BOOTSTRAP_DIR,
)
from test_module.eval_tests.tau2_voice.settings import Settings  # noqa: E402

PROBE = """
import json, os
import tau2.config as c
from tau2.data_model.cascaded import CascadedConfigRequest
from tau2.data_model.semantic_communication import SemanticCommunicateSettings
from tau2.user import user_simulator_streaming as u
from tau2.voice.audio_native.livekit.provider import CascadedVoiceProvider
from tau2.voice.synthesis import synthesize
resolved = CascadedConfigRequest(preset="tt").resolve("en")
print(json.dumps({
    "nl_assertions": c.DEFAULT_LLM_NL_ASSERTIONS,
    "decision": u.VOICE_USER_SIMULATOR_DECISION_MODEL,
    "semantic": SemanticCommunicateSettings().model,
    "stt": resolved.stt.model, "llm": resolved.llm.model,
    "init_stt": CascadedVoiceProvider._init_stt.__module__,
    "caller_tts": synthesize.tts_elevenlabs.__module__,
    "base_url": os.environ["OPENAI_BASE_URL"],
}))
"""


def _env(**settings) -> dict:
    values = dict(
        asr_base_url="http://asr/v1",
        asr_model="Qwen/Qwen3-ASR-1.7B",
        tts_base_url="http://tts/v1",
        tts_model="tts",
        voices_dir=Path("/voices"),
        caller_llm="caller",
        judge_llm="judge",
        llm_base_url="http://llm/v1",
    )
    values.update(settings)
    env = {**os.environ, **Settings(**values).to_env(), "TT_TAU2_VOICE": "1"}
    env["PYTHONPATH"] = os.pathsep.join([str(BOOTSTRAP_DIR), env.get("PYTHONPATH", "")])
    return env


def test_a_fresh_interpreter_runs_tau2_on_our_models_and_servers():
    out = subprocess.run(
        [sys.executable, "-c", PROBE], env=_env(), capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr[-2000:]
    seen = json.loads(out.stdout.strip().splitlines()[-1])
    assert seen["nl_assertions"] == "openai/judge"
    assert seen["decision"] == "openai/caller"
    assert seen["semantic"] == "openai/judge"
    assert (seen["stt"], seen["llm"]) == ("Qwen/Qwen3-ASR-1.7B", "Qwen/Qwen3-32B")
    assert seen["init_stt"].endswith("tau2_voice.patch")
    assert seen["caller_tts"].endswith("tau2_voice.patch")
    assert seen["base_url"] == "http://llm/v1"


def test_a_failed_patch_stops_the_process():
    env = _env()
    del env["TT_ASR_MODEL"]
    out = subprocess.run(
        [sys.executable, "-c", "print('ran')"], env=env, capture_output=True, text=True
    )
    assert out.returncode != 0
    assert "tau2 voice patch failed" in out.stderr
    assert "ran" not in out.stdout


class _FakeTranscriber(stt.STT):
    def __init__(self):
        super().__init__(
            capabilities=stt.STTCapabilities(streaming=False, interim_results=False)
        )
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def _recognize_impl(self, buffer, *, language, conn_options):
        self.started.set()
        await self.release.wait()
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(language="en", text="my order is late")],
        )


class _FakeVADStream:
    def __init__(self, events):
        self._events = asyncio.Queue()
        for event in events:
            self._events.put_nowait(event)

    def push_frame(self, frame):
        pass

    def flush(self):
        pass

    def end_input(self):
        self._events.put_nowait(None)

    async def aclose(self):
        pass

    def __aiter__(self):
        return self

    async def __anext__(self):
        event = await self._events.get()
        if event is None:
            raise StopAsyncIteration
        return event


class _FakeVAD:
    def __init__(self, events):
        self._events = events

    def stream(self):
        return _FakeVADStream(self._events)


def _vad_event(kind, frames=()):
    return VADEvent(
        type=kind,
        samples_index=0,
        timestamp=0.0,
        speech_duration=0.0,
        silence_duration=0.0,
        frames=list(frames),
    )


def test_the_transcript_comes_before_end_of_speech_and_counts_as_pending():
    async def run():
        frame = rtc.AudioFrame(
            data=b"\0\0" * 160,
            sample_rate=16000,
            num_channels=1,
            samples_per_channel=160,
        )
        transcriber = _FakeTranscriber()
        adapter = components.TurnOrderedStreamAdapter(
            stt=transcriber,
            vad=_FakeVAD([
                _vad_event(VADEventType.START_OF_SPEECH),
                _vad_event(VADEventType.END_OF_SPEECH, [frame]),
            ]),
        )  # fmt: skip
        stream = adapter.stream()
        stream.end_input()
        events = []

        async def collect():
            async for event in stream:
                events.append(event)

        task = asyncio.create_task(collect())
        await asyncio.wait_for(transcriber.started.wait(), 5)
        pending_while_transcribing = adapter.pending
        transcriber.release.set()
        await asyncio.wait_for(task, 5)
        await stream.aclose()
        return events, pending_while_transcribing, adapter.pending

    events, pending_while_transcribing, pending_after = asyncio.run(run())

    assert [e.type for e in events] == [
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
    ]
    assert events[1].alternatives[0].text == "my order is late"
    assert (pending_while_transcribing, pending_after) == (1, 0)


def test_the_agent_is_busy_while_a_pipeline_or_a_transcription_runs():
    class Adapter:
        _tt_in_flight = 0
        _provider = type("P", (), {"_stt_client": type("S", (), {"pending": 0})()})()

    adapter = Adapter()
    assert not patch.agent_busy(adapter)
    adapter._provider._stt_client.pending = 1
    assert patch.agent_busy(adapter)
    adapter._provider._stt_client.pending = 0
    adapter._tt_in_flight = 1
    assert patch.agent_busy(adapter)
