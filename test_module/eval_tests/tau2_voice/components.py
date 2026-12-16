# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""LiveKit STT, LLM and TTS for tau2's cascaded agent, on OpenAI-compatible servers.

Pinned to livekit-agents 1.5.1, which tau2-bench v2.0.0 locks.

- STT: LiveKit's OpenAI STT posts each utterance to ``/audio/transcriptions``
  on the ASR server under test; Silero VAD cuts utterances. Unlike LiveKit's
  StreamAdapter, the transcript is emitted before end of speech, the order
  Deepgram uses and tau2's turn-taking expects; otherwise tau2 waits 2 s of
  wall-clock time before answering.
- LLM: LiveKit's OpenAI LLM at the agent LLM's base URL.
- TTS: Qwen3-TTS on vLLM-Omni, cloning the agent's reference clip, or timed
  silence when only the length of the agent's speech matters.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Optional

from livekit.agents import APIConnectOptions, stt, tts, utils
from livekit.agents.stt.stream_adapter import StreamAdapter, StreamAdapterWrapper
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN
from livekit.agents.vad import VADEventType

from . import speech
from .settings import Settings

_vad = None
_vad_lock = threading.Lock()


def shared_vad():
    """One Silero VAD per process; each stream keeps its own state."""
    global _vad
    with _vad_lock:
        if _vad is None:
            from livekit.plugins import silero

            _vad = silero.VAD.load()
        return _vad


class TurnOrderedStreamAdapter(StreamAdapter):
    """StreamAdapter that emits FINAL_TRANSCRIPT before END_OF_SPEECH and
    counts the transcriptions in flight (``pending``)."""

    def __init__(self, *, stt: stt.STT, vad) -> None:
        super().__init__(stt=stt, vad=vad)
        self.pending = 0

    def stream(self, *, language=NOT_GIVEN, conn_options=DEFAULT_API_CONNECT_OPTIONS):
        return _TurnOrderedWrapper(
            self,
            vad=self._vad,
            wrapped_stt=self._stt,
            language=language,
            conn_options=conn_options,
        )


class _TurnOrderedWrapper(StreamAdapterWrapper):
    async def _run(self) -> None:
        vad_stream = self._vad.stream()
        adapter: TurnOrderedStreamAdapter = self._stt

        async def forward_input() -> None:
            async for frame in self._input_ch:
                if isinstance(frame, self._FlushSentinel):
                    vad_stream.flush()
                    continue
                vad_stream.push_frame(frame)
            vad_stream.end_input()

        async def recognize() -> None:
            async for event in vad_stream:
                if event.type == VADEventType.START_OF_SPEECH:
                    self._event_ch.send_nowait(
                        stt.SpeechEvent(stt.SpeechEventType.START_OF_SPEECH)
                    )
                elif event.type == VADEventType.END_OF_SPEECH:
                    adapter.pending += 1
                    try:
                        result = await self._wrapped_stt.recognize(
                            buffer=utils.merge_frames(event.frames),
                            language=self._language,
                            conn_options=self._wrapped_stt_conn_options,
                        )
                        if result.alternatives and result.alternatives[0].text:
                            self._event_ch.send_nowait(
                                stt.SpeechEvent(
                                    type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                                    alternatives=[result.alternatives[0]],
                                )
                            )
                        self._event_ch.send_nowait(
                            stt.SpeechEvent(stt.SpeechEventType.END_OF_SPEECH)
                        )
                    finally:
                        adapter.pending -= 1

        tasks = [
            asyncio.create_task(forward_input(), name="forward_input"),
            asyncio.create_task(recognize(), name="recognize"),
        ]
        try:
            await asyncio.gather(*tasks)
        finally:
            await utils.aio.cancel_and_wait(*tasks)
            await vad_stream.aclose()


def make_stt(settings: Settings) -> TurnOrderedStreamAdapter:
    from livekit.plugins import openai

    transcriber = openai.STT(
        model=settings.asr_model,
        language=settings.asr_language,
        base_url=settings.asr_base_url,
        api_key=settings.asr_api_key or "none",
    )
    return TurnOrderedStreamAdapter(stt=transcriber, vad=shared_vad())


def make_llm(settings: Settings, temperature: Optional[float] = 0.0):
    from livekit.plugins import openai

    kwargs = {
        "model": settings.agent_llm_model,
        "base_url": settings.agent_llm_base_url,
        "api_key": settings.agent_llm_api_key or "none",
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if settings.agent_llm_extra_body:
        kwargs["extra_body"] = settings.agent_llm_extra_body
    return openai.LLM(**kwargs)


class SpeechServerTTS(tts.TTS):
    """The agent's voice: a clip cloned by an OpenAI-compatible speech server."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        reference_wav: bytes,
        sample_rate: int,
        api_key: Optional[str] = None,
    ) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=sample_rate,
            num_channels=1,
        )
        self._base_url = base_url
        self._model_name = model
        self._reference_wav = reference_wav
        self._api_key = api_key
        self._client = None

    @property
    def model(self) -> str:
        return self._model_name

    @property
    def provider(self) -> str:
        return "openai-compatible"

    async def speak(self, text: str) -> bytes:
        import httpx

        if self._client is None:
            self._client = httpx.AsyncClient()
        return await speech.synthesize_async(
            self._client,
            self._base_url,
            self._model_name,
            text,
            self._reference_wav,
            rate=self.sample_rate,
            api_key=self._api_key,
        )

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ):
        return _PcmChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class SilentTTS(tts.TTS):
    """The agent's voice as timed silence: the caller reads the agent's words,
    so only how long the agent speaks matters."""

    def __init__(self, *, sample_rate: int) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=sample_rate,
            num_channels=1,
        )

    @property
    def model(self) -> str:
        return "silent"

    @property
    def provider(self) -> str:
        return "silent"

    async def speak(self, text: str) -> bytes:
        return speech.silence_for(text, self.sample_rate)

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ):
        return _PcmChunkedStream(tts=self, input_text=text, conn_options=conn_options)


class _PcmChunkedStream(tts.ChunkedStream):
    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        pcm = await self._tts.speak(self.input_text)
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=self._tts.sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
        )
        output_emitter.push(pcm)
        output_emitter.flush()


def make_tts(settings: Settings, sample_rate: int) -> tts.TTS:
    if settings.agent_voice == "silent":
        return SilentTTS(sample_rate=sample_rate)
    from .voices import AGENT, clip_path

    return SpeechServerTTS(
        base_url=settings.tts_base_url,
        model=settings.tts_model,
        reference_wav=clip_path(settings.voices_dir, AGENT).read_bytes(),
        sample_rate=sample_rate,
        api_key=settings.tts_api_key,
    )
