# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Point tau2-bench v2.0.0's voice runs at our servers, in-process.

tau2 has no plugin hook for a new voice agent or caller voice, so ``install``
patches the pinned release where it chooses them. It runs from
``bootstrap/sitecustomize.py`` before tau2 is imported, in the runner's tau2
process and in every benchmark worker that process spawns.

- Models: every LLM role tau2 defaults (caller, caller turn-taking, judges)
  becomes the caller or judge model, set in ``tau2.config`` before any tau2
  module copies it. ``OPENAI_BASE_URL``/``OPENAI_API_BASE`` point LiteLLM and
  the OpenAI SDK at ``llm_base_url``, so a role missed here fails there, and
  never sends the key to api.openai.com.
- Agent: the cascaded provider ("livekit") gets preset ``tt``: our ASR, agent
  LLM and TTS (components.py). Recorded component labels stay tau2's
  ("deepgram"); the runner writes the real servers and models to its summary.
- Time: by default each tick waits while the agent transcribes, thinks or
  speaks, so server latency does not reach the conversation (``real_time``).
- Caller voice: ElevenLabs synthesis becomes the TTS server cloning the
  persona's reference clip (voices.py).
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import re
import sys
import types
from copy import deepcopy
from pathlib import Path
from typing import Optional

from .settings import PRESET, Settings, litellm_model

_installed: Optional[Settings] = None

# ElevenLabs v3 audio tags ("[cough]") the caller simulator may add; a cloned
# voice would read them out.
_AUDIO_TAG = re.compile(r"\[[^\]]*\]")


def install(settings: Optional[Settings] = None) -> Settings:
    """Patch tau2 for ``settings`` (from the environment by default). Idempotent."""
    global _installed
    if _installed is not None:
        return _installed
    settings = settings or Settings.from_env()
    os.environ["OPENAI_BASE_URL"] = settings.llm_base_url
    os.environ["OPENAI_API_BASE"] = settings.llm_base_url
    _stub_pyaudio()
    configure_defaults(settings)
    register_preset(settings)
    patch_resolver()
    patch_provider(settings)
    patch_adapter(settings)
    patch_caller_voice(settings)
    patch_plugin_registration()
    _installed = settings
    return settings


def _stub_pyaudio() -> None:
    """tau2 imports PyAudio for local playback only; it needs PortAudio to build."""
    try:
        import pyaudio  # noqa: F401
    except ImportError:
        stub = types.ModuleType("pyaudio")

        def unavailable(name):
            raise ImportError("pyaudio is not installed: no local audio playback")

        stub.__getattr__ = unavailable
        sys.modules["pyaudio"] = stub


def role_defaults(settings: Settings) -> dict:
    """tau2.config defaults -> values: each LLM role on the caller or judge model."""
    caller = litellm_model(settings.caller_llm)
    judge = litellm_model(settings.judge_llm)
    deterministic = {"temperature": 0.0}
    return {
        "DEFAULT_LLM_AGENT": litellm_model(settings.agent_llm_model),
        "DEFAULT_LLM_USER": caller,
        "DEFAULT_ELICITATION_LLM_USER": caller,
        "DEFAULT_ELICITATION_LLM_ARGS_USER": dict(deterministic),
        "DEFAULT_BENCHMARK_USER_MODEL": caller,
        "DEFAULT_BENCHMARK_USER_ARGS": dict(deterministic),
        "VOICE_USER_SIMULATOR_DECISION_MODEL": caller,
        "VOICE_USER_SIMULATOR_DECISION_MODEL_ARGS": dict(deterministic),
        "DEFAULT_LLM_ENV_INTERFACE": caller,
        "DEFAULT_LLM_NL_ASSERTIONS": judge,
        "DEFAULT_LLM_NL_ASSERTIONS_ARGS": dict(deterministic),
        "DEFAULT_SEMANTIC_COMMUNICATE_MODEL": judge,
        "DEFAULT_SEMANTIC_COMMUNICATE_MODEL_ARGS": dict(deterministic),
        "DEFAULT_LLM_EVAL_USER_SIMULATOR": judge,
        "DEFAULT_AUDIO_NATIVE_PROVIDER": "livekit",
    }


def configure_defaults(settings: Settings) -> types.ModuleType:
    """Load tau2/config.py on its own, set the role defaults, register it as
    ``tau2.config``; tau2's modules then import our values."""
    if "tau2.config" in sys.modules:
        module = sys.modules["tau2.config"]
        if getattr(module, "_tt_tau2_voice", False):
            return module
        raise RuntimeError("tau2 was imported before the tau2 voice patch")
    package = importlib.util.find_spec("tau2")
    if package is None or not package.submodule_search_locations:
        raise RuntimeError("tau2 is not installed")
    path = Path(list(package.submodule_search_locations)[0]) / "config.py"
    spec = importlib.util.spec_from_file_location("tau2.config", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, value in role_defaults(settings).items():
        if not hasattr(module, name):
            raise RuntimeError(f"tau2.config has no {name}: not tau2-bench v2.0.0?")
        setattr(module, name, value)
    module._tt_tau2_voice = True
    sys.modules["tau2.config"] = module
    import tau2

    tau2.config = module
    return module


def register_preset(settings: Settings) -> None:
    from tau2.data_model.cascaded import (
        CASCADED_CONFIGS,
        CascadedConfig,
        DeepgramSTTConfig,
        DeepgramTTSConfig,
        OpenAILLMConfig,
    )

    CASCADED_CONFIGS[PRESET] = CascadedConfig(
        stt=DeepgramSTTConfig(model=settings.asr_model, language=settings.asr_language),
        llm=OpenAILLMConfig(model=settings.agent_llm_model, temperature=0.0),
        tts=DeepgramTTSConfig(
            model="silent" if settings.agent_voice == "silent" else settings.tts_model
        ),
    )


def patch_resolver() -> None:
    """The ``tt`` preset is used as registered: tau2's resolver would require
    Deepgram nova-3 and ElevenLabs models for any language-resolved run."""
    from tau2.data_model import benchmark, cascaded

    stock = cascaded.resolve_cascaded_config
    if getattr(stock, "_tt_tau2_voice", False):
        return

    def resolve(*, config, preset_name, language):
        if preset_name == PRESET:
            return (config or cascaded.CASCADED_CONFIGS[PRESET]).model_copy(deep=True)
        return stock(config=config, preset_name=preset_name, language=language)

    resolve._tt_tau2_voice = True
    cascaded.resolve_cascaded_config = resolve
    benchmark.resolve_cascaded_config = resolve


def patch_provider(settings: Settings) -> None:
    from tau2.voice.audio_native.livekit.provider import CascadedVoiceProvider

    from . import components

    async def _init_stt(self) -> None:
        self._stt_client = components.make_stt(settings)

    async def _init_llm(self) -> None:
        self._llm_client = components.make_llm(settings, self.config.llm.temperature)

    async def _init_tts(self) -> None:
        self._tts_client = components.make_tts(settings, self.config.tts.sample_rate)

    CascadedVoiceProvider._init_stt = _init_stt
    CascadedVoiceProvider._init_llm = _init_llm
    CascadedVoiceProvider._init_tts = _init_tts


def agent_busy(adapter) -> bool:
    """Whether the agent is transcribing, thinking, calling tools or speaking."""
    provider = getattr(adapter, "_provider", None)
    stt_client = getattr(provider, "_stt_client", None)
    return (
        getattr(adapter, "_tt_in_flight", 0) > 0
        or getattr(stt_client, "pending", 0) > 0
    )


def patch_adapter(settings: Settings) -> None:
    from tau2.voice.audio_native.livekit.discrete_time_adapter import (
        LiveKitCascadedAdapter,
    )

    if getattr(LiveKitCascadedAdapter, "_tt_tau2_voice", False):
        return
    drain_to_queue = LiveKitCascadedAdapter._drain_to_queue
    drain_event_queue = LiveKitCascadedAdapter._drain_event_queue

    async def _drain_to_queue(self, async_gen) -> None:
        self._tt_in_flight = getattr(self, "_tt_in_flight", 0) + 1
        try:
            await drain_to_queue(self, async_gen)
        finally:
            self._tt_in_flight -= 1

    async def _drain_event_queue(self, deadline, *collected) -> None:
        await drain_event_queue(self, deadline, *collected)
        if settings.real_time:
            return
        loop = asyncio.get_running_loop()
        give_up = loop.time() + settings.hold_seconds
        while agent_busy(self) and loop.time() < give_up:
            await drain_event_queue(self, loop.time() + 0.05, *collected)
        # Events sent as the last piece of work finished.
        await drain_event_queue(self, loop.time() + 0.01, *collected)

    LiveKitCascadedAdapter._drain_to_queue = _drain_to_queue
    LiveKitCascadedAdapter._drain_event_queue = _drain_event_queue
    LiveKitCascadedAdapter._tt_tau2_voice = True


def caller_text(text: str) -> str:
    """What the cloned caller voice reads: audio tags out, pauses as ellipses."""
    text = re.sub(r"\[pause\]", "...", text, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", _AUDIO_TAG.sub(" ", text)).strip()


def patch_caller_voice(settings: Settings) -> None:
    from tau2.data_model.audio import AudioData
    from tau2.voice.synthesis import synthesize as synthesis

    from . import speech, voices

    clips: dict[str, bytes] = {}

    def tts_server(text: str, config) -> AudioData:
        audio_format = deepcopy(config.output_audio_format)
        rate = audio_format.sample_rate
        spoken = caller_text(text)
        if not spoken:
            pcm = b"\0\0" * (rate // 5)
        else:
            persona = voices.persona_for_voice_id(config.voice_id)
            if persona not in clips:
                clips[persona] = voices.clip_path(
                    settings.voices_dir, persona
                ).read_bytes()
            pcm = speech.synthesize(
                settings.tts_base_url,
                settings.tts_model,
                spoken,
                clips[persona],
                rate=rate,
                api_key=settings.tts_api_key,
            )
        return AudioData(data=pcm, format=audio_format)

    synthesis.tts_elevenlabs = tts_server


def patch_plugin_registration() -> None:
    """LiveKit plugins register on the main thread, before simulation threads."""
    from tau2.voice.audio_native import livekit

    stock = livekit.preregister_livekit_plugins

    def preregister() -> None:
        stock()
        from livekit.plugins import openai, silero  # noqa: F401

        from .components import shared_vad

        shared_vad()

    # The batch runner and the benchmark worker import it from the package
    # when they need it, so replacing the attribute reaches both.
    livekit.preregister_livekit_plugins = preregister
