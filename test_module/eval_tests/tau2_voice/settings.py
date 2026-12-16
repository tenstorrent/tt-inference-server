# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""What a patched tau2 process talks to, passed from the runner in env vars.

Standard library only: the runner builds these in the workflow's own Python,
and the tau2 process reads them back before tau2 is imported. Every base URL
is an OpenAI base URL, ending in ``/v1``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional

# Turns the patch on in a Python process that has bootstrap/ on PYTHONPATH.
ENABLE_ENV = "TT_TAU2_VOICE"

CONSOLE_BASE_URL = "https://console.tenstorrent.com/v1"
DEFAULT_AGENT_LLM = "Qwen/Qwen3-32B"
DEFAULT_CALLER_LLM = "zai-org/GLM-5.3"
DEFAULT_JUDGE_LLM = "moonshotai/Kimi-K3.1-Pro"
# The tau2 preset name the patched pipeline registers under.
PRESET = "tt"

AGENT_VOICES = ("tts", "silent")

_ENV = {
    "asr_base_url": "TT_ASR_BASE_URL",
    "asr_model": "TT_ASR_MODEL",
    "asr_api_key": "TT_ASR_API_KEY",
    "asr_language": "TT_ASR_LANGUAGE",
    "tts_base_url": "TT_TTS_BASE_URL",
    "tts_model": "TT_TTS_MODEL",
    "tts_api_key": "TT_TTS_API_KEY",
    "agent_llm_base_url": "TT_AGENT_LLM_BASE_URL",
    "agent_llm_model": "TT_AGENT_LLM_MODEL",
    "agent_llm_api_key": "TT_AGENT_LLM_API_KEY",
    "agent_llm_extra_body": "TT_AGENT_LLM_EXTRA_BODY",
    "llm_base_url": "TT_LLM_BASE_URL",
    "caller_llm": "TT_CALLER_LLM",
    "judge_llm": "TT_JUDGE_LLM",
    "voices_dir": "TT_VOICES_DIR",
    "agent_voice": "TT_AGENT_VOICE",
    "real_time": "TT_REAL_TIME",
    "hold_seconds": "TT_HOLD_SECONDS",
}
SECRET_FIELDS = frozenset({"asr_api_key", "tts_api_key", "agent_llm_api_key"})


def litellm_model(model: str) -> str:
    """``model`` as LiteLLM's OpenAI-compatible provider names it."""
    return model if model.startswith("openai/") else f"openai/{model}"


@dataclass(frozen=True)
class Settings:
    """The servers and models of one tau2 voice run.

    The agent under test is a cascade: the ASR server transcribes the caller,
    the agent LLM answers with tools, and the agent speaks with the TTS server
    (or ``agent_voice="silent"``: timed silence, as the caller reads the agent's
    text, not its audio). The caller speaks with the TTS server; the caller LLM
    and the judge are reached through LiteLLM at ``llm_base_url``.
    """

    asr_base_url: str
    asr_model: str
    tts_base_url: str
    tts_model: str
    voices_dir: Path
    asr_api_key: Optional[str] = None
    asr_language: str = "en"
    tts_api_key: Optional[str] = None
    agent_llm_base_url: str = CONSOLE_BASE_URL
    agent_llm_model: str = DEFAULT_AGENT_LLM
    agent_llm_api_key: Optional[str] = None
    agent_llm_extra_body: Optional[dict] = field(default=None, hash=False)
    llm_base_url: str = CONSOLE_BASE_URL
    caller_llm: str = DEFAULT_CALLER_LLM
    judge_llm: str = DEFAULT_JUDGE_LLM
    agent_voice: str = "tts"
    # False: the simulation waits while the agent transcribes, thinks or
    # speaks, so server latency does not reach the conversation.
    real_time: bool = False
    # The longest one tick waits for the agent before giving up the hold.
    hold_seconds: float = 300.0

    def __post_init__(self):
        if self.agent_voice not in AGENT_VOICES:
            raise ValueError(f"agent_voice must be one of {AGENT_VOICES}")

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "Settings":
        env = os.environ if env is None else env
        values = {}
        for name, var in _ENV.items():
            raw = env.get(var)
            if raw is None or raw == "":
                continue
            if name == "agent_llm_extra_body":
                values[name] = json.loads(raw)
            elif name == "real_time":
                values[name] = raw == "1"
            elif name == "hold_seconds":
                values[name] = float(raw)
            elif name == "voices_dir":
                values[name] = Path(raw)
            else:
                values[name] = raw
        missing = [
            _ENV[name]
            for name in ("asr_base_url", "asr_model", "tts_base_url", "tts_model")
            + ("voices_dir",)
            if name not in values
        ]
        if missing:
            raise ValueError(f"tau2 voice settings missing: {', '.join(missing)}")
        return cls(**values)

    def to_env(self) -> dict[str, str]:
        """The env vars ``from_env`` reads back; unset fields are left out."""
        env = {}
        for name, var in _ENV.items():
            value = getattr(self, name)
            if value is None:
                continue
            if name == "agent_llm_extra_body":
                env[var] = json.dumps(value)
            elif name == "real_time":
                env[var] = "1" if value else "0"
            else:
                env[var] = str(value)
        return env

    def manifest(self) -> dict:
        """Servers and models of the run, for the report; no keys."""
        return {
            name: str(value) if isinstance(value, Path) else value
            for name in _ENV
            if name not in SECRET_FIELDS and (value := getattr(self, name)) is not None
        }
