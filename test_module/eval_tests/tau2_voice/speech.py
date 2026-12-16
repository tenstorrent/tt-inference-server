# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Speech from an OpenAI-compatible ``/audio/speech`` server, as 16-bit PCM.

The request is vLLM-Omni's for Qwen3-TTS Base: a voice cloned from a reference
clip by its speaker embedding (``x_vector_only_mode``), so no transcript of the
clip is needed. Shared by the caller (synchronous, tau2's synthesis thread) and
the agent (asynchronous, inside the LiveKit pipeline).
"""

from __future__ import annotations

import base64
import struct
from typing import Optional

REQUEST_TIMEOUT_S = 300.0
# Speaking rate of the silent agent voice: 150 words a minute.
WORDS_PER_SECOND = 2.5


def speech_request(model: str, text: str, reference_wav: bytes) -> dict:
    return {
        "model": model,
        "input": text,
        "task_type": "Base",
        "ref_audio": "data:audio/wav;base64,"
        + base64.b64encode(reference_wav).decode(),
        "x_vector_only_mode": True,
        "response_format": "wav",
    }


def headers(api_key: Optional[str]) -> dict:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def pcm16_from_wav(data: bytes) -> tuple[bytes, int]:
    """(mono PCM16 samples, sample rate) of a PCM16 WAV.

    Reads to the end of the body whatever the data chunk's declared size, as a
    streamed WAV declares a placeholder size.
    """
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE body")
    pos, rate, channels = 12, None, None
    while pos + 8 <= len(data):
        chunk, size = (
            data[pos : pos + 4],
            struct.unpack("<I", data[pos + 4 : pos + 8])[0],
        )
        body = pos + 8
        if chunk == b"fmt ":
            fmt, channels, rate = struct.unpack("<HHI", data[body : body + 8])
            bits = struct.unpack("<H", data[body + 14 : body + 16])[0]
            if fmt not in (1, 0xFFFE) or bits != 16:
                raise ValueError(f"not 16-bit PCM (format {fmt}, {bits} bits)")
        elif chunk == b"data":
            if rate is None:
                raise ValueError("data chunk before fmt chunk")
            samples = data[body:]
            samples = samples[: len(samples) - len(samples) % (2 * channels)]
            if channels > 1:
                samples = _first_channel(samples, channels)
            return samples, rate
        pos = body + size + (size & 1)
    raise ValueError("no data chunk")


def _first_channel(samples: bytes, channels: int) -> bytes:
    import numpy as np

    return np.frombuffer(samples, dtype="<i2")[::channels].tobytes()


def resample_pcm16(samples: bytes, rate: int, target: int) -> bytes:
    """Mono PCM16 ``samples`` at ``target`` Hz."""
    if rate == target or not samples:
        return samples
    from math import gcd

    import numpy as np
    from scipy.signal import resample_poly

    divisor = gcd(rate, target)
    audio = np.frombuffer(samples, dtype="<i2").astype(np.float32)
    out = resample_poly(audio, target // divisor, rate // divisor)
    return np.clip(np.round(out), -32768, 32767).astype("<i2").tobytes()


def silence_for(text: str, rate: int) -> bytes:
    """PCM16 silence lasting as long as ``text`` takes to say."""
    seconds = 0.3 + len(text.split()) / WORDS_PER_SECOND
    return b"\0\0" * int(seconds * rate)


def synthesize(
    base_url: str,
    model: str,
    text: str,
    reference_wav: bytes,
    *,
    rate: int,
    api_key: Optional[str] = None,
) -> bytes:
    """``text`` spoken in the clip's voice, as mono PCM16 at ``rate`` Hz."""
    import httpx

    response = httpx.post(
        base_url.rstrip("/") + "/audio/speech",
        json=speech_request(model, text, reference_wav),
        headers=headers(api_key),
        timeout=REQUEST_TIMEOUT_S,
    )
    response.raise_for_status()
    samples, server_rate = pcm16_from_wav(response.content)
    if not samples:
        raise ValueError(f"empty speech for {text[:60]!r}")
    return resample_pcm16(samples, server_rate, rate)


async def synthesize_async(
    client,
    base_url: str,
    model: str,
    text: str,
    reference_wav: bytes,
    *,
    rate: int,
    api_key: Optional[str] = None,
) -> bytes:
    """``synthesize`` with an ``httpx.AsyncClient``."""
    response = await client.post(
        base_url.rstrip("/") + "/audio/speech",
        json=speech_request(model, text, reference_wav),
        headers=headers(api_key),
        timeout=REQUEST_TIMEOUT_S,
    )
    response.raise_for_status()
    samples, server_rate = pcm16_from_wav(response.content)
    if not samples:
        raise ValueError(f"empty speech for {text[:60]!r}")
    return resample_pcm16(samples, server_rate, rate)
