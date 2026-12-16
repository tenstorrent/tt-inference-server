# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Reference clips the TTS server clones for the caller and the agent.

Qwen3-TTS Base speaks only in a voice cloned from a clip. Each tau2 voice
persona gets its own LibriTTS-R test.clean speaker (CC-BY-4.0) of the persona's
gender, the agent another; pitch confirmed each speaker's gender (median F0
104-140 Hz for the men, 166-222 Hz for the women). Cloning carries a speaker's
timbre, not the persona's accent.

``extract`` writes the clips once, at venv setup, so runs never download the
460 MB shard they come from.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Optional

LIBRITTS_R = "blabble-io/libritts_r"
LIBRITTS_R_REVISION = "0d1718db351207d5a493135a62d5ed8cc4733830"
LIBRITTS_R_SHARD = "data/test.clean/test.clean-00000-of-00003.parquet"

AGENT = "agent"
# tau2 persona name (tau2.data_model.voice_personas) or AGENT -> utterance id.
VOICES = {
    "matt_delaney": "1188_133604_000004_000005",  # man
    "arjun_roy": "7127_75946_000002_000001",  # man
    "mamadou_diallo": "8224_274384_000000_000001",  # man
    "lisa_brenner": "4992_41797_000018_000000",  # woman
    "mildred_kaplan": "121_121726_000025_000001",  # woman
    "wei_lin": "5142_33396_000039_000001",  # woman
    "priya_patil": "4507_16021_000021_000002",  # woman
    AGENT: "237_134493_000002_000003",  # woman
}
# A voice id no persona has (a TAU2_VOICE_ID_* override) speaks as tau2's default.
DEFAULT_PERSONA = "matt_delaney"
MANIFEST = "voices.json"


def clip_path(voices_dir: Path, role: str) -> Path:
    return Path(voices_dir) / f"{role}.wav"


def extract(voices_dir: Path) -> Path:
    """Write every clip in ``VOICES`` as ``<role>.wav`` and a manifest; returns it."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    voices_dir = Path(voices_dir)
    voices_dir.mkdir(parents=True, exist_ok=True)
    shard = hf_hub_download(
        LIBRITTS_R,
        LIBRITTS_R_SHARD,
        repo_type="dataset",
        revision=LIBRITTS_R_REVISION,
    )
    wanted = {utterance: role for role, utterance in VOICES.items()}
    found = {}
    table = pq.read_table(shard, columns=["id", "audio", "text_normalized"])
    for row in table.to_pylist():
        role = wanted.get(row["id"])
        if role is None:
            continue
        clip_path(voices_dir, role).write_bytes(_as_wav(row["audio"]["bytes"]))
        found[role] = {"utterance": row["id"], "text": row["text_normalized"]}
    missing = sorted(set(VOICES) - set(found))
    if missing:
        raise RuntimeError(f"{LIBRITTS_R_SHARD} has no clip for {missing}")
    manifest = voices_dir / MANIFEST
    manifest.write_text(
        json.dumps(
            {
                "source": f"{LIBRITTS_R}@{LIBRITTS_R_REVISION}/{LIBRITTS_R_SHARD}",
                "license": "CC-BY-4.0",
                "voices": found,
            },
            indent=1,
        )
    )
    return manifest


def ensure(voices_dir: Path) -> Path:
    """``extract`` unless ``voices_dir`` already holds every clip in ``VOICES``."""
    manifest = Path(voices_dir) / MANIFEST
    if manifest.is_file():
        have = json.loads(manifest.read_text()).get("voices", {})
        if {role: v.get("utterance") for role, v in have.items()} == VOICES and all(
            clip_path(voices_dir, role).is_file() for role in VOICES
        ):
            return manifest
    return extract(voices_dir)


def _as_wav(audio: bytes) -> bytes:
    """``audio`` (any format soundfile reads) as 16-bit mono WAV."""
    import soundfile as sf

    samples, rate = sf.read(io.BytesIO(audio), dtype="int16")
    if samples.ndim > 1:
        samples = samples[:, 0]
    out = io.BytesIO()
    sf.write(out, samples, rate, format="WAV", subtype="PCM_16")
    return out.getvalue()


def persona_for_voice_id(voice_id: Optional[str]) -> str:
    """The tau2 persona whose ElevenLabs voice is ``voice_id``, else the default."""
    from tau2.data_model.voice_personas import ALL_PERSONAS

    for name, persona in ALL_PERSONAS.items():
        if persona.elevenlabs_voice_id == voice_id and name in VOICES:
            return name
    return DEFAULT_PERSONA


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract the reference clips.")
    parser.add_argument("dest", type=Path)
    print(ensure(parser.parse_args().dest))
