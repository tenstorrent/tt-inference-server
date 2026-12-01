# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""The MAGI-2 request: text to a landscape video with its soundtrack.

One output shape, the model's trained 896×512, so the request has no size
field. The negative prompt is the reference pipeline's fixed one.
"""

from typing import Optional

from domain.generation_request import GenerationModel, GenerationRequest, Seed
from pydantic import Field, field_validator

MAGI2_WIDTH = 896
MAGI2_HEIGHT = 512
MAGI2_FPS = 12.5
# Only 1 s is measured on device; 2 s is allowed but slow.
MAGI2_DURATIONS_S = (1, 2)
MAGI2_DEFAULT_DURATION_S = 1


class Magi2Request(GenerationRequest):
    """One output shape: 896×512 (landscape), the size the model was trained
    at. The negative prompt is the reference pipeline's fixed one."""

    OUTPUT_TYPE = "video"

    prompt: str = Field(min_length=1)
    duration: int = Field(
        default=MAGI2_DEFAULT_DURATION_S,
        ge=MAGI2_DURATIONS_S[0],
        le=MAGI2_DURATIONS_S[-1],
        description=(
            f"Seconds, {MAGI2_DURATIONS_S[0]} or {MAGI2_DURATIONS_S[-1]}. The "
            f"video is {MAGI2_WIDTH}×{MAGI2_HEIGHT} at {MAGI2_FPS:g} fps, with "
            "stereo sound. Each output reports its exact `duration` and "
            "`num_frames`. A 1 s video takes 10–17 minutes."
        ),
    )
    seed: Optional[Seed] = None

    @field_validator("prompt")
    @classmethod
    def _prompt_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be empty")
        return value

    @property
    def fps(self) -> float:
        return MAGI2_FPS

    @property
    def frames(self) -> int:
        """The frame count to report when the video can't be probed."""
        return round(self.duration * MAGI2_FPS)

    def output_size(self) -> tuple[int, int]:
        return MAGI2_WIDTH, MAGI2_HEIGHT

    @classmethod
    def warmup_sizes(cls) -> list[tuple[int, int]]:
        # The pipeline warms itself up.
        return []


MAGI_2 = GenerationModel(
    id="sand-ai/magi-2-preview",
    request=Magi2Request,
    title="MAGI-2",
    summary="Submit a MAGI-2 job",
    description=(
        f"Video with sound from text, {MAGI2_WIDTH}×{MAGI2_HEIGHT} at "
        f"{MAGI2_FPS:g} fps. Runs `sand-ai/MAGI-2-preview` with 100 denoising "
        "steps."
    ),
    example={
        "prompt": (
            "A red fox trots across a snowy meadow at dawn, its breath steaming "
            "in the cold air, birds calling in the distance."
        ),
        "duration": 1,
    },
)
