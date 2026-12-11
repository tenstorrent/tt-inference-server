# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

from typing import Literal, Optional

from domain.generation_request import (
    Count,
    GenerationModel,
    GenerationRequest,
    ImageFormat,
    Seed,
)
from pydantic import Field

MingImageRatio = Literal["1:1"]
MingImageSize = Literal["2K"]

# (width, height) per size tier and ratio. The first release serves the model
# card's recommended size only: 2048x2048 (tt-metal's
# models/tt_dit/pipelines/ming_image/policy.py, MING_IMAGE_SERVING_SIZES).
MING_IMAGE_SIZES: dict[str, dict[str, tuple[int, int]]] = {
    "2K": {"1:1": (2048, 2048)},
}
# The model card's recommended run: 12 steps, guidance 1.0 (no negative prompt).
MING_IMAGE_STEPS = 12
# Longest prompt in tokens, chat template included (tt-metal's
# MING_IMAGE_MAX_TEXT_TOKENS); the runner checks it with the model's tokenizer.
MING_IMAGE_MAX_TEXT_TOKENS = 256


class MingImageRequest(GenerationRequest):
    OUTPUT_TYPE = "image"

    prompt: str = Field(
        min_length=1,
        description=(
            "What to generate, in plain words. Ming-Image renders text in the "
            "image well: quote it, e.g. a headline \"Slow Mornings\". At most "
            f"{MING_IMAGE_MAX_TEXT_TOKENS} tokens as the model reads it, with "
            "its chat template (about 230 for the prompt itself); a longer one "
            "fails the job, it is not truncated."
        ),
    )
    count: Count = 1
    aspect_ratio: MingImageRatio = Field(
        default="1:1",
        description=(
            "Output shape. Only `1:1` for now; more can be allowed later without "
            "a schema change. Each output reports its exact size."
        ),
    )
    size: MingImageSize = Field(
        default="2K",
        description=(
            "Size tier. With `aspect_ratio`, it fixes the output size:\n\n"
            "| `aspect_ratio` | `2K`      |\n"
            "| -------------- | --------- |\n"
            "| `1:1`          | 2048×2048 |"
        ),
    )
    format: ImageFormat = Field(
        default="png",
        description=(
            "Output image format. The model draws RGBA: `png` and `webp` keep "
            "the alpha channel, `jpeg` drops it."
        ),
    )
    seed: Optional[Seed] = None

    def output_size(self) -> tuple[int, int]:
        return MING_IMAGE_SIZES[self.size][self.aspect_ratio]

    @classmethod
    def warmup_sizes(cls) -> list[tuple[int, int]]:
        return [size for sizes in MING_IMAGE_SIZES.values() for size in sizes.values()]


MING_IMAGE_0_2_DESIGN = GenerationModel(
    id="inclusionai/ming-image-0.2-design",
    request=MingImageRequest,
    title="Ming-Image 0.2 Design",
    summary="Submit a Ming-Image 0.2 Design job",
    description=(
        "Text to image, 2048x2048 RGBA, at the model card's recommended "
        "settings (12 steps, guidance 1.0)."
    ),
    example={
        "prompt": (
            "A minimalist e-commerce hero image of a matte white ceramic coffee "
            "mug on a pale oak table, soft morning light from the left, the "
            "headline \"Slow Mornings\" in clean sans-serif type above the mug."
        ),
        "aspect_ratio": "1:1",
        "size": "2K",
        "format": "png",
    },
)
