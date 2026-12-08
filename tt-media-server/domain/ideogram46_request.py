# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

from typing import Literal, Optional

from domain.generation_request import (
    Count,
    GenerationModel,
    GenerationRequest,
    ImageFormat,
    Media,
    Seed,
)
from ideogram_tt.policy import (
    IDEOGRAM46_MAX_TEXT_TOKENS,
    snap_reference_size,
    validate_caption,
    validate_reference_sizes,
    validate_size,
)
from pydantic import Field, field_validator, model_validator

Ideogram46Ratio = Literal["adaptive", "1:1", "16:9", "9:16", "3:2", "2:3"]
Ideogram46Size = Literal["1K", "2K"]

# (width, height) per size tier and ratio, every side a multiple of 16.
IDEOGRAM46_SIZES: dict[str, dict[str, tuple[int, int]]] = {
    "1K": {
        "1:1": (1024, 1024),
        "16:9": (1360, 768),
        "9:16": (768, 1360),
        "3:2": (1248, 832),
        "2:3": (832, 1248),
    },
    "2K": {
        "1:1": (2048, 2048),
        "16:9": (2048, 1152),
        "9:16": (1152, 2048),
        "3:2": (2048, 1360),
        "2:3": (1360, 2048),
    },
}


class Ideogram46Request(GenerationRequest):
    OUTPUT_TYPE = "image"
    MEDIA_FIELDS = ("images",)
    RUNNER_DECODES_IMAGES = True

    prompt: str = Field(
        min_length=1,
        description=(
            "What to generate: plain words, or a JSON caption in the format "
            "Ideogram 4.6 was trained on. Sent to the model as is. A JSON caption "
            "the model's caption verifier rejects is a 422. At most "
            f"{IDEOGRAM46_MAX_TEXT_TOKENS} tokens as the model reads it; a longer "
            "prompt fails the job."
        ),
    )
    images: list[Media] = Field(
        default_factory=list,
        description=(
            "Reference images to edit or draw from. Omitted = text to image. "
            "Each is resized to at most 4096×4096, and together they share the "
            "model's reference token budget; the server checks both at submit."
        ),
    )
    count: Count = 1
    aspect_ratio: Ideogram46Ratio = Field(
        default="1:1",
        description=(
            "Output shape. `adaptive` means the first reference image's size, "
            "snapped to a 32-pixel grid; it needs `images` (422 otherwise). Each "
            "output reports its exact size."
        ),
    )
    size: Ideogram46Size = Field(
        default="1K",
        description=(
            "Size tier. With `aspect_ratio`, it fixes the output size; ignored "
            "with `adaptive`:\n\n"
            "| `aspect_ratio` | `1K`      | `2K`      |\n"
            "| -------------- | --------- | --------- |\n"
            "| `1:1`          | 1024×1024 | 2048×2048 |\n"
            "| `16:9`         | 1360×768  | 2048×1152 |\n"
            "| `9:16`         | 768×1360  | 1152×2048 |\n"
            "| `3:2`          | 1248×832  | 2048×1360 |\n"
            "| `2:3`          | 832×1248  | 1360×2048 |"
        ),
    )
    format: ImageFormat = "png"
    seed: Optional[Seed] = None

    @field_validator("prompt")
    @classmethod
    def _valid_caption(cls, prompt: str) -> str:
        validate_caption(prompt)
        return prompt

    @model_validator(mode="after")
    def _adaptive_needs_images(self):
        if self.aspect_ratio == "adaptive" and not self.images:
            raise ValueError("aspect_ratio adaptive needs images")
        return self

    def output_size(self) -> tuple[int, int]:
        if self.aspect_ratio == "adaptive":
            return snap_reference_size(self._image_sizes["images"][0])
        return IDEOGRAM46_SIZES[self.size][self.aspect_ratio]

    def media_errors(self) -> list[tuple[str, int | None, str]]:
        try:
            validate_reference_sizes(self._image_sizes.get("images", []))
        except ValueError as e:
            return [("images", None, str(e))]
        width, height = self.output_size()
        try:
            validate_size(width=width, height=height)
        except ValueError as e:
            return [("aspect_ratio", None, str(e))]
        return []

    @classmethod
    def warmup_sizes(cls) -> list[tuple[int, int]]:
        return []


IDEOGRAM_4_6 = GenerationModel(
    id="ideogram-ai/ideogram-4.6",
    request=Ideogram46Request,
    title="Ideogram 4.6",
    summary="Submit an Ideogram 4.6 job",
    description="Text to image, or editing when `images` is given.",
    example={
        "prompt": 'a neon sign reading "OPEN LATE" on a brick wall at night',
        "aspect_ratio": "16:9",
        "size": "2K",
    },
)
