# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

import base64
import functools
import io
import json
import os
from typing import Any, Literal, Optional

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
    CaptionVerifier,
    snap_reference_size,
    validate_caption,
    validate_prompt,
    validate_reference_sizes,
    validate_size,
)
from ideogram_tt.tokenizer import WEIGHTS_ENV, count_text_tokens, load_tokenizer
from PIL import Image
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

_CAPTION_KEYS = CaptionVerifier()


def _data_uri(data: bytes) -> str:
    with Image.open(io.BytesIO(data)) as image:
        mime = image.get_format_mimetype()
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


_load_tokenizer = functools.cache(load_tokenizer)


def _tokenizer():
    weights_dir = os.environ.get(WEIGHTS_ENV)
    if not weights_dir:
        raise RuntimeError(
            f"Ideogram 4.6 counts prompt tokens with the tokenizer of its "
            f"weights; set {WEIGHTS_ENV} to the weights folder"
        )
    return _load_tokenizer(weights_dir)


def _model_caption(caption: dict) -> dict:
    """The enhancer's caption in the form the model was trained on, as the
    reference magic prompt writes it: an edit caption is its
    `instruction_caption` alone; a text-to-image caption loses `aspect_ratio`
    and the elements' `bbox`. Keys follow the caption verifier's order."""
    if "instruction_caption" in caption:
        instruction = caption["instruction_caption"]
        if not isinstance(instruction, dict):
            raise ValueError("the prompt enhancer returned no instruction_caption")
        ordered = {}
        for key in _CAPTION_KEYS.instruction_caption_key_order:
            if key not in instruction:
                continue
            value = instruction[key]
            if isinstance(value, list):
                value = [
                    {
                        k: entry[k]
                        for k in _CAPTION_KEYS.instruction_entry_key_order
                        if k in entry
                    }
                    if isinstance(entry, dict)
                    else entry
                    for entry in value
                ]
            ordered[key] = value
        return {"instruction_caption": ordered}
    caption = {k: v for k, v in caption.items() if k != "aspect_ratio"}
    composition = caption.get("compositional_deconstruction")
    elements = composition.get("elements") if isinstance(composition, dict) else None
    if isinstance(elements, list):
        known = [
            *_CAPTION_KEYS.element_key_order_text,
            *_CAPTION_KEYS.element_key_order_obj,
        ]
        caption["compositional_deconstruction"] = {
            **composition,
            "elements": [
                {
                    k: element[k]
                    for k in [*known, *element]
                    if k in element and k != "bbox"
                }
                if isinstance(element, dict)
                else element
                for element in elements
            ],
        }
    return caption


class Ideogram46Request(GenerationRequest):
    OUTPUT_TYPE = "image"
    MEDIA_FIELDS = ("images",)
    RUNNER_DECODES_IMAGES = True
    PROMPT_ENHANCER = "magic-prompt"
    ENHANCER_OFF_HINT = "send magic_prompt auto or off"

    prompt: str = Field(
        min_length=1,
        description=(
            "What to generate: plain words, or a JSON caption in the format "
            "Ideogram 4.6 was trained on. A JSON caption is sent to the model as "
            "is, and one the model's caption verifier rejects is a 422; plain "
            "words may be rewritten first, see `magic_prompt`. At most "
            f"{IDEOGRAM46_MAX_TEXT_TOKENS} tokens as the model reads it; a longer "
            "prompt is a 422."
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
    magic_prompt: Literal["auto", "on", "off"] = Field(
        default="auto",
        description=(
            "Rewrite `prompt` with a prompt enhancer (an LLM) before generating, "
            "adding detail on composition, style, lighting and any text, for the "
            "output's aspect ratio. The enhancer is also shown the reference "
            "`images`. `on` always rewrites, and a deployment that doesn't run "
            "the prompt enhancer answers it with 422. `off` sends `prompt` to the "
            "model as written. `auto` rewrites when the deployment runs the "
            "enhancer and `prompt` is not a JSON caption, and sends it as written "
            "otherwise. The rewritten prompt is held to the "
            f"same {IDEOGRAM46_MAX_TEXT_TOKENS}-token limit; one over it fails the "
            "job with `prompt_enhancement_error`. Each output reports the prompt "
            "the model got as its `prompt`. The enhancer isn't seeded, so to "
            "reproduce an output, send its reported `prompt` with `magic_prompt` "
            "`off`."
        ),
    )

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
        try:
            self._check_prompt_length(self.prompt)
        except ValueError as e:
            return [("prompt", None, str(e))]
        return []

    def _check_prompt_length(self, prompt: str) -> None:
        tokenizer = _tokenizer()
        edit = bool(self.images)
        validate_prompt(
            prompt, lambda text: count_text_tokens(tokenizer, text, edit=edit)
        )

    @classmethod
    def check_deployment(cls) -> None:
        _tokenizer()

    @classmethod
    def warmup_sizes(cls) -> list[tuple[int, int]]:
        return []

    def needs_prompt_enhancement(self) -> bool:
        return self.magic_prompt == "on"

    def wants_prompt_enhancement(self) -> bool:
        return self.magic_prompt == "on" or (
            self.magic_prompt == "auto" and not self.prompt.lstrip().startswith("{")
        )

    def enhancer_arguments(self) -> tuple[str, str, list[str]]:
        """(prompt, aspect ratio, reference images) for the prompt enhancer.

        `adaptive` stays `adaptive`: the magic-prompt service takes it from the
        first reference. Each image is sent as a data URI of the bytes the
        server fetched and checked, whether it was submitted inline or as a
        URL."""
        images = [
            _data_uri(self._files["images"][index]) for index in range(len(self.images))
        ]
        return self.prompt, self.aspect_ratio, images

    def prompt_from_enhancer(self, caption: Any) -> str:
        if isinstance(caption, str) and caption.lstrip().startswith("{"):
            try:
                parsed = json.loads(caption)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                caption = parsed
        if isinstance(caption, dict):
            caption = json.dumps(
                _model_caption(caption), ensure_ascii=False, separators=(",", ":")
            )
        if not isinstance(caption, str):
            raise ValueError("the prompt enhancer returned no caption")
        validate_caption(caption)
        self._check_prompt_length(caption)
        return caption


IDEOGRAM_4_6 = GenerationModel(
    id="ideogram-ai/ideogram-4.6",
    request=Ideogram46Request,
    title="Ideogram 4.6",
    summary="Submit an Ideogram 4.6 job",
    description=(
        "Text to image, or editing when `images` is given. At submit the server "
        "checks `prompt` with the caption verifier and the "
        f"{IDEOGRAM46_MAX_TEXT_TOKENS}-token limit, the reference image sizes "
        "and their shared reference budget, and that `adaptive` comes with "
        "`images`; a request that fails a check is a 422. Once a job is queued, "
        "the only step before the device that can still fail it is the prompt "
        "enhancer, with `prompt_enhancement_error`."
    ),
    example={
        "prompt": 'a neon sign reading "OPEN LATE" on a brick wall at night',
        "aspect_ratio": "16:9",
        "size": "2K",
    },
)
