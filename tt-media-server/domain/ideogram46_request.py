# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

import base64
import functools
import io
import json
import math
import os
import re
from typing import Annotated, Any, Literal, Optional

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
from pydantic import (
    AfterValidator,
    Field,
    WithJsonSchema,
    field_validator,
    model_validator,
)

Ideogram46Ratio = Literal["1:1", "16:9", "9:16", "3:2", "2:3"]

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
    "4K": {
        "1:1": (4096, 4096),
        "16:9": (4096, 2304),
        "9:16": (2304, 4096),
        "3:2": (4096, 2720),
        "2:3": (2720, 4096),
    },
}

_EXACT_SIZE = re.compile(r"([0-9]+)x([0-9]+)")
_MAX_ASPECT_QUOTIENT = 6


def _exact_size(size: str) -> tuple[int, int] | None:
    match = _EXACT_SIZE.fullmatch(size)
    return (int(match[1]), int(match[2])) if match else None


def _valid_size(size: str) -> str:
    exact = _exact_size(size)
    if exact is None:
        if size not in IDEOGRAM46_SIZES:
            raise ValueError("size must be 1K, 2K, 4K or an exact WxH, e.g. 1536x1024")
    else:
        validate_size(width=exact[0], height=exact[1])
    return size


Ideogram46Size = Annotated[
    str,
    AfterValidator(_valid_size),
    WithJsonSchema({"type": "string", "pattern": "^(1K|2K|4K|[0-9]+x[0-9]+)$"}),
]


def _lowest_terms_aspect(width: int, height: int) -> str:
    """`width:height` reduced by their gcd and clamped to 1:6..6:1, as the
    reference magic prompt's `lowest_terms_aspect`."""
    if width > _MAX_ASPECT_QUOTIENT * height:
        return f"{_MAX_ASPECT_QUOTIENT}:1"
    if height > _MAX_ASPECT_QUOTIENT * width:
        return f"1:{_MAX_ASPECT_QUOTIENT}"
    divisor = math.gcd(width, height)
    return f"{width // divisor}:{height // divisor}"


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
    aspect_ratio: Optional[Ideogram46Ratio] = Field(
        default=None,
        description=(
            "Output shape for the `1K`, `2K` and `4K` tiers of `size`, and for "
            "`1K` when `size` is omitted. Omitted, it is `1:1`, unless `size` is "
            "omitted too and `images` is given: then the output is the first "
            "reference image's exact size. Not allowed with an exact size (422)."
        ),
    )
    size: Optional[Ideogram46Size] = Field(
        default=None,
        description=(
            "Output size, a size tier or an exact size. `1K`, `2K` or `4K` is a size "
            "tier, shaped by `aspect_ratio`:\n\n"
            "| `aspect_ratio` | `1K`      | `2K`      | `4K`      |\n"
            "| -------------- | --------- | --------- | --------- |\n"
            "| `1:1`          | 1024×1024 | 2048×2048 | 4096×4096 |\n"
            "| `16:9`         | 1360×768  | 2048×1152 | 4096×2304 |\n"
            "| `9:16`         | 768×1360  | 1152×2048 | 2304×4096 |\n"
            "| `3:2`          | 1248×832  | 2048×1360 | 4096×2720 |\n"
            "| `2:3`          | 832×1248  | 1360×2048 | 2720×4096 |\n\n"
            "`WxH`, e.g. `1536x1024`, is exactly that size: each side a multiple "
            "of 16 and at least 256, at most 4096×4096 pixels in total and an "
            "aspect ratio within 6:1; any other size is a 422. Omitted, it is "
            "`1K`, unless `aspect_ratio` is omitted too and `images` is given: "
            "then the output is the first reference image's exact size. Each "
            "output reports its exact size."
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
    def _size_fits_aspect_ratio(self):
        if _exact_size(self.size or "") is not None and self.aspect_ratio is not None:
            raise ValueError(
                f"aspect_ratio is not allowed with size {self.size}; "
                "it shapes only the 1K, 2K and 4K tiers"
            )
        return self

    def follows_reference(self) -> bool:
        return self.size is None and self.aspect_ratio is None and bool(self.images)

    def output_size(self) -> tuple[int, int]:
        if self.follows_reference():
            return self._image_sizes["images"][0]
        exact = _exact_size(self.size or "")
        if exact is not None:
            return exact
        return IDEOGRAM46_SIZES[self.size or "1K"][self.aspect_ratio or "1:1"]

    def media_errors(self) -> list[tuple[str, int | None, str]]:
        try:
            validate_reference_sizes(self._image_sizes.get("images", []))
        except ValueError as e:
            return [("images", None, str(e))]
        if self.follows_reference():
            field = "images"
            width, height = snap_reference_size(self._image_sizes["images"][0])
        else:
            field = "size"
            width, height = self.output_size()
        try:
            validate_size(width=width, height=height)
        except ValueError as e:
            return [(field, None, str(e))]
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

        A tier sends its `aspect_ratio`, `1:1` when omitted; an exact size
        sends its ratio in lowest terms, as the reference code does; an output
        that follows the first reference sends `adaptive`: the magic-prompt
        service takes the ratio from that reference. Each image is sent as a
        data URI of the bytes the server fetched and checked, whether it was
        submitted inline or as a URL."""
        images = [
            _data_uri(self._files["images"][index]) for index in range(len(self.images))
        ]
        if self.follows_reference():
            aspect_ratio = "adaptive"
        elif (exact := _exact_size(self.size or "")) is not None:
            aspect_ratio = _lowest_terms_aspect(*exact)
        else:
            aspect_ratio = self.aspect_ratio or "1:1"
        return self.prompt, aspect_ratio, images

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
    id="ideogram-ai/ideogram-4.6-dev",
    request=Ideogram46Request,
    title="Ideogram 4.6",
    summary="Submit an Ideogram 4.6 job",
    description=(
        "Text to image, or editing when `images` is given. At submit the server "
        "checks `prompt` with the caption verifier and the "
        f"{IDEOGRAM46_MAX_TEXT_TOKENS}-token limit, the reference image sizes "
        "and their shared reference budget, and the output size; a request "
        "that fails a check is a 422. "
        "Once a job is queued, the only step before the device that can still "
        "fail it is the prompt enhancer, with `prompt_enhancement_error`."
    ),
    example={
        "prompt": 'a neon sign reading "OPEN LATE" on a brick wall at night',
        "aspect_ratio": "16:9",
        "size": "2K",
    },
)
