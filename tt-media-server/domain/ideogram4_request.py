# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

import json
from typing import Annotated, Any, Literal, Optional, Union

from config.settings import get_settings
from domain.generation_request import (
    Count,
    GenerationModel,
    GenerationRequest,
    ImageApi,
    ImageApiError,
    ImageApiFields,
    ImageFormat,
    SchemaComponent,
    Seed,
    served_size,
)
from domain.image_generate_request import BaseImageRequest
from models.tt_dit.pipelines.ideogram4.policy import (
    IDEOGRAM4_MAX_TEXT_TOKENS,
    IDEOGRAM4_SERVING_SIZES,
    validate_size,
)
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

IdeogramRatio = Literal["1:1", "16:9", "9:16", "2:3"]
IdeogramSize = Literal["2K"]

# (width, height) per size tier and ratio: a long side of 2048, the open
# model's maximum. The initial release serves these four.
IDEOGRAM_SIZES: dict[str, dict[str, tuple[int, int]]] = {
    "2K": {
        "1:1": IDEOGRAM4_SERVING_SIZES[0],
        "16:9": IDEOGRAM4_SERVING_SIZES[1],
        "9:16": IDEOGRAM4_SERVING_SIZES[2],
        "2:3": IDEOGRAM4_SERVING_SIZES[3],
    },
}

# The open release's sampler presets: 12, 20 and 48 steps, each with its own
# guidance schedule.
IDEOGRAM_PRESETS = {
    "turbo": "V4_TURBO_12",
    "default": "V4_DEFAULT_20",
    "quality": "V4_QUALITY_48",
}

# The caption models declare their fields in the model's key order, which
# model_dump keeps whatever order the client sent.


Color = Annotated[str, Field(pattern=r"^#[0-9A-Fa-f]{6}$"), AfterValidator(str.upper)]
Bbox = Annotated[
    list[Annotated[int, Field(ge=0, le=1000)]],
    Field(min_length=4, max_length=4),
    SchemaComponent(
        "Ideogram4Bbox",
        "`[ymin, xmin, ymax, xmax]` on a 0–1000 grid, origin top left, with "
        "`ymin <= ymax` and `xmin <= xmax`.",
    ),
]
Palette = Annotated[
    list[Color],
    SchemaComponent(
        "Ideogram4Palette",
        "Dominant colors as `#RRGGBB`, either case; sent to the model in uppercase.",
    ),
]
ElementPalette = Annotated[
    list[Color],
    SchemaComponent(
        "Ideogram4ElementPalette",
        "The element's colors as `#RRGGBB`, either case; sent to the model in "
        "uppercase.",
    ),
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Ideogram4StyleDescription(_Strict):
    """Visual style. Every field is optional. The open model's prompting
    guide gives `aesthetics`, `lighting` and `medium`, with `photo` for
    photographs or `art_style` for everything else."""

    aesthetics: Optional[str] = Field(
        default=None, examples=["moody, cinematic, desaturated"]
    )
    lighting: Optional[str] = Field(
        default=None, examples=["golden hour, rim light, dramatic shadows"]
    )
    photo: Optional[str] = Field(
        default=None,
        description="Camera and lens, for photographs.",
        examples=["35mm, f/1.4, bokeh"],
    )
    medium: Optional[str] = Field(
        default=None,
        examples=[
            "photograph",
            "illustration",
            "3d_render",
            "painting",
            "graphic_design",
        ],
    )
    art_style: Optional[str] = Field(
        default=None,
        description="Art style, for anything but photographs.",
        examples=["flat vector illustration, bold outlines"],
    )
    color_palette: Optional[Palette] = None


class _Element(_Strict):
    # bbox is declared by each element type, after `type`.
    @field_validator("bbox", check_fields=False)
    @classmethod
    def _ordered_corners(cls, bbox):
        if bbox is not None and (bbox[0] > bbox[2] or bbox[1] > bbox[3]):
            raise ValueError("bbox needs ymin <= ymax and xmin <= xmax")
        return bbox


class Ideogram4ObjectElement(_Element):
    type: Literal["obj"]
    bbox: Optional[Bbox] = None
    desc: str
    color_palette: Optional[ElementPalette] = None


class Ideogram4TextElement(_Element):
    type: Literal["text"]
    bbox: Optional[Bbox] = None
    text: str = Field(description="The literal text to render.")
    desc: str
    color_palette: Optional[ElementPalette] = None


class Ideogram4CompositionalDeconstruction(_Strict):
    background: str
    elements: list[
        Annotated[
            Union[Ideogram4ObjectElement, Ideogram4TextElement],
            Field(discriminator="type"),
        ]
    ]


class Ideogram4Caption(_Strict):
    """A structured caption in the format Ideogram 4 was trained on. The server
    writes it out in the model's key order, with colors in uppercase; key
    order in the request does not matter. Each output reports it as its
    `prompt`.

    Use this to bypass the prompt enhancer, e.g. with a caption written by
    your own LLM.

    Schema: `V4JsonPrompt` of Ideogram's hosted API, with two stricter rules:
    unknown keys are rejected, and a `bbox` needs exactly four values with
    `ymin <= ymax` and `xmin <= xmax`.
    Prompting guide: `docs/prompting.md` in `ideogram-oss/ideogram4`."""

    high_level_description: str = Field(
        description="One or two sentences summing up the image."
    )
    style_description: Optional[Ideogram4StyleDescription] = None
    compositional_deconstruction: Ideogram4CompositionalDeconstruction


# The prompt enhancer's caption is checked against the hosted API's published
# schema (V4JsonPrompt, developer.ideogram.ai/openapi/ideogram-api-v1.json).
# That schema allows keys it doesn't name; they are dropped. Fields are
# declared in the model's key order, as above.

_EnhancedColor = Annotated[
    str, Field(pattern=r"^#[0-9a-fA-F]{6}$"), AfterValidator(str.upper)
]
# Validated, then excluded from the model's caption: the reference magic-prompt
# client (ideogram-oss/ideogram4) strips bboxes by default.
_EnhancedBbox = Annotated[
    Optional[list[Annotated[int, Field(ge=0, le=1000)]]],
    Field(default=None, exclude=True),
]


class _EnhancedStyle(BaseModel):
    aesthetics: Optional[str] = None
    lighting: Optional[str] = None
    photo: Optional[str] = None
    medium: Optional[str] = None
    art_style: Optional[str] = None
    color_palette: Optional[list[_EnhancedColor]] = None


class _EnhancedObject(BaseModel):
    type: Literal["obj"]
    bbox: _EnhancedBbox
    desc: str
    color_palette: Optional[list[_EnhancedColor]] = None


class _EnhancedText(BaseModel):
    type: Literal["text"]
    bbox: _EnhancedBbox
    text: str
    desc: str
    color_palette: Optional[list[_EnhancedColor]] = None


class _EnhancedComposition(BaseModel):
    background: str
    elements: list[
        Annotated[Union[_EnhancedObject, _EnhancedText], Field(discriminator="type")]
    ]


class _EnhancedCaption(BaseModel):
    high_level_description: str
    style_description: Optional[_EnhancedStyle] = None
    compositional_deconstruction: _EnhancedComposition


def serialize_caption(caption: BaseModel) -> str:
    """Compact, in the model's key order, as the reference serializes it."""
    return json.dumps(
        caption.model_dump(exclude_none=True), ensure_ascii=False, separators=(",", ":")
    )


def caption_from_enhancer(caption: Any) -> str:
    """The prompt enhancer's caption as the model gets it.

    Checks the caption against the hosted API's schema, then drops the keys
    that schema doesn't name and every element's bbox. Raises ValueError when
    the caption breaks the schema.
    """
    if not isinstance(caption, dict):
        raise ValueError("the prompt enhancer returned no caption")
    try:
        return serialize_caption(_EnhancedCaption.model_validate(caption))
    except ValidationError as e:
        # Where and what, without the caption's text.
        issues = "; ".join(
            f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()
        )
        raise ValueError(f"the prompt enhancer's caption is invalid: {issues}") from e


class Ideogram4Request(GenerationRequest):
    """Exactly one of `prompt` or `structured_prompt`."""

    model_config = ConfigDict(
        json_schema_extra={
            "oneOf": [{"required": ["prompt"]}, {"required": ["structured_prompt"]}]
        }
    )

    OUTPUT_TYPE = "image"
    PROMPT_ENHANCER = "ideogram"

    prompt: Union[Annotated[str, Field(min_length=1)], SkipJsonSchema[None]] = Field(
        default=None,
        description=(
            "What to generate, in plain words. Ideogram 4 only works from a "
            "structured caption, so the server first rewrites the prompt into one "
            "with a prompt enhancer (an LLM), adding detail on composition, style, "
            "lighting and any text, for the requested `aspect_ratio`. A deployment "
            "with the prompt enhancer off answers a `prompt` with 422. Each output "
            "reports the caption the model received as its `prompt`. The enhancer "
            "isn't seeded, so the same `prompt` and `seed` can give different "
            "images; to reproduce one, send its reported caption as "
            "`structured_prompt`. To skip the enhancer, send `structured_prompt` "
            "instead."
        ),
    )
    structured_prompt: Union[Ideogram4Caption, SkipJsonSchema[None]] = Field(
        default=None,
        description=(
            f"At most {IDEOGRAM4_MAX_TEXT_TOKENS} tokens as the model reads it, "
            "chat template included; a longer caption fails the job."
        ),
    )
    count: Count = 1
    aspect_ratio: IdeogramRatio = Field(
        default="1:1",
        description=(
            "Output shape. Only these for now; more can be allowed later without "
            "a schema change. Each output reports its exact size."
        ),
    )
    size: IdeogramSize = Field(
        default="2K",
        description=(
            "Size tier: a long side of 2048, the open model's maximum. Only `2K` "
            "for now; `1K` can be allowed later without a schema change.\n\n"
            "| `aspect_ratio` | `2K`      |\n"
            "| -------------- | --------- |\n"
            "| `1:1`          | 2048×2048 |\n"
            "| `16:9`         | 2048×1152 |\n"
            "| `9:16`         | 1152×2048 |\n"
            "| `2:3`          | 1360×2048 |"
        ),
    )
    format: ImageFormat = "png"
    seed: Optional[Seed] = None
    rendering_speed: Literal["turbo", "default", "quality"] = Field(
        default="default",
        description=(
            "Speed and quality preset: `turbo` is fastest, `quality` gives the "
            "best images, `default` is in between."
        ),
    )

    @model_validator(mode="after")
    def _one_prompt(self):
        # An explicit null counts as sent, as in the schema's oneOf.
        if (self.prompt is None) == (self.structured_prompt is None) or {
            "prompt",
            "structured_prompt",
        } <= self.model_fields_set:
            raise ValueError("exactly one of prompt and structured_prompt is required")
        return self

    def output_size(self) -> tuple[int, int]:
        return IDEOGRAM_SIZES[self.size][self.aspect_ratio]

    def media_errors(self) -> list[tuple[str, int | None, str]]:
        width, height = self.output_size()
        try:
            validate_size(
                mesh_shape=get_settings().device_mesh_shape, width=width, height=height
            )
        except ValueError as e:
            return [("size", None, str(e))]
        return []

    @classmethod
    def warmup_sizes(cls) -> list[tuple[int, int]]:
        return [size for sizes in IDEOGRAM_SIZES.values() for size in sizes.values()]

    def needs_prompt_enhancement(self) -> bool:
        return self.prompt is not None

    def enhancer_arguments(self) -> tuple[str, str]:
        """(prompt, aspect ratio "W:H") for the prompt enhancer."""
        return self.prompt, self.aspect_ratio

    def prompt_from_enhancer(self, caption: Any) -> str:
        return caption_from_enhancer(caption)

    def model_prompt(self) -> str:
        """The caption of a `structured_prompt` request. A `prompt` request's
        comes from the prompt enhancer, through ``caption_from_enhancer``."""
        if self.structured_prompt is None:
            raise ValueError("a prompt request's caption comes from the enhancer")
        return serialize_caption(self.structured_prompt)


class Ideogram4ImageRequest(ImageApiFields, BaseImageRequest):
    """Ideogram 4 on POST /v1/images/generations: text to image, waited for.
    The image API's other fields (negative prompt, guidance, LoRA) are
    ignored."""

    prompt: str = Field(
        description=(
            "Plain words, rewritten by the prompt enhancer as `prompt` is on "
            "/v1/generations; or an Ideogram 4 caption as JSON, sent to the model "
            "as `structured_prompt` is."
        )
    )
    width: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "With `height`, one of the sizes the model serves; a 422 lists them. "
            "Omitted: the square one."
        ),
    )
    height: Optional[int] = Field(default=None, ge=1)
    # Ideogram 4 has presets rather than a step count: `rendering_speed`.
    num_inference_steps: Optional[int] = None
    rendering_speed: Literal["turbo", "default", "quality"] = "default"

    # Replaces BaseImageRequest's check by name: steps are ignored.
    @field_validator("num_inference_steps")
    @classmethod
    def validate_num_inference_steps(cls, value):
        return value


def _from_image_request(body: Ideogram4ImageRequest) -> Ideogram4Request:
    fields = {
        "format": (body.image_return_format or "JPEG").lower(),
        "seed": body.seed,
        "rendering_speed": body.rendering_speed,
    }
    if body.width is not None:
        fields["size"], fields["aspect_ratio"] = served_size(
            body.width, body.height, IDEOGRAM_SIZES
        )
    if body.prompt.lstrip().startswith("{"):
        try:
            fields["structured_prompt"] = json.loads(body.prompt)
        except json.JSONDecodeError as e:
            raise ImageApiError("prompt", f"not a JSON caption: {e}") from e
    else:
        fields["prompt"] = body.prompt
    return Ideogram4Request(**fields)


IDEOGRAM_4 = GenerationModel(
    id="ideogram-ai/ideogram-4",
    request=Ideogram4Request,
    title="Ideogram 4.0",
    summary="Submit an Ideogram 4.0 text-to-image job",
    example={
        "structured_prompt": {
            "high_level_description": (
                'A neon sign reading "OPEN LATE" on a brick wall at night.'
            ),
            "style_description": {
                "aesthetics": "moody, urban, vibrant",
                "lighting": "neon glow, deep shadows",
                "medium": "graphic_design",
                "art_style": "retro neon signage",
                "color_palette": ["#FF2E88", "#1B1B2F", "#F5F5F5"],
            },
            "compositional_deconstruction": {
                "background": "A dark red brick wall, wet from rain.",
                "elements": [
                    {
                        "type": "text",
                        "bbox": [350, 150, 650, 850],
                        "text": "OPEN LATE",
                        "desc": "Glowing pink neon letters, slightly flickering.",
                    }
                ],
            },
        },
        "aspect_ratio": "2:3",
        "size": "2K",
        "rendering_speed": "quality",
    },
    image_api=ImageApi(
        to_request=_from_image_request,
        generations=Ideogram4ImageRequest,
        schema=Ideogram4ImageRequest,
        error_fields={
            "structured_prompt": "prompt",
            "size": "width",
            "aspect_ratio": "width",
            "format": "image_return_format",
        },
    ),
)
