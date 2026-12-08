# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""The image API's requests (ImageGenerateRequest and its subclasses) as
Ideogram 4.6's synchronous /v1/images routes take them. Each is turned into an
ordinary Ideogram46Request job (open_ai_api/image.py)."""

from typing import Literal, Optional

from domain.image_edit_request import ImageEditRequest
from domain.image_generate_request import BaseImageRequest, ImageGenerateRequest
from domain.image_to_image_request import ImageToImageRequest
from pydantic import BaseModel, Field, field_validator


class _Ideogram46ImageFields(BaseModel):
    """The image API's fields as Ideogram 4.6 takes them, over
    BaseImageRequest's."""

    # One of Ideogram 4.6's output sizes (IDEOGRAM46_SIZES); checked against
    # them when the job is made. Omitted: 1024x1024, or the reference's shape
    # for an edit.
    width: Optional[int] = Field(default=None, ge=256, le=2048)
    height: Optional[int] = Field(default=None, ge=256, le=2048)
    # As on /v1/generations: `auto` (the default), `on` or `off`.
    magic_prompt: Optional[Literal["auto", "on", "off"]] = None
    # Ideogram 4.6 has no step count, guidance or negative prompt. Ignored.
    num_inference_steps: Optional[int] = None
    guidance_scale: Optional[float] = None

    # Replaces BaseImageRequest's check by name: steps are ignored.
    @field_validator("num_inference_steps")
    @classmethod
    def validate_num_inference_steps(cls, v):
        return v

    # One render per request, as on /v1/generations (count is 1).
    @field_validator("number_of_images", check_fields=False)
    @classmethod
    def _one_image(cls, v):
        if v not in (None, 1):
            raise ValueError(
                "Ideogram 4.6 makes 1 image per request; send one request per image"
            )
        return v


class Ideogram46ImageGenerateRequest(_Ideogram46ImageFields, ImageGenerateRequest):
    pass


def _no_mask(v):
    if v:
        raise ValueError(
            "Ideogram 4.6 does not inpaint with a mask; send the image to "
            "/v1/images/image-to-image without one"
        )
    return v


class Ideogram46ImageToImageRequest(_Ideogram46ImageFields, ImageToImageRequest):
    # Not in ImageToImageRequest, so it would pass unread.
    mask: Optional[str] = None

    _no_mask = field_validator("mask")(_no_mask)


class Ideogram46ImageEditRequest(_Ideogram46ImageFields, ImageEditRequest):
    _no_mask = field_validator("mask")(_no_mask)


class Ideogram46ImageRequest(_Ideogram46ImageFields, BaseImageRequest):
    """What the routes take together, as GET /v1/models lists it: with `image`
    (and `strength`, ignored) on /v1/images/image-to-image. Without
    ImageGenerateRequest's other fields, which Ideogram 4.6 ignores: Console
    offers a LoRA control for a schema with lora_path and lora_scale."""

    image: Optional[str] = None
    # Ideogram 4.6 has no strength. Console offers image to image only for a
    # schema whose strength has a numeric default: ImageToImageRequest's.
    strength: Optional[float] = Field(default=0.6, ge=0.0, le=1.0)
