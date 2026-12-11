# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Annotated, ClassVar, Literal, Optional

from domain.base_request import BaseRequest
from PIL import Image
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
)

MAX_SEED = 2**31 - 1

MediaKind = Literal["image", "video", "audio"]
# Per file, inline or fetched.
MEDIA_MAX_BYTES: dict[str, int] = {
    "image": 30_000_000,
    "video": 50_000_000,
    "audio": 15_000_000,
}
# All data URIs in one request, in characters; URLs don't count, they aren't in the body.
MAX_INLINE_MEDIA_CHARS = 64_000_000


def _media_checker(kind: MediaKind, example: str):
    data_uri = re.compile(rf"^data:{kind}/[a-z0-9.+-]+;base64,", re.IGNORECASE)

    def check(value: str) -> str:
        # An http:// URL passes here: the fetch policy refuses it with a 400.
        if value.startswith(("https://", "http://")) or data_uri.match(value):
            return value
        raise ValueError(f"must be an https:// URL or a base64 data URI ({example})")

    return AfterValidator(check)


class SchemaComponent:
    """Makes an annotated type a named schema of its own, which the fields
    using it refer to, so a field's description doesn't replace the type's."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    def __get_pydantic_core_schema__(self, source, handler):
        schema = handler(source)
        schema["ref"] = self.name
        return schema

    def __get_pydantic_json_schema__(self, schema, handler):
        json_schema = handler(schema)
        handler.resolve_ref_schema(json_schema)["description"] = self.description
        return json_schema


Media = Annotated[
    str,
    _media_checker("image", "data:image/png;base64,..."),
    SchemaComponent(
        "Media",
        "An `https://` URL, which the server fetches, or a data URI "
        "(`data:image/png;base64,…`). Inline images must be data URIs: bare "
        "base64 without the `data:` prefix is rejected with 422.\n\n"
        "PNG, JPEG or WebP, at most 30 MB per image. All data URIs in one "
        "request together may hold at most 64,000,000 characters (about 48 MB); "
        "send larger inputs by URL. URLs are fetched when the "
        "job is submitted, so a URL only has to stay valid until then (a "
        "presigned URL is fine). Which hosts may be fetched is set per "
        "deployment: an allowlist of domains, or any public host; private, "
        "loopback and cloud-metadata addresses never are, including after a "
        "redirect. Submission fails with 400 if a URL is not allowed, 413 if an "
        "image is too large, and 422 if a URL can't be fetched (expired, network "
        "error, timeout) or doesn't hold a supported image.",
    ),
]
VideoMedia = Annotated[
    str,
    _media_checker("video", "data:video/mp4;base64,..."),
    SchemaComponent(
        "VideoMedia",
        "A video clip: an `https://` URL or a data URI "
        "(`data:video/mp4;base64,…`), fetched and checked as for `Media`.\n\n"
        "MP4 or MOV, H.264 or H.265 video, optionally with an AAC or MP3 audio "
        "track; at most 50 MB. Each model states the durations it accepts.",
    ),
]
AudioMedia = Annotated[
    str,
    _media_checker("audio", "data:audio/wav;base64,..."),
    SchemaComponent(
        "AudioMedia",
        "An audio clip: an `https://` URL or a data URI "
        "(`data:audio/wav;base64,…`), fetched and checked as for `Media`.\n\n"
        "WAV or MP3, mono or stereo; at most 15 MB. Each model states the "
        "durations it accepts.",
    ),
]
Seed = Annotated[
    int,
    Field(ge=0, le=MAX_SEED),
    SchemaComponent(
        "Seed", "Omitted = random. Each output reports the seed it was made with."
    ),
]
ImageFormat = Annotated[
    Literal["png", "jpeg", "webp"],
    SchemaComponent("ImageFormat", "Output image format."),
]
Count = Annotated[
    int,
    Field(
        ge=1,
        le=1,
        description=(
            "Number of images. Only 1 for now; kept so more can be allowed later "
            "without a schema change."
        ),
    ),
]


def closest_ratio(width: int, height: int, ratios) -> str:
    """The ratio in ``ratios`` ("W:H" strings) closest to ``width`` x
    ``height`` by factor. The distances are exact, so a tie, such as 4:3
    between 16:9 and 1:1, goes to the earlier ratio in ``ratios``."""
    target = Fraction(width, height)

    def distance(ratio: str) -> Fraction:
        value = Fraction(*map(int, ratio.split(":")))
        return max(value / target, target / value)

    return min(ratios, key=distance)


# The request of one model's submit endpoint. The service fills in the private
# attributes before queueing it; the model's runner then consumes it directly.
class GenerationRequest(BaseRequest):
    model_config = ConfigDict(extra="forbid")

    OUTPUT_TYPE: ClassVar[Literal["image", "video"]]
    # Fields holding media, alone or in a list.
    MEDIA_FIELDS: ClassVar[tuple[str, ...]] = ()
    # The kind of each media field that does not hold images.
    MEDIA_KINDS: ClassVar[dict[str, MediaKind]] = {}
    # Whether the runner decodes the input images from their files. The
    # request then carries files rather than pixels to the device worker and
    # to the other ranks of a multi-host mesh: a decoded image can be a
    # hundred times its file.
    RUNNER_DECODES_IMAGES: ClassVar[bool] = False
    # The prompt enhancer that turns the request's plain prompt into the
    # model's prompt, by name (utils.prompt_enhancer); None for none.
    PROMPT_ENHANCER: ClassVar[Optional[str]] = None

    _images: dict[str, list[Image.Image]] = PrivateAttr(default_factory=dict)
    # (width, height) of each input image, after EXIF orientation.
    _image_sizes: dict[str, list[tuple[int, int]]] = PrivateAttr(default_factory=dict)
    # The input files, and the metadata probed from videos and audio clips.
    _files: dict[str, list[bytes]] = PrivateAttr(default_factory=dict)
    _probes: dict[str, list[object]] = PrivateAttr(default_factory=dict)
    _width: int = PrivateAttr(default=0)
    _height: int = PrivateAttr(default=0)
    _seed: int = PrivateAttr(default=0)
    _prompt: str = PrivateAttr(default="")
    # JPEG quality of the outputs; None: the server's default. Set by the
    # synchronous image routes from the image API's `image_quality`.
    _image_quality: Optional[int] = PrivateAttr(default=None)
    # Shared with the device worker: a set cancel event keeps a worker from
    # claiming the request, and the assignment tells the job manager whether
    # one already has.
    _cancel_event: object = PrivateAttr(default=None)
    _worker_assignment: object = PrivateAttr(default=None)

    def media(self) -> dict[str, list[str]]:
        media = {}
        for name in self.MEDIA_FIELDS:
            value = getattr(self, name)
            if value is not None:
                media[name] = value if isinstance(value, list) else [value]
        return media

    def inline_media_chars(self) -> int:
        """Characters of media sent inline, as data URIs."""
        return sum(
            len(value)
            for values in self.media().values()
            for value in values
            if not value.startswith(("https://", "http://"))
        )

    @classmethod
    def media_kind(cls, name: str) -> MediaKind:
        return cls.MEDIA_KINDS.get(name, "image")

    def uses_soundtrack(self, name: str, index: int) -> bool:
        """Whether the model takes the audio track of the ``index``-th clip of
        ``name``; when it does not, the track's format is not checked."""
        return True

    def media_errors(self) -> list[tuple[str, int | None, str]]:
        """(field, index, message) for each loaded input the model cannot
        take, from what the schema cannot see: image sizes, clip lengths. An
        index of None reports against the field as a whole."""
        return []

    def output_size(self) -> tuple[int, int]:
        """(width, height) of the outputs, from the fields and the decoded input
        images."""
        raise NotImplementedError

    @classmethod
    def warmup_sizes(cls) -> list[tuple[int, int]]:
        """Every (width, height) a request can produce, as far as they can be
        listed, so the runner can compile and trace them before serving."""
        raise NotImplementedError

    def needs_prompt_enhancement(self) -> bool:
        """Whether the model's prompt comes from the prompt enhancer rather
        than ``model_prompt``."""
        return False

    def model_prompt(self) -> str:
        """The prompt as the model gets it."""
        return getattr(self, "prompt")


# Inputs for the example requests: a sailboat at dawn, 256×256, inline; and
# public files, which a deployment fetches only if it allows public hosts.
EXAMPLE_PNG = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAQAAAAEABAMAAACuXLVVAAAAFVBMVEX0smbw"
    "jFr61oz/7KooTm4cOFQeHiinjRUIAAAB7klEQVR42u2d222DQBBF90EBSyqIqGDTQ8pOC2khogOoAPIR"
    "RVEk46xmZ3dMOPfLNmZ9dOeFANt+dLYKDgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AIQQQgghhBBCCCGEEEIIIYQQQsbyVXvH7Jxz71YAXx9fieAn0W6v7s359PN8EQMM4j1/fWN63FfhMkEp"
    "duJQigHSPUN6AOS/iFoDRKV6UryFI3UE8Ldi4DsCpFsxkFkQ5CWoY0HQjHbqBOAP6kBkQU0VZI3aCar1"
    "lroA+MNeJIlBVSPKRiE4bsd9AJJqO66bBdnCAa87Es9+R2W2BogGAOmuBelqOVAfg2oHsjWAuQPR3IFs"
    "DRCvngO1MVAAiJ0B1oqtjXIgWydhNK+C3BVgF29s50BNDIZJg+Bl/n70dMVOWLeKkgPP1gDBGsB+HItj"
    "ID5b/vFgDpwXoCQEU+GL29zIgdJ1Z5EDBRcaSs86jK1yoHDG7u2SsOxAbz1pFRRd8Ss57bAt53QgqBXY"
    "3BJgU3nLqWfB3CoCpQBbqwicZxzPjSLwAJ1Q55fbd/EyxceEi3EO/ONjwuXqDgAAAAAADPyPCTnANAQA"
    "AADohExDcoBpCAAAANAJmYbkANMQAAAAoBMyDckBpiEAAABweYBPtZUsv0RpNtoAAAAASUVORK5CYII="
)
EXAMPLE_IMAGE_URL = (
    "https://interactive-examples.mdn.mozilla.net/media/examples/plumeria.jpg"
)
EXAMPLE_VIDEO_URL = (
    "https://interactive-examples.mdn.mozilla.net/media/cc0-videos/flower.mp4"
)
EXAMPLE_AUDIO_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/c/ce/"
    "Carolina_Wren_%28Thryothorus_ludovicianus%29_-_New_Jersey_2023-02-23.mp3"
)


class ImageApiError(ValueError):
    """Raised by an ``ImageApi.to_request`` for a request the model can't
    serve; a 422 on the image API's ``field``."""

    def __init__(self, field: str, message: str):
        super().__init__(message)
        self.field = field


class ImageApiFields(BaseModel):
    """For the bodies of a generation model's synchronous image routes, over
    the image API's own requests (``BaseImageRequest`` and its subclasses):
    one image per request, as ``count`` is on /v1/generations."""

    @field_validator("number_of_images", check_fields=False)
    @classmethod
    def _one_image(cls, value):
        if value not in (None, 1):
            raise ValueError("1 image per request; send one request per image")
        return value


def served_size(
    width: int, height: int, sizes: Mapping[str, Mapping[str, tuple[int, int]]]
) -> tuple[str, str]:
    """(size tier, aspect ratio) of ``sizes`` (tier -> ratio -> (width,
    height)) whose output is exactly ``width`` x ``height``; ImageApiError on
    `width` listing the served sizes when none is."""
    for tier, ratios in sizes.items():
        for ratio, shape in ratios.items():
            if tuple(shape) == (width, height):
                return tier, ratio
    served = ", ".join(
        f"{w}x{h}" for ratios in sizes.values() for w, h in ratios.values()
    )
    raise ImageApiError(
        "width", f"{width}x{height} is not served; this model serves {served}"
    )


def image_api_media(image: str) -> str:
    """The image API's `image` as a ``Media``: a URL as it is; bare base64 or a
    data URL, as ImageManager.base64_to_pil_image takes them, as a data URL
    with its padding restored. The decoder reads the format from the bytes."""
    if image.startswith(("https://", "http://")):
        return image
    prefix, _, data = image.rpartition(",")
    return (prefix or "data:image/png;base64") + "," + data + "=" * (-len(data) % 4)


def _no_mask(value):
    # Console sends an empty mask when it has none.
    if value:
        raise ValueError(
            "this model does not inpaint with a mask; send the image to "
            "/v1/images/image-to-image without one"
        )
    return value


class NoMaskFields(BaseModel):
    """For an /image-to-image or /edits body of a model that does not
    inpaint: a mask is a 422 rather than dropped unread. An empty or null
    mask is no mask."""

    mask: Optional[str] = None

    _no_mask = field_validator("mask")(_no_mask)


@dataclass(frozen=True)
class ImageApi:
    """How a generation model serves the synchronous image API: POST
    /v1/images/generations, /image-to-image and /edits, which wait for the
    image and return it inline, for clients that can't poll a job. Each
    request becomes one ordinary job of the model's request
    (open_ai_api/image.py)."""

    # The model's request for a route's body: raises ImageApiError, or the
    # request's own ValidationError, for what the model can't make.
    to_request: Callable[[BaseModel], "GenerationRequest"]
    # Each route's body; None leaves the route unserved (404).
    generations: Optional[type[BaseModel]] = None
    image_to_image: Optional[type[BaseModel]] = None
    edits: Optional[type[BaseModel]] = None
    # What GET /v1/models lists as the model's schema, for clients that find
    # the model's image features there; None lists the request's.
    schema: Optional[type[BaseModel]] = None
    # The body's field each request field is made from, for the errors of the
    # request and of its submit, e.g. {"images": "image"}; "" names the field
    # for an error of the request as a whole.
    error_fields: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class GenerationModel:
    """What a deployment serves: the model, the request it takes, and its
    submit route's docs. Deployments that differ only in sampling take the same
    request."""

    # The `{org}/{model}` of the submit path, the upstream model's lowercase
    # Hugging Face ID.
    id: str
    request: type[GenerationRequest]
    # The submit route's tag, summary and description, and an example request.
    title: str
    summary: str
    example: dict
    description: Optional[str] = None
    # The synchronous image routes, for an image model that serves them.
    image_api: Optional[ImageApi] = None
