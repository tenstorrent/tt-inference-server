# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""The OpenVDN request: text to a video with its soundtrack.

OpenVDN (`OpenVDN/vdn-minimax-h3`) is a MiniMax-H3 fine-tune whose transformer
mixes windowed softmax attention with a linear-attention branch, distilled to
8 steps. Its request is MiniMax-H3's text-to-video one, limited to the shape
tt-metal has measured and warms up: 16:9 at 768p, 5 s (tt-metal's
`OPENVDN_SERVED_ASPECT_RATIOS` and `OPENVDN_SERVED_DURATIONS_S` in
models/tt_dit/pipelines/openvdn/pipeline_openvdn.py, which these mirror).
"""

from typing import Annotated, Literal

from domain.generation_request import GenerationModel
from domain.minimax_h3_request import (
    _MiniMaxH3Request,
    _frames_for,
    _normalized_ratio,
    _ratio_text,
    h3_canvas,
)
from pydantic import BeforeValidator, Field

OPENVDN_ASPECT_RATIOS = ((16, 9),)
OPENVDN_DURATIONS_S = (5,)

OPENVDN_RATIOS = tuple(_ratio_text(ratio) for ratio in OPENVDN_ASPECT_RATIOS)
OpenVDNRatio = Annotated[Literal[OPENVDN_RATIOS], BeforeValidator(_normalized_ratio)]


def _shapes() -> str:
    return ", ".join(
        "`{}` ({}×{})".format(_ratio_text(ratio), *h3_canvas(*ratio))
        for ratio in OPENVDN_ASPECT_RATIOS
    )


class OpenVDNRequest(_MiniMaxH3Request):
    """MiniMax-H3's text-to-video request at the shapes OpenVDN serves."""

    aspect_ratio: OpenVDNRatio = Field(
        default=OPENVDN_RATIOS[0],
        description=(
            f"Output shape: only {_shapes()} for now. Each output reports its "
            "exact size."
        ),
    )
    duration: int = Field(
        default=OPENVDN_DURATIONS_S[0],
        ge=OPENVDN_DURATIONS_S[0],
        le=OPENVDN_DURATIONS_S[-1],
        description=(
            f"Seconds: only {OPENVDN_DURATIONS_S[0]} for now. "
            f"{_frames_for(OPENVDN_DURATIONS_S[0])}. Each output reports its exact "
            "`duration` and `num_frames`."
        ),
    )


OPENVDN = GenerationModel(
    id="openvdn/vdn-minimax-h3",
    request=OpenVDNRequest,
    title="OpenVDN",
    summary="Submit an OpenVDN job",
    description=(
        "Video with sound from text. Runs the 8-step `stage-dmd-step-250` "
        "checkpoint of `OpenVDN/vdn-minimax-h3`, a MiniMax-H3 fine-tune with "
        "hybrid windowed-softmax and linear attention."
    ),
    example={
        "prompt": (
            "A red fox trots through fresh snow in a quiet pine forest at dawn, "
            "its breath visible in the cold air."
        ),
        "duration": 5,
    },
)
