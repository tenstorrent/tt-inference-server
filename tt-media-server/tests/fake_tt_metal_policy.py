# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Placeholders for tt-metal's Wan, MiniMax-H3 and Ideogram 4 policy modules,
and the Ideogram 4.6 port's policy and tokenizer, so the request modules load
where tt-metal, the port or its weights aren't installed.

These are not tt-metal's values: they only have to be valid. Every check
accepts everything. No test may assert on them; tests that depend on the
model's values are marked `requires_tt_metal_policy` and skipped here.
"""

from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

WAN_POLICY = "models.tt_dit.pipelines.wan.policy"
H3_POLICY = "models.tt_dit.pipelines.minimax_h3.policy"
IDEOGRAM_POLICY = "models.tt_dit.pipelines.ideogram4.policy"
IDEOGRAM46_POLICY = "ideogram_tt.policy"
IDEOGRAM46_TOKENIZER = "ideogram_tt.tokenizer"


def _wan_policy() -> ModuleType:
    module = ModuleType(WAN_POLICY)
    module.WAN_RESOLUTIONS_480P = ((64, 32), (32, 64))
    module.WAN_RESOLUTIONS_720P = ((128, 64), (64, 128))
    module.WAN_DEFAULT_RESOLUTION = (64, 32)
    module.served_resolutions = lambda mesh_shape: (module.WAN_DEFAULT_RESOLUTION,)
    module.validate_request = lambda *, mesh_shape, width, height: None
    return module


class MiniMaxH3AdmissionError(ValueError):
    def __init__(self, errors):
        super().__init__("; ".join(message for _, message in errors))
        self.errors = errors


@dataclass(frozen=True)
class MiniMaxH3ReferenceInfo:
    name: str
    kind: str
    size: tuple[int, int] | None = None
    fps: float | None = None
    audio_channels: int | None = None
    duration_s: float | None = None


def _h3_policy() -> ModuleType:
    module = ModuleType(H3_POLICY)
    values = {
        "MINIMAX_H3_ASPECT_RATIOS": ((1, 1),),
        "MINIMAX_H3_DEFAULT_ASPECT_RATIO": (1, 1),
        "MINIMAX_H3_DURATIONS_S": (1,),
        "MINIMAX_H3_DEFAULT_DURATION_S": 1,
        "MINIMAX_H3_FPS": 1,
        "MINIMAX_H3_FRAMES_PER_CHUNK": 1,
        "MINIMAX_H3_LATENTS_PER_CHUNK": 1,
        "MINIMAX_H3_SHORT_EDGE": 64,
        "MINIMAX_H3_MAX_PIXELS": 64 * 64,
        "MINIMAX_H3_CANVAS_MULTIPLE": 64,
        "MINIMAX_H3_MIN_ASPECT_RATIO": 1.0,
        "MINIMAX_H3_MAX_ASPECT_RATIO": 1.0,
        "MINIMAX_H3_KEYFRAME_MIN_SIDE": 1,
        "MINIMAX_H3_KEYFRAME_MAX_SIDE": 64,
        "MINIMAX_H3_MAX_REFERENCE_IMAGES": 1,
        "MINIMAX_H3_MAX_REFERENCE_VIDEOS": 2,
        "MINIMAX_H3_MAX_REFERENCE_AUDIOS": 1,
        "MINIMAX_H3_MAX_REFERENCES": 4,
        "MINIMAX_H3_REFERENCE_CLIP_MIN_S": 1.0,
        "MINIMAX_H3_REFERENCE_CLIP_MAX_S": 2.0,
        "MINIMAX_H3_REFERENCE_CLIPS_MAX_S": 2.0,
        "MINIMAX_H3_AUDIO_CHANNELS": 2,
    }
    for name, value in values.items():
        setattr(module, name, value)
    module.MiniMaxH3AdmissionError = MiniMaxH3AdmissionError
    module.MiniMaxH3ReferenceInfo = MiniMaxH3ReferenceInfo
    module.get_num_frames = lambda duration_s: 1
    module.resolve_canvas_size = lambda width, height: (64, 64)
    module.admit_request = lambda **kwargs: None
    module.check_keyframe_aspect_ratio = lambda aspect_ratio, has_keyframe: None
    module.check_reference_kinds = lambda kinds: None
    module.minimax_h3_parse_aspect_ratio = lambda value: (1, 1)
    return module


def _ideogram_policy() -> ModuleType:
    module = ModuleType(IDEOGRAM_POLICY)
    module.IDEOGRAM4_SERVING_SIZES = ((64, 64), (64, 32), (32, 64), (48, 64))
    module.IDEOGRAM4_MAX_TEXT_TOKENS = 64
    module.served_resolutions = lambda mesh_shape: module.IDEOGRAM4_SERVING_SIZES
    module.validate_size = lambda *, mesh_shape, width, height: None
    module.validate_prompt = lambda prompt, count_text_tokens: None
    return module


def _ideogram46_policy() -> ModuleType:
    module = ModuleType(IDEOGRAM46_POLICY)
    values = {
        "IDEOGRAM46_OUTPUT_PIXELS_PER_SIDE": 16,
        "IDEOGRAM46_REFERENCE_TOKEN_PIXELS": 32,
        "IDEOGRAM46_MIN_IMAGE_SIDE": 32,
        "IDEOGRAM46_MAX_IMAGE_SIDE": 64,
        "IDEOGRAM46_MAX_IMAGE_PIXELS": 64 * 64,
        "IDEOGRAM46_MAX_ASPECT_RATIO": 2.0,
        "IDEOGRAM46_MAX_REFERENCE_PIXELS": 64 * 64,
        "IDEOGRAM46_MAX_REFERENCE_TOKENS": 4,
        "IDEOGRAM46_MAX_TEXT_TOKENS": 64,
    }
    for name, value in values.items():
        setattr(module, name, value)
    module.snap_reference_size = lambda size: size
    module.validate_size = lambda *, width, height: None
    module.validate_reference_sizes = lambda sizes: list(sizes)
    module.validate_prompt = lambda prompt, count_text_tokens: None
    module.validate_caption = lambda prompt, *, raise_on_issues=True: None
    module.CaptionVerifier = lambda: SimpleNamespace(
        element_key_order_text=(),
        element_key_order_obj=(),
        instruction_caption_key_order=(),
        instruction_entry_key_order=(),
    )
    module.validate_request = lambda *args, **kwargs: None
    return module


def ideogram46_tokenizer() -> ModuleType:
    """Counts the prompt's words, with no tokenizer to load."""
    module = ModuleType(IDEOGRAM46_TOKENIZER)
    module.WEIGHTS_ENV = "IDEOGRAM46_WEIGHTS"
    module.load_tokenizer = lambda weights_dir: None
    module.count_text_tokens = lambda tokenizer, prompt, *, edit=False: len(
        prompt.split()
    )
    return module


def placeholder_policies() -> dict[str, ModuleType]:
    return {
        WAN_POLICY: _wan_policy(),
        H3_POLICY: _h3_policy(),
        IDEOGRAM_POLICY: _ideogram_policy(),
        IDEOGRAM46_POLICY: _ideogram46_policy(),
        IDEOGRAM46_TOKENIZER: ideogram46_tokenizer(),
    }
