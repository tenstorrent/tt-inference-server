# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""check_video_output: a Wan2.2 clip has its frames, its shape and its frame rate."""

from __future__ import annotations

import pytest

from test_module._test_common.video_output_check import (
    WAN22_FPS,
    WAN22_NUM_FRAMES,
    check_video_output,
)
from test_module._test_common.video_quality_metrics import parse_frame_rate
from tests.test_module.video_clips import moving_frames, write_clip

WAN = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
SHAPE = (64, 48)


@pytest.fixture
def wan_clip(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("imageio_ffmpeg")
    pytest.importorskip("PIL.Image")

    def write(fps=WAN22_FPS, frames=WAN22_NUM_FRAMES):
        path = tmp_path / f"{fps}_{frames}.mp4"
        return write_clip(path, moving_frames(frames, *SHAPE), fps=fps)

    return write


def check(path):
    return check_video_output(
        path, hf_model_repo=WAN, device_name="BLACKHOLE_GALAXY", shape=SHAPE
    )


def test_a_clip_with_every_frame_at_16_fps_passes(wan_clip):
    assert check(wan_clip()) is None


def test_a_clip_encoded_at_twice_the_frame_rate_fails(wan_clip):
    problem = check(wan_clip(fps=2 * WAN22_FPS))
    assert "encoded at 32 fps, expected 16" in problem
    assert "2.53 s long, expected 5.06 s" in problem


@pytest.mark.parametrize(
    ("value", "fps"),
    [("16/1", 16.0), ("30000/1001", 30000 / 1001), (25.0, 25.0), ("24", 24.0)]
    + [("0/0", None), (None, None), ("n/a", None)],
)
def test_parse_frame_rate(value, fps):
    assert parse_frame_rate(value) == (pytest.approx(fps) if fps else None)
