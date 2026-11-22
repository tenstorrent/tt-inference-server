#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""Same MiniMax-H3 requests through the Python server's submit checks (called directly, no device) and through the
C++ server (mock runner, the same MODEL_RUNNER). Prints status and message of both and marks the differences.

Needs the Python server's code and tt-metal (the policy module imports from it): set TT_PYTHON_PATH to the
tt-media-server folder and TT_METAL_HOME to tt-metal, and run it with tt-metal's Python environment. Start the C++
server first, as the same deployment (MODEL_RUNNER=tt-minimax-h3-fl2va or -ref2va, MODEL_RUNNER_TYPE=video_mock):

    ./tests/video/mock/python_parity_cases.py fl2va <port of that server>

The wording of pydantic's own messages ("Field required", "Input should be less than 81") is not copied, so a few
cases differ in wording; the statuses are the same. A status difference is a bug.
"""

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

kind, port = sys.argv[1], int(sys.argv[2])
os.environ["MODEL_RUNNER"] = f"tt-minimax-h3-{kind}"
os.environ.setdefault("MODEL", "MiniMax-H3")
os.environ.setdefault("DEVICE", "galaxy")
sys.path[:0] = [os.environ["TT_PYTHON_PATH"], os.environ["TT_METAL_HOME"]]
from fastapi import HTTPException
from pydantic import ValidationError
from open_ai_api import video as v
from domain.video_i2v_generate_request import VideoI2VGenerateRequest
from domain.video_ref2va_generate_request import VideoRef2VAGenerateRequest
from PIL import Image


def png(w, h):
    b = io.BytesIO()
    Image.new("RGB", (w, h), (200, 30, 30)).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def clip(k, sec, channels=None):
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "c.mp4" if k == "video" else "c.wav")
        src = (
            ["-f", "lavfi", "-i", f"testsrc=duration={sec}:size=64x64:rate=10"]
            if k == "video"
            else ["-f", "lavfi", "-i", f"sine=frequency=440:duration={sec}"]
        )
        out = ["-ac", str(channels)] if channels else []
        subprocess.run(["ffmpeg", "-v", "error", "-y", *src, *out, p], check=True)
        return base64.b64encode(open(p, "rb").read()).decode()


def py(route, body):
    cls = VideoI2VGenerateRequest if route == "i2v" else VideoRef2VAGenerateRequest
    try:
        req = cls(**body)
    except ValidationError as e:
        errs = e.errors(include_url=False, include_context=False)
        return 422, errs[0]["msg"].removeprefix("Value error, ")
    try:
        v._enforce_inline_media_total(req)
        v._check_reference_counts(req)
        v._check_request_media(req)
    except HTTPException as e:
        return e.status_code, str(e.detail)
    except ValueError as e:
        return 422, str(e)
    return 202, ""


def cpp(route, body):
    path = "/v1/videos/generations/" + route
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), method="POST"
    )
    req.add_header("content-type", "application/json")
    req.add_header("authorization", "Bearer test")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, ""
    except urllib.error.HTTPError as e:
        d = json.loads(e.read().decode() or "{}")
        return e.code, str(d.get("detail") or d.get("error", {}).get("message", ""))


P = {"prompt": "a stream"}
k = png(320, 256)
wide = png(1280, 720)
cases = []
if kind == "fl2va":

    def kp(*pairs):
        return {
            **P,
            "image_prompts": [{"image": i, "frame_pos": f} for i, f in pairs],
        }

    cases = [
        ("two good keyframes", "i2v", kp((k, 0), (wide, -1))),
        ("one keyframe at the end", "i2v", kp((k, -1))),
        ("three keyframes", "i2v", kp((k, 0), (k, -1), (k, 5))),
        ("frame_pos 7", "i2v", kp((k, 7))),
        ("keyframe 100x100", "i2v", kp((png(100, 100), 0))),
        ("keyframe 6000x300", "i2v", kp((png(6000, 300), 0))),
        ("not an image", "i2v", kp(("bm90IGFuIGltYWdl", 0))),
        ("duplicate frame_pos", "i2v", kp((k, 0), (k, 0))),
        ("empty image_prompts", "i2v", {**P, "image_prompts": []}),
        ("frame_pos 81", "i2v", kp((k, 81))),
        ("frame_pos -2", "i2v", kp((k, -2))),
        ("image_prompts missing", "i2v", P),
    ]
    # the served envelope (Python `admit_request`)
    one = kp((k, 0))
    cases += [
        ("aspect_ratio 16:9", "i2v", {**one, "aspect_ratio": "16:9"}),
        ("aspect_ratio 9x16", "i2v", {**one, "aspect_ratio": "9x16"}),
        ("aspect_ratio 7:5", "i2v", {**one, "aspect_ratio": "7:5"}),
        ("aspect_ratio abc", "i2v", {**one, "aspect_ratio": "abc"}),
        ("aspect_ratio 1:2:3", "i2v", {**one, "aspect_ratio": "1:2:3"}),
        (
            "aspect_ratio huge number",
            "i2v",
            {**one, "aspect_ratio": "99999999999999999999:1"},
        ),
        ("duration 5", "i2v", {**one, "duration": 5}),
        ("duration 3", "i2v", {**one, "duration": 3}),
        ("duration 16", "i2v", {**one, "duration": 16}),
        ("duration 4.5", "i2v", {**one, "duration": 4.5}),
        ("height only", "i2v", {**one, "height": 480}),
        ("canvas 480x832", "i2v", {**one, "height": 480, "width": 832}),
        ("canvas 480x833", "i2v", {**one, "height": 480, "width": 833}),
        ("canvas 1088x1024 (area cap)", "i2v", {**one, "height": 1088, "width": 1024}),
        ("canvas 128x1024 (aspect)", "i2v", {**one, "height": 128, "width": 1024}),
        ("keyframe 1600x300 (more than 4:1)", "i2v", kp((png(1600, 300), 0))),
    ]
else:
    v3, a3 = clip("video", 3), clip("audio", 3)

    def R(**groups):
        return {
            **P,
            "references": {
                g: [{"b64": b} for b in items] for g, items in groups.items()
            },
        }

    cases = [
        (
            "image + 3 s video + 3 s audio",
            "ref2va",
            R(images=[k], videos=[v3], audios=[a3]),
        ),
        ("ten images", "ref2va", R(images=[k] * 10)),
        ("13 references", "ref2va", R(images=[k] * 9, videos=[v3] * 3, audios=[a3])),
        ("four videos", "ref2va", R(images=[k], videos=[v3] * 4)),
        ("four audios", "ref2va", R(images=[k], audios=[a3] * 4)),
        ("audio only", "ref2va", R(audios=[a3])),
        ("video 1 s", "ref2va", R(videos=[clip("video", 1)])),
        ("audio 16 s", "ref2va", R(images=[k], audios=[clip("audio", 16)])),
        ("two videos of 8 s", "ref2va", R(videos=[clip("video", 8)] * 2)),
        (
            "video that is not media",
            "ref2va",
            R(images=[k], videos=["aGVsbG8gd29ybGQ="]),
        ),
        ("image that is not an image", "ref2va", R(images=["bm90IGFuIGltYWdl"])),
        ("references empty", "ref2va", {**P, "references": {}}),
        ("references missing", "ref2va", P),
        (
            "b64 and url together",
            "ref2va",
            {
                **P,
                "references": {
                    "images": [{"b64": k, "url": "https://example.com/a.png"}]
                },
            },
        ),
        ("neither b64 nor url", "ref2va", {**P, "references": {"images": [{}]}}),
        ("unknown group", "ref2va", {**P, "references": {"gifs": [{"b64": k}]}}),
    ]
    # the served envelope (Python `admit_request`)
    cases += [
        ("reference image 1000x100", "ref2va", R(images=[png(1000, 100)])),
        ("reference image 400x100", "ref2va", R(images=[png(400, 100)])),
        ("aspect_ratio 7:5", "ref2va", {**R(images=[k]), "aspect_ratio": "7:5"}),
        ("duration 3", "ref2va", {**R(images=[k]), "duration": 3}),
        ("height only", "ref2va", {**R(images=[k]), "height": 480}),
        (
            "audio with 3 channels",
            "ref2va",
            R(images=[k], audios=[clip("audio", 3, channels=3)]),
        ),
        ("mono audio", "ref2va", R(images=[k], audios=[clip("audio", 3, channels=1)])),
    ]
same = diff = 0
print(f"{'case':32} {'python':>7} {'c++':>5}  message (python | c++ if different)")
for name, route, body in cases:
    ps, pm = py(route, body)
    cs, cm = cpp(route, body)
    ok_status, ok_msg = ps == cs, pm == cm
    flag = (
        "same" if ok_status and ok_msg else ("STATUS" if not ok_status else "wording")
    )
    same += flag == "same"
    diff += flag != "same"
    print(
        f"{name:32} {ps:>7} {cs:>5}  [{flag}] {pm[:95]}"
        + ("" if ok_msg else f"  |  {cm[:95]}")
    )
print(f"\n{same} identical, {diff} different")
