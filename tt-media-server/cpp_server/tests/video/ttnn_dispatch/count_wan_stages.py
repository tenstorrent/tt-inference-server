#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""Time and count the ttnn calls of the two stages of a Wan2.2 T2V generation that are still Python: the text encoder (umT5)
and the VAE decode. Also times the denoising for scale. One warm-up generation, then one measured generation.

  python count_wan_stages.py out.json
"""

import json
import sys
import time
from collections import defaultdict

import ttnn
from ttnn import decorators as dec

from models.tt_dit.pipelines.wan.pipeline_wan import WanPipeline

STAGE = {"name": None}
CALLS = defaultdict(lambda: [0, 0.0])  # stage -> [top-level ttnn calls, seconds inside them]
WALL = defaultdict(float)


def instrument():
    original = dec.FastOperation.__call__
    state = {"depth": 0}

    def call(self, *args, **kwargs):
        if state["depth"] > 0 or STAGE["name"] is None:
            return original(self, *args, **kwargs)
        state["depth"] += 1
        t0 = time.perf_counter()
        try:
            return original(self, *args, **kwargs)
        finally:
            dt = time.perf_counter() - t0
            state["depth"] -= 1
            c = CALLS[STAGE["name"]]
            c[0] += 1
            c[1] += dt

    dec.FastOperation.__call__ = call
    return original


def stage(pipe, mesh, obj, attr, name):
    fn = getattr(obj, attr)

    def wrapped(*a, **k):
        ttnn.synchronize_device(mesh)
        STAGE["name"] = name
        t0 = time.perf_counter()
        try:
            out = fn(*a, **k)
            ttnn.synchronize_device(mesh)
            return out
        finally:
            WALL[name] += time.perf_counter() - t0
            STAGE["name"] = None

    setattr(obj, attr, wrapped)


def main():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 4))
    try:
        pipe = WanPipeline.create_pipeline(
            mesh_device=mesh, checkpoint_name="Wan-AI/Wan2.2-T2V-A14B-Diffusers", height=480, width=832, num_frames=81
        )

        def run():
            t0 = time.perf_counter()
            pipe(prompts=["a red ball rolling on grass"], num_inference_steps=4, guidance_scale=4.0, guidance_scale_2=3.0, seed=7, traced=False)
            ttnn.synchronize_device(mesh)
            return time.perf_counter() - t0

        run()  # compile
        total_plain = run()
        stage(pipe, mesh, pipe._text_encoder, "encode_cfg", "text_encoder")
        stage(pipe, mesh, pipe, "_decode_latents", "vae_decode")
        instrument()
        total = run()
        out = {
            "total_plain_s": total_plain,
            "total_instrumented_s": total,
            "stages": {s: {"wall_s": WALL[s], "ttnn_calls": CALLS[s][0], "seconds_inside_calls": CALLS[s][1]} for s in WALL},
        }
        json.dump(out, open(sys.argv[1], "w"), indent=1)
        print(json.dumps(out, indent=1))
    finally:
        ttnn.close_mesh_device(mesh)


main()
