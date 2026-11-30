#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""Time of the VAE decode stage of a Wan2.2 generation, Python decoder against the C++ decoder, in one process (3 generations each)."""

import json
import sys
import time

import ttnn

import wan_cpp_shim
from models.tt_dit.pipelines.wan.pipeline_wan import WanPipeline


def main():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 4))
    out = {"python_vae_s": [], "cpp_vae_s": []}
    try:
        pipe = WanPipeline.create_pipeline(
            mesh_device=mesh, checkpoint_name="Wan-AI/Wan2.2-T2V-A14B-Diffusers", height=480, width=832, num_frames=81
        )
        times = []
        original = pipe._decode_latents

        def timed(*a, **k):
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            r = original(*a, **k)
            ttnn.synchronize_device(mesh)
            times.append(time.perf_counter() - t0)
            return r

        pipe._decode_latents = timed

        def run():
            pipe(prompts=["a red ball rolling on grass"], num_inference_steps=4, guidance_scale=4.0, guidance_scale_2=3.0, seed=7, traced=False)

        run()  # compile
        times.clear()
        for _ in range(3):
            run()
        out["python_vae_s"] = list(times)
        assert wan_cpp_shim.install_vae()
        times.clear()
        run()  # first C++ decode builds the C++ decoder
        out["cpp_vae_first_s"] = times[0]
        times.clear()
        for _ in range(3):
            run()
        out["cpp_vae_s"] = list(times)
    finally:
        ttnn.close_mesh_device(mesh)
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print(json.dumps(out, indent=1))


main()
