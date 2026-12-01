#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""WanPipeline.__call__ in Python against the C++ Generator on a T3K, same prompt, seed and steps: the uint8 videos must be identical.
Order: Python, C++, Python, C++ (the first C++ call builds the objects)."""

import json
import os
import sys
import time

import numpy as np

import ttnn
import wan_cpp_shim
from models.tt_dit.pipelines.wan.pipeline_wan import WanPipeline

PROMPT = "a red ball rolling on grass"
WIDTH, HEIGHT = (int(v) for v in os.environ.get("WAN_RESOLUTION", "832x480").split("x"))


def main():
    # T3K (8 chips): 2x4, line fabric. Galaxy (32 chips): 4x8; the Ring topology of its preset needs the ring fabric (as the pipeline tests open it).
    galaxy = ttnn.get_num_devices() >= 32
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING if galaxy else ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(4, 8) if galaxy else ttnn.MeshShape(2, 4))
    out = {}
    try:
        pipe = WanPipeline.create_pipeline(mesh_device=mesh, checkpoint_name="Wan-AI/Wan2.2-T2V-A14B-Diffusers", height=HEIGHT, width=WIDTH, num_frames=81)

        def call():
            t0 = time.perf_counter()
            v = pipe(prompts=[PROMPT], num_inference_steps=4, guidance_scale=4.0, guidance_scale_2=3.0, seed=7, traced=False)
            return np.asarray(v), time.perf_counter() - t0

        call()  # compile
        ref, t_py1 = call()
        assert wan_cpp_shim.install_blocks() and wan_cpp_shim.install_step() and wan_cpp_shim.install_denoise() and wan_cpp_shim.install_t5() and wan_cpp_shim.install_vae() and wan_cpp_shim.install_schedule() and wan_cpp_shim.install_generate()
        cpp1, t_c1 = call()
        cpp2, t_c2 = call()
        wan_cpp_shim.uninstall()
        py2, t_py2 = call()
        out = {
            "python_s": [t_py1, t_py2], "cpp_s": [t_c1, t_c2], "stats": dict(wan_cpp_shim.GENERATE_STATS),
            "shape": list(ref.shape),
            "cpp1_identical": bool(np.array_equal(ref, cpp1)), "cpp2_identical": bool(np.array_equal(ref, cpp2)), "python_again_identical": bool(np.array_equal(ref, py2)),
            "cpp1_max_abs_diff": int(np.abs(ref.astype(int) - cpp1.astype(int)).max()),
        }
        print(json.dumps(out, indent=1), flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
    json.dump(out, open(sys.argv[1], "w"), indent=1)


main()
