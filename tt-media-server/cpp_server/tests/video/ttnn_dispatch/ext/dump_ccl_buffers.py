#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""Lists the persistent CCL buffers the Python CCLManager has allocated after one whole Wan2.2 call (what the C++ code has to match)."""

import json
import math
import sys

import ttnn
from models.tt_dit.pipelines.wan.pipeline_wan import WanPipeline


def main():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 4))
    try:
        pipe = WanPipeline.create_pipeline(
            mesh_device=mesh, checkpoint_name="Wan-AI/Wan2.2-T2V-A14B-Diffusers", height=480, width=832, num_frames=81
        )
        import os

        os.environ["WAN_MEMLOG"] = "1"
        import wan_cpp_shim
        from models.tt_dit.models.transformers.wan2_2.transformer_wan import WanTransformer3DModel

        orig_inner = WanTransformer3DModel.inner_step

        def inner(self, *a, **k):
            wan_cpp_shim.memlog(f"python flow, start of inner_step (model {id(self) % 1000})", mesh)
            return orig_inner(self, *a, **k)

        WanTransformer3DModel.inner_step = inner
        pipe(prompts=["a red ball rolling on grass"], num_inference_steps=4, guidance_scale=4.0, guidance_scale_2=3.0, seed=7, traced=False)
        m = pipe.dit_ccl_manager
        rows = []
        for key, bufs in m._ping_pong_buffer_cache.items():
            flat = []
            for b in bufs:
                flat += b if isinstance(b, list) else [b]
            for b in flat:
                if b is None:
                    continue
                shp = list(b.shape)
                rows.append({"key": str(key), "shape": shp, "dtype": str(b.dtype), "mb_per_device": math.prod(shp) * (2 if "BFLOAT16" in str(b.dtype) else 1) / 2**20})
        for key, e in m._fused_norm_stats_buffer_cache.items():
            for b in e["bufs"]:
                if b is not None:
                    shp = list(b.shape)
                    rows.append({"key": "stats " + str(key), "shape": shp, "dtype": str(b.dtype), "mb_per_device": math.prod(shp) * 4 / 2**20})
        json.dump(rows, open(sys.argv[1], "w"), indent=1)
        print("buffers:", len(rows), "total MB/device (rough):", round(sum(r["mb_per_device"] for r in rows)))
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
