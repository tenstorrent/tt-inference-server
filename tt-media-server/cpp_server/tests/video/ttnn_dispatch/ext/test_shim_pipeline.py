#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""Whole Wan2.2 pipeline calls, original block against the block with the C++ modulation (shim), untraced.

Same seed and prompt. Prints the time of each call and whether the videos are bit-identical.
"""

import gc
import json
import os
import sys
import time

import numpy as np
import ttnn

import wan_cpp_shim
from models.tt_dit.pipelines.wan.pipeline_wan import WanPipeline
from models.tt_dit.models.transformers.wan2_2.transformer_wan import WanTransformerBlock


def main():
    out = {}
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 4))
    try:
        pipe = WanPipeline.create_pipeline(
            mesh_device=mesh, checkpoint_name="Wan-AI/Wan2.2-T2V-A14B-Diffusers", height=480, width=832, num_frames=81
        )

        def call():
            t0 = time.perf_counter()
            v = pipe(
                prompts=["a red ball rolling on grass"], num_inference_steps=4, guidance_scale=4.0, guidance_scale_2=3.0, seed=7, traced=False
            )
            return np.asarray(v), time.perf_counter() - t0

        own_only = bool(os.environ.get("WAN_OWN_BUFFERS_ONLY"))
        if own_only:
            # Python's pipeline made the CCL buffers while it was being created. Free them, so that the C++ code has to
            # allocate its own persistent buffers (nothing of the manager is shared), then compare with plain Python.
            m = pipe.dit_ccl_manager
            for bufs in m._ping_pong_buffer_cache.values():
                for b in bufs:
                    for t in (b if isinstance(b, list) else [b]):
                        if t is not None:
                            ttnn.deallocate(t)
            m._ping_pong_buffer_cache.clear()
            m._ping_pong_buffer_indices.clear()
            for e in m._fused_norm_stats_buffer_cache.values():
                for t in e["bufs"]:
                    if t is not None:
                        ttnn.deallocate(t)
            m._fused_norm_stats_buffer_cache.clear()
        # the very first call of the process (it also compiles the kernels) already runs the block loop in C++: no Python
        # block has run before it, so nothing but the C++ code has created the persistent buffers
        assert wan_cpp_shim.install_blocks() and wan_cpp_shim.install_step() and wan_cpp_shim.install_denoise() and wan_cpp_shim.install_t5() and wan_cpp_shim.install_vae() and wan_cpp_shim.install_schedule(), "denoise/t5/vae/schedule shim not installed"
        v_first, s_first = call()
        print("cpp_first block loop:", wan_cpp_shim.BLOCK_LOOP_STATS, flush=True)
        out["block_loop_first_call"] = dict(wan_cpp_shim.BLOCK_LOOP_STATS)
        out["denoise_steps_first_call"] = dict(wan_cpp_shim.STEP_STATS)
        out["t5_first_call"] = dict(wan_cpp_shim.T5_STATS)
        out["schedule_first_call"] = dict(wan_cpp_shim.SCHEDULE_STATS)
        wan_cpp_shim.uninstall()
        wan_cpp_shim._blocks_cache.clear()
        wan_cpp_shim._ccl_stores.clear()
        gc.collect()
        runs = []
        for label, parts in (
            ("original", ()),
            ("original_2", ()),
        ) if own_only else (
            ("original", ()),
            ("original_2", ()),
            ("cpp_blocks", ("denoise",)),
            ("original_3", ()),
        ):
            wan_cpp_shim.uninstall()
            if "block" in parts:
                assert wan_cpp_shim.install(), "block shim not installed"
            if "attention" in parts:
                assert wan_cpp_shim.install_attention(), "attention shim not installed"
            if "linear" in parts:
                assert wan_cpp_shim.install_linear_split(), "linear shim not installed"
            if "norms" in parts:
                assert wan_cpp_shim.install_norms(), "norm shim not installed"
            if "rest" in parts:
                assert wan_cpp_shim.install_rest(), "rest shim not installed"
            if "blocks" in parts:
                assert wan_cpp_shim.install_blocks(), "block loop shim not installed"
            if "denoise" in parts:
                assert wan_cpp_shim.install_blocks() and wan_cpp_shim.install_step() and wan_cpp_shim.install_denoise() and wan_cpp_shim.install_t5() and wan_cpp_shim.install_vae() and wan_cpp_shim.install_schedule(), "denoise/t5/vae/schedule shim not installed"
            if "step" in parts:
                assert wan_cpp_shim.install_blocks() and wan_cpp_shim.install_step(), "step shim not installed"
            wan_cpp_shim.TIMING = "time" in parts
            wan_cpp_shim.FORCE_PYTHON = "force_python" in parts
            wan_cpp_shim.TIMES["py"].clear()
            wan_cpp_shim.TIMES["cpp"].clear()
            for k in wan_cpp_shim.SCHEDULE_STATS:
                wan_cpp_shim.SCHEDULE_STATS[k] = 0
            for k in wan_cpp_shim.T5_STATS:
                wan_cpp_shim.T5_STATS[k] = 0
            for k in wan_cpp_shim.STEP_STATS:
                wan_cpp_shim.STEP_STATS[k] = 0
            for k in wan_cpp_shim.BLOCK_LOOP_STATS:
                wan_cpp_shim.BLOCK_LOOP_STATS[k] = 0
            # count the calls that really reach the C++ functions
            import ttnn_wan_cpp

            counts = {}
            saved = {}
            if parts:
                for name in dir(ttnn_wan_cpp):
                    f = getattr(ttnn_wan_cpp, name)
                    if callable(f) and not name.startswith("_") and name != "add":
                        saved[name] = f

                        def wrapped(*a, _f=f, _n=name, **k):
                            counts[_n] = counts.get(_n, 0) + 1
                            return _f(*a, **k)

                        setattr(ttnn_wan_cpp, name, wrapped)
            try:
                video, secs = call()
            finally:
                for name, f in saved.items():
                    setattr(ttnn_wan_cpp, name, f)
            out.setdefault("cpp_calls", {})[label] = counts
            out.setdefault("block_loop", {})[label] = dict(wan_cpp_shim.BLOCK_LOOP_STATS)
            out.setdefault("denoise_steps", {})[label] = dict(wan_cpp_shim.STEP_STATS)
            out.setdefault("t5", {})[label] = dict(wan_cpp_shim.T5_STATS)
            out.setdefault("schedule", {})[label] = dict(wan_cpp_shim.SCHEDULE_STATS)
            out.setdefault("host_seconds_per_block", {})[label] = {k: [list(x) for x in v] for k, v in wan_cpp_shim.TIMES.items()}
            print(label, "block loop:", wan_cpp_shim.BLOCK_LOOP_STATS, flush=True)
            out.setdefault("attention_skips", {})[label] = {str(k): v for k, v in wan_cpp_shim.SKIPS.items()}
            wan_cpp_shim.SKIPS.clear()
            print(label, "C++ calls:", counts, flush=True)
            runs.append((label, video, secs))
            print(f"{label}: {secs:.2f} s", flush=True)
        runs.append(("cpp_first", v_first, s_first))
        ref = runs[0][1]
        for label, video, secs in runs:
            mse = float(((video.astype(np.float32) - ref.astype(np.float32)) ** 2).mean())
            psnr = float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)
            out[label] = {"seconds": secs, "bit_identical_to_original": bool(np.array_equal(video, ref)), "psnr_vs_original": psnr,
                          "bit_identical_to_original_2": bool(np.array_equal(video, runs[1][1]))}
            print(label, out[label], flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
    json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
