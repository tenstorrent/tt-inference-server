#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""Count the ttnn operations of one Wan2.2 T2V generation and time the host side of each call.

Opens the T3K mesh like the video runner does, builds the pipeline, then runs one generation with
every top-level ttnn operation call counted and timed (Python wrapper + nanobind + C++ enqueue).
The same generation is also timed with no instrumentation, so the cost of the counting is known.

  python count_wan_ops.py --steps 4 [--traced] --out result.json
Needs TT_METAL_HOME, the tt_dit weight cache (TT_DIT_CACHE_DIR) and HF_HUB_OFFLINE=1 for the usual setup.
"""

import argparse
import json
import time
from collections import defaultdict

import ttnn
from ttnn import decorators as dec

from models.tt_dit.pipelines.wan.pipeline_wan import WanPipeline


def instrument(stats):
    original = dec.FastOperation.__call__
    state = {"depth": 0}

    def call(self, *args, **kwargs):
        if state["depth"] > 0:
            return original(self, *args, **kwargs)
        state["depth"] += 1
        t0 = time.perf_counter()
        try:
            return original(self, *args, **kwargs)
        finally:
            dt = time.perf_counter() - t0
            state["depth"] -= 1
            entry = stats[self.python_fully_qualified_name]
            entry[0] += 1
            entry[1] += dt

    dec.FastOperation.__call__ = call
    return original


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--traced", action="store_true")
    ap.add_argument("--checkpoint", default="Wan-AI/Wan2.2-T2V-A14B-Diffusers")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--frames", type=int, default=81)
    ap.add_argument("--repeat", type=int, default=2, help="timed runs without instrumentation")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    params = {"trace_region_size": 150000000} if args.traced else {}
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 4), **params)
    result = {"steps": args.steps, "traced": args.traced}
    try:
        t0 = time.perf_counter()
        pipeline = WanPipeline.create_pipeline(
            mesh_device=mesh,
            checkpoint_name=args.checkpoint,
            height=args.height,
            width=args.width,
            num_frames=args.frames,
        )
        result["pipeline_create_s"] = time.perf_counter() - t0

        def run(seed):
            t = time.perf_counter()
            pipeline(
                prompts=["A red ball rolls across a green field"],
                num_inference_steps=args.steps,
                guidance_scale=4.0,
                guidance_scale_2=3.0,
                seed=seed,
                traced=args.traced,
            )
            ttnn.synchronize_device(mesh)
            return time.perf_counter() - t

        run(0)  # the first run after creation compiles trace and kernels
        result["plain_runs_s"] = [run(1) for _ in range(args.repeat)]

        stats = defaultdict(lambda: [0, 0.0])
        original = instrument(stats)
        result["instrumented_run_s"] = run(1)
        dec.FastOperation.__call__ = original
        rows = sorted(stats.items(), key=lambda kv: -kv[1][1])
        result["ops_total_calls"] = sum(v[0] for v in stats.values())
        result["ops_total_host_s"] = sum(v[1] for v in stats.values())
        result["ops"] = [{"op": k, "calls": v[0], "host_s": v[1]} for k, v in rows]
    finally:
        ttnn.close_mesh_device(mesh)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "ops"}, indent=1))
    for row in result["ops"][:15]:
        print(f"{row['op']:60s} {row['calls']:8d} {row['host_s']:8.3f} s  {1e6 * row['host_s'] / row['calls']:8.1f} us/call")


if __name__ == "__main__":
    main()
