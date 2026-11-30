#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""Loads the 863 weight tensorbins of one Wan2.2 transformer from the tt_dit cache three ways and times them:
Python ttnn.load_tensor in a loop (what Parameter.load does), the C++ loader with 1 thread, and with 4 threads."""

import glob
import sys
import time

import ttnn
import ttnn_wan_cpp


def main():
    cache = sys.argv[1]
    paths = sorted(glob.glob(cache + "/*.tensorbin"))
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 4))
    try:
        results = {}
        for label, fn in (
            ("python_warmup", lambda: [ttnn.load_tensor(p, device=mesh) for p in paths]),
            ("python", lambda: [ttnn.load_tensor(p, device=mesh) for p in paths]),
            ("cpp_1_thread", lambda: ttnn_wan_cpp.load_tensors(paths, mesh, 1)),
            ("cpp_4_threads", lambda: ttnn_wan_cpp.load_tensors(paths, mesh, 4)),
            ("python_again", lambda: [ttnn.load_tensor(p, device=mesh) for p in paths]),
            ("cpp_1_thread_again", lambda: ttnn_wan_cpp.load_tensors(paths, mesh, 1)),
        ):
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            ts = fn()
            ttnn.synchronize_device(mesh)
            dt = time.perf_counter() - t0
            results[label] = dt
            print(f"{label}: {len(ts)} tensors in {dt:.2f} s", flush=True)
            for t in ts:
                ttnn.deallocate(t)
            del ts
    finally:
        ttnn.close_mesh_device(mesh)


main()
