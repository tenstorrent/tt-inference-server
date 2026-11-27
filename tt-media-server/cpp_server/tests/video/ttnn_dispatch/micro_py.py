#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""Host cost of one ttnn operation call from Python (the same cases as micro_cpp.cpp).

For every case: N calls in a loop without waiting ("host_us" = loop time / N, the cost of
building and enqueueing one op), then a device sync ("total_us" = time to the end of the last op / N).
Tiny tensors make the device time about zero, so host_us is the dispatch cost; the large cases show how
much of it a long device run hides.
"""

import argparse
import json
import time

import ttnn

CASES = [
    # name, shape a, shape b (for matmul), N
    ("add_tiny", (1, 1, 32, 32), None, 3000),
    ("multiply_tiny", (1, 1, 32, 32), None, 3000),
    ("layer_norm_tiny", (1, 1, 32, 1024), None, 3000),
    ("matmul_tiny", (1, 1, 32, 32), (1, 1, 32, 32), 3000),
    ("matmul_1k", (1, 1, 1024, 1024), (1, 1, 1024, 1024), 1000),
    ("add_4k", (1, 1, 4096, 4096), None, 300),
    ("matmul_4k", (1, 1, 4096, 4096), (1, 1, 4096, 4096), 100),
]


def make(shape, mesh):
    return ttnn.ones(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 4))
    rows = []
    try:
        for name, shape_a, shape_b, n in CASES:
            a = make(shape_a, mesh)
            b = make(shape_b or shape_a, mesh)
            if name.startswith("add"):
                fn = lambda: ttnn.add(a, b)
            elif name.startswith("multiply"):
                fn = lambda: ttnn.multiply(a, b)
            elif name.startswith("layer_norm"):
                fn = lambda: ttnn.layer_norm(a, epsilon=1e-5)
            else:
                fn = lambda: ttnn.matmul(a, b)
            for _ in range(20):  # compile
                fn()
            ttnn.synchronize_device(mesh)
            for rep in range(args.repeat):
                t0 = time.perf_counter()
                for _ in range(n):
                    out = fn()
                t1 = time.perf_counter()
                ttnn.synchronize_device(mesh)
                t2 = time.perf_counter()
                rows.append({"case": name, "rep": rep, "n": n, "host_us": 1e6 * (t1 - t0) / n, "total_us": 1e6 * (t2 - t0) / n})
                print(json.dumps(rows[-1]), flush=True)
                del out
    finally:
        ttnn.close_mesh_device(mesh)
    json.dump({"lang": "python", "rows": rows}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
