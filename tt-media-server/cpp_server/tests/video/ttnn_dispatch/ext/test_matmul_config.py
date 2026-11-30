#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""The C++ get_matmul_config against tt_dit's Python one: every table key, same-M-per-core neighbours, and random shapes.

No device needed. Run with the tt-metal python env and the extension on PYTHONPATH.
"""

import hashlib
import inspect
import random

import ttnn
import ttnn_wan_cpp
from models.tt_dit.utils import matmul

assert ttnn_wan_cpp.matmul_tables_source_sha256 == hashlib.sha256(inspect.getsource(matmul).encode()).hexdigest(), "tables are stale"


def same(py, cpp):
    return (
        py.M_block_size == cpp.M_block_size
        and py.K_block_size == cpp.K_block_size
        and py.N_block_size == cpp.N_block_size
        and py.subblock_h == cpp.subblock_h
        and py.subblock_w == cpp.subblock_w
        and py.compute_with_storage_grid_size.x == cpp.compute_with_storage_grid_size.x
        and py.compute_with_storage_grid_size.y == cpp.compute_with_storage_grid_size.y
    )


checked = bad = 0


def check(M, K, N, gx, gy):
    global checked, bad
    py = matmul.get_matmul_config(M, K, N, ttnn.CoreCoord(gx, gy))
    cpp = ttnn_wan_cpp.get_matmul_config(M, K, N, gx, gy)
    checked += 1
    if not same(py, cpp):
        bad += 1
        if bad < 10:
            print("MISMATCH", (M, K, N, gx, gy), (py.M_block_size, py.K_block_size, py.N_block_size, py.subblock_h, py.subblock_w),
                  (cpp.M_block_size, cpp.K_block_size, cpp.N_block_size, cpp.subblock_h, cpp.subblock_w))


random.seed(1)
for (gx, gy), table in matmul._grid_config_lookup.items():
    for (m, k, n) in table:
        check(m, k, n, gx, gy)  # exact entries
        for dm in (-31, -7, 1, 5, 32, 64):  # neighbours: same M per core, or a different one
            check(max(1, m + dm), k, n, gx, gy)
        check(m, k + 32, n, gx, gy)  # unknown K -> the 8x8x8 default
    for _ in range(300):
        check(random.randint(1, 40000), random.choice([1280, 3456, 5120, 6144]), random.choice([1280, 3840, 5120]), gx, gy)
for gx, gy in ((8, 7), (5, 5), (13, 10)):  # grids with no table
    for _ in range(100):
        check(random.randint(1, 40000), random.choice([1280, 5120]), random.choice([1280, 5120]), gx, gy)
print(f"checked {checked}, mismatches {bad}")
assert bad == 0
