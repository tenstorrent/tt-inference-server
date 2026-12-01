#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""The C++ configuration functions of the Ring path against tt_dit's Python ones: get_agmm_config (rules v3), get_fused_mmrs_config (rules v2.3),
get_fabric_agmm_config. Host only (no device). The Blackhole branches are exercised by patching is_blackhole in utils/matmul.py.

Run with the tt-metal python env and the extension on PYTHONPATH."""

import random

import ttnn
import ttnn_wan_cpp
from models.tt_dit.utils import matmul

random.seed(3)
bad = checked = 0


def run_agmm(bh):
    global bad, checked
    matmul.is_blackhole = lambda: bh
    for (fx, fy) in ((12, 10), (8, 9), (8, 8), (13, 10), (11, 10)):
        for links in (1, 2, 4):
            for cluster in (4, 8):
                for _ in range(400):
                    M = random.choice([random.randint(32, 20000), 9472 // 4, 9472, 4864, 1216, 14400, 7200, 3456, 128, 1024])
                    K = random.choice([5120, 3456, 13824, 5376, 7168, 4096, 6144, 1280, 2560, 5120 + 32])
                    N = random.choice([5120, 1280, 3456, 13824 // 4, 1344, 5376, 7168, 3840, 1920, 32, 512])
                    swi = random.random() < 0.1
                    addc = random.random() < 0.3
                    force = random.random() < 0.8
                    py_grid, py_cfg, py_w = matmul.get_agmm_config(
                        M, K, N, full_grid=ttnn.CoreCoord(fx, fy), cluster_size=cluster, num_links=links, fuse_swiglu=swi, use_addcmul=addc, force_transpose=force)
                    py = [py_grid.x, py_grid.y, py_cfg.M_block_size, py_cfg.K_block_size, py_cfg.N_block_size, py_cfg.subblock_h, py_cfg.subblock_w, py_w]
                    cpp = ttnn_wan_cpp.get_agmm_config(M, K, N, fx, fy, cluster, links, swi, addc, force, bh)
                    checked += 1
                    if py != cpp:
                        bad += 1
                        if bad < 10:
                            print("AGMM MISMATCH", bh, (M, K, N, fx, fy, cluster, links, swi, addc, force), py, cpp)


def run_mmrs(bh):
    global bad, checked
    matmul.is_blackhole = lambda: bh
    matmul.default_fused_mmrs_config = matmul.FusedMMRSConfig(ttnn.CoreCoord(12, 8), 8, 4, 8, 2, 1, None, 1) if bh else matmul.FusedMMRSConfig(ttnn.CoreCoord(8, 7), 2, 8, 8, 1, 1, None, 1)
    shapes = [(9472, 5120, 1280)]
    for (dx, dy) in ((12, 10), (8, 9), (8, 8), (13, 10)):
        for links in (1, 2, 4):
            for _ in range(400):
                M = random.choice([random.randint(32, 20000), 9472, 2368, 1216, 4864, 11520, 7200, 128, 4096, 4224, 512, 1024, 1152])
                K = random.choice([3456, 5120, 4096, 2304, 3072, 1280, 13824 // 4 + 32, 3584, 5376])
                N = random.choice([5120, 6144, 4096, 1280, 3456, 5376, 4608, 32 * 7])
                if dx - 0 < 1:
                    continue
                try:
                    py = matmul.get_fused_mmrs_config(M, K, N, ttnn.CoreCoord(dx, dy), links)
                    py_err = None
                except ValueError as e:
                    py_err = e
                try:
                    cpp = ttnn_wan_cpp.get_fused_mmrs_params(M, K, N, dx, dy, links, bh)
                    cpp_err = None
                except RuntimeError as e:
                    cpp_err = e
                checked += 1
                if (py_err is None) != (cpp_err is None):
                    bad += 1
                    print("MMRS error mismatch", (M, K, N, dx, dy, links, bh), py_err, cpp_err)
                    continue
                if py_err is not None:
                    continue
                c = py["config"]
                want = [py["reduce_scatter_core_grid_offset"].x, py["reduce_scatter_core_grid_offset"].y, py["num_links"], c.M_block_size, c.K_block_size, c.N_block_size,
                        c.subblock_h, c.subblock_w, c.compute_with_storage_grid_size.x, c.compute_with_storage_grid_size.y,
                        -1 if py["num_buffers_per_channel"] is None else py["num_buffers_per_channel"], py["chunk_width_in_mm_blocks"],
                        py["num_workers_per_link"], -1 if py["mm_window_blocks"] is None else py["mm_window_blocks"]]
                if want != list(cpp):
                    bad += 1
                    if bad < 10:
                        print("MMRS MISMATCH", (M, K, N, dx, dy, links, bh), want, list(cpp))
    # every table key
    for core, table in matmul.fused_mmrs_configs.items():
        for (M, K, N) in table:
            py = matmul.get_fused_mmrs_config(M, K, N, core, 2)
            c = py["config"]
            want = [py["reduce_scatter_core_grid_offset"].x, py["reduce_scatter_core_grid_offset"].y, py["num_links"], c.M_block_size, c.K_block_size, c.N_block_size,
                    c.subblock_h, c.subblock_w, c.compute_with_storage_grid_size.x, c.compute_with_storage_grid_size.y, -1, py["chunk_width_in_mm_blocks"],
                    py["num_workers_per_link"], -1 if py["mm_window_blocks"] is None else py["mm_window_blocks"]]
            cpp = list(ttnn_wan_cpp.get_fused_mmrs_params(M, K, N, core.x, core.y, 2, bh))
            checked += 1
            if want != cpp:
                bad += 1
                print("MMRS TABLE MISMATCH", (M, K, N), want, cpp)


def run_fabric():
    global bad, checked
    for core, table in matmul.fabric_agmm_configs.items():
        for (M, K, N, ch), c in table.items():
            for m in (M, 77 if M == -1 else M, M + 1):
                py = matmul.get_fabric_agmm_config(m, K, N, ch, core)
                cpp = ttnn_wan_cpp.get_fabric_agmm_config(m, K, N, ch, core.x, core.y)
                want = None if py is None else [py.mm_core_grid.x, py.mm_core_grid.y, py.ag_core_grid_offset[0], py.ag_core_grid_offset[1], py.M_block_size, py.K_block_size,
                                                py.N_block_size, py.subblock_h, py.subblock_w, py.num_workers_per_link, py.num_buffers_per_channel]
                checked += 1
                if want != (None if cpp is None else list(cpp)):
                    bad += 1
                    print("FABRIC MISMATCH", (m, K, N, ch), want, cpp)
    for _ in range(200):
        args = (random.randint(1, 5000), random.choice([4096, 6144, 5120]), random.choice([1024, 4608, 5120]), 1)
        py = matmul.get_fabric_agmm_config(*args, ttnn.CoreCoord(12, 10))
        cpp = ttnn_wan_cpp.get_fabric_agmm_config(*args, 12, 10)
        checked += 1
        if (py is None) != (cpp is None):
            bad += 1
            print("FABRIC MISMATCH random", args)


for bh in (False, True):
    run_agmm(bh)
    run_mmrs(bh)
run_fabric()
print(f"checked {checked}, mismatches {bad}")
assert bad == 0
