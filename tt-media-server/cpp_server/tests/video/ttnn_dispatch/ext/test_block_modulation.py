#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""The C++ block_modulation against the Python lines it replaces: bit-exact, and the host time of each.

Shapes of the 832x480 T3K run: scale_shift_table [1,1,6,1280] fp32 (D per TP chip), temb [1,1,6,1280] fp32.
"""

import json
import sys
import time

import torch
import ttnn
import ttnn_wan_cpp


def python_modulation(table, temb):
    shifted = table + temb
    shift, scale, gate, c_shift, c_scale, c_gate = ttnn.chunk(shifted, 6, dim=2)
    gate = ttnn.typecast(gate, dtype=ttnn.bfloat16)
    c_gate = ttnn.typecast(c_gate, dtype=ttnn.bfloat16)
    return [shift, 1.0 + scale, gate, c_shift, 1.0 + c_scale, c_gate]


def host(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def main():
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 4))
    result = {}
    try:
        torch.manual_seed(0)
        mk = lambda: ttnn.from_torch(
            torch.randn(1, 1, 6, 1280), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
        )
        table, temb = mk(), mk()
        py = python_modulation(table, temb)
        cpp = ttnn_wan_cpp.block_modulation(table, temb)
        names = ["shift_msa", "1+scale_msa", "gate_msa", "c_shift", "1+c_scale", "c_gate"]
        ok = True
        for n, a, b in zip(names, py, cpp):
            same = torch.equal(host(a), host(b)) and a.dtype == b.dtype and a.shape == b.shape
            ok &= same
            print(f"{n:12s} dtype {b.dtype} shape {tuple(b.shape)} bit-exact: {same}")
        result["bit_exact"] = bool(ok)
        for name, fn in (("python", lambda: python_modulation(table, temb)), ("cpp", lambda: ttnn_wan_cpp.block_modulation(table, temb))):
            for _ in range(20):
                fn()
            ttnn.synchronize_device(mesh)
            reps = []
            for _ in range(3):
                t0 = time.perf_counter()
                for _ in range(500):
                    fn()
                reps.append(1e6 * (time.perf_counter() - t0) / 500)
                ttnn.synchronize_device(mesh)
            result[name + "_us_per_call"] = reps
            print(f"{name}: {['%.1f' % r for r in reps]} us per modulation")
    finally:
        ttnn.close_mesh_device(mesh)
    json.dump(result, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
