#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""The C++ Resample (upsample2d and upsample3d) against tt_dit's WanResample on a T3K, bit for bit.

upsample3d with the feature cache: a chain of chunks that goes through every cache case (empty cache with one frame -> the "Rep" marker,
then the Rep path, then a real cache; and an empty cache with more than two frames), and without a cache (T = 1, 2, 3)."""

import json
import sys

import torch

import ttnn
import ttnn_wan_cpp
import wan_cpp_shim
from models.tt_dit.models.vae.vae_wan2_1 import WanResample
from models.tt_dit.parallel.config import VaeHWParallelConfig
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils.tensor import typed_tensor_2dshard

DIM, H, W = 96, 32, 32


def main():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 4))
    results = {}
    try:
        pc = VaeHWParallelConfig.from_tuples(height=(4, 1), width=(2, 0))
        ccl = CCLManager(mesh_device=mesh, num_links=1, topology=ttnn.Topology.Linear)

        def upload(x):
            return typed_tensor_2dshard(
                x, mesh, layout=ttnn.ROW_MAJOR_LAYOUT, shard_mapping={pc.height_parallel.mesh_axis: 2, pc.width_parallel.mesh_axis: 3}, dtype=ttnn.bfloat16
            )

        def to_torch(t):
            dims = [None, None]
            dims[pc.height_parallel.mesh_axis], dims[pc.width_parallel.mesh_axis] = 2, 3
            return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, dims=dims, mesh_shape=tuple(mesh.shape))).float()

        for mode in ("upsample2d", "upsample3d"):
            torch.manual_seed(0)
            layer = WanResample(dim=DIM, mode=mode, mesh_device=mesh, parallel_config=pc, ccl_manager=ccl, dtype=ttnn.bfloat16)
            state = {"resample.1.weight": torch.randn(DIM // 2, DIM, 3, 3) * 0.05, "resample.1.bias": torch.randn(DIM // 2) * 0.1}
            if layer.is_3d:
                state["time_conv.weight"] = torch.randn(DIM * 2, DIM, 3, 1, 1) * 0.05
                state["time_conv.bias"] = torch.randn(DIM * 2) * 0.1
            layer.load_torch_state_dict(state)
            cpp = wan_cpp_shim.build_resample(layer)

            def compare(x, py_cache, idx, fc):
                tx = upload(x)
                idx[0] = 0
                if fc is not None:
                    fc.begin_chunk()
                py, lh, lw = layer(tx, H, feat_cache=py_cache, feat_idx=idx, logical_w=W)
                cp, clh, clw = cpp.forward(tx, H, fc, W)
                py, cp = to_torch(py), to_torch(cp)
                return bool(torch.equal(py, cp)) and (lh, lw) == (clh, clw), (py - cp).abs().max().item(), list(py.shape)

            chains = {"no_cache_T1": [1], "no_cache_T2": [2], "no_cache_T3": [3]} if mode == "upsample3d" else {"no_cache_T2": [2]}
            for name, ts in chains.items():
                for t in ts:
                    ok, d, shape = compare(torch.randn(1, t, H, W, DIM), None, [0], None)
                    results[f"{mode}_{name}"] = {"bit_identical": ok, "max_abs_diff": d, "out_shape": shape}
            if mode == "upsample3d":
                for name, ts in {"cache_1_2_2": [1, 2, 2], "cache_3_2": [3, 2], "cache_1_1_2": [1, 1, 2]}.items():
                    py_cache, idx = [None], [0]
                    fc = ttnn_wan_cpp.FeatCache()
                    fc.reset(1)
                    ok_all, worst = True, 0.0
                    for t in ts:
                        ok, d, _ = compare(torch.randn(1, t, H, W, DIM), py_cache, idx, fc)
                        ok_all &= ok
                        worst = max(worst, d)
                    results[f"{mode}_{name}"] = {"bit_identical": ok_all, "max_abs_diff": worst}
            for k, v in results.items():
                if k.startswith(mode):
                    print(k, v, flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
    json.dump(results, open(sys.argv[1], "w"), indent=1)


main()
