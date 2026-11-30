#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""The C++ ResidualBlock against tt_dit's WanResidualBlock on a T3K, bit for bit: two chunks in a row (the first with an empty cache, the
second with the cache of the first), with and without the shortcut linear (in_dim != out_dim), and without a cache."""

import json
import sys

import torch

import ttnn
import ttnn_wan_cpp
import wan_cpp_shim
from models.tt_dit.models.vae.vae_wan2_1 import WanResidualBlock
from models.tt_dit.parallel.config import VaeHWParallelConfig
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils.tensor import typed_tensor_2dshard


def main():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 4))
    results = {}
    try:
        pc = VaeHWParallelConfig.from_tuples(height=(4, 1), width=(2, 0))
        ccl = CCLManager(mesh_device=mesh, num_links=1, topology=ttnn.Topology.Linear)

        def upload(x):
            t = typed_tensor_2dshard(
                x, mesh, layout=ttnn.ROW_MAJOR_LAYOUT, shard_mapping={pc.height_parallel.mesh_axis: 2, pc.width_parallel.mesh_axis: 3}, dtype=ttnn.bfloat16
            )
            return ttnn.to_layout(t, ttnn.TILE_LAYOUT)

        def to_torch(t):
            dims = [None, None]
            dims[pc.height_parallel.mesh_axis], dims[pc.width_parallel.mesh_axis] = 2, 3
            return ttnn.to_torch(ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT), mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, dims=dims, mesh_shape=tuple(mesh.shape))).float()

        for name, (cin, cout) in {"same_dim_96": (96, 96), "shortcut_96_to_192": (96, 192)}.items():
            torch.manual_seed(0)
            layer = WanResidualBlock(in_dim=cin, out_dim=cout, mesh_device=mesh, parallel_config=pc, ccl_manager=ccl, dtype=ttnn.bfloat16)
            state = {
                "norm1.gamma": torch.rand(cin, 1, 1, 1) + 0.5,
                "conv1.weight": torch.randn(cout, cin, 3, 3, 3) * 0.05, "conv1.bias": torch.randn(cout) * 0.1,
                "norm2.gamma": torch.rand(cout, 1, 1, 1) + 0.5,
                "conv2.weight": torch.randn(cout, cout, 3, 3, 3) * 0.05, "conv2.bias": torch.randn(cout) * 0.1,
            }
            if cin != cout:
                state["conv_shortcut.weight"] = torch.randn(cout, cin, 1, 1, 1) * 0.05
                state["conv_shortcut.bias"] = torch.randn(cout) * 0.1
            layer.load_torch_state_dict(state)
            cpp = wan_cpp_shim.build_residual_block(layer)

            H = W = 64
            chunks = [torch.randn(1, 1, H, W, cin), torch.randn(1, 2, H, W, cin)]
            # with the cache: two chunks
            py_cache, idx = [None, None], [0]
            fc = ttnn_wan_cpp.FeatCache()
            fc.reset(2)
            ok, worst = True, 0.0
            for i, x in enumerate(chunks):
                tx = upload(x)
                idx[0] = 0
                fc.begin_chunk()
                py = to_torch(layer(tx, H, feat_cache=py_cache, feat_idx=idx, logical_w=W))
                cp = to_torch(cpp.forward(tx, H, fc, W))
                ok &= bool(torch.equal(py, cp))
                worst = max(worst, (py - cp).abs().max().item())
            results[name + "_cached_2_chunks"] = {"bit_identical": ok, "max_abs_diff": worst}
            # without a cache
            tx = upload(chunks[1])
            py = to_torch(layer(tx, H, logical_w=W))
            cp = to_torch(cpp.forward(tx, H, None, W))
            results[name + "_no_cache"] = {"bit_identical": bool(torch.equal(py, cp)), "max_abs_diff": (py - cp).abs().max().item()}
            print(name, results[name + "_cached_2_chunks"], results[name + "_no_cache"], flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
    json.dump(results, open(sys.argv[1], "w"), indent=1)


main()
