#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""The C++ AttentionBlock against tt_dit's WanAttentionBlock on a T3K, bit for bit: with T > 1 (T split over the devices), with T = 1,
with padded rows and columns (logical size smaller than the gathered one)."""

import json
import sys

import torch

import ttnn
import wan_cpp_shim
from models.tt_dit.models.vae.vae_wan2_1 import WanAttentionBlock, WanCausalConv3d
from models.tt_dit.parallel.config import VaeHWParallelConfig
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils.tensor import typed_tensor_2dshard

DIM = 96


def main():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 4))
    results = {}
    try:
        pc = VaeHWParallelConfig.from_tuples(height=(4, 1), width=(2, 0))
        ccl = CCLManager(mesh_device=mesh, num_links=1, topology=ttnn.Topology.Linear)
        torch.manual_seed(0)
        layer = WanAttentionBlock(dim=DIM, mesh_device=mesh, parallel_config=pc, ccl_manager=ccl, dtype=ttnn.bfloat16)
        layer.load_torch_state_dict(
            {
                "norm.gamma": torch.rand(DIM, 1, 1) + 0.5,
                "to_qkv.weight": torch.randn(3 * DIM, DIM, 1, 1) * 0.1, "to_qkv.bias": torch.randn(3 * DIM) * 0.1,
                "proj.weight": torch.randn(DIM, DIM, 1, 1) * 0.1, "proj.bias": torch.randn(DIM) * 0.1,
            }
        )
        carrier = WanCausalConv3d(DIM, DIM, kernel_size=3, padding=1, mesh_device=mesh, parallel_config=pc, ccl_manager=ccl, dtype=ttnn.bfloat16)
        ctx = wan_cpp_shim.build_causal_conv3d(carrier)
        cpp = wan_cpp_shim.build_attention_block(layer, ctx)

        def upload(x):
            t = typed_tensor_2dshard(
                x, mesh, layout=ttnn.ROW_MAJOR_LAYOUT, shard_mapping={pc.height_parallel.mesh_axis: 2, pc.width_parallel.mesh_axis: 3}, dtype=ttnn.bfloat16
            )
            return ttnn.to_layout(t, ttnn.TILE_LAYOUT)

        def to_torch(t):
            dims = [None, None]
            dims[pc.height_parallel.mesh_axis], dims[pc.width_parallel.mesh_axis] = 2, 3
            return ttnn.to_torch(ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT), mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, dims=dims, mesh_shape=tuple(mesh.shape))).float()

        cases = {
            "T3": dict(T=3, H=32, W=32, lh=32, lw=32),
            "T1": dict(T=1, H=32, W=32, lh=32, lw=32),
            "T2_padded": dict(T=2, H=32, W=32, lh=28, lw=24),
        }
        for name, c in cases.items():
            tx = upload(torch.randn(1, c["T"], c["H"], c["W"], DIM))
            py = to_torch(layer(tx, c["lh"], logical_w=c["lw"]))
            cp = to_torch(cpp.forward(tx, c["lh"], c["lw"]))
            results[name] = {"bit_identical": bool(torch.equal(py, cp)), "max_abs_diff": (py - cp).abs().max().item()}
            print(name, results[name], flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
    json.dump(results, open(sys.argv[1], "w"), indent=1)


main()
