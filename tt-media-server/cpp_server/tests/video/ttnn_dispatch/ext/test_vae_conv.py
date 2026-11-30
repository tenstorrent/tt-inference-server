#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""The C++ CausalConv3d against tt_dit's WanCausalConv3d on a T3K: same layer, same input, compared bit for bit.

VAE layout of the T3K preset (height over mesh axis 1 with factor 4, width over axis 0 with factor 2). Cases: plain, with the cache
of the previous chunk, and with padding rows and columns (logical size smaller than the padded one).
"""

import json
import sys

import torch

import ttnn
import ttnn_wan_cpp
import wan_cpp_shim
from models.tt_dit.models.vae.vae_wan2_1 import WanCausalConv3d
from models.tt_dit.parallel.config import VaeHWParallelConfig
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils.tensor import typed_tensor_2dshard

IN_C, OUT_C = 96, 96


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def main():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 4))
    results = {}
    try:
        pc = VaeHWParallelConfig.from_tuples(height=(4, 1), width=(2, 0))
        ccl = CCLManager(mesh_device=mesh, num_links=1, topology=ttnn.Topology.Linear)
        layer = WanCausalConv3d(IN_C, OUT_C, kernel_size=3, padding=1, mesh_device=mesh, parallel_config=pc, ccl_manager=ccl, dtype=ttnn.bfloat16)
        torch.manual_seed(0)
        layer.load_torch_state_dict({"weight": torch.randn(OUT_C, IN_C, 3, 3, 3) * 0.05, "bias": torch.randn(OUT_C) * 0.1})
        cpp = wan_cpp_shim.build_causal_conv3d(layer)

        def upload(x):
            return typed_tensor_2dshard(
                x, mesh, layout=ttnn.ROW_MAJOR_LAYOUT, shard_mapping={pc.height_parallel.mesh_axis: 2, pc.width_parallel.mesh_axis: 3}, dtype=ttnn.bfloat16
            )

        def to_torch(t):
            dims = [None, None]
            dims[pc.height_parallel.mesh_axis], dims[pc.width_parallel.mesh_axis] = 2, 3
            return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, dims=dims, mesh_shape=tuple(mesh.shape))).float()

        cases = {
            "plain": dict(T=2, H=64, W=64, logical_h=64, logical_w=64, cache=False),
            "with_cache": dict(T=2, H=64, W=64, logical_h=64, logical_w=64, cache=True),
            "padded_rows_cols": dict(T=1, H=64, W=64, logical_h=60, logical_w=56, cache=True),
        }
        for name, c in cases.items():
            x = torch.randn(1, c["T"], c["H"], c["W"], IN_C)
            cache_x = torch.randn(1, 2, c["H"], c["W"], IN_C) if c["cache"] else None
            tx = upload(x)
            tc = upload(cache_x) if cache_x is not None else None
            py = to_torch(layer(tx, c["logical_h"], cache_x_BTHWC=tc, logical_w=c["logical_w"]))
            cp = to_torch(cpp.forward(tx, c["logical_h"], tc, c["logical_w"]))
            results[name] = {"bit_identical": bool(torch.equal(py, cp)), "pcc": pcc(py, cp), "max_abs_diff": (py - cp).abs().max().item(), "shape": list(py.shape)}
            print(name, results[name], flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
    json.dump(results, open(sys.argv[1], "w"), indent=1)


main()
