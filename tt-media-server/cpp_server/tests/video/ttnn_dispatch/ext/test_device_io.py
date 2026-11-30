#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""C++ host to device and device to host against tt_dit's torch paths on a T3K: the same data uploaded both ways must give tensors with the
same dtype, layout, shape and, device by device, the same values; the downloads must equal ttnn.to_torch with the mesh composers."""

import json
import sys

import numpy as np
import torch

import ttnn
import ttnn_wan_cpp
from models.tt_dit.utils.tensor import bf16_tensor, from_torch, typed_tensor_2dshard


def per_device(t):
    return [ttnn.to_torch(s).float().numpy() for s in ttnn.get_device_tensors(t)]


def same(a, b):
    if a.dtype != b.dtype or a.layout != b.layout or list(a.shape) != list(b.shape):
        return False, f"spec {a.dtype} {a.layout} {list(a.shape)} vs {b.dtype} {b.layout} {list(b.shape)}"
    pa, pb = per_device(a), per_device(b)
    ok = len(pa) == len(pb) and all(x.shape == y.shape and np.array_equal(x, y) for x, y in zip(pa, pb))
    return ok, "values differ" if not ok else ""


def main():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 4))
    results = {}
    try:
        torch.manual_seed(0)

        def check(name, py, cpp):
            ok, why = same(py, cpp)
            results[name] = {"identical": ok, "why": why}
            print(name, results[name], flush=True)

        # tokens: uint32 row-major, batch sharded over mesh axis 0
        ids = torch.randint(0, 250000, (2, 512))
        py = ttnn.from_torch(ids, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=[0, None]))
        cpp = ttnn_wan_cpp.upload_u32(mesh, [int(v) for v in ids.flatten()], [2, 512], "row_major", [0, -1])
        check("tokens_uint32_rm_shard0", py, cpp)
        # attention mask: bfloat16 tile, same sharding
        mask = (torch.rand(2, 512) > 0.3).long()
        py = ttnn.from_torch(mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=[0, None]))
        cpp = ttnn_wan_cpp.upload_f32(mesh, mask.float().numpy().tobytes(), [2, 512], "bfloat16", "tile", [0, -1])
        check("mask_bf16_tile_shard0", py, cpp)
        # latents and rope: float32 tile, sequence sharded over mesh axis 0
        x = torch.randn(1, 1, 256, 64)
        py = from_torch(x, device=mesh, dtype=ttnn.float32, mesh_axes=[..., 0, None])
        cpp = ttnn_wan_cpp.upload_f32(mesh, x.numpy().tobytes(), [1, 1, 256, 64], "float32", "tile", [2, -1])
        check("latent_f32_tile_shard2_axis0", py, cpp)
        # rotation matrix: bfloat16 tile, replicated
        tm = torch.randn(1, 1, 32, 32)
        py = bf16_tensor(tm, device=mesh)
        cpp = ttnn_wan_cpp.upload_f32(mesh, tm.numpy().tobytes(), [1, 1, 32, 32], "bfloat16", "tile", [-1, -1])
        check("trans_mat_bf16_tile_replicated", py, cpp)
        # VAE input: bfloat16 row-major, height over axis 1 (dim 2), width over axis 0 (dim 3)
        v = torch.randn(1, 3, 32, 32, 32)
        py = typed_tensor_2dshard(v, mesh, layout=ttnn.ROW_MAJOR_LAYOUT, shard_mapping={1: 2, 0: 3}, dtype=ttnn.bfloat16)
        cpp = ttnn_wan_cpp.upload_f32(mesh, v.numpy().tobytes(), [1, 3, 32, 32, 32], "bfloat16", "row_major", [3, 2])
        check("vae_input_bf16_rm_shard_hw", py, cpp)

        # downloads
        u8 = ttnn.typecast(ttnn.to_layout(ttnn.multiply(ttnn.to_layout(py, ttnn.TILE_LAYOUT), 20.0), ttnn.ROW_MAJOR_LAYOUT), ttnn.uint8)  # sharded uint8 [1,3,32,32,32] per axis
        # concat as the pipeline does: dim 3 over axis 1 and dim 2 over axis 0 for this layout (axis 0 -> width dim 3, axis 1 -> height dim 2)
        ref = ttnn.to_torch(u8, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, dims=[3, 2], mesh_shape=tuple(mesh.shape))).numpy()
        data, shape = ttnn_wan_cpp.download_concat_u8(u8, mesh, [3, 2])
        mine = np.frombuffer(data, dtype=np.uint8).reshape(shape)
        results["download_concat_u8"] = {"identical": bool(np.array_equal(mine, ref)), "shape": list(shape)}
        print("download_concat_u8", results["download_concat_u8"], flush=True)
        lat = from_torch(x, device=mesh, dtype=ttnn.float32, mesh_axes=[..., 0, None])
        data, shape = ttnn_wan_cpp.download_first_f32(lat)
        ref0 = ttnn.to_torch(ttnn.get_device_tensors(lat)[0]).float().numpy()
        mine = np.frombuffer(data, dtype=np.float32).reshape(shape)
        results["download_first_f32"] = {"identical": bool(np.array_equal(mine, ref0)), "shape": list(shape)}
        print("download_first_f32", results["download_first_f32"], flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
    json.dump(results, open(sys.argv[1], "w"), indent=1)
    sys.exit(0 if all(v["identical"] for v in results.values()) else 1)


main()
