#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""PCC of one real Wan2.2 transformer block (block 0, real weights) on a T3K: torch reference, tt_dit's Python block and the
C++ block (WanBlocks with one block).

Same setup as tt_dit's test_wan_transformer_block (2x4 mesh, sp axis 0, tp axis 1, 1 link, Linear topology, FSDP), same random
inputs (seed 0). Prints the PCC and the relative RMSE of: Python against torch, C++ against torch, C++ against Python.

  python test_block_pcc.py out.json [short_seq|14b-480p ...]
"""

import json
import sys
import types

import torch
from diffusers import WanTransformer3DModel as TorchWanTransformer3DModel
from huggingface_hub import constants as hf_constants

import ttnn
import ttnn_wan_cpp
import wan_cpp_shim
from models.tt_dit.models.transformers.wan2_2.transformer_wan import WanTransformerBlock
from models.tt_dit.parallel.config import DiTParallelConfig, ParallelFactor
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils.mochi import get_rot_transformation_mat, stack_cos_sin
from models.tt_dit.utils.padding import pad_vision_seq_parallel
from models.tt_dit.utils.tensor import bf16_tensor, bf16_tensor_2dshard, from_torch

CHECKPOINT = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
DIM, FFN_DIM, NUM_HEADS, HEAD_DIM, EPS = 5120, 13824, 40, 128, 1e-6
PATCH = (1, 2, 2)
SIZES = {"short_seq": (1, 8, 40, 50, 118), "14b-480p": (1, 21, 60, 104, 512)}
SP_AXIS, TP_AXIS = 0, 1


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def rrmse(a, ref):
    a, ref = a.double(), ref.double()
    return (((a - ref) ** 2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()


def main():
    names = sys.argv[2:] or ["short_seq"]
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 4))
    results = {}
    try:
        parent = TorchWanTransformer3DModel.from_pretrained(
            CHECKPOINT, subfolder="transformer", torch_dtype=torch.float32, trust_remote_code=True,
            local_files_only=hf_constants.HF_HUB_OFFLINE,
        )
        torch_block = parent.blocks[0].eval()
        state = torch_block.state_dict()

        pc = DiTParallelConfig(
            tensor_parallel=ParallelFactor(mesh_axis=TP_AXIS, factor=4),
            sequence_parallel=ParallelFactor(mesh_axis=SP_AXIS, factor=2),
            cfg_parallel=None,
        )
        ccl = CCLManager(mesh_device=mesh, num_links=1, topology=ttnn.Topology.Linear)
        tt_block = WanTransformerBlock(
            dim=DIM, ffn_dim=FFN_DIM, num_heads=NUM_HEADS, cross_attention_norm=True, eps=EPS,
            mesh_device=mesh, ccl_manager=ccl, parallel_config=pc, is_fsdp=True,
        )
        tt_block.load_torch_state_dict(state)

        for name in names:
            B, T, H, W, P = SIZES[name]
            N = (T // PATCH[0]) * (H // PATCH[1]) * (W // PATCH[2])
            torch.manual_seed(0)
            spatial = torch.randn((B, N, DIM), dtype=torch.float32)
            prompt = torch.randn((B, P, DIM), dtype=torch.float32)
            temb = torch.randn((B, 6, DIM), dtype=torch.float32)
            rope_cos = torch.randn(B, N, 1, HEAD_DIM // 2)
            rope_sin = torch.randn(B, N, 1, HEAD_DIM // 2)
            t_cos, t_sin = stack_cos_sin(rope_cos, rope_sin)
            with torch.no_grad():
                ref = torch_block(hidden_states=spatial, encoder_hidden_states=prompt, temb=temb, rotary_emb=[t_cos, t_sin])

            sp_f = 2
            cos_p = pad_vision_seq_parallel(t_cos.permute(0, 2, 1, 3), num_devices=sp_f)
            sin_p = pad_vision_seq_parallel(t_sin.permute(0, 2, 1, 3), num_devices=sp_f)
            tt_spatial = bf16_tensor_2dshard(
                pad_vision_seq_parallel(spatial.unsqueeze(0), num_devices=sp_f), device=mesh, shard_mapping={SP_AXIS: 2, TP_AXIS: 3}
            )
            tt_prompt = bf16_tensor(prompt.unsqueeze(0), device=mesh)
            tt_temb = from_torch(temb.unsqueeze(0), device=mesh, dtype=ttnn.float32, mesh_axes=[..., TP_AXIS])
            tt_cos = from_torch(cos_p, device=mesh, dtype=ttnn.float32, mesh_axes=[..., SP_AXIS, None])
            tt_sin = from_torch(sin_p, device=mesh, dtype=ttnn.float32, mesh_axes=[..., SP_AXIS, None])
            tt_trans = bf16_tensor(get_rot_transformation_mat(), device=mesh)

            def to_torch(t):
                dims = [None, None]
                dims[SP_AXIS], dims[TP_AXIS] = 2, 3
                out = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, dims=dims, mesh_shape=tuple(mesh.shape)))
                return out[:, :, :N, :].reshape(B, N, DIM).float()

            py_out = to_torch(
                tt_block(spatial_1BND=tt_spatial, prompt_1BLP=tt_prompt, temb_1BTD=tt_temb, N=N, rope_cos=tt_cos, rope_sin=tt_sin, trans_mat=tt_trans)
            )
            blocks = wan_cpp_shim._build_blocks(types.SimpleNamespace(blocks=[tt_block]), tt_spatial, tt_prompt)
            assert blocks is not None, "the C++ block is not eligible for this configuration"
            cpp_out = to_torch(blocks.forward(tt_spatial, tt_prompt, tt_temb, N, tt_cos, tt_sin, tt_trans, None))

            r = {
                "tokens": N,
                "pcc_python_vs_torch": pcc(py_out, ref), "rrmse_python_vs_torch": rrmse(py_out, ref),
                "pcc_cpp_vs_torch": pcc(cpp_out, ref), "rrmse_cpp_vs_torch": rrmse(cpp_out, ref),
                "pcc_cpp_vs_python": pcc(cpp_out, py_out), "rrmse_cpp_vs_python": rrmse(cpp_out, py_out),
                "cpp_equals_python_bitwise": bool(torch.equal(cpp_out, py_out)),
            }
            results[name] = r
            print(name, json.dumps(r, indent=1), flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
    json.dump(results, open(sys.argv[1], "w"), indent=1)


main()
