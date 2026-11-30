#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""The C++ host side of the Wan pipeline (patchify, rope features, unpatchify, VAE input) against the torch code of tt_dit and diffusers,
bit for bit, for several latent sizes. No device needed."""

import sys

import numpy as np
import torch

import ttnn  # noqa: F401
import ttnn_wan_cpp
from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed

PATCH = (1, 2, 2)
bad = checked = 0


def check(name, mine, ref):
    global bad, checked
    checked += 1
    ok = np.array_equal(mine, ref)
    if not ok:
        bad += 1
        print("MISMATCH", name, int((mine != ref).sum()), "of", mine.size)


def f32(b, shape):
    return np.frombuffer(b, dtype=np.float32).reshape(shape)


for (B, C, F, H, W) in ((1, 16, 21, 60, 104), (1, 16, 6, 30, 52), (1, 16, 3, 8, 12), (2, 16, 5, 10, 14)):
    torch.manual_seed(1)
    x = torch.randn(B, C, F, H, W)
    pF, pH, pW = PATCH
    pf, ph, pw = F // pF, H // pH, W // pW
    N = pf * ph * pw
    padded_n = ((N + 64 * 2 - 1) // (64)) * 64  # any multiple of 64 above N
    # patchify (WanTransformer3DModel.preprocess_spatial_input_host + torch_pad)
    s = x.reshape(B, C, pf, pF, ph, pH, pw, pW).permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(1, B, N, pF * pH * pW * C)
    s = torch.nn.functional.pad(s, (0, 0, 0, padded_n - N))
    mine = f32(ttnn_wan_cpp.host_patchify_pad(x.numpy().tobytes(), B, C, F, H, W, pF, pH, pW, padded_n), s.shape)
    check(f"patchify {x.shape}", mine, s.numpy())
    # unpatchify (postprocess_spatial_output_host)
    out_c = C
    spatial_bnd = s.squeeze(0)[:, :N]
    patches = spatial_bnd.reshape(B, pf, ph, pw, pF, pH, pW, out_c)
    ref = patches.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(B, out_c, F, H, W)
    mine = f32(ttnn_wan_cpp.host_unpatchify(s.numpy().tobytes(), B, padded_n, out_c, F, H, W, pF, pH, pW), ref.shape)
    check(f"unpatchify {x.shape}", mine, ref.numpy())
    check(f"patchify-unpatchify round trip {x.shape}", mine, x.numpy())
    # rope (diffusers WanRotaryPosEmbed, then permute and pad)
    rope = WanRotaryPosEmbed(attention_head_dim=128, patch_size=PATCH, max_seq_len=1024)
    cos, sin = rope(x)  # [1, N, 1, 128]
    cos = torch.nn.functional.pad(cos.permute(0, 2, 1, 3), (0, 0, 0, padded_n - N))
    sin = torch.nn.functional.pad(sin.permute(0, 2, 1, 3), (0, 0, 0, padded_n - N))
    mc, ms = ttnn_wan_cpp.host_rope_features(128, F, H, W, pF, pH, pW, padded_n)
    check(f"rope cos {x.shape}", f32(mc, cos.shape), cos.numpy())
    check(f"rope sin {x.shape}", f32(ms, sin.shape), sin.numpy())

# VAE input: latents * std + mean, permute (0, 2, 3, 4, 1), pad channels (to 32), height and width (to the mesh factors)
mean = [float(v) for v in torch.randn(16)]
stdv = [float(abs(v)) + 0.5 for v in torch.randn(16)]
for (B, C, T, H, W, hf, wf) in ((1, 16, 21, 60, 104, 4, 2), (1, 16, 6, 30, 52, 4, 2), (1, 16, 3, 7, 9, 4, 2)):
    torch.manual_seed(2)
    x = torch.randn(B, C, T, H, W)
    m_t = torch.tensor(mean).view(1, C, 1, 1, 1)
    s_t = torch.tensor(stdv).view(1, C, 1, 1, 1)
    ref = (x * s_t + m_t).permute(0, 2, 3, 4, 1)
    cpad = (32 - C % 32) % 32
    ref = torch.nn.functional.pad(ref, (0, cpad))
    hpad, wpad = (hf - H % hf) % hf, (wf - W % wf) % wf
    ref = torch.nn.functional.pad(ref, (0, 0, 0, wpad, 0, hpad))
    data, Hp, Wp, Cp, lh, lw = ttnn_wan_cpp.host_vae_input(x.numpy().tobytes(), B, C, T, H, W, mean, stdv, 32, hf, wf)
    check(f"vae_input {x.shape}", f32(data, (B, T, Hp, Wp, Cp)), ref.numpy())
    assert (Hp, Wp, Cp, lh, lw) == (ref.shape[2], ref.shape[3], ref.shape[4], H, W)

print(f"checked {checked}, mismatches {bad}")
sys.exit(1 if bad else 0)
