#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""One Wan2.2 transformer block's op sequence from Python (twin of block_cpp.cpp).

Per-chip shapes of the 832x480x81 T3K run (SP=2, TP=4): N=16384 tokens, 10 heads of 128, D=5120 gathered / 1280 per chip,
FFN 3456 per chip, prompt L=512. Random weights, no CCL: this measures the host cost of the block's own ops with real
sizes, not the numbers of the model. Prints the host time to enqueue one block and the time until the device is done.
"""

import argparse
import json
import time

import ttnn

N, D_FULL, D, HEADS, HD, FFN, L = 16384, 5120, 1280, 10, 128, 3456, 512
BF16, TILE = ttnn.bfloat16, ttnn.TILE_LAYOUT


def build(mesh):
    def t(*shape):
        return ttnn.ones(shape, dtype=BF16, layout=TILE, device=mesh)

    w = {
        "x": t(1, 1, N, D),
        "x_full": t(1, 1, N, D_FULL),
        "prompt": t(1, 1, L, D_FULL),
        "w_qkv": t(1, 1, D_FULL, 3 * D),
        "w_out": t(1, 1, D, D),
        "w_q2": t(1, 1, D_FULL, D),
        "w_kv2": t(1, 1, D_FULL, 2 * D),
        "w_ff1": t(1, 1, D_FULL, FFN),
        "w_ff2": t(1, 1, FFN, D),
        "scale": t(1, 1, 1, D),
        "shift": t(1, 1, 1, D),
        "gate": t(1, 1, 1, D),
    }
    return w


def block(w):
    x = w["x"]
    # norm1 + modulation
    n1 = ttnn.layer_norm(x, epsilon=1e-6)
    n1 = ttnn.add(ttnn.multiply(n1, w["scale"]), w["shift"])
    # self attention (its input is the gathered activation in the real model)
    qkv = ttnn.matmul(w["x_full"], w["w_qkv"])
    q, k, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=HEADS, num_kv_heads=HEADS, transpose_k_heads=False)
    a = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=False)
    a = ttnn.transformer.concatenate_heads(a)
    a = ttnn.matmul(a, w["w_out"])
    x = ttnn.addcmul(x, a, w["gate"])
    # cross attention
    n2 = ttnn.layer_norm(x, epsilon=1e-6)
    q2 = ttnn.matmul(w["x_full"], w["w_q2"])
    kv2 = ttnn.matmul(w["prompt"], w["w_kv2"])
    q2 = ttnn.reshape(q2, (1, N, HEADS, HD))
    q2 = ttnn.transpose(q2, 1, 2)
    kv2 = ttnn.reshape(kv2, (1, L, 2 * HEADS, HD))
    kv2 = ttnn.transpose(kv2, 1, 2)
    k2 = ttnn.slice(kv2, [0, 0, 0, 0], [1, HEADS, L, HD])
    v2 = ttnn.slice(kv2, [0, HEADS, 0, 0], [1, 2 * HEADS, L, HD])
    a2 = ttnn.transformer.scaled_dot_product_attention(q2, k2, v2, is_causal=False)
    a2 = ttnn.transformer.concatenate_heads(a2)
    a2 = ttnn.matmul(a2, w["w_out"])
    x = ttnn.add(x, ttnn.reshape(a2, (1, 1, N, D)))
    # FFN
    n3 = ttnn.layer_norm(x, epsilon=1e-6)
    n3 = ttnn.add(ttnn.multiply(n3, w["scale"]), w["shift"])
    h = ttnn.matmul(w["x_full"], w["w_ff1"])
    h = ttnn.gelu(h)
    h = ttnn.matmul(h, w["w_ff2"])
    return ttnn.addcmul(x, h, w["gate"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=40)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 4))
    rows = []
    try:
        w = build(mesh)
        for _ in range(2):  # compile
            block(w)
        ttnn.synchronize_device(mesh)
        for rep in range(args.repeat):
            t0 = time.perf_counter()
            for _ in range(args.blocks):
                out = block(w)
            t1 = time.perf_counter()
            ttnn.synchronize_device(mesh)
            t2 = time.perf_counter()
            rows.append({"rep": rep, "blocks": args.blocks, "host_ms_per_block": 1e3 * (t1 - t0) / args.blocks, "total_ms_per_block": 1e3 * (t2 - t0) / args.blocks})
            print(json.dumps(rows[-1]), flush=True)
            del out
    finally:
        ttnn.close_mesh_device(mesh)
    json.dump({"lang": "python", "rows": rows}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
