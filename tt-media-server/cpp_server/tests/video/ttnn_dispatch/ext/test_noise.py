#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""The C++ torch.randn (seed, float32) against torch, bit for bit, for the latent shapes of Wan2.2 and others. No device needed."""

import sys

import numpy as np
import torch

import ttnn  # noqa: F401  (registers the ttnn types the extension uses)
import ttnn_wan_cpp

shapes = [(1, 16, 21, 60, 104), (1, 16, 21, 90, 160), (1, 16, 31, 40, 80), (1, 16, 6, 30, 52), (1, 16, 2, 6, 6), (5, 7, 9), (16,), (17,), (31,), (1000,)]
seeds = [0, 1, 7, 42, 123, 99999, 2**31 + 5]
bad = checked = 0
for shape in shapes:
    for seed in seeds:
        mine = np.frombuffer(ttnn_wan_cpp.torch_randn(seed, list(shape)), dtype=np.float32)
        torch.manual_seed(seed)
        ref = torch.randn(shape, dtype=torch.float32).numpy().reshape(-1)
        checked += 1
        if not np.array_equal(mine, ref):
            bad += 1
            print("MISMATCH", shape, seed, int((mine != ref).sum()))
print(f"checked {checked}, mismatches {bad}")
sys.exit(1 if bad else 0)
