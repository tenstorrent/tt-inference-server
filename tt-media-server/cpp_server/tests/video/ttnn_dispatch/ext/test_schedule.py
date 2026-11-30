#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""The C++ noise schedule against tt_dit's Schedule.from_scheduler (diffusers UniPC with flow sigmas): exact equality of sigmas, alphas and
timesteps for many step counts and shifts. No device needed."""

import sys

import ttnn  # noqa: F401  (registers the ttnn types the extension uses)
import ttnn_wan_cpp
from diffusers import UniPCMultistepScheduler
from models.tt_dit.solvers.schedule import Schedule

sched = UniPCMultistepScheduler.from_pretrained("Wan-AI/Wan2.2-T2V-A14B-Diffusers", subfolder="scheduler", flow_shift=5.0)
checked = bad = 0
for shift in (5.0, 12.0, 3.0, 1.0, 8.5):
    sched.register_to_config(flow_shift=shift)
    for steps in (1, 2, 3, 4, 5, 8, 10, 20, 30, 40, 50, 100):
        ref = Schedule.from_scheduler(sched, steps)
        sig, alph, ts = ttnn_wan_cpp.make_flow_schedule(steps, shift, sched.config.num_train_timesteps)
        checked += 1
        if tuple(sig) != ref.sigmas or tuple(alph) != ref.alphas or tuple(ts) != ref.timesteps:
            bad += 1
            if bad < 5:
                print("MISMATCH", shift, steps, tuple(sig)[:3], ref.sigmas[:3], tuple(ts)[:3], ref.timesteps[:3])
print(f"checked {checked}, mismatches {bad}")
sys.exit(1 if bad else 0)
