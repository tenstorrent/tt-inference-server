#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""Whole pipeline calls (denoising and VAE in one call, as the server runs them), traced against untraced.

Same call as the video runner: default output type, seed 7, 4 steps, the server's prompt. Prints the pixel statistics
and the PSNR of every call against the first untraced one, and writes frame 40 of each as a PNG.
"""

import argparse
import json

import numpy as np
import ttnn
from PIL import Image

from models.tt_dit.pipelines.wan.pipeline_wan import WanPipeline


def to_array(frames):
    a = np.asarray(frames)
    return a.astype(np.float32)


def psnr(a, b, peak):
    mse = float(((a - b) ** 2).mean())
    return float("inf") if mse == 0 else 10 * np.log10(peak * peak / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-region", type=int, default=0)
    ap.add_argument("--no-dynamic-load", action="store_true", help="keep both transformers and the VAE in DRAM (may not fit a T3K)")
    ap.add_argument("--release-between", action="store_true", help="release the traces after every call, so the next traced call captures again")
    ap.add_argument("--recapture", action="store_true", help="release the traces after the first traced call, so the second one captures again with the settled memory layout")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    params = {"trace_region_size": args.trace_region} if args.trace_region else {}
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 4), **params)
    report = {"runs": []}
    try:
        pipe = WanPipeline.create_pipeline(
            mesh_device=mesh,
            checkpoint_name="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            height=480,
            width=832,
            num_frames=81,
            config_overrides={"dynamic_load": False} if args.no_dynamic_load else None,
        )
        ref = None
        addresses = []  # (run, expert index, address of the first weight tensor found) at every weight load

        def first_weight(module):
            for _, parameter in module.named_parameters():
                if getattr(parameter, "data", None) is not None:
                    return parameter.data
            for _, child in module.named_children():
                found = first_weight(child)
                if found is not None:
                    return found
            return None

        current = {"run": None}
        original_prepare = pipe._prepare_transformer

        def logging_prepare(idx):
            original_prepare(idx)
            weight = first_weight(pipe.transformer_states[idx].model)
            addresses.append({"run": current["run"], "expert": idx, "address": weight.buffer_address() if weight is not None else None})

        pipe._prepare_transformer = logging_prepare
        import time

        for name, traced in (("untraced_1", False), ("traced_1", True), ("traced_2", True), ("traced_3", True), ("traced_4", True), ("untraced_2", False)):
            row = {"run": name, "traced": traced}
            current["run"] = name
            t0 = time.perf_counter()
            try:
                frames = pipe(
                    prompts=["a red ball rolling on grass"],
                    num_inference_steps=4,
                    guidance_scale=4.0,
                    guidance_scale_2=3.0,
                    seed=7,
                    traced=traced,
                )
                arr = to_array(frames)
                row["seconds"] = time.perf_counter() - t0
                if args.release_between or (args.recapture and name == "traced_1"):
                    pipe.release_traces()
                row.update(dtype=str(np.asarray(frames).dtype), shape=list(arr.shape), mean=float(arr.mean()), std=float(arr.std()), min=float(arr.min()), max=float(arr.max()))
                peak = 255.0 if arr.max() > 1.5 else 1.0
                if ref is None:
                    ref = arr
                row["psnr_vs_untraced_1"] = psnr(arr, ref, peak)
                frame = arr[0, 40] if arr.ndim == 5 else arr[40]
                frame = (frame * (255 if peak == 1.0 else 1)).clip(0, 255).astype("uint8")
                Image.fromarray(frame).save(f"{args.out}.{name}.png")
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {str(e)[:400]}"
            report["runs"].append(row)
            print(json.dumps(row), flush=True)
        report["weight_addresses"] = addresses
        for a in addresses:
            print("ADDR", json.dumps(a), flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
    json.dump(report, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
