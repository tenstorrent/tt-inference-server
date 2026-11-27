#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""Where does the noise of a traced Wan2.2 run come from: the denoising loop or the VAE?

Same seed and prompt, 4 steps. Compares the latents (before the VAE) of an untraced run with those of traced runs,
then decodes the same latents with the VAE in different orders (before any trace exists, after traced runs).
Prints relative error and correlation of every pair, and the pixel statistics of every decoded video.
"""

import argparse
import json
import time

import numpy as np
import ttnn
import torch

from models.tt_dit.pipelines.events import PipelineEventCallback  # noqa: F401
from models.tt_dit.pipelines.wan.pipeline_wan import WanPipeline


def stats(name, x):
    x = np.asarray(x, dtype=np.float64)
    return {"name": name, "shape": list(x.shape), "mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()), "max": float(x.max())}


def compare(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    rel = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return {"rel_err": rel, "cosine": cos}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--trace-region", type=int, default=150000000, help="0 = what the server uses (no argument)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    params = {"trace_region_size": args.trace_region} if args.trace_region else {}
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 4), **params)
    report_errors = {}
    report = {"stats": [], "compare": {}}
    try:
        pipe = WanPipeline.create_pipeline(
            mesh_device=mesh, checkpoint_name="Wan-AI/Wan2.2-T2V-A14B-Diffusers", height=480, width=832, num_frames=81
        )

        def latents(traced, seed=7):
            out = pipe(
                prompts=["A red ball rolls across a green field"],
                num_inference_steps=args.steps,
                guidance_scale=4.0,
                guidance_scale_2=3.0,
                seed=seed,
                traced=traced,
                output_type="latent",
            )
            ttnn.synchronize_device(mesh)
            return out.float().cpu().numpy()

        def decode(lat):
            v = pipe._decode_latents(torch.from_numpy(lat).to(torch.bfloat16), output_type="np", on_event=lambda e: None, size=(832, 480))
            return np.asarray(v, dtype=np.float32)

        lat = {}
        lat["u1"] = latents(False)  # untraced reference
        vid = {"u1_decoded_first": decode(lat["u1"])}  # VAE before any trace exists
        lat["u2"] = latents(False)  # untraced again (is the device deterministic?)
        for name in ("t1", "t2"):  # traced: capture run, then replay
            try:
                lat[name] = latents(True)
            except Exception as e:  # a failed capture is a result too
                report_errors[name] = f"{type(e).__name__}: {str(e)[:400]}"
        report["errors"] = report_errors
        vid["u1_decoded_after_trace"] = decode(lat["u1"])  # same latents, VAE after traces exist
        traced_key = "t2" if "t2" in lat else ("t1" if "t1" in lat else None)
        if traced_key:
            vid["t2_decoded"] = decode(lat[traced_key])
        lat["u3"] = latents(False)  # untraced after traces exist
        vid["u3_decoded"] = decode(lat["u3"])

        for k, v in lat.items():
            report["stats"].append(stats("latent_" + k, v))
        for k, v in vid.items():
            report["stats"].append(stats("video_" + k, v))
        for a, b in [("u2", "u1"), ("t1", "u1"), ("t2", "u1"), ("t2", "t1"), ("u3", "u1")]:
            if a not in lat or b not in lat:
                continue
            report["compare"][f"latent {a} vs {b}"] = compare(lat[a], lat[b])
        from PIL import Image

        for key in ("u1_decoded_first", "t2_decoded"):
            if key in vid:
                frame = (vid[key][0, 40] * 255).clip(0, 255).astype("uint8")
                Image.fromarray(frame).save(f"{args.out}.{key}.png")
        for a, b in [
            ("u1_decoded_after_trace", "u1_decoded_first"),
            ("t2_decoded", "u1_decoded_first"),
            ("u3_decoded", "u1_decoded_first"),
        ]:
            if a not in vid:
                continue
            report["compare"][f"video {a} vs {b}"] = compare(vid[a], vid[b])
    finally:
        ttnn.close_mesh_device(mesh)
    json.dump(report, open(args.out, "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
