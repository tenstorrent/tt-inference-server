# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Wan2.2 adapters (tt_model_runners/dit_runners.py TTWan22*Runner)."""

from __future__ import annotations

import os

from . import register
from ._common import Adapter, StageTimer, decode_image, frames_result


def _shape(o: dict) -> dict:
    """One (height, width), a list of (width, height) resolutions, or neither:
    then the pipeline builds every size tt-metal's policy serves on the mesh."""
    shape = {"num_frames": o["num_frames"]}
    if "height" in o:
        shape.update(height=o["height"], width=o["width"])
    if "resolutions" in o:
        shape["resolutions"] = [tuple(size) for size in o["resolutions"]]
    return shape


def _run(pipeline, kwargs: dict) -> dict:
    """One pipeline call, timing its denoising and VAE stages."""
    timer = StageTimer()
    frames = pipeline(**kwargs, on_event=timer)
    return frames_result(frames, stages=timer.seconds)


def _image_prompts(args: dict) -> list:
    from models.tt_dit.pipelines.wan.pipeline_wan_i2v import ImagePrompt

    return [
        ImagePrompt(image=decode_image(e["image"]), frame_pos=e["frame_pos"])
        for e in args.get("image_prompts", [])
    ]


def _call_with_images(pipeline):
    """args -> pipeline(**kwargs) with image_prompts as ImagePrompt objects."""

    def run(args: dict) -> dict:
        kwargs = {k: v for k, v in args.items() if k != "image_prompts"}
        kwargs["image_prompt"] = _image_prompts(args)
        return _run(pipeline, kwargs)

    return run


@register("wan_t2v")
def wan_t2v(mesh, o: dict) -> Adapter:
    from models.tt_dit.pipelines.wan.pipeline_wan import WanPipeline

    pipeline = WanPipeline.create_pipeline(
        mesh_device=mesh, checkpoint_name=o["checkpoint"], **_shape(o)
    )
    return Adapter(lambda args: _run(pipeline, args), pipeline)


def i2v_cache_kwargs() -> dict:
    """WAN22_I2V_DBCACHE=0 builds the I2V pipeline without its default DBCache.

    The pipeline caches residuals by default (about 2x faster on a Blackhole
    galaxy), which needs DRAM that a T3K does not have: warmup fails with an
    out-of-memory error. Unset keeps the pipeline default. The Python server's
    I2V runner reads the same variable."""
    if os.environ.get("WAN22_I2V_DBCACHE") == "0":
        return {"config_overrides": {"cache_config": None}}
    return {}


def _i2v_checkpoint(o: dict) -> dict:
    """The checkpoint the C++ model resolved (MODEL_WEIGHTS_DIR when weights are
    mounted). Without it the I2V pipelines look their repo id up in the
    container's Hugging Face cache, which mounted weights do not fill."""
    return {"checkpoint_name": o["checkpoint"]} if o.get("checkpoint") else {}


@register("wan_i2v")
def wan_i2v(mesh, o: dict) -> Adapter:
    from models.tt_dit.pipelines.wan.pipeline_wan_i2v import WanPipelineI2V

    pipeline = WanPipelineI2V.create_pipeline(
        mesh_device=mesh, **_i2v_checkpoint(o), **_shape(o), **i2v_cache_kwargs()
    )
    return Adapter(_call_with_images(pipeline), pipeline)


@register("wan_anisora")
def wan_anisora(mesh, o: dict) -> Adapter:
    from models.tt_dit.experimental.pipelines.pipeline_anisora import AniSoraPipeline

    pipeline = AniSoraPipeline.create_pipeline(
        mesh_device=mesh, **_i2v_checkpoint(o), **_shape(o)
    )
    return Adapter(_call_with_images(pipeline), pipeline)


@register("wan_distill")
def wan_distill(mesh, o: dict) -> Adapter:
    from models.tt_dit.experimental.pipelines.pipeline_wan_distill import (
        WanDistillPipelineI2V,
    )

    pipeline = WanDistillPipelineI2V.create_pipeline(
        mesh_device=mesh, **_i2v_checkpoint(o), **_shape(o)
    )
    return Adapter(_call_with_images(pipeline), pipeline)


@register("wan_lora")
def wan_lora(mesh, o: dict) -> Adapter:
    """I2V with LoRA adapters. create_pipeline cannot forward LoRA stacks, so
    the config is built and the pipeline constructed directly. A missing path
    is downloaded from o["download_repo"] when the C++ model names one."""
    from models.tt_dit.experimental.pipelines.pipeline_wan_lora import (
        WanPipelineI2VLora,
    )

    high, low = o.get("lora_high"), o.get("lora_low")
    if o.get("download_repo") and not (high and low):
        from huggingface_hub import hf_hub_download

        high = high or hf_hub_download(
            repo_id=o["download_repo"], filename=o["download_high"]
        )
        low = low or hf_hub_download(
            repo_id=o["download_repo"], filename=o["download_low"]
        )
    extra = {}
    if o.get("cfg_enabled") is False:
        extra["cfg_enabled"] = False
    if "boundary_ratio" in o:
        extra["config_overrides"] = {"boundary_ratio": o["boundary_ratio"]}
    config = WanPipelineI2VLora.default_config(
        mesh_device=mesh, **_i2v_checkpoint(o), **_shape(o), **extra
    )
    pipeline = WanPipelineI2VLora(
        device=mesh, config=config, lora_high=high, lora_low=low
    )
    return Adapter(_call_with_images(pipeline), pipeline)
