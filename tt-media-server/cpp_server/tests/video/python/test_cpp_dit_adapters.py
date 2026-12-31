# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Device-free checks of cpp_server/python/cpp_dit_adapters, the only Python of
the C++ video worker. tt_dit pipelines are replaced by fakes, so this runs
anywhere with numpy, PIL and pytest.

The rest of the runner layer is C++ and is tested by build/dit_runner_test.

Run: python -m pytest -q tests/video/python   (from cpp_server)
"""

import base64
import io
import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

CPP_SERVER = Path(__file__).resolve().parents[3]
MEDIA_SERVER = CPP_SERVER.parent
sys.path.insert(0, str(CPP_SERVER / "python"))

import cpp_dit_adapters as adapters  # noqa: E402
from cpp_dit_adapters import _common  # noqa: E402


def png_b64(size=(8, 6), color=(255, 0, 0)):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def fake_module(monkeypatch, dotted, **attrs):
    parts = dotted.split(".")
    for i in range(1, len(parts) + 1):
        name = ".".join(parts[:i])
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    module = sys.modules[dotted]
    for key, value in attrs.items():
        monkeypatch.setattr(module, key, value, raising=False)
    return module


class FakePipeline:
    """Records the calls; create_pipeline returns an instance of it."""

    created = []

    def __init__(self, result=None, **kwargs):
        self.result = result
        self.kwargs = kwargs
        self.calls = []

    @classmethod
    def create_pipeline(cls, *args, **kwargs):
        pipe = cls(result=cls.result_for_create, **kwargs)
        cls.created.append((args, kwargs, pipe))
        return pipe

    result_for_create = None

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


def pipeline_class(result):
    return type("P", (FakePipeline,), {"result_for_create": result, "created": []})


FRAMES = np.zeros((1, 2, 4, 6, 3), np.uint8)


# --------------------------------------------------------------------------
# the registry and its match with the C++ models
# --------------------------------------------------------------------------


def cpp_adapter_names():
    """Adapter names the C++ models ask for."""
    models = (CPP_SERVER / "include/runtime/dit/dit_models.hpp").read_text()
    return set(
        re.findall(r'adapterName\(\) const override \{ return "(\w+)"; \}', models)
    )


def test_every_adapter_the_cpp_models_name_exists():
    wanted = cpp_adapter_names()
    assert wanted == {
        "wan_t2v",
        "wan_i2v",
        "wan_anisora",
        "wan_distill",
        "wan_lora",
        "minimax",
        "mochi",
        "ltx",
    }
    assert wanted <= set(adapters.adapter_names()), wanted - set(
        adapters.adapter_names()
    )


def test_every_adapter_is_used_by_a_cpp_model():
    assert set(adapters.adapter_names()) <= cpp_adapter_names()


def test_unknown_adapter_and_double_registration():
    with pytest.raises(ValueError, match="no adapter"):
        adapters.create("nope", None, {})
    with pytest.raises(ValueError, match="already registered"):
        adapters.register("wan_t2v")(lambda mesh, o: None)


def _checked_in_mesh_table() -> dict:
    """tests/unit/dit/dit_meshes.tsv: {runner: {device: [rows, cols]}}. The C++
    test dit_runner_test keeps the C++ runners equal to this file."""
    table: dict = {}
    path = CPP_SERVER / "tests" / "unit" / "dit" / "dit_meshes.tsv"
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        runner, device, rows, cols = line.split()
        table.setdefault(runner, {})[device] = [int(rows), int(cols)]
    return table


def test_cpp_runner_list_and_meshes_match_the_python_server():
    """The checked-in mesh table of the C++ runners equals the Python server's
    config (skipped only when the Python server's config cannot be imported)."""
    sys.path.insert(0, str(MEDIA_SERVER))
    try:
        from config.constants import ModelConfigs, ModelRunners
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Python server config not importable here: {e}")
    finally:
        sys.path.remove(str(MEDIA_SERVER))
    source = (MEDIA_SERVER / "tt_model_runners" / "dit_runners.py").read_text()
    start = source.index("dit_runner_log_map")
    log_map = source[start : source.index("}", start)]
    python_runners = {
        ModelRunners[e].value
        for e in re.findall(r"ModelRunners\.(\w+)\.value", log_map)
        if e != "SP_RUNNER"  # drives an external process, not a tt_dit pipeline
    }
    # LTX-2.3 is a generation runner: runner_fabric maps it to generation_runners.py.
    fabric = (MEDIA_SERVER / "tt_model_runners" / "runner_fabric.py").read_text()
    python_runners |= {
        ModelRunners[e].value
        for e in re.findall(
            r"ModelRunners\.(\w+): lambda wid: __import__\(\s*"
            r'"tt_model_runners\.generation_runners"',
            fabric,
        )
    }
    cpp = _checked_in_mesh_table()
    # The C++ server runs the Wan2.2, MiniMax-H3 and LTX-2.3 runners (the rest of
    # the Python runners are not ported here); each of them must be a Python
    # runner.
    assert set(cpp) == {
        "tt-wan2.2",
        "tt-wan2.2-i2v",
        "tt-wan2.2-i2v-anisora",
        "tt-wan2.2-i2v-distill",
        "tt-wan2.2-i2v-lightning",
        "tt-wan2.2-i2v-lora",
        "tt-minimax-h3-fl2va",
        "tt-minimax-h3-ref2va",
        "tt-minimax-h3-fl2va-lightx2v",
        "tt-minimax-h3-ref2va-lightx2v",
        "tt-minimax-h3-fl2va-hyperflow",
        "tt-minimax-h3-ref2va-hyperflow",
        "tt-minimax-h3-t2va-fasth3",
        "tt-minimax-h3-ref2va-fasth3-omni",
        "tt-ltx-2.3-distilled",
        "tt-mochi-1",
    }
    assert set(cpp) <= python_runners
    expected = {}
    for (runner, device), cfg in ModelConfigs.items():
        if runner.value in cpp:
            expected.setdefault(runner.value, {})[device.value] = list(
                cfg["device_mesh_shape"]
            )
    assert cpp == expected


# --------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------


def test_frames_result_normalizes_what_pipelines_return():
    out = _common.frames_result(FRAMES)
    assert out["kind"] == "frames" and out["frames"].dtype == np.uint8
    assert _common.frames_result([FRAMES[0]])["frames"].shape == (2, 4, 6, 3)
    ints = _common.frames_result(np.zeros((2, 2, 2, 3), np.int16))["frames"]
    assert ints.dtype == np.float32 and ints.flags["C_CONTIGUOUS"]
    from PIL import Image

    pil = [[Image.new("RGB", (6, 4)) for _ in range(3)]]
    assert _common.frames_result(pil)["frames"].shape == (1, 3, 4, 6, 3)
    with pytest.raises(ValueError):
        _common.frames_result([])


def test_images_result_is_png_bytes():
    from PIL import Image

    out = _common.images_result(
        [Image.new("RGB", (4, 4)), np.zeros((1, 4, 6, 3), np.float32)]
    )
    assert out["kind"] == "images"
    assert Image.open(io.BytesIO(out["images"][0])).size == (4, 4)
    assert Image.open(io.BytesIO(out["images"][1])).size == (6, 4)
    assert _common.path_result(["/a.mp4"]) == {"kind": "path", "path": "/a.mp4"}


def test_base64_decoding():
    assert _common.decode_base64("aGVsbG8") == b"hello"  # padding restored
    assert _common.decode_base64("data:text/plain;base64,aGVsbG8=") == b"hello"
    with pytest.raises(ValueError, match="URLs"):
        _common.decode_base64("https://example.com/a.png")
    assert _common.decode_image(png_b64(), size=(4, 2)).size == (4, 2)


# --------------------------------------------------------------------------
# Wan2.2
# --------------------------------------------------------------------------

WAN_OPTIONS = {"checkpoint": "ckpt", "height": 480, "width": 832, "num_frames": 81}


def test_wan_t2v_creates_and_calls_the_pipeline_with_the_cpp_arguments(monkeypatch):
    P = pipeline_class(FRAMES)
    fake_module(monkeypatch, "models.tt_dit.pipelines.wan.pipeline_wan", WanPipeline=P)
    adapter = adapters.create("wan_t2v", "MESH", WAN_OPTIONS)
    assert P.created[0][1] == {
        "mesh_device": "MESH", "checkpoint_name": "ckpt",
        "height": 480, "width": 832, "num_frames": 81,
    }  # fmt: skip
    args = {"prompts": ["a"], "num_inference_steps": 4, "seed": 1, "traced": False}
    result = adapter.call(args)
    kwargs = P.created[0][2].calls[0][1]
    assert kwargs.pop("on_event") is not None  # the stage timer
    assert kwargs == args
    assert result["kind"] == "frames" and result["frames"].shape == (1, 2, 4, 6, 3)
    assert "stages" not in result  # the fake pipeline sent no events


class SectionStart:
    def __init__(self, name):
        self.name = name


class SectionEnd:
    def __init__(self, name):
        self.name = name


class DenoiseStep:  # carries no name, like the real step event
    pass


def test_stage_timer_times_denoising_and_vae_from_the_event_stream(monkeypatch):
    clock = iter([10.0, 14.5, 20.0, 22.0])
    monkeypatch.setattr(_common.time, "monotonic", lambda: next(clock))
    timer = _common.StageTimer()
    for event in (
        SectionStart("t5_encoding"),  # not timed
        SectionStart("denoising"), DenoiseStep(), SectionEnd("denoising"),
        SectionEnd("t5_encoding"),
        SectionStart("vae"), SectionEnd("vae"),
        SectionEnd("never_started"),
    ):  # fmt: skip
        timer(event)
    assert timer.seconds == {"denoising": 4.5, "vae": 2.0}


def test_a_stage_that_never_closed_is_not_reported():
    timer = _common.StageTimer()
    timer(SectionStart("denoising"))
    timer(SectionStart("vae"))
    timer(SectionEnd("denoising"))  # the decode died: no SectionEnd for vae
    assert set(timer.seconds) == {"denoising"}


def test_wan_adapters_return_the_stage_timings_of_the_call(monkeypatch):
    class TimedPipeline(FakePipeline):
        def __call__(self, *args, on_event=None, **kwargs):
            for event in (
                SectionStart("denoising"), SectionEnd("denoising"),
                SectionStart("vae"), SectionEnd("vae"),
            ):  # fmt: skip
                on_event(event)
            return super().__call__(*args, **kwargs)

    P = type("P", (TimedPipeline,), {"result_for_create": FRAMES, "created": []})
    fake_module(monkeypatch, "models.tt_dit.pipelines.wan.pipeline_wan", WanPipeline=P)
    result = adapters.create("wan_t2v", "MESH", WAN_OPTIONS).call({"prompts": ["a"]})
    assert set(result["stages"]) == {"denoising", "vae"}
    assert all(seconds >= 0 for seconds in result["stages"].values())


@dataclass
class ImagePrompt:
    image: object
    frame_pos: int


def test_wan_i2v_turns_image_prompts_into_pipeline_objects(monkeypatch):
    P = pipeline_class(FRAMES)
    fake_module(
        monkeypatch, "models.tt_dit.pipelines.wan.pipeline_wan_i2v",
        WanPipelineI2V=P, ImagePrompt=ImagePrompt,
    )  # fmt: skip
    adapter = adapters.create("wan_i2v", "MESH", WAN_OPTIONS)
    assert P.created[0][1]["checkpoint_name"] == "ckpt"
    adapters.create("wan_i2v", "MESH", {"num_frames": 81})
    assert "checkpoint_name" not in P.created[1][1]  # the pipeline's own default
    adapter.call(
        {"prompts": ["a"], "image_prompts": [{"image": png_b64(), "frame_pos": -1}]}
    )
    kwargs = P.created[0][2].calls[0][1]
    assert "image_prompts" not in kwargs
    assert kwargs["on_event"] is not None  # the stage timer
    (prompt,) = kwargs["image_prompt"]
    assert prompt.frame_pos == -1 and prompt.image.size == (8, 6)


@pytest.mark.parametrize(
    "sizes, built",
    [
        # No size: the pipeline builds every size its policy serves.
        ({}, {}),
        (
            {"resolutions": [[1280, 720], [720, 1280]]},
            {"resolutions": [(1280, 720), (720, 1280)]},
        ),
    ],
)
def test_wan_i2v_builds_the_sizes_it_is_given(monkeypatch, sizes, built):
    P = pipeline_class(FRAMES)
    fake_module(
        monkeypatch, "models.tt_dit.pipelines.wan.pipeline_wan_i2v",
        WanPipelineI2V=P, ImagePrompt=ImagePrompt,
    )  # fmt: skip
    options = {"checkpoint": "ckpt", "num_frames": 81, **sizes}
    adapter = adapters.create("wan_i2v", "MESH", options)
    assert P.created[0][1] == {
        "mesh_device": "MESH", "checkpoint_name": "ckpt", "num_frames": 81, **built,
    }  # fmt: skip
    adapter.call(
        {
            "prompts": ["a"],
            "width": 720,
            "height": 1280,
            "image_prompts": [{"image": png_b64(), "frame_pos": 0}],
        }
    )
    kwargs = P.created[0][2].calls[0][1]
    assert (kwargs["width"], kwargs["height"]) == (720, 1280)


@pytest.mark.parametrize(
    "name, dotted, cls",
    [
        (
            "wan_anisora",
            "models.tt_dit.experimental.pipelines.pipeline_anisora",
            "AniSoraPipeline",
        ),
        (
            "wan_distill",
            "models.tt_dit.experimental.pipelines.pipeline_wan_distill",
            "WanDistillPipelineI2V",
        ),
    ],
)
def test_wan_anisora_and_distill_create_the_pipeline_and_pass_images(
    monkeypatch, name, dotted, cls
):
    P = pipeline_class(FRAMES)
    fake_module(monkeypatch, dotted, **{cls: P})
    fake_module(
        monkeypatch, "models.tt_dit.pipelines.wan.pipeline_wan_i2v",
        ImagePrompt=ImagePrompt,
    )  # fmt: skip
    adapter = adapters.create(name, "MESH", WAN_OPTIONS)
    assert P.created[0][1] == {
        "mesh_device": "MESH", "checkpoint_name": "ckpt",
        "height": 480, "width": 832, "num_frames": 81,
    }  # fmt: skip
    adapter.call(
        {
            "prompts": ["a"], "num_inference_steps": 8, "guidance_scale": 3.5,
            "image_prompts": [{"image": png_b64(), "frame_pos": 0}],
        }
    )  # fmt: skip
    kwargs = P.created[0][2].calls[0][1]
    assert "image_prompts" not in kwargs
    assert kwargs["num_inference_steps"] == 8 and kwargs["guidance_scale"] == 3.5
    (prompt,) = kwargs["image_prompt"]
    assert prompt.frame_pos == 0 and prompt.image.size == (8, 6)


def _fake_lora_pipeline(monkeypatch):
    seen = {}

    class Lora(FakePipeline):
        def __init__(self, device, config, lora_high, lora_low):
            super().__init__(FRAMES)
            seen.update(device=device, config=config, high=lora_high, low=lora_low)

        @staticmethod
        def default_config(**kwargs):
            seen["config_kwargs"] = kwargs
            return "CONFIG"

    fake_module(
        monkeypatch, "models.tt_dit.experimental.pipelines.pipeline_wan_lora",
        WanPipelineI2VLora=Lora,
    )  # fmt: skip
    fake_module(
        monkeypatch,
        "models.tt_dit.pipelines.wan.pipeline_wan_i2v",
        ImagePrompt=ImagePrompt,
    )
    return seen


def test_wan_lora_passes_the_paths_the_cpp_model_read_from_the_environment(
    monkeypatch,
):
    seen = _fake_lora_pipeline(monkeypatch)
    options = {**WAN_OPTIONS, "lora_high": "/h", "lora_low": "/l"}
    adapters.create("wan_lora", "MESH", options)
    assert seen["high"] == "/h" and seen["low"] == "/l"
    assert seen["config"] == "CONFIG" and seen["device"] == "MESH"
    # No Lightning switches: the shared defaults of the I2V config stay.
    assert seen["config_kwargs"] == {
        "mesh_device": "MESH", "checkpoint_name": "ckpt",
        "height": 480, "width": 832, "num_frames": 81,
    }  # fmt: skip


def test_wan_lightning_downloads_missing_adapters_and_turns_cfg_off(monkeypatch):
    seen = _fake_lora_pipeline(monkeypatch)
    downloads = []
    fake_module(
        monkeypatch, "huggingface_hub",
        hf_hub_download=lambda repo_id, filename: downloads.append(filename) or f"/dl/{filename}",
    )  # fmt: skip
    options = {
        **WAN_OPTIONS, "lora_high": "/mine/high", "cfg_enabled": False,
        "boundary_ratio": 0.875, "download_repo": "r", "download_high": "h", "download_low": "l",
    }  # fmt: skip
    adapters.create("wan_lora", "MESH", options)
    assert (
        seen["high"] == "/mine/high" and seen["low"] == "/dl/l" and downloads == ["l"]
    )
    assert seen["config_kwargs"]["cfg_enabled"] is False
    assert seen["config_kwargs"]["config_overrides"] == {"boundary_ratio": 0.875}


# --------------------------------------------------------------------------
# LTX-2.3
# --------------------------------------------------------------------------


def test_ltx_returns_the_path_the_pipeline_wrote(monkeypatch):
    calls = []

    class Ltx:
        @staticmethod
        def create_pipeline(**kwargs):
            calls.append(kwargs)
            return Ltx()

        def generate(self, prompt, **kwargs):
            calls.append((prompt, kwargs))
            return kwargs["output_path"]

    fake_module(
        monkeypatch,
        "models.tt_dit.pipelines.ltx.pipeline_ltx_distilled",
        LTXDistilledPipeline=Ltx,
    )
    fake_module(
        monkeypatch, "models.tt_dit.utils.ltx", default_ltx_gemma=lambda: "/gemma"
    )
    fake_module(monkeypatch, "ttnn", Topology=types.SimpleNamespace(Ring="Ring"))
    options = {
        "checkpoint": "c",
        "traced": True,
        "num_frames": 153,
        "height": 1088,
        "width": 1920,
        "fps": 25.0,
    }
    adapter = adapters.create("ltx", "MESH", options)
    assert calls[0] == {
        "mesh_device": "MESH", "checkpoint_name": "c", "gemma_path": "/gemma",
        "sp_axis": 1, "tp_axis": 0, "num_links": 2, "dynamic_load": False,
        "topology": "Ring", "is_fsdp": False, "traced": True,
        "num_frames": 153, "height": 1088, "width": 1920, "fps": 25.0,
        "image_conditioning": False,
    }  # fmt: skip
    result = adapter.call({"prompt": "x", "output_path": "/o/a.mp4", "seed": 1})
    assert result == {"kind": "path", "path": "/o/a.mp4"}
    assert calls[1] == ("x", {"output_path": "/o/a.mp4", "seed": 1})


# --------------------------------------------------------------------------
# MiniMax-H3
# --------------------------------------------------------------------------


# --- device_check (deep canary probe) ---------------------------------------
# The ttnn calls need a device; what is checked here is the arithmetic and the
# detection of a wrong chip, with torch only.


def test_device_check_values_are_exact_and_distinct_per_chip():
    torch = pytest.importorskip("torch")
    from cpp_dit_adapters import device_check

    host, expected = device_check._expected_and_input(32, 99)
    assert host.dtype == torch.bfloat16 and tuple(host.shape) == (32, 1, 32, 32)
    # bfloat16 holds every input exactly, so the doubled values are exact too.
    exact = torch.arange(32).float().add(99).reshape(32, 1, 1, 1)
    assert torch.equal(host.float(), exact.expand(32, 1, 32, 32))
    assert len({float(expected[chip, 0, 0, 0]) for chip in range(32)}) == 32
    tiles = {chip: expected[chip].clone() for chip in range(32)}
    assert device_check.wrong_chips(tiles, expected) == []


def test_device_check_names_the_wrong_chip():
    pytest.importorskip("torch")
    from cpp_dit_adapters import device_check

    host, expected = device_check._expected_and_input(8, 5)
    tiles = {chip: expected[chip].clone() for chip in range(8)}
    tiles[3][0, 7, 7] += 2  # one value of chip 3 is off
    assert device_check.wrong_chips(tiles, expected) == [3]
    # A chip that did not compute returns its input.
    stale = {chip: host[chip].float() for chip in range(8)}
    assert device_check.wrong_chips(stale, expected) == list(range(8))
    # A tile with the wrong number of values is wrong; the leading dimension a chip
    # keeps ((1, 1, 32, 32) for a (1, 32, 32) shard) is not.
    assert device_check.wrong_chips({2: expected[2][:, :16]}, expected) == [2]
    kept = {chip: expected[chip].reshape(1, 1, 32, 32) for chip in range(8)}
    assert device_check.wrong_chips(kept, expected) == []
    # On a mesh across hosts a rank reads only its own chips.
    mine = {chip: expected[chip].clone() for chip in (4, 5, 6, 7)}
    assert device_check.wrong_chips(mine, expected) == []


def test_mochi_stacks_pil_frames(monkeypatch):
    from PIL import Image

    P = pipeline_class([[Image.new("RGB", (6, 4)) for _ in range(3)]])
    fake_module(
        monkeypatch, "models.tt_dit.pipelines.mochi.pipeline_mochi", MochiPipeline=P
    )
    adapter = adapters.create("mochi", "MESH", {"checkpoint": "m"})
    assert P.created[0][1] == {"mesh_device": "MESH", "checkpoint_name": "m"}
    result = adapter.call({"prompts": ["x"]})
    assert result["frames"].shape == (1, 3, 4, 6, 3)


def test_i2v_dbcache_switch(monkeypatch):
    """WAN22_I2V_DBCACHE=0 builds the I2V pipeline without its default DBCache
    (it does not fit the DRAM of a T3K); unset or any other value keeps the default."""
    from cpp_dit_adapters import wan

    monkeypatch.delenv("WAN22_I2V_DBCACHE", raising=False)
    assert wan.i2v_cache_kwargs() == {}
    monkeypatch.setenv("WAN22_I2V_DBCACHE", "1")
    assert wan.i2v_cache_kwargs() == {}
    monkeypatch.setenv("WAN22_I2V_DBCACHE", "0")
    assert wan.i2v_cache_kwargs() == {"config_overrides": {"cache_config": None}}


def minimax_output(video_format="rgb_float"):
    import torch

    video = (
        torch.zeros(1, 3, 2, 4, 6)
        if video_format == "rgb_float"
        else np.zeros((2, 6, 4), np.uint8)
    )
    return types.SimpleNamespace(
        video=video, audio=torch.zeros(1, 2, 100), sampling_rate=16000,
        fps=24.0, video_format=video_format,
    )  # fmt: skip


def test_minimax_maps_the_cpp_call_to_the_pipeline(monkeypatch):
    P = pipeline_class(minimax_output())
    fake_module(
        monkeypatch,
        "models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3",
        MiniMaxH3Pipeline=P,
    )
    refs = {}
    fake_module(
        monkeypatch, "models.tt_dit.pipelines.minimax_h3.packing_ref2va",
        MiniMaxH3Reference=lambda **kw: refs.setdefault("made", []).append(kw) or kw,
        decode_reference_audio=lambda p: ("wave", 16000),
        reference_from_video_file=lambda p, with_audio: ("video", with_audio),
    )  # fmt: skip
    options = {
        "pipeline": "h3", "task": "ref2va", "weights_dir": None, "dit_fsdp": True,
        "trace_denoise": None, "bucket_denoise": None,
    }  # fmt: skip
    adapter = adapters.create("minimax", "MESH", options)
    assert P.created[0][1]["task"] == "ref2va" and "lora_path" not in P.created[0][1]
    result = adapter.call(
        {
            "prompt": "x", "num_frames": 124, "aspect_ratio": [16, 9], "height": None,
            "width": None, "num_inference_steps": 50, "seed": 3,
            "first_image": png_b64(),
            "references": {
                "images": [png_b64()], "videos": ["VklE", "VklE"],
                "use_audio": [False, True], "audios": ["QVVE"],
            },
        }
    )  # fmt: skip
    args, kwargs = P.created[0][2].calls[0]
    assert args == ("x",) and kwargs["aspect_ratio"] == (16, 9)
    assert kwargs["image"].size == (8, 6) and kwargs["last_image"] is None
    assert kwargs["references"][0]["image"].size == (8, 6)
    assert kwargs["references"][1:] == [
        ("video", False),
        ("video", True),
        {"audio": "wave", "sample_rate": 16000},
    ]
    assert result["kind"] == "av" and result["frames"].shape == (2, 4, 6, 3)
    assert result["frames"].dtype == np.float32 and result["audio"].shape == (2, 100)
    assert result["sampling_rate"] == 16000 and result["pixel_format"] == "rgb24"


def test_minimax_variants_and_planar_video(monkeypatch):
    P = pipeline_class(minimax_output("yuv420"))
    fake_module(
        monkeypatch, "models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo",
        MiniMaxH3TurboPipeline=P,
    )  # fmt: skip
    options = {
        "pipeline": "turbo", "task": "t2va", "weights_dir": "/w", "dit_fsdp": False,
        "trace_denoise": False, "bucket_denoise": None, "lora_path": "/l",
        "video_shift": 6.0, "audio_shift": 3.0,
    }  # fmt: skip
    adapter = adapters.create("minimax", "MESH", options)
    assert (
        P.created[0][1]["video_shift"] == 6.0 and P.created[0][1]["lora_path"] == "/l"
    )
    result = adapter.call({"prompt": "x", "aspect_ratio": [16, 9]})
    assert result["pixel_format"] == "yuv420p" and result["frames"].dtype == np.uint8


def test_minimax_hyperflow_uses_its_own_pipeline(monkeypatch):
    Turbo, HyperFlow = pipeline_class(None), pipeline_class(None)
    fake_module(
        monkeypatch, "models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo",
        MiniMaxH3TurboPipeline=Turbo, MiniMaxH3HyperFlowPipeline=HyperFlow,
    )  # fmt: skip
    options = {
        "pipeline": "hyperflow", "task": "ref2va", "weights_dir": "/w", "dit_fsdp": True,
        "trace_denoise": False, "bucket_denoise": None, "lora_path": "/l",
    }  # fmt: skip
    adapters.create("minimax", "MESH", options)
    assert not Turbo.created
    kwargs = HyperFlow.created[0][1]
    assert kwargs["lora_path"] == "/l" and kwargs["task"] == "ref2va"
    # The pipeline takes the checkpoint's shifts when none is passed.
    assert "video_shift" not in kwargs and "audio_shift" not in kwargs


def test_minimax_fasth3_pipelines(monkeypatch):
    fast, pdd = pipeline_class(minimax_output()), pipeline_class(minimax_output())
    fake_module(
        monkeypatch, "models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_fast",
        MiniMaxH3FastPipeline=fast,
    )  # fmt: skip
    fake_module(
        monkeypatch, "models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_pdd",
        MiniMaxH3PDDPipeline=pdd,
    )  # fmt: skip
    options = {
        "pipeline": "fast", "task": "t2va", "weights_dir": "/w", "dit_fsdp": False,
        "trace_denoise": None, "bucket_denoise": None, "lora_path": "/l",
    }  # fmt: skip
    adapters.create("minimax", "MESH", options)
    assert fast.created[0][1]["lora_path"] == "/l"
    assert "video_shift" not in fast.created[0][1]

    options = {
        "pipeline": "pdd", "task": "ref2va", "weights_dir": "/w", "dit_fsdp": True,
        "trace_denoise": None, "bucket_denoise": None, "pdd_export_dir": "/e",
    }  # fmt: skip
    adapters.create("minimax", "MESH", options)
    assert pdd.created[0][1]["pdd_export_dir"] == "/e"
    assert pdd.created[0][1]["task"] == "ref2va" and not fast.created[1:]


def test_minimax_preset(monkeypatch):
    fake_module(monkeypatch, "ttnn", Topology=types.SimpleNamespace(Ring="Ring"))
    seen = []
    fake_module(
        monkeypatch, "models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3",
        resolve_mesh_preset=lambda shape: seen.append(shape) or {"topology": "Ring", "trace_denoise": True},
    )  # fmt: skip
    assert adapters.minimax_preset(4, 32) == {"ring": True, "trace_denoise": True}
    assert seen == [(4, 32)]
