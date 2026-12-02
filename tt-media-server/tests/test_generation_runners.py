# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""What the generations API's runners pass their tt_dit pipelines, and the
warmup requests they build. The pipelines are stubs; the runner module is
loaded against fake tt-metal modules, as in test_video_stage_metrics_wiring."""

import importlib.util
import pathlib
import queue
import sys
from io import BytesIO
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from device_workers.encode_stage import EncodeStage
from domain.flux3_image_klein_request import Flux3ImageKleinRequest
from domain.flux2_klein_4b_request import Flux2klein4bRequest
from domain.ltx23_distilled_request import Ltx23DistilledRequest
from domain.ideogram4_request import Ideogram4Request
from domain.image_output import PendingImage
from domain.minimax_h3_image_request import (
    H3_IMAGE_REFERENCE_AREA_LIMIT,
    MiniMaxH3ImageRequest,
)
from domain.minimax_h3_request import (
    MiniMaxH3FL2VARequest,
    MiniMaxH3Ref2VARequest,
)
from domain.qwen_image_edit_2511_request import QwenImageEdit2511Request
from domain.wan22_i2v_a14b_request import (
    WAN_NEGATIVE_PROMPT,
    WAN_SIZES,
    Wan22i2vA14bRequest,
)
from PIL import Image

_RUNNERS = Path(__file__).resolve().parent.parent / "tt_model_runners"

_TT_METAL_MODULES = (
    "models",
    "models.common",
    "models.common.utility_functions",
    "models.tt_dit",
    "models.tt_dit.pipelines",
    "models.tt_dit.pipelines.flux1",
    "models.tt_dit.pipelines.flux1.pipeline_flux1",
    "models.tt_dit.pipelines.flux1.pipeline_flux1_kontext",
    "models.tt_dit.pipelines.minimax_h3",
    "models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3",
    "models.tt_dit.pipelines.mochi",
    "models.tt_dit.pipelines.mochi.pipeline_mochi",
    "models.tt_dit.pipelines.motif",
    "models.tt_dit.pipelines.motif.pipeline_motif",
    "models.tt_dit.pipelines.qwenimage",
    "models.tt_dit.pipelines.qwenimage.pipeline_qwenimage",
    "models.tt_dit.pipelines.stable_diffusion_35_large",
    "models.tt_dit.pipelines.stable_diffusion_35_large.pipeline_stable_diffusion_35_large",
    "models.tt_dit.pipelines.wan",
    "models.tt_dit.pipelines.wan.pipeline_wan",
    "models.tt_dit.pipelines.wan.pipeline_wan_i2v",
)


def _load_generation_runners():
    settings = SimpleNamespace(
        model_runner="tt-wan2.2-i2v",
        model_service="generation",
        device_mesh_shape=(2, 4),
        enable_telemetry=False,
    )
    settings_module = ModuleType("config.settings")
    settings_module.settings = settings
    settings_module.get_settings = lambda: settings

    replaced = {
        name: sys.modules.get(name)
        for name in (
            *_TT_METAL_MODULES,
            "ttnn",
            "config.settings",
            "tt_model_runners.dit_runners",
        )
    }
    logger_module = sys.modules.get("utils.logger")
    patch_logger = logger_module is not None and not hasattr(
        logger_module, "log_exception_chain"
    )
    for name in _TT_METAL_MODULES:
        sys.modules.setdefault(name, Mock())
    sys.modules.setdefault("ttnn", Mock())
    sys.modules["config.settings"] = settings_module
    if patch_logger:
        logger_module.log_exception_chain = Mock()
    try:
        modules = {}
        for name in ("dit_runners", "generation_runners"):
            spec = importlib.util.spec_from_file_location(
                f"tt_model_runners.{name}", _RUNNERS / f"{name}.py"
            )
            modules[name] = importlib.util.module_from_spec(spec)
            sys.modules[f"tt_model_runners.{name}"] = modules[name]
            spec.loader.exec_module(modules[name])
        return modules["generation_runners"]
    finally:
        for name, module in replaced.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
        sys.modules.pop("tt_model_runners.generation_runners", None)
        if patch_logger:
            del logger_module.log_exception_chain


runners = _load_generation_runners()


class _Pipeline:
    def __init__(self):
        self.calls = []
        self.resolutions = [
            size for sizes in WAN_SIZES.values() for size in sizes.values()
        ]

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return ["output"]

    def count_text_tokens(self, prompt):
        return 1

    def generate(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        pathlib.Path(kwargs["output_path"]).write_bytes(b"mp4")
        return kwargs["output_path"]


def _runner(class_name: str, warming_up: bool = False):
    cls = getattr(runners, class_name)
    runner = cls.__new__(cls)
    runner.device_id = "0"
    runner._warming_up = warming_up
    runner._image_stage_recorder = lambda: None
    runner._video_stage_recorder = lambda resolution: None
    runner.logger = Mock()
    runner.settings = SimpleNamespace(model_runner="tt-wan2.2-i2v")
    runner.pipeline = _Pipeline()
    return runner


def _resolved(request, width, height, files=None, seed=5, prompt=None):
    request._width, request._height, request._seed = width, height, seed
    request._files = files or {}
    request._prompt = prompt if prompt is not None else request.prompt
    return request


@pytest.fixture
def wan_exports(monkeypatch, tmp_path):
    """The (frames, kwargs) of each MP4 the runner exports, which it writes
    under ``tmp_path/encoded``."""
    monkeypatch.setenv("TT_GENERATIONS_DIR", str(tmp_path / "generations"))
    exports = []

    class _VideoManager:
        def export_to_mp4(self, frames, **kwargs):
            exports.append((frames, kwargs))
            path = tmp_path / "encoded" / f"{len(exports)}.mp4"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"mp4")
            return str(path)

    monkeypatch.setattr(runners, "VideoManager", _VideoManager)
    return exports


def _wan_request(first, last):
    return _resolved(
        Wan22i2vA14bRequest(
            prompt="a boat",
            first_frame="https://x/a.png",
            last_frame="https://x/b.png",
            aspect_ratio="16:9",
            size="720p",
        ),
        1280,
        720,
        {"first_frame": [first], "last_frame": [last]},
    )


def test_wan_passes_both_frames_as_they_are(monkeypatch, wan_exports, tmp_path):
    monkeypatch.setattr(
        runners, "ImagePrompt", lambda image, frame_pos: (image.size, frame_pos)
    )
    runner = _runner("TTWan22I2VA14BRunner")
    # The runner decodes them; the pipeline crops and resizes them.
    request = _wan_request(_png(2000, 720), _png(640, 360))
    (tmp_path / "generations" / request._task_id).mkdir(parents=True)
    (path,) = runner.run([request])
    assert path == str(tmp_path / "generations" / request._task_id / "wan.mp4")
    assert pathlib.Path(path).read_bytes() == b"mp4"
    # The pipeline's batch of one video.
    assert wan_exports == [("output", {"fps": 16})]
    (call,) = runner.pipeline.calls
    assert call.pop("image_prompt") == [((2000, 720), 0), ((640, 360), 80)]
    assert call == {
        "prompts": ["a boat"],
        "negative_prompts": [WAN_NEGATIVE_PROMPT],
        "num_inference_steps": 40,
        "guidance_scale": 3.5,
        "guidance_scale_2": 3.5,
        "flow_shift": 5.0,
        "seed": 5,
        "height": 720,
        "width": 1280,
        "traced": True,
        "on_event": None,
    }


def test_wan_does_not_bring_back_a_deleted_jobs_directory(wan_exports, tmp_path):
    runner = _runner("TTWan22I2VA14BRunner")
    request = _wan_request(_png(1280, 720), _png(1280, 720))
    # A ValueError, which a multi-host deployment survives.
    with pytest.raises(runners.JobDeletedError) as error:
        runner.run([request])
    assert isinstance(error.value, ValueError)
    assert not (tmp_path / "generations").exists()
    assert not any((tmp_path / "encoded").iterdir())


def test_wan_exports_nothing_where_no_job_keeps_the_video(wan_exports):
    runner = _runner("TTWan22I2VA14BRunner", warming_up=True)
    assert runner.run(runner.warmup_requests()[:1]) == [None]
    runner._warming_up = False
    # The deep canary, and the other ranks of a multi-host mesh.
    assert runner.run([runner._build_warmup_video_request()]) == [None]
    runner.export_in_runner = False
    request = _wan_request(_png(1280, 720), _png(1280, 720))
    assert runner.run([request]) == [None]
    assert wan_exports == []


def test_wan_warmup_covers_every_combination():
    runner = _runner("TTWan22I2VA14BRunner", warming_up=True)
    requests = runner.warmup_requests()
    # 4 sizes, with and without the last frame.
    assert len(requests) == 8
    for request in requests:
        runner.pipeline.calls.clear()
        runner.run([request])
        (call,) = runner.pipeline.calls
        assert (call["width"], call["height"]) == (request._width, request._height)
        assert call["num_inference_steps"] == 2


def test_wan_deep_canary_runs_a_short_warmup_request():
    from config.constants import CANARY_DEEP_TASK_ID

    # The multi-host lockstep runner and its followers run it outside warmup.
    runner = _runner("TTWan22I2VA14BRunner")
    request = runner._build_warmup_video_request()
    assert isinstance(request, Wan22i2vA14bRequest)
    assert request._task_id == CANARY_DEEP_TASK_ID
    runner.run([request])
    (call,) = runner.pipeline.calls
    assert (call["width"], call["height"]) == (request._width, request._height)
    assert call["num_inference_steps"] == 2


@pytest.mark.parametrize(
    "mesh_shape, inherited, expected",
    [
        ((4, 8), {"trace_region_size": 125_000_000}, 512 * 1024 * 1024),
        ((4, 32), {"trace_region_size": 125_000_000}, 512 * 1024 * 1024),
        # No region reserved: the traces are allocated as they are captured.
        ((2, 2), {}, None),
    ],
)
@pytest.mark.requires_tt_metal_policy
def test_wan_trace_region_fits_every_bucket(
    monkeypatch, mesh_shape, inherited, expected
):
    monkeypatch.setattr(
        sys.modules["models.tt_dit.pipelines.wan.policy"], "_is_blackhole", lambda: True
    )
    runner = _runner("TTWan22I2VA14BRunner")
    runner.settings.device_mesh_shape = mesh_shape
    monkeypatch.setitem(
        runners.TTWan22I2VRunner.get_pipeline_device_params.__globals__,
        "_wan22_dit_device_params",
        lambda shape: {"fabric_config": "ring", **inherited},
    )
    params = runner.get_pipeline_device_params()
    assert params["fabric_config"] == "ring"
    assert params.get("trace_region_size") == expected


def test_wan_warmup_conditions_the_last_frame(monkeypatch):
    monkeypatch.setattr(
        runners, "ImagePrompt", lambda image, frame_pos: (image, frame_pos)
    )
    runner = _runner("TTWan22I2VA14BRunner", warming_up=True)
    runner.pipeline.resolutions = list(WAN_SIZES["480p"].values())
    requests = runner.warmup_requests()
    assert {(r._width, r._height) for r in requests} == set(WAN_SIZES["480p"].values())
    frame_positions = set()
    for request in requests:
        runner.pipeline.calls.clear()
        runner.run([request])
        (call,) = runner.pipeline.calls
        frame_positions.add(tuple(pos for _, pos in call["image_prompt"]))
    assert frame_positions == {(0,), (0, 80)}


class _Flux3Pipeline:
    def __init__(self):
        self.calls = []
        self.warmed = 0

    def warmup(self, sizes=None):
        self.warmed += 1
        self.warmed_sizes = sizes

    def generate(self, request):
        self.calls.append(request)
        return SimpleNamespace(
            image=Image.new("RGB", (request.width, request.height)),
            prompt=f"a detailed caption of {request.prompt}",
            timings={
                "upsample": 1.0,
                "encode": 0.5,
                "encode_reference": 0.25,
                "denoise": 2.0,
                "decode": 0.5,
                "to_host": 0.1,
            },
        )


class _StageRecorder:
    flushed = "never"

    def flush(self, images=None, resolution=None):
        self.flushed = images


@pytest.fixture
def flux3_runner(monkeypatch):
    pipeline_module = ModuleType("pipeline_flux3_klein")
    pipeline_module.Flux3KleinRequest = SimpleNamespace
    monkeypatch.setitem(
        sys.modules,
        "models.tt_dit.pipelines.flux3_klein.pipeline_flux3_klein",
        pipeline_module,
    )
    # the deployment's own settings do not reach the tests
    monkeypatch.delenv("FLUX3_PROMPT_UPSAMPLER_FROZEN", raising=False)
    monkeypatch.delenv("FLUX3_WARMUP_REFERENCE_SHAPES", raising=False)
    runner = _runner("TTFlux3ImageKleinRunner")
    runner.pipeline = _Flux3Pipeline()
    return runner


@pytest.mark.parametrize("with_image", [False, True])
def test_flux3_passes_the_reference_as_it_is(flux3_runner, with_image):
    request = _resolved(Flux3ImageKleinRequest(prompt="a cat"), 2048, 2048)
    # The runner decodes FLUX.3's reference from its file, at its own size.
    request._files = {"images": [_png(3000, 1000)]} if with_image else {}
    (image,) = flux3_runner.run([request])
    (call,) = flux3_runner.pipeline.calls
    assert (call.prompt, call.width, call.height, call.seed) == ("a cat", 2048, 2048, 5)
    assert call.steps == 16
    assert [reference.size for reference in call.images] == (
        [(3000, 1000)] if with_image else []
    )
    assert image.size == (2048, 2048)
    assert image.info["prompt"] == "a detailed caption of a cat"


def test_flux3_passes_a_transparent_reference_with_its_alpha(flux3_runner):
    # The prompt upsampler composites it over white, not over its hidden pixels.
    buffer = BytesIO()
    Image.new("RGBA", (64, 64), (0, 0, 0, 0)).save(buffer, "PNG")
    request = _resolved(Flux3ImageKleinRequest(prompt="a cat"), 1024, 1024)
    request._files = {"images": [buffer.getvalue()]}
    flux3_runner.run([request])
    (call,) = flux3_runner.pipeline.calls
    (reference,) = call.images
    assert reference.mode == "RGBA"
    assert reference.getpixel((0, 0)) == (0, 0, 0, 0)


def test_flux3_records_the_pipeline_stage_times(flux3_runner):
    recorder = _StageRecorder()
    flux3_runner._image_stage_recorder = lambda: recorder
    request = _resolved(Flux3ImageKleinRequest(prompt="a cat"), 1024, 1024)
    (image,) = flux3_runner.run([request])
    assert recorder.flushed == [image]
    assert recorder.engine_seconds == pytest.approx(4.35)
    assert (recorder.denoise_seconds, recorder.vae_seconds) == (2.0, 0.5)
    assert recorder.conditioning_seconds == {"all": 1.75}


def test_flux3_records_a_failed_run_too(flux3_runner):
    recorder = _StageRecorder()
    flux3_runner._image_stage_recorder = lambda: recorder
    flux3_runner.pipeline.generate = Mock(side_effect=RuntimeError("device"))
    request = _resolved(Flux3ImageKleinRequest(prompt="a cat"), 1024, 1024)
    with pytest.raises(RuntimeError):
        flux3_runner.run([request])
    assert recorder.flushed is None


def test_flux3_fails_the_job_not_the_worker_on_a_corrupt_reference(flux3_runner):
    request = _resolved(Flux3ImageKleinRequest(prompt="a cat"), 1024, 1024)
    request._files = {"images": [_png(64, 64)[:40]]}
    with pytest.raises(ValueError, match="an input could not be decoded: "):
        flux3_runner.run([request])
    assert flux3_runner.pipeline.calls == []


@pytest.mark.parametrize("frozen", [None, "0", "1"])
def test_flux3_creates_the_pipeline_warmed_up_with_its_upsampler_unless_frozen(
    flux3_runner, monkeypatch, frozen
):
    if frozen is not None:
        monkeypatch.setenv("FLUX3_PROMPT_UPSAMPLER_FROZEN", frozen)
    pipeline, built = _Flux3Pipeline(), {}

    def create(device, **kwargs):
        built.update(device=device, **kwargs)
        return pipeline

    monkeypatch.setattr(
        sys.modules["models.tt_dit.pipelines.flux3_klein.pipeline_flux3_klein"],
        "Flux3KleinPipeline",
        create,
        raising=False,
    )
    weights = ModuleType("weights_flux3_klein")
    weights.resolve_weights_dir = lambda model: f"/weights/{model}"
    monkeypatch.setitem(
        sys.modules, "models.tt_dit.pipelines.flux3_klein.weights_flux3_klein", weights
    )
    flux3_runner.ttnn_device = "mesh"
    flux3_runner.settings = SimpleNamespace(model_weights_path="not-a-dir")
    assert flux3_runner.create_pipeline() is pipeline
    assert built == {
        "device": "mesh",
        "snapshots": {"distilled": "/weights/distilled"},
        "upsample": frozen != "1",
    }
    assert pipeline.warmed == 1
    # resident, 4K is not served, so not warmed
    assert pipeline.warmed_sizes == (
        (1024, 2048, 4096) if frozen == "1" else (1024, 2048)
    )


def _flux3_upsampler_module(monkeypatch, shared_mesh_params):
    module = ModuleType("upsampler_flux3_klein")
    module.SHARED_MESH_PARAMS = shared_mesh_params
    monkeypatch.setitem(
        sys.modules, "models.tt_dit.pipelines.flux3_klein.upsampler_flux3_klein", module
    )


def test_flux3_opens_the_mesh_as_its_upsampler_needs(flux3_runner, monkeypatch):
    shared = {"num_command_queues": 2, "trace_region_size": 7}
    _flux3_upsampler_module(monkeypatch, shared)
    params = flux3_runner.get_pipeline_device_params()
    assert params["l1_small_size"] == 65536
    assert {name: params[name] for name in shared} == shared
    # frozen: the upsampler's command queue and trace region are not reserved
    monkeypatch.setenv("FLUX3_PROMPT_UPSAMPLER_FROZEN", "true")
    params = flux3_runner.get_pipeline_device_params()
    assert params["l1_small_size"] == 65536
    assert not shared.keys() & params.keys()
    monkeypatch.setenv("FLUX3_PROMPT_UPSAMPLER_FROZEN", "maybe")
    with pytest.raises(ValueError, match="FLUX3_PROMPT_UPSAMPLER_FROZEN"):
        flux3_runner.get_pipeline_device_params()


def test_flux3_frozen_prompt_is_rendered_and_reported_as_sent(
    flux3_runner, monkeypatch
):
    """Without its upsampler the pipeline renders the prompt as sent and
    reports it; the runner passes it through unchanged and reports what the
    pipeline rendered from."""
    monkeypatch.setenv("FLUX3_PROMPT_UPSAMPLER_FROZEN", "1")
    caption = "A long caption, upsampled ahead of the deployment."
    flux3_runner.pipeline.generate = lambda request: SimpleNamespace(
        image=Image.new("RGB", (request.width, request.height)),
        prompt=request.prompt,
        timings={},
    )
    request = _resolved(Flux3ImageKleinRequest(prompt=caption), 1024, 1024)
    (image,) = flux3_runner.run([request])
    assert image.info["prompt"] == caption


def test_flux3_warms_only_the_extra_reference_shapes_it_is_given(
    flux3_runner, monkeypatch
):
    assert flux3_runner.warmup_requests() == []
    monkeypatch.setenv("FLUX3_WARMUP_REFERENCE_SHAPES", "1600x912, 3000x2000")
    flux3_runner._warming_up = True
    for request in flux3_runner.warmup_requests():
        flux3_runner.run([request])
    assert [
        (call.width, call.height, call.steps, [image.size for image in call.images])
        for call in flux3_runner.pipeline.calls
    ] == [(1024, 1024, 2, [(1600, 912)]), (1024, 1024, 2, [(3000, 2000)])]
    monkeypatch.setenv("FLUX3_WARMUP_REFERENCE_SHAPES", "1600")
    with pytest.raises(ValueError, match="FLUX3_WARMUP_REFERENCE_SHAPES"):
        flux3_runner.warmup_requests()


def test_flux3_deep_canary_is_the_smallest_size_at_warmup_steps(flux3_runner):
    flux3_runner.run([flux3_runner._build_warmup_video_request()])
    (call,) = flux3_runner.pipeline.calls
    assert (call.width, call.height, call.steps, call.images) == (1024, 1024, 2, ())


def test_flux3_serves_the_shapes_the_pipeline_warms(
    tt_metal_flux3, flux3_runner, monkeypatch
):
    """The server's copies of tt-metal's constants, against tt-metal."""
    pipeline = tt_metal_flux3[
        "models.tt_dit.pipelines.flux3_klein.pipeline_flux3_klein"
    ]
    upsampler = tt_metal_flux3[
        "models.tt_dit.pipelines.flux3_klein.upsampler_flux3_klein"
    ]
    # Every size the schema accepts is one the pipeline serves and warms; with
    # the upsampler resident, all but the largest.
    monkeypatch.setenv("FLUX3_PROMPT_UPSAMPLER_FROZEN", "1")
    assert Flux3ImageKleinRequest.warmup_sizes() == [
        (side, side) for side in pipeline.SIZES
    ]
    monkeypatch.setenv("FLUX3_PROMPT_UPSAMPLER_FROZEN", "0")
    assert Flux3ImageKleinRequest.warmup_sizes() == [
        (side, side) for side in pipeline.SIZES if side < max(pipeline.SIZES)
    ]
    assert runners.FLUX3_KLEIN_STEPS == pipeline.STEPS["distilled"]
    _flux3_upsampler_module(monkeypatch, upsampler.SHARED_MESH_PARAMS)
    params = flux3_runner.get_pipeline_device_params()
    assert {
        name: params[name] for name in upsampler.SHARED_MESH_PARAMS
    } == upsampler.SHARED_MESH_PARAMS


@pytest.mark.parametrize("with_images", [False, True])
def test_klein_edits_only_with_images(with_images):
    runner = _runner("TTFlux2Klein4BRunner")
    files = {"images": [_png(8, 16)]} if with_images else {}
    request = _resolved(Flux2klein4bRequest(prompt="a cat"), 1024, 1024, files)
    runner.run([request])
    (call,) = runner.pipeline.calls
    if with_images:
        assert [image.size for image in call["images"]] == [(8, 16)]
    else:
        assert call["images"] is None
    assert call["num_inference_steps"] == 4


def test_klein_pipeline_warms_itself_up(monkeypatch):
    module = Mock()
    monkeypatch.setitem(
        sys.modules, "models.tt_dit.pipelines.flux2.pipeline_flux2", module
    )
    runner = _runner("TTFlux2Klein4BRunner")
    runner.ttnn_device = Mock()
    runner.settings = SimpleNamespace(
        model_weights_path="black-forest-labs/FLUX.2-klein-4B"
    )
    runner.create_pipeline()
    assert module.Flux2Pipeline.create_pipeline.call_args.kwargs["trace_warmup"] is True
    assert runner.warmup_requests() == []


@pytest.fixture
def ltx_remuxes(monkeypatch, tmp_path):
    """The (input, output) of each faststart remux the runner makes."""
    monkeypatch.setenv("TT_GENERATIONS_DIR", str(tmp_path))
    remuxes = []

    def ensure_faststart(input_path, output_path):
        remuxes.append((input_path, output_path))
        pathlib.Path(output_path).write_bytes(pathlib.Path(input_path).read_bytes())

    monkeypatch.setattr(runners.VideoManager, "ensure_faststart", ensure_faststart)
    return remuxes


def test_ltx_writes_the_served_shape_and_remuxes_it(ltx_remuxes, tmp_path):
    runner = _runner("TTLtx23DistilledRunner")
    request = _resolved(Ltx23DistilledRequest(prompt="a violinist"), 1920, 1088, seed=5)
    directory = tmp_path / request._task_id
    directory.mkdir()
    (path,) = runner.run([request])
    (call,) = runner.pipeline.calls
    raw = str(directory / "ltx.raw.mp4")
    assert call == {
        "prompt": request._prompt,
        "output_path": raw,
        "num_frames": 153,
        "height": 1088,
        "width": 1920,
        "seed": request._seed,
        "fps": 25,
    }
    assert path == str(directory / "ltx.mp4")
    assert ltx_remuxes == [(raw, path)]
    assert pathlib.Path(path).read_bytes() == b"mp4"
    assert not pathlib.Path(raw).exists()


def test_ltx_does_not_remux_where_no_job_keeps_the_video(ltx_remuxes, tmp_path):
    runner = _runner("TTLtx23DistilledRunner", warming_up=True)
    (request,) = runner.warmup_requests()
    (path,) = runner.run([request])
    # Warmup only captures the traces, and its video is not kept.
    assert pathlib.Path(path).parent == tmp_path / request._task_id
    assert not pathlib.Path(path).parent.exists()
    runner._warming_up = False
    request._task_id = runners.CANARY_DEEP_TASK_ID
    (path,) = runner.run([request])
    assert path == str(tmp_path / runners.CANARY_DEEP_TASK_ID / "ltx.raw.mp4")
    assert ltx_remuxes == []


def test_ltx_does_not_bring_back_a_deleted_jobs_directory(ltx_remuxes, tmp_path):
    runner = _runner("TTLtx23DistilledRunner")
    request = _resolved(Ltx23DistilledRequest(prompt="a violinist"), 1920, 1088, seed=5)
    with pytest.raises(FileNotFoundError):
        runner.run([request])
    assert list(tmp_path.iterdir()) == []
    assert ltx_remuxes == []


def test_qwen_passes_the_input_images():
    runner = _runner("TTQwenImageEdit2511Runner")
    request = _resolved(
        QwenImageEdit2511Request(
            prompt="add a hat", negative_prompt="blurry", images=["https://x/a.png"] * 2
        ),
        1376,
        768,
        {"images": [_png(8, 16), _png(24, 12)]},
    )
    runner.run([request])
    (call,) = runner.pipeline.calls
    assert [image.size for image in call["image"]] == [(8, 16), (24, 12)]
    assert (call["width"], call["height"], call["cfg_scale"]) == (1376, 768, 4.0)
    assert call["negative_prompts"] == ["blurry"]
    assert call["num_inference_steps"] == 40


def test_qwen_records_the_stages_of_a_failed_edit():
    runner = _runner("TTQwenImageEdit2511Runner")
    recorder = Mock()
    runner._image_stage_recorder = lambda: recorder
    runner.pipeline = Mock(side_effect=RuntimeError("device error"))
    request = _resolved(
        QwenImageEdit2511Request(prompt="add a hat", images=["https://x/a.png"]),
        1376,
        768,
        {"images": [_png(8, 8)]},
    )
    with pytest.raises(RuntimeError):
        runner.run([request])
    recorder.flush.assert_called_once_with(None)


def test_qwen_pipeline_warms_itself_up():
    assert _runner("TTQwenImageEdit2511Runner").warmup_requests() == []


def test_qwen_pipeline_runs_with_dbcache(monkeypatch):
    module = Mock()
    monkeypatch.setitem(
        sys.modules, "models.tt_dit.pipelines.qwenimage.pipeline_qwenimage", module
    )
    runner = _runner("TTQwenImageEdit2511Runner")
    runner.ttnn_device = SimpleNamespace(shape=(4, 8))
    runner.settings = SimpleNamespace(model_weights_path="Qwen/Qwen-Image-Edit-2511")
    assert runner.create_pipeline() is module.QwenImagePipeline.return_value
    kwargs = module.QwenImagePipelineConfig.default.call_args.kwargs
    assert kwargs == {
        "mesh_shape": (4, 8),
        "checkpoint_name": "Qwen/Qwen-Image-Edit-2511",
        "dbcache": module.DEFAULT_DBCACHE,
    }
    module.QwenImagePipeline.assert_called_once_with(
        device=runner.ttnn_device,
        config=module.QwenImagePipelineConfig.default.return_value,
    )


class _H3Pipeline:
    """Returns planar yuv420 frames and a stereo soundtrack, as the device
    stitch does."""

    def __init__(self):
        self.calls = []

    def __call__(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        audio = np.zeros((2, 4800), dtype=np.float32)
        return SimpleNamespace(
            video_format="yuv420",
            video=np.zeros((kwargs["num_frames"], 12, 8), dtype=np.uint8),
            audio=[SimpleNamespace(numpy=lambda: audio)],
            sampling_rate=48000,
            fps=24,
        )


def _h3_runner(class_name: str):
    runner = _runner(class_name)
    runner.pipeline = _H3Pipeline()
    runner.settings = SimpleNamespace(
        model_runner="tt-minimax-h3-fl2va",
        model_weights_path=None,
        device_mesh_shape=(4, 8),
    )
    runner.ttnn_device = Mock()
    return runner


def _png(width: int, height: int) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (width, height), "red").save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture
def h3_exports(monkeypatch, tmp_path):
    """The (frames, audio, sampling_rate, kwargs) of each MP4 the runner
    exports, which it writes under ``tmp_path/encoded``."""
    monkeypatch.setenv("TT_GENERATIONS_DIR", str(tmp_path / "generations"))
    exports = []

    class _VideoManager:
        def export_to_mp4_with_audio(self, frames, audio, sampling_rate, **kwargs):
            exports.append((frames, audio, sampling_rate, kwargs))
            path = tmp_path / "encoded" / f"{len(exports)}.mp4"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"mp4")
            return str(path)

    monkeypatch.setattr(runners, "VideoManager", _VideoManager)
    return exports


@pytest.mark.requires_tt_metal_policy
def test_h3_passes_the_shape_and_writes_the_video_into_the_job(h3_exports, tmp_path):
    runner = _h3_runner("TTMiniMaxH3Runner")
    request = _resolved(
        MiniMaxH3FL2VARequest(prompt="waves", aspect_ratio="9:16", duration=6),
        768,
        1344,
    )
    (tmp_path / "generations" / request._task_id).mkdir(parents=True)
    (path,) = runner.run([request])
    (call,) = runner.pipeline.calls
    assert call == {
        "prompt": "waves",
        "num_frames": 158,
        "aspect_ratio": (9, 16),
        "num_inference_steps": 50,
        "seed": 5,
    }
    assert path == str(tmp_path / "generations" / request._task_id / "h3.mp4")
    assert pathlib.Path(path).read_bytes() == b"mp4"
    ((frames, audio, sampling_rate, kwargs),) = h3_exports
    assert frames.shape == (158, 12, 8)
    assert (audio.shape, sampling_rate) == ((2, 4800), 48000)
    assert kwargs == {"fps": 24, "pixel_format": "yuv420p"}


@pytest.mark.requires_tt_metal_policy
def test_h3_does_not_bring_back_a_deleted_jobs_directory(h3_exports, tmp_path):
    runner = _h3_runner("TTMiniMaxH3Runner")
    request = _resolved(MiniMaxH3FL2VARequest(prompt="waves", duration=6), 768, 1344)
    with pytest.raises(runners.JobDeletedError):
        runner.run([request])
    assert not (tmp_path / "generations").exists()
    assert not any((tmp_path / "encoded").iterdir())


def test_h3_leaves_the_shape_of_an_adaptive_request_to_the_keyframe(
    h3_exports, tmp_path
):
    runner = _h3_runner("TTMiniMaxH3Runner")
    request = _resolved(
        MiniMaxH3FL2VARequest(prompt="waves", first_frame="https://x/a.png"), 768, 1344
    )
    request._files = {"first_frame": [_png(32, 64)]}
    (tmp_path / "generations" / request._task_id).mkdir(parents=True)
    runner.run([request])
    (call,) = runner.pipeline.calls
    assert "aspect_ratio" not in call


def test_h3_exports_nothing_where_no_job_keeps_the_video(h3_exports):
    runner = _h3_runner("TTMiniMaxH3Runner")
    # The deep canary, and the other ranks of a multi-host mesh.
    assert runner.run([runner._build_warmup_video_request()]) == [None]
    runner.export_in_runner = False
    request = _resolved(MiniMaxH3FL2VARequest(prompt="waves"), 1344, 768)
    assert runner.run([request]) == [None]
    assert h3_exports == []


@pytest.mark.parametrize(
    "keyframes, expected",
    [
        ({}, {}),
        ({"first_frame": [(64, 32)]}, {"image": (64, 32), "last_image": None}),
        ({"last_frame": [(32, 64)]}, {"image": None, "last_image": (32, 64)}),
        (
            {"first_frame": [(64, 32)], "last_frame": [(32, 64)]},
            {"image": (64, 32), "last_image": (32, 64)},
        ),
    ],
)
def test_h3_decodes_the_keyframes(keyframes, expected):
    runner = _h3_runner("TTMiniMaxH3TurboRunner")
    request = _resolved(MiniMaxH3FL2VARequest(prompt="waves"), 1344, 768)
    request._files = {
        name: [_png(*size) for size in sizes] for name, sizes in keyframes.items()
    }
    inputs = runner._inputs(request)
    assert {
        name: image if image is None else image.size for name, image in inputs.items()
    } == expected


def test_h3_ref2va_packs_images_then_videos_then_audio(monkeypatch):
    packing = ModuleType("packing_ref2va")
    packing.MiniMaxH3Reference = lambda **kwargs: kwargs
    packing.reference_from_video_file = lambda path: {
        "video": pathlib.Path(path).read_bytes()
    }
    packing.decode_reference_audio = lambda path: (
        pathlib.Path(path).read_bytes(),
        16000,
    )
    monkeypatch.setitem(
        sys.modules, "models.tt_dit.pipelines.minimax_h3.packing_ref2va", packing
    )
    runner = _h3_runner("TTMiniMaxH3Ref2VARunner")
    request = _resolved(
        MiniMaxH3Ref2VARequest(prompt="a song", images=["https://x/a.png"]), 1344, 768
    )
    request._files = {
        "images": [_png(48, 64)],
        "videos": [b"v0", b"v1"],
        "audios": [b"a0"],
    }
    image, *clips = runner._inputs(request)["references"]
    assert image["image"].size == (48, 64)
    assert clips == [
        {"video": b"v0"},
        {"video": b"v1"},
        {"audio": b"a0", "sample_rate": 16000},
    ]


def test_h3_undecodable_input_fails_only_the_request(monkeypatch, h3_exports):
    # On a multi-host mesh any other error ends the job on every rank.
    packing = ModuleType("packing_ref2va")
    packing.MiniMaxH3Reference = lambda **kwargs: kwargs

    def truncated(path):
        raise EOFError("end of stream")

    packing.reference_from_video_file = truncated
    packing.decode_reference_audio = Mock()
    monkeypatch.setitem(
        sys.modules, "models.tt_dit.pipelines.minimax_h3.packing_ref2va", packing
    )
    runner = _h3_runner("TTMiniMaxH3Ref2VARunner")
    request = _resolved(
        MiniMaxH3Ref2VARequest(prompt="a song", videos=["https://x/a.mp4"]), 1344, 768
    )
    request._files = {"videos": [b"v0"]}
    with pytest.raises(ValueError, match="could not be decoded: end of stream"):
        runner.run([request])
    assert runner.pipeline.calls == []


@pytest.mark.parametrize(
    "class_name, inputs",
    [
        ("TTMiniMaxH3Runner", {}),
        ("TTMiniMaxH3Ref2VARunner", {"images": [(768, 768)]}),
    ],
)
@pytest.mark.requires_tt_metal_policy
def test_h3_deep_canary_is_the_shortest_video(class_name, inputs):
    runner = _h3_runner(class_name)
    request = runner._build_warmup_video_request()
    assert (request.frames, request.aspect_ratio) == (107, "16:9")
    assert request._prompt
    assert {
        name: [runner._images(request, name)[0].size] for name in request._files
    } == inputs


# The Turbo runners, with the base runner each extends, its pipeline task and
# the (video, audio) shift its adapter was distilled at.
H3_TURBO_RUNNERS = [
    ("TTMiniMaxH3TurboRunner", "TTMiniMaxH3Runner", "t2va", (6.0, 3.0)),
    ("TTMiniMaxH3TurboRef2VARunner", "TTMiniMaxH3Ref2VARunner", "ref2va", (12.0, 3.0)),
]


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    path = tmp_path / "turbo.safetensors"
    path.write_bytes(b"")
    monkeypatch.setenv("MINIMAX_H3_LORA_PATH", str(path))
    monkeypatch.delenv("MINIMAX_H3_VIDEO_SHIFT", raising=False)
    monkeypatch.delenv("MINIMAX_H3_AUDIO_SHIFT", raising=False)
    return str(path)


@pytest.mark.parametrize("name, base, task, shifts", H3_TURBO_RUNNERS)
def test_h3_turbo_keeps_the_base_task_and_runs_five_grid_points(
    name, base, task, shifts
):
    cls, base_cls = getattr(runners, name), getattr(runners, base)
    assert issubclass(cls, base_cls)
    assert cls.pipeline_task == task
    assert cls.dit_fsdp == base_cls.dit_fsdp
    assert cls.num_inference_steps == 5


@pytest.mark.parametrize("name, base, task, shifts", H3_TURBO_RUNNERS)
def test_h3_turbo_pipeline_gets_the_adapter_and_its_shift(
    name, base, task, shifts, adapter, monkeypatch
):
    turbo = Mock()
    monkeypatch.setattr(
        runners._MiniMaxH3TurboMixin, "_pipeline_factory", lambda self: turbo
    )
    _h3_runner(name).create_pipeline()
    kwargs = turbo.create_pipeline.call_args.kwargs
    assert kwargs["task"] == task
    assert kwargs["lora_path"] == adapter
    assert (kwargs["video_shift"], kwargs["audio_shift"]) == shifts


@pytest.mark.parametrize("name, base, task, shifts", H3_TURBO_RUNNERS)
def test_h3_turbo_shift_env_overrides_the_default(
    name, base, task, shifts, adapter, monkeypatch
):
    monkeypatch.setenv("MINIMAX_H3_VIDEO_SHIFT", "12")
    monkeypatch.setenv("MINIMAX_H3_AUDIO_SHIFT", "2.5")
    kwargs = _h3_runner(name)._create_pipeline_kwargs()
    assert (kwargs["video_shift"], kwargs["audio_shift"]) == (12.0, 2.5)


@pytest.mark.parametrize("name, base, task, shifts", H3_TURBO_RUNNERS)
@pytest.mark.parametrize("lora_path", [None, "/nonexistent/turbo.safetensors"])
def test_h3_turbo_refuses_to_start_without_an_adapter_file(
    name, base, task, shifts, lora_path, monkeypatch
):
    if lora_path is None:
        monkeypatch.delenv("MINIMAX_H3_LORA_PATH", raising=False)
    else:
        monkeypatch.setenv("MINIMAX_H3_LORA_PATH", lora_path)
    with pytest.raises(ValueError, match="MINIMAX_H3_LORA_PATH"):
        _h3_runner(name)._create_pipeline_kwargs()


@pytest.mark.parametrize(
    "class_name, l1_small_size",
    [
        ("TTMiniMaxH3Runner", None),
        ("TTMiniMaxH3Ref2VARunner", 16384),
        ("TTMiniMaxH3TurboRef2VARunner", 16384),
    ],
)
def test_h3_ref2va_keeps_its_l1_pool(class_name, l1_small_size, monkeypatch):
    captured = {}

    def fake_params(mesh_shape, *, l1_small_size=None):
        captured["l1_small_size"] = l1_small_size
        return {}

    monkeypatch.setattr(runners, "_minimax_h3_device_params", fake_params)
    _h3_runner(class_name).get_pipeline_device_params()
    assert captured["l1_small_size"] == l1_small_size


def test_ideogram_gets_the_caption_and_preset():
    runner = _runner("TTIdeogram4Runner")
    request = Ideogram4Request(
        structured_prompt={
            "high_level_description": "h",
            "compositional_deconstruction": {"background": "b", "elements": []},
        },
        rendering_speed="quality",
    )
    request = _resolved(request, 1024, 1024, prompt=request.model_prompt())
    runner.run([request])
    (call,) = runner.pipeline.calls
    assert call["prompts"] == [
        '{"high_level_description":"h",'
        '"compositional_deconstruction":{"background":"b","elements":[]}}'
    ]
    assert call["preset"] == "V4_QUALITY_48"


def _ideogram_runner_and_request(tokens):
    runner = _runner("TTIdeogram4Runner")
    runner.pipeline.count_text_tokens = lambda prompt: tokens
    request = Ideogram4Request(
        structured_prompt={
            "high_level_description": "h",
            "compositional_deconstruction": {"background": "b", "elements": []},
        }
    )
    return runner, _resolved(request, 2048, 2048, prompt=request.model_prompt())


@pytest.mark.requires_tt_metal_policy
def test_ideogram_runs_a_caption_at_the_token_limit():
    runner, request = _ideogram_runner_and_request(2048)
    runner.run([request])
    assert len(runner.pipeline.calls) == 1


@pytest.mark.requires_tt_metal_policy
def test_ideogram_fails_an_over_long_caption():
    runner, request = _ideogram_runner_and_request(2049)
    with pytest.raises(
        ValueError, match="prompt is 2049 tokens, over the 2048-token limit"
    ):
        runner.run([request])
    assert runner.pipeline.calls == []


def test_ideogram_warmup_covers_every_size():
    # 4 sizes; one preset compiles all three.
    runner = _runner("TTIdeogram4Runner", warming_up=True)
    requests = runner.warmup_requests()
    assert len(requests) == 4
    for request in requests:
        runner.pipeline.calls.clear()
        runner.run([request])
        (call,) = runner.pipeline.calls
        assert (call["width"], call["height"]) == (request._width, request._height)


@pytest.mark.parametrize(
    ("mesh_shape", "fabric"), [((4, 8), "FABRIC_1D_RING"), ((2, 4), "FABRIC_1D")]
)
def test_ideogram_fabric_follows_the_pipeline_preset(mesh_shape, fabric):
    runner = _runner("TTIdeogram4Runner")
    runner.settings.device_mesh_shape = mesh_shape
    params = runner.get_pipeline_device_params()
    assert params["fabric_config"] is getattr(runners.ttnn.FabricConfig, fabric)


def test_ideogram_pipeline_gets_the_weights_path_as_is(monkeypatch):
    # The pipeline resolves a repo id itself, from tenstorrent/tt-metal#63894 on.
    pipeline = ModuleType("pipeline_ideogram4")
    pipeline.Ideogram4Pipeline = Mock()
    monkeypatch.setitem(
        sys.modules, "models.tt_dit.pipelines.ideogram4.pipeline_ideogram4", pipeline
    )
    runner = _runner("TTIdeogram4Runner")
    runner.settings.model_weights_path = "ideogram-ai/ideogram-4-fp8"
    runner.ttnn_device = Mock()
    runner.create_pipeline()
    kwargs = pipeline.Ideogram4Pipeline.create_pipeline.call_args.kwargs
    assert kwargs["weights_dir"] == "ideogram-ai/ideogram-4-fp8"


# --- MiniMax-H3-Image ------------------------------------------------------------


class _H3ImagePipeline:
    def __init__(self):
        self.calls = []

    def __call__(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        timings = SimpleNamespace(
            total=1.0,
            encode_prompt=0.1,
            encode_references=0.2,
            denoise=0.5,
            decode=0.2,
            program_misses={"denoise": 0},
        )
        image = Image.new("RGB", (kwargs["width"], kwargs["height"]), "blue")
        if kwargs.get("defer_finish"):
            return SimpleNamespace(image=None, finish=lambda: image, timings=timings)
        return SimpleNamespace(image=image, finish=None, timings=timings)


def _h3_image_runner(model_weights_path=None):
    runner = _runner("TTMiniMaxH3ImageRunner")
    runner.pipeline = _H3ImagePipeline()
    runner.settings = SimpleNamespace(
        model_runner="tt-minimax-h3-image",
        model_weights_path=model_weights_path,
        device_mesh_shape=(4, 8),
    )
    runner.ttnn_device = Mock()
    return runner


def test_h3_image_edit_passes_the_references_in_order():
    runner = _h3_image_runner()
    request = _resolved(
        MiniMaxH3ImageRequest(
            prompt="<Picture 2> on <Picture 1>", images=["https://x/a.png"] * 2
        ),
        2368,
        1760,
        {"images": [_png(8, 16), _png(24, 12)]},
        seed=11,
    )
    (output,) = runner.run([request])
    (call,) = runner.pipeline.calls
    assert call["prompt"] == "<Picture 2> on <Picture 1>"
    assert [reference.size for reference in call["images"]] == [(8, 16), (24, 12)]
    assert (call["width"], call["height"], call["seed"]) == (2368, 1760, 11)
    assert isinstance(output, PendingImage) and output.format == "jpeg"
    assert output.size == (2368, 1760)
    assert output.resolve().size == (2368, 1760)


def test_h3_image_text_to_image_passes_no_references():
    runner = _h3_image_runner()
    request = _resolved(MiniMaxH3ImageRequest(prompt="a cat"), 4096, 4096)
    runner.run([request])
    (call,) = runner.pipeline.calls
    assert call["images"] is None
    assert set(call) == {"prompt", "width", "height", "seed", "images", "defer_finish"}
    # Without an encode stage the image comes back finished: a deferred finish
    # (a callable) could not cross to the API process.
    assert call["defer_finish"] is False


def test_h3_image_defers_the_host_tail_when_its_encode_stage_asks():
    runner = _h3_image_runner()
    stage = EncodeStage.for_runner(
        runner,
        SimpleNamespace(model_service="generation"),
        "w0",
        queue.Queue(),
        queue.Queue(),
    )
    try:
        request = _resolved(
            MiniMaxH3ImageRequest(prompt="a cat", format="png"), 2048, 2048
        )
        (output,) = runner.run([request])
        (call,) = runner.pipeline.calls
        assert call["defer_finish"] is True
        assert callable(output.image) and output.format == "png"
        assert output.resolve().size == (2048, 2048)
    finally:
        stage.close()


def test_h3_image_records_its_stage_timings():
    runner = _h3_image_runner()
    recorder = Mock()
    runner._image_stage_recorder = lambda: recorder
    request = _resolved(MiniMaxH3ImageRequest(prompt="a cat"), 2048, 2048)
    (output,) = runner.run([request])
    assert recorder.engine_seconds == 1.0
    assert (recorder.denoise_seconds, recorder.vae_seconds) == (0.5, 0.2)
    assert recorder.conditioning_seconds == {"all": pytest.approx(0.3)}
    recorder.flush.assert_called_once_with([output])


def test_h3_image_undecodable_reference_fails_only_the_request():
    runner = _h3_image_runner()
    request = _resolved(
        MiniMaxH3ImageRequest(prompt="x", images=["https://x/a.png"]),
        2048,
        2048,
        {"images": [b"not an image"]},
    )
    with pytest.raises(ValueError, match="could not be decoded"):
        runner.run([request])
    assert runner.pipeline.calls == []


def test_h3_image_pipeline_is_warmed_up_on_creation(monkeypatch):
    module = Mock()
    monkeypatch.setitem(
        sys.modules,
        "models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_image",
        module,
    )
    runner = _h3_image_runner()
    runner._weights_dir = lambda: "/weights/converted"
    pipeline = module.MiniMaxH3ImagePipeline.return_value
    assert runner.create_pipeline() is pipeline
    # No topology or adaLN settings: the pipeline chooses them.
    module.MiniMaxH3ImagePipeline.assert_called_once_with(
        mesh_device=runner.ttnn_device,
        weights_dir="/weights/converted",
        reference_area_limit=H3_IMAGE_REFERENCE_AREA_LIMIT,
    )
    pipeline.warmup.assert_called_once_with()
    # The pipeline's warmup covers every size: no warmup requests.
    assert runner.warmup_requests() == []


def test_h3_image_uses_the_h3_device_params(monkeypatch):
    captured = []
    monkeypatch.setattr(
        runners,
        "_minimax_h3_device_params",
        lambda mesh_shape, **kwargs: captured.append((mesh_shape, kwargs)) or {},
    )
    _h3_image_runner().get_pipeline_device_params()
    assert captured == [((4, 8), {})]


@pytest.fixture
def h3_image_converter(monkeypatch):
    """A fake convert_h3_image: a directory holding ``converted`` is converted,
    one holding ``release`` is a release snapshot."""
    converter = ModuleType("convert_h3_image")
    converter.is_converted = lambda path: (Path(path) / "converted").exists()
    converter.is_release_snapshot = lambda path: (Path(path) / "release").exists()
    converter.conversions = []

    def convert(source, out):
        converter.conversions.append((source, out))
        (Path(out) / "converted").write_text("")

    converter.convert = convert
    package = ModuleType("models.tt_dit.pipelines.minimax_h3")
    package.convert_h3_image = converter
    monkeypatch.setitem(sys.modules, "models.tt_dit.pipelines.minimax_h3", package)
    monkeypatch.delenv("MINIMAX_H3_IMAGE_MODEL_PATH", raising=False)
    monkeypatch.delenv("MINIMAX_H3_TEXT_ENCODER_DIR", raising=False)
    return converter


def test_h3_image_uses_a_converted_snapshot_as_is(h3_image_converter, tmp_path):
    (tmp_path / "converted").write_text("")
    assert _h3_image_runner(str(tmp_path))._weights_dir() == str(tmp_path)
    assert h3_image_converter.conversions == []


def test_h3_image_converts_a_release_snapshot_once(
    h3_image_converter, tmp_path, monkeypatch
):
    source = tmp_path / "MiniMax-H3-Image"
    (source / "text_encoder").mkdir(parents=True)
    (source / "release").write_text("")
    (source / "text_encoder" / "config.json").write_text("{}")
    out = tmp_path / "converted-out"
    monkeypatch.setenv("MINIMAX_H3_IMAGE_MODEL_PATH", str(source))
    monkeypatch.setenv("MINIMAX_H3_IMAGE_CONVERTED_DIR", str(out))
    runner = _h3_image_runner("MiniMaxAI/MiniMax-H3-Image")  # a repo id, not a dir
    assert runner._weights_dir() == str(out)
    assert runner._weights_dir() == str(out)
    assert h3_image_converter.conversions == [(str(source), str(out))]
    assert (out / ".converted").is_file()
    assert (out / "text_encoder").resolve() == (source / "text_encoder").resolve()


def test_h3_image_needs_the_text_encoder(h3_image_converter, tmp_path, monkeypatch):
    (tmp_path / "release").write_text("")
    monkeypatch.setenv("MINIMAX_H3_IMAGE_CONVERTED_DIR", str(tmp_path / "out"))
    with pytest.raises(FileNotFoundError, match="text encoder"):
        _h3_image_runner(str(tmp_path))._weights_dir()


def test_h3_image_without_weights_fails_to_start(h3_image_converter):
    with pytest.raises(FileNotFoundError, match="MINIMAX_H3_IMAGE_MODEL_PATH"):
        _h3_image_runner("MiniMaxAI/MiniMax-H3-Image")._weights_dir()
