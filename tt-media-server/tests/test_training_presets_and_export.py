# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Training with presets and preparing checkpoints for inference: the training
model's id, the training workers' chip groups, the catalog's presets, the one
endpoint that merges a LoRA checkpoint or exports a full fine-tune's, the export
subprocess, and a diverged run's metrics. tests/test_safetensors_merge.py has the
merge on safetensors files.
"""

import json
import os
from unittest.mock import MagicMock, patch

import pytest

from config.constants import (
    DeviceIds,
    DeviceTypes,
    JobTypes,
    ModelConfigs,
    ModelNames,
    ModelRunners,
    SupportedModels,
    training_model_id,
)

from tests.test_adapter_merge_workflow import FakeJobManager


@pytest.fixture
def merge_service(tmp_path, monkeypatch):
    """A TrainingService wired to a FakeJobManager, as test_adapter_merge_workflow
    makes it."""
    from contextlib import ExitStack

    monkeypatch.setenv("CACHE_ROOT", str(tmp_path))
    settings = MagicMock()
    settings.training_model = ModelNames.LLAMA_3_1_8B.value
    settings.download_weights_from_service = False
    fake_jm = FakeJobManager(checkpoints=[], result_path=None)
    # No training job is queued or running, unless a test says so.
    fake_jm.has_unfinished_jobs = lambda job_type: False
    with ExitStack() as stack:
        for target in (
            "model_services.training_service.Manager",
            "model_services.base_job_service.Manager",
            "model_services.base_service.get_scheduler",
            "model_services.base_service.TTLogger",
            "model_services.base_service.HuggingFaceUtils",
        ):
            stack.enter_context(patch(target))
        stack.enter_context(
            patch("model_services.training_service.get_settings", return_value=settings)
        )
        stack.enter_context(patch("model_services.base_service.settings", settings))
        stack.enter_context(patch("model_services.base_job_service.settings", settings))
        stack.enter_context(
            patch(
                "model_services.base_job_service.get_job_manager", return_value=fake_jm
            )
        )
        from model_services.training_service import TrainingService

        yield TrainingService(), fake_jm


class TestTrainingModel:
    def test_a_model_name_of_the_server_is_its_hub_id(self):
        assert (
            training_model_id(ModelNames.LLAMA_3_1_8B_INSTRUCT.value)
            == SupportedModels.LLAMA_3_1_8B_INSTRUCT.value
        )

    def test_any_other_name_is_a_hub_id_a_preset_covers(self):
        assert training_model_id("my-org/brought-up-model") == "my-org/brought-up-model"

    @pytest.mark.parametrize(
        "device, device_ids, mesh",
        [
            (DeviceTypes.P150, DeviceIds.DEVICE_IDS_1, (1, 1)),
            (DeviceTypes.P300, DeviceIds.DEVICE_IDS_2_GROUP, (1, 2)),
            (DeviceTypes.P300X2, DeviceIds.DEVICE_IDS_4_GROUP, (1, 4)),
        ],
    )
    def test_one_training_worker_takes_all_of_a_boards_chips(
        self, device, device_ids, mesh
    ):
        config = ModelConfigs[(ModelRunners.TTML_TRAINING, device)]
        assert config["device_ids"] == device_ids.value
        assert config["device_mesh_shape"] == mesh


class TestRunnerEnvironment:
    @pytest.mark.parametrize("device_id, described", [("0", True), ("0,1", False)])
    def test_a_training_worker_on_one_chip_of_a_board_gets_the_mesh_descriptor(
        self, monkeypatch, device_id, described
    ):
        import utils.runner_utils as runner_utils

        settings = MagicMock()
        settings.model_runner = ModelRunners.TTML_TRAINING.value
        settings.device = "p300"
        settings.is_galaxy = False
        settings.enable_telemetry = False
        settings.default_throttle_level = None
        monkeypatch.setattr(runner_utils, "settings", settings)
        monkeypatch.delenv("TT_MESH_GRAPH_DESC_PATH", raising=False)
        with patch.object(runner_utils, "set_torch_thread_limits"):
            runner_utils.setup_runner_environment(device_id)
        assert ("TT_MESH_GRAPH_DESC_PATH" in os.environ) == described
        monkeypatch.delenv("TT_MESH_GRAPH_DESC_PATH", raising=False)
        monkeypatch.delenv("TT_VISIBLE_DEVICES", raising=False)


class TestCatalogPresets:
    def test_lists_the_presets_the_runner_wrote(self, tmp_path, monkeypatch):
        from utils.build_catalog import build_training_catalog

        monkeypatch.setenv("TRAINING_STORE_ROOT", str(tmp_path))
        catalog = build_training_catalog(DeviceTypes.P150.value, (1, 1), 1)
        assert catalog["presets"] == [], "no runner has warmed up"
        presets = [{"name": "llama-3.1-8b/p150-lora", "method": "lora"}]
        (tmp_path / "training_presets.json").write_text(json.dumps(presets))
        catalog = build_training_catalog(DeviceTypes.P150.value, (1, 1), 1)
        assert catalog["presets"] == presets

    def test_lists_a_model_a_preset_covers_that_the_server_doesnt_name(
        self, tmp_path, monkeypatch
    ):
        from utils.build_catalog import build_training_catalog

        monkeypatch.setenv("TRAINING_STORE_ROOT", str(tmp_path))
        model = "my-org/brought-up-model"
        assert build_training_catalog("p150", (1, 1), 1, model=model)["models"] == []
        presets = [{"name": "mine/p150-lora", "method": "lora", "model": model}]
        (tmp_path / "training_presets.json").write_text(json.dumps(presets))
        [listed] = build_training_catalog("p150", (1, 1), 1, model=model)["models"]
        assert listed["id"] == model and listed["supported"] is True


class TestCheckpointExport:
    def _checkpoint(self, tmp_path, job, adapter=False, state=False):
        directory = tmp_path / job / "ckpt-step-100"
        directory.mkdir(parents=True)
        if adapter:
            (directory / "adapter_config.json").write_text("{}")
        if state:
            (directory / "state").mkdir()
        return directory

    def _wire(self, service, fake_jm, tmp_path, job, training=False):
        fake_jm._checkpoints = [{"id": "ckpt-step-100"}]
        fake_jm._result_path = str(tmp_path / job)
        fake_jm.has_unfinished_jobs = lambda job_type: (
            training and job_type == JobTypes.TRAINING
        )
        created = []

        async def create_job(**kwargs):
            created.append(kwargs)
            return {"job_id": kwargs["job_id"]}

        fake_jm.create_job = create_job
        return created

    @pytest.mark.asyncio
    async def test_a_full_fine_tunes_checkpoint_is_exported(
        self, merge_service, tmp_path
    ):
        from domain.adapter_merge_request import AdapterMergeRequest

        service, fake_jm = merge_service
        checkpoint = self._checkpoint(tmp_path, "full-1", state=True)
        created = self._wire(service, fake_jm, tmp_path, "full-1")
        request = AdapterMergeRequest(
            source_job_id="full-1", checkpoint_id="ckpt-step-100"
        )
        await service.create_checkpoint_export_job(request)

        [job] = created
        assert job["job_type"] == JobTypes.MODEL_EXPORT
        assert job["task_function"] == service.run_model_export
        assert request._adapter_path == str(checkpoint)
        assert request._output_model_path.startswith(str(tmp_path / "merged_models"))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "state", [False, True], ids=["adapter", "adapter_and_state"]
    )
    async def test_a_lora_checkpoints_export_is_a_merge(
        self, merge_service, tmp_path, state
    ):
        from domain.adapter_merge_request import AdapterMergeRequest

        service, fake_jm = merge_service
        checkpoint = self._checkpoint(tmp_path, "lora-1", adapter=True, state=state)
        created = self._wire(service, fake_jm, tmp_path, "lora-1")
        request = AdapterMergeRequest(
            source_job_id="lora-1", checkpoint_id="ckpt-step-100"
        )
        await service.create_checkpoint_export_job(request)

        [job] = created
        assert job["job_type"] == JobTypes.MODEL_EXPORT
        assert job["task_function"] == service.run_adapter_merge
        assert request._adapter_path == str(checkpoint)

    @pytest.mark.asyncio
    async def test_an_export_is_refused_while_a_training_job_is_unfinished(
        self, merge_service, tmp_path
    ):
        """An export waits for the chips a training job holds, so it isn't queued
        behind one; a merge needs no chips and is."""
        from domain.adapter_merge_request import AdapterMergeRequest
        from fastapi import HTTPException

        service, fake_jm = merge_service
        self._checkpoint(tmp_path, "full-1", state=True)
        created = self._wire(service, fake_jm, tmp_path, "full-1", training=True)
        with pytest.raises(HTTPException) as refused:
            await service.create_checkpoint_export_job(
                AdapterMergeRequest(
                    source_job_id="full-1", checkpoint_id="ckpt-step-100"
                )
            )
        assert refused.value.status_code == 409
        assert "training job is queued or running" in refused.value.detail
        assert created == []

        self._checkpoint(tmp_path, "lora-1", adapter=True)
        created = self._wire(service, fake_jm, tmp_path, "lora-1", training=True)
        await service.create_checkpoint_export_job(
            AdapterMergeRequest(source_job_id="lora-1", checkpoint_id="ckpt-step-100")
        )
        assert [job["task_function"] for job in created] == [service.run_adapter_merge]

    @pytest.mark.asyncio
    async def test_an_export_fails_if_training_started_while_it_waited(
        self, merge_service, tmp_path
    ):
        from domain.adapter_merge_request import AdapterMergeRequest
        from utils.job_manager import JobFailure

        service, fake_jm = merge_service
        fake_jm.has_unfinished_jobs = lambda job_type: job_type == JobTypes.TRAINING
        request = AdapterMergeRequest(
            source_job_id="full-1", checkpoint_id="ckpt-step-100"
        )
        request._adapter_path = str(tmp_path / "full-1" / "ckpt-step-100")
        request._output_model_path = str(tmp_path / "merged_models" / "model-x")

        with patch("model_services.training_service.run_export_subprocess") as run:
            with pytest.raises(JobFailure, match="did not start") as failed:
                await service.run_model_export(request)
        assert failed.value.code == "training_in_progress"
        run.assert_not_called()

    def test_lists_only_the_checkpoints_still_on_disk(self, merge_service, tmp_path):
        """A full fine-tune keeps its last few checkpoints and deletes the older
        ones; the job recorded every one it saved."""
        service, fake_jm = merge_service
        for step in (10, 15):
            (tmp_path / "full-1" / f"ckpt-step-{step}" / "state").mkdir(parents=True)
        fake_jm._checkpoints = [{"id": f"ckpt-step-{step}"} for step in (5, 10, 15)]
        fake_jm._result_path = str(tmp_path / "full-1")

        listed = service.get_job_checkpoints("full-1")

        assert [ckpt["id"] for ckpt in listed] == ["ckpt-step-10", "ckpt-step-15"]
        assert service.get_checkpoint_download_path("full-1", "ckpt-step-5") is None

    @pytest.mark.asyncio
    async def test_the_export_writes_its_info_or_leaves_nothing(
        self, merge_service, tmp_path
    ):
        from domain.adapter_merge_request import AdapterMergeRequest
        from model_services.training_service import MERGE_INFO_FILE_NAME

        service, _ = merge_service
        request = AdapterMergeRequest(
            source_job_id="full-1", checkpoint_id="ckpt-step-100"
        )
        request._adapter_path = str(tmp_path / "full-1" / "ckpt-step-100")
        request._output_model_path = str(tmp_path / "merged_models" / "model-x")

        def export(checkpoint, output_dir):
            os.makedirs(output_dir, exist_ok=True)
            (open(os.path.join(output_dir, "config.json"), "w")).close()

        with patch(
            "model_services.training_service.run_export_subprocess", side_effect=export
        ) as run:
            assert await service.run_model_export(request) == request._output_model_path
        run.assert_called_once_with(request._adapter_path, request._output_model_path)
        info = json.load(
            open(os.path.join(request._output_model_path, MERGE_INFO_FILE_NAME))
        )
        assert info["checkpoint_id"] == "ckpt-step-100"

        failed = AdapterMergeRequest(
            source_job_id="full-1", checkpoint_id="ckpt-step-100"
        )
        failed._adapter_path = request._adapter_path
        failed._output_model_path = str(tmp_path / "merged_models" / "model-y")

        def broken(checkpoint, output_dir):
            os.makedirs(output_dir, exist_ok=True)
            raise RuntimeError("export failed")

        with patch(
            "model_services.training_service.run_export_subprocess", side_effect=broken
        ):
            with pytest.raises(RuntimeError, match="export failed"):
                await service.run_model_export(failed)
        assert not os.path.exists(failed._output_model_path)

    def test_export_is_the_one_endpoint(self):
        from open_ai_api.fine_tuning import router

        paths = {route.path for route in router.routes}
        assert "/jobs/{job_id}/checkpoints/{checkpoint_id}/export" in paths
        assert "/jobs/{job_id}/checkpoints/{checkpoint_id}/merge" not in paths


class TestMetricsOfARunThatDiverged:
    def test_a_loss_that_is_not_finite_reads_as_null(self, merge_service, tmp_path):
        """JSON has no inf or NaN: the endpoints would fail with a 500 otherwise."""
        service, fake_jm = merge_service
        fake_jm.get_job_metrics = lambda job_id, org_id=None: [
            {"global_step": 5, "metric_name": "train_loss", "value": 2.0},
            {"global_step": 10, "metric_name": "train_loss", "value": float("inf")},
            {"global_step": 10, "metric_name": "val_loss", "value": float("nan")},
        ]
        (tmp_path / "full-1" / "ckpt-step-10").mkdir(parents=True)
        fake_jm._checkpoints = [
            {"id": "ckpt-step-10", "metrics": {"train_loss": float("inf"), "x": 0.5}}
        ]
        fake_jm._result_path = str(tmp_path / "full-1")

        metrics = service.get_job_metrics("full-1")
        checkpoints = service.get_job_checkpoints("full-1")

        assert [metric["value"] for metric in metrics] == [2.0, None, None]
        assert checkpoints[0]["metrics"] == {"train_loss": None, "x": 0.5}
        json.dumps([metrics, checkpoints], allow_nan=False)


class TestExportSubprocess:
    def test_runs_ttmls_export_and_raises_on_failure(self):
        from utils.model_export_utils import run_export_subprocess

        done = MagicMock(returncode=0)
        with patch("utils.model_export_utils.subprocess.run", return_value=done) as run:
            run_export_subprocess(
                "/store/checkpoints/j/ckpt-step-5", "/out", python_executable="py"
            )
        assert run.call_args.args[0] == [
            "py",
            "-m",
            "ttml.training.export",
            "/store/checkpoints/j/ckpt-step-5",
            "/out",
        ]
        failed = MagicMock(returncode=1, stdout="", stderr="no state")
        with patch("utils.model_export_utils.subprocess.run", return_value=failed):
            with pytest.raises(RuntimeError, match="no state"):
                run_export_subprocess("/c", "/out")
