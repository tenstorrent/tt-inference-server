# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Training with presets and preparing checkpoints for inference: the training
model's id, the training workers' chip groups, the catalog's presets, the one
endpoint that merges a LoRA checkpoint or exports a full fine-tune's, the export
subprocess, and a diverged run's metrics. tests/test_safetensors_merge.py has the
merge on safetensors files.
"""

import asyncio
import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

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
            (DeviceTypes.P150X4, DeviceIds.DEVICE_IDS_4_GROUP, (1, 4)),
            (DeviceTypes.P150X8, DeviceIds.DEVICE_IDS_8_GROUP, (2, 4)),
            (DeviceTypes.BLACKHOLE_GALAXY, DeviceIds.DEVICE_IDS_32_GROUP, (8, 4)),
            (DeviceTypes.GALAXY, DeviceIds.DEVICE_IDS_32_GROUP, (4, 8)),
        ],
    )
    def test_one_training_worker_takes_all_of_a_boards_chips(
        self, device, device_ids, mesh
    ):
        config = ModelConfigs[(ModelRunners.TTML_TRAINING, device)]
        assert config["device_ids"] == device_ids.value
        assert config["device_mesh_shape"] == mesh
        assert config["is_galaxy"] is False

    @pytest.mark.parametrize("model_env", ["brought-up-model", None])
    def test_settings_applies_training_config_for_non_enum_model(
        self, monkeypatch, model_env
    ):
        import importlib
        import sys

        if model_env is None:
            monkeypatch.delenv("MODEL", raising=False)
        else:
            monkeypatch.setenv("MODEL", model_env)
        monkeypatch.setenv("MODEL_RUNNER", ModelRunners.TTML_TRAINING.value)
        monkeypatch.setenv("TRAINING_MODEL", "my-org/brought-up-model")
        monkeypatch.setenv("DEVICE", DeviceTypes.P300X2.value)
        monkeypatch.delenv("DEVICE_IDS", raising=False)
        monkeypatch.delenv("IS_GALAXY", raising=False)
        monkeypatch.delenv("DEVICE_MESH_SHAPE", raising=False)

        # Earlier test modules (e.g. test_scheduler.py) replace sys.modules["config.settings"]
        # with a Mock at import time; load the real Settings class in isolation.
        saved_settings = sys.modules.pop("config.settings", None)
        try:
            real_settings_mod = importlib.import_module("config.settings")
            loaded = real_settings_mod.Settings()
        finally:
            if saved_settings is not None:
                sys.modules["config.settings"] = saved_settings
            else:
                sys.modules.pop("config.settings", None)

        assert loaded.model_runner == ModelRunners.TTML_TRAINING.value
        assert loaded.device_ids == DeviceIds.DEVICE_IDS_4_GROUP.value
        assert loaded.device_mesh_shape == (1, 4)
        assert loaded.is_galaxy is False
        assert loaded.download_weights_from_service is False


class TestRunnerEnvironment:
    @pytest.mark.parametrize(
        "device, device_id, expected_desc",
        [
            ("p150", "0", "p150_mesh_graph_descriptor.textproto"),
            ("p300", "0", "p150_mesh_graph_descriptor.textproto"),
            ("p300", "0,1", None),
            ("p300x2", "0", "p150_mesh_graph_descriptor.textproto"),
            ("p300x2", "0,1,2,3", None),
            ("p150x4", "0", "p150_mesh_graph_descriptor.textproto"),
            ("p150x4", "0,1,2,3", None),
            ("p150x8", "0", "p150_mesh_graph_descriptor.textproto"),
        ],
    )
    def test_a_training_worker_on_one_chip_of_a_board_gets_the_mesh_descriptor(
        self, monkeypatch, device, device_id, expected_desc
    ):
        import utils.runner_utils as runner_utils

        assert (
            runner_utils._BH_DEVICE_MESH_DESCRIPTORS["p150x4"]
            == "p150_x4_mesh_graph_descriptor.textproto"
        )
        assert (
            runner_utils._BH_DEVICE_MESH_DESCRIPTORS["p150x8"]
            == "p150_x8_mesh_graph_descriptor.textproto"
        )

        settings = MagicMock()
        settings.model_runner = ModelRunners.TTML_TRAINING.value
        settings.device = device
        settings.is_galaxy = False
        settings.enable_telemetry = False
        settings.default_throttle_level = None
        monkeypatch.setattr(runner_utils, "settings", settings)
        monkeypatch.delenv("TT_MESH_GRAPH_DESC_PATH", raising=False)
        with patch.object(runner_utils, "set_torch_thread_limits"):
            runner_utils.setup_runner_environment(device_id)
        if expected_desc is None:
            assert "TT_MESH_GRAPH_DESC_PATH" not in os.environ
        else:
            assert os.environ["TT_MESH_GRAPH_DESC_PATH"].endswith(f"/{expected_desc}")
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

    def test_lists_a_model_enum_without_display_name_when_preset_matches_hf_id(
        self, tmp_path, monkeypatch
    ):
        from utils.build_catalog import build_training_catalog

        monkeypatch.setenv("TRAINING_STORE_ROOT", str(tmp_path))
        model_id = ModelNames.QWEN_3_32B.value
        hf_id = SupportedModels.QWEN_3_32B.value
        presets = [{"name": "qwen3-32b/p300x2-lora", "method": "lora", "model": hf_id}]
        (tmp_path / "training_presets.json").write_text(json.dumps(presets))
        [listed] = build_training_catalog("p300x2", (1, 4), 1, model=model_id)["models"]
        assert listed["id"] == model_id
        assert listed["model_config"] == hf_id
        assert listed["supported"] is True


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

        with patch(
            "model_services.training_service.run_export_subprocess_async"
        ) as run:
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

        async def export(checkpoint, output_dir):
            os.makedirs(output_dir, exist_ok=True)
            (open(os.path.join(output_dir, "config.json"), "w")).close()

        with patch(
            "model_services.training_service.run_export_subprocess_async",
            side_effect=export,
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

        async def broken(checkpoint, output_dir):
            os.makedirs(output_dir, exist_ok=True)
            raise RuntimeError("export failed")

        with patch(
            "model_services.training_service.run_export_subprocess_async",
            side_effect=broken,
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
    @pytest.mark.asyncio
    async def test_runs_ttmls_export_and_raises_on_failure(self):
        from utils.model_export_utils import run_export_subprocess_async

        done = MagicMock(returncode=0)
        done.communicate = AsyncMock(return_value=(b"", b""))
        with patch(
            "utils.model_export_utils.asyncio.create_subprocess_exec",
            new=AsyncMock(return_value=done),
        ) as create_proc:
            await run_export_subprocess_async(
                "/store/checkpoints/j/ckpt-step-5", "/out", python_executable="py"
            )
        assert list(create_proc.call_args.args) == [
            "py",
            "-m",
            "ttml.jobs.export",
            "/store/checkpoints/j/ckpt-step-5",
            "/out",
        ]
        failed = MagicMock(returncode=1)
        failed.communicate = AsyncMock(return_value=(b"", b"no state"))
        with patch(
            "utils.model_export_utils.asyncio.create_subprocess_exec",
            new=AsyncMock(return_value=failed),
        ):
            with pytest.raises(RuntimeError, match="no state"):
                await run_export_subprocess_async("/c", "/out")

    @pytest.mark.asyncio
    async def test_run_merge_subprocess_async_cmd_env_error_timeout_and_cancel(
        self, tmp_path, monkeypatch
    ):
        import sys

        from utils.model_export_utils import run_merge_subprocess_async

        monkeypatch.setenv("TT_METAL_HOME", "/should/be/dropped")
        done = MagicMock(returncode=0)
        done.communicate = AsyncMock(return_value=(b"", b""))
        with patch(
            "utils.model_export_utils.asyncio.create_subprocess_exec",
            new=AsyncMock(return_value=done),
        ) as create_proc:
            await run_merge_subprocess_async(
                "org/base",
                "/adp",
                "/out",
                python_executable="py-merge",
                cwd="/app",
                dtype_str="torch.float16",
            )
        assert list(create_proc.call_args.args) == [
            "py-merge",
            "-m",
            "utils.adapter_merge_utils",
            "--base-model",
            "org/base",
            "--adapter-path",
            "/adp",
            "--output-dir",
            "/out",
            "--dtype",
            "torch.float16",
        ]
        assert create_proc.call_args.kwargs["cwd"] == "/app"
        assert create_proc.call_args.kwargs["env"]["PYTHONPATH"] == "/app"
        assert "TT_METAL_HOME" not in create_proc.call_args.kwargs["env"]

        # Non-zero exit raises RuntimeError with stderr.
        failed = MagicMock(returncode=2)
        failed.communicate = AsyncMock(return_value=(b"out", b"merge boom"))
        with patch(
            "utils.model_export_utils.asyncio.create_subprocess_exec",
            new=AsyncMock(return_value=failed),
        ):
            with pytest.raises(RuntimeError, match="merge boom"):
                await run_merge_subprocess_async(
                    "org/base", "/adp", "/out", python_executable="py-merge", cwd="/app"
                )

        # Real sleeping subprocess is terminated and reaped on timeout and on cancel.
        with patch(
            "utils.adapter_merge_utils._build_merge_cmd_and_env",
            return_value=(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                str(tmp_path),
                dict(os.environ),
            ),
        ):
            with pytest.raises(RuntimeError, match="timed out"):
                await run_merge_subprocess_async(
                    "org/base", "/adp", "/out", timeout=0.05
                )

            task = asyncio.create_task(
                run_merge_subprocess_async("org/base", "/adp", "/out")
            )
            await asyncio.sleep(0.1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    @pytest.mark.asyncio
    async def test_terminate_and_reap_survives_repeated_cancel_on_sigterm_ignoring_child(
        self, monkeypatch
    ):
        import sys

        from utils import model_export_utils as meu

        monkeypatch.setattr(meu, "_TERMINATE_GRACE_SECONDS", 0.05)
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await asyncio.sleep(0.08)
        reap_task = asyncio.create_task(meu._terminate_and_reap(proc))
        await asyncio.sleep(0.02)
        reap_task.cancel()
        await reap_task
        assert proc.returncode is not None

    def test_job_database_migration_and_checkpoint_metric_sanitization(self, tmp_path):
        import sqlite3

        from utils.job_database import JobDatabase
        from utils.job_manager import JobManager

        db_path = tmp_path / "legacy.db"
        # Pre-seed legacy metrics table with value NOT NULL and a stale leftover metrics_new table.
        conn = sqlite3.connect(str(db_path))
        conn.executescript("""
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY,
                job_type TEXT NOT NULL,
                model TEXT NOT NULL,
                request_parameters TEXT,
                status TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                completed_at INTEGER,
                error_message TEXT,
                result_path TEXT,
                org_id TEXT
            );
            CREATE TABLE metrics (
                job_id TEXT NOT NULL,
                global_step INTEGER NOT NULL,
                epoch INTEGER NOT NULL,
                metric_name TEXT NOT NULL,
                value FLOAT NOT NULL,
                learning_rate FLOAT,
                timestamp REAL NOT NULL,
                PRIMARY KEY (job_id, global_step, metric_name)
            );
            CREATE TABLE metrics_new (dummy INT);
        """)
        conn.commit()
        conn.close()

        db = JobDatabase(db_path)
        db.insert_job(
            job_id="j1",
            job_type="training",
            model="m",
            request_parameters={},
            status="in_progress",
            created_at=1,
        )
        jm = SimpleNamespace(db=db, _sanitize_json=JobManager._sanitize_json)
        JobManager._insert_checkpoint(
            jm,
            "j1",
            {
                "id": "ckpt-step-1",
                "step": 1,
                "epoch": 0,
                "metrics": {"train_loss": float("nan"), "nested": [float("inf"), 0.5]},
                "created_at": 2.0,
            },
            0,
        )
        saved = db.get_checkpoints("j1")
        assert saved[0]["metrics"] == {"train_loss": None, "nested": [None, 0.5]}

    @pytest.mark.asyncio
    async def test_training_is_refused_while_a_model_export_is_unfinished(
        self, merge_service, tmp_path
    ):
        from domain.adapter_merge_request import AdapterMergeRequest
        from domain.training_request import TrainingRequest
        from fastapi import HTTPException

        service, fake_jm = merge_service
        checkpoint = tmp_path / "full-1" / "ckpt-step-100"
        (checkpoint / "state").mkdir(parents=True)
        fake_jm._checkpoints = [{"id": "ckpt-step-100"}]
        fake_jm._result_path = str(tmp_path / "full-1")
        fake_jm.has_unfinished_jobs = lambda job_type: False
        fake_jm.get_job_metadata = lambda job_id: {"status": "in_progress"}

        async def create_job(**kwargs):
            return {"job_id": kwargs["job_id"]}

        fake_jm.create_job = create_job
        await service.create_checkpoint_export_job(
            AdapterMergeRequest(source_job_id="full-1", checkpoint_id="ckpt-step-100")
        )

        with pytest.raises(HTTPException) as refused:
            await service.create_job(JobTypes.TRAINING, TrainingRequest())
        assert refused.value.status_code == 409
        assert "model export job is queued or running" in refused.value.detail

        # Once a queued export is cancelled/terminal, _has_unfinished_ttml_export prunes it.
        fake_jm.get_job_metadata = lambda job_id: {"status": "cancelled"}
        assert service._has_unfinished_ttml_export() is False
        assert not service._active_ttml_export_jobs

    @pytest.mark.asyncio
    async def test_lora_tt_checkpoint_routes_through_lora_state_export(
        self, merge_service, tmp_path
    ):
        from domain.adapter_merge_request import AdapterMergeRequest

        service, fake_jm = merge_service
        checkpoint = tmp_path / "lora-tt" / "ckpt-step-100"
        (checkpoint / "state").mkdir(parents=True)
        (checkpoint / "state" / "header.json").write_text(
            json.dumps(
                {
                    "format": "ttml.dcp",
                    "version": 2,
                    "user": {
                        "job": {
                            "schema_version": 1,
                            "strategy": "sft",
                            "lora": {"r": 4, "alpha": 8},
                        }
                    },
                }
            )
        )
        fake_jm._checkpoints = [{"id": "ckpt-step-100"}]
        fake_jm._result_path = str(tmp_path / "lora-tt")
        created = []

        async def create_job(**kwargs):
            created.append(kwargs)
            return {"job_id": kwargs["job_id"]}

        fake_jm.create_job = create_job
        await service.create_checkpoint_export_job(
            AdapterMergeRequest(source_job_id="lora-tt", checkpoint_id="ckpt-step-100")
        )
        assert [job["task_function"] for job in created] == [
            service.run_lora_state_export
        ]

    @pytest.mark.asyncio
    async def test_run_lora_state_export_extracts_then_merges(
        self, merge_service, tmp_path
    ):
        from domain.adapter_merge_request import AdapterMergeRequest
        from model_services.training_service import MERGE_INFO_FILE_NAME

        service, _ = merge_service
        request = AdapterMergeRequest(
            source_job_id="lora-tt", checkpoint_id="ckpt-step-100"
        )
        request._adapter_path = str(tmp_path / "lora-tt" / "ckpt-step-100")
        request._output_model_path = str(tmp_path / "merged_models" / "lora-merged")
        seen_temp_dirs = []

        async def fake_export(ckpt, temp_dir):
            seen_temp_dirs.append(temp_dir)
            assert os.path.isdir(temp_dir)
            with open(os.path.join(temp_dir, "adapter_config.json"), "w") as f:
                f.write("{}")

        async def fake_merge(base, temp_dir, out_dir):
            assert temp_dir == seen_temp_dirs[0]
            assert not service._active_ttml_export_jobs
            os.makedirs(out_dir, exist_ok=True)

        service._active_ttml_export_jobs.add(request._task_id)
        with patch(
            "model_services.training_service.run_export_subprocess_async",
            side_effect=fake_export,
        ), patch(
            "model_services.training_service.run_merge_subprocess_async",
            side_effect=fake_merge,
        ):
            assert (
                await service.run_lora_state_export(request)
                == request._output_model_path
            )
        assert not os.path.exists(seen_temp_dirs[0])
        assert os.path.isfile(
            os.path.join(request._output_model_path, MERGE_INFO_FILE_NAME)
        )

        # Negative holds_lora_state cases: bool/wrong schema_version and non-dict lora.
        from model_services.training_service import holds_lora_state

        bad_ckpt = tmp_path / "bad-lora-tt"
        (bad_ckpt / "state").mkdir(parents=True)
        for bad_job in (
            {"schema_version": True, "lora": {"r": 4}},
            {"schema_version": 2, "lora": {"r": 4}},
            {"schema_version": 1, "lora": None},
            {"schema_version": 1, "lora": False},
        ):
            (bad_ckpt / "state" / "header.json").write_text(
                json.dumps(
                    {"format": "ttml.dcp", "version": 2, "user": {"job": bad_job}}
                )
            )
            assert holds_lora_state(str(bad_ckpt)) is False

        # _has_unfinished_ttml_export stays True while _model_export_lock is held
        # (e.g. during stuck-job force-cancel teardown after metadata flips to failed).
        async with service._model_export_lock:
            assert service._has_unfinished_ttml_export() is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "with_state", [False, True], ids=["hf_only", "hf_with_resume_state"]
    )
    async def test_hf_checkpoint_stages_directly_on_export(
        self, merge_service, tmp_path, with_state
    ):
        from domain.adapter_merge_request import AdapterMergeRequest
        from model_services.training_service import MERGE_INFO_FILE_NAME

        service, fake_jm = merge_service
        checkpoint = tmp_path / "full-hf" / "ckpt-step-100"
        checkpoint.mkdir(parents=True)
        (checkpoint / "config.json").write_text('{"model_type": "llama"}')
        if with_state:
            (checkpoint / "state").mkdir()
            (checkpoint / "state" / "index.json").write_text("{}")
        fake_jm._checkpoints = [{"id": "ckpt-step-100"}]
        fake_jm._result_path = str(tmp_path / "full-hf")
        created = []

        async def create_job(**kwargs):
            created.append(kwargs)
            return {"job_id": kwargs["job_id"]}

        fake_jm.create_job = create_job
        request = AdapterMergeRequest(
            source_job_id="full-hf", checkpoint_id="ckpt-step-100"
        )
        await service.create_checkpoint_export_job(request)
        assert [job["task_function"] for job in created] == [
            service.run_hf_checkpoint_stage
        ]

        out = await service.run_hf_checkpoint_stage(request)
        assert os.path.isfile(os.path.join(out, "config.json"))
        assert os.path.isfile(os.path.join(out, MERGE_INFO_FILE_NAME))
        assert not os.path.exists(os.path.join(out, "state"))

    @pytest.mark.asyncio
    async def test_cancelled_export_terminates_live_subprocess_before_cleanup(
        self, merge_service, tmp_path
    ):
        import asyncio
        import sys
        from domain.adapter_merge_request import AdapterMergeRequest

        service, _ = merge_service
        request = AdapterMergeRequest(
            source_job_id="full-1", checkpoint_id="ckpt-step-100"
        )
        request._adapter_path = str(tmp_path / "full-1" / "ckpt-step-100")
        request._output_model_path = str(tmp_path / "merged_models" / "model-cancel")
        pid_file = tmp_path / "child.pid"

        # Spawn a real sleeping child process so task cancellation must terminate and reap it.
        child_script = (
            "import os, sys, time; "
            f"os.makedirs({request._output_model_path!r}, exist_ok=True); "
            f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
            "time.sleep(30)"
        )
        service._active_ttml_export_jobs.add(request._task_id)
        with patch(
            "utils.model_export_utils._export_cmd",
            return_value=[sys.executable, "-c", child_script],
        ):
            task = asyncio.create_task(service.run_model_export(request))
            for _ in range(100):
                if pid_file.is_file() and pid_file.read_text().strip():
                    break
                await asyncio.sleep(0.02)
            assert pid_file.is_file(), "child export subprocess did not start"
            child_pid = int(pid_file.read_text().strip())
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        # Child process must already be dead before run_model_export returned and released locks.
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
        assert not os.path.exists(request._output_model_path)
        assert not service._active_ttml_export_jobs
        assert not service._model_export_lock.locked()

    def test_training_service_refuses_unset_training_model(self):
        from model_services.training_service import TrainingService

        fake_settings = MagicMock(training_model=None)
        with patch(
            "model_services.training_service.get_settings", return_value=fake_settings
        ):
            with pytest.raises(ValueError, match="TRAINING_MODEL must be set"):
                TrainingService()

    def test_job_database_persists_non_finite_metric_as_null(self, tmp_path):
        from utils.job_database import JobDatabase
        from utils.job_manager import JobManager

        db = JobDatabase(tmp_path / "jobs.db")
        db.insert_job("job-nan", "training", "m", {}, "running", 1)
        jm = JobManager.__new__(JobManager)
        jm.db = db
        jm._insert_metric(
            "job-nan",
            {
                "global_step": 1,
                "epoch": 1,
                "metric_name": "train_loss",
                "value": float("nan"),
                "learning_rate": 1e-4,
                "timestamp": 1.0,
            },
            0,
        )
        jm._insert_metric(
            "job-nan",
            {
                "global_step": 2,
                "epoch": 1,
                "metric_name": "train_loss",
                "value": float("inf"),
                "learning_rate": 1e-4,
                "timestamp": 2.0,
            },
            1,
        )
        metrics = db.get_metrics_flat("job-nan")
        assert [m["value"] for m in metrics] == [None, None]

    def test_job_database_migrates_existing_not_null_metrics_table(self, tmp_path):
        import sqlite3

        from utils.job_database import JobDatabase
        from utils.job_manager import JobManager

        db_path = tmp_path / "legacy_jobs.db"
        conn = sqlite3.connect(str(db_path))
        conn.executescript("""
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY,
                job_type TEXT NOT NULL,
                model TEXT NOT NULL,
                request_parameters TEXT,
                status TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                completed_at INTEGER,
                error_message TEXT,
                result_path TEXT,
                org_id TEXT
            );
            CREATE TABLE metrics (
                job_id TEXT NOT NULL,
                global_step INTEGER NOT NULL,
                epoch INTEGER NOT NULL,
                metric_name TEXT NOT NULL,
                value FLOAT NOT NULL,
                learning_rate FLOAT,
                timestamp REAL NOT NULL,
                PRIMARY KEY (job_id, global_step, metric_name),
                FOREIGN KEY(job_id) REFERENCES jobs(id) ON DELETE CASCADE
            );
            INSERT INTO jobs (id, job_type, model, request_parameters, status, created_at)
            VALUES ('job-1', 'training', 'm', '{}', 'running', 1);
            INSERT INTO metrics (job_id, global_step, epoch, metric_name, value, learning_rate, timestamp)
            VALUES ('job-1', 1, 1, 'train_loss', 2.5, 1e-4, 1.0);
        """)
        conn.commit()
        conn.close()

        db = JobDatabase(db_path)
        jm = JobManager.__new__(JobManager)
        jm.db = db
        jm._insert_metric(
            "job-1",
            {
                "global_step": 2,
                "epoch": 1,
                "metric_name": "train_loss",
                "value": float("nan"),
                "learning_rate": 1e-4,
                "timestamp": 2.0,
            },
            1,
        )
        assert [m["value"] for m in db.get_metrics_flat("job-1")] == [2.5, None]
