# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

import io
import zipfile
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from open_ai_api.fine_tuning import router
from resolver.service_resolver import service_resolver
from security.api_key_checker import get_api_key
from security.org_id_checker import get_org_id


@pytest.fixture
def mock_service():
    service = MagicMock()
    service.delete_job = AsyncMock()
    return service


@pytest.fixture
def client(mock_service):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[service_resolver] = lambda: mock_service
    app.dependency_overrides[get_api_key] = lambda: "test-key"
    app.dependency_overrides[get_org_id] = lambda: "test-org"
    return TestClient(app)


class TestSubmitCustomDatasetJob:
    @pytest.fixture
    def submit(self, client, mock_service):
        settings = MagicMock()
        settings.device = "p150"
        mock_service.create_job = AsyncMock(return_value={"id": "job-1"})

        def _submit(custom_options=None, **overrides):
            dataset = {"id": "custom"}
            if custom_options is not None:
                dataset["custom_options"] = custom_options
            body = {"device_type": "p150", "dataset": dataset}
            body.update(overrides)
            with patch("open_ai_api.fine_tuning.get_settings", return_value=settings):
                return client.post("/jobs", json=body)

        return _submit

    def test_accepts_a_custom_dataset_path_as_given(self, submit, mock_service):
        response = submit(
            {
                "train_dataset_path": "/datasets/train.json",
                "file_type": "json",
                "template": "alpaca",
            }
        )

        assert response.status_code == 201
        request = mock_service.create_job.call_args.args[1]
        custom_options = request.dataset.custom_options
        assert custom_options.train_dataset_path == "/datasets/train.json"
        assert custom_options.file_type == "json"
        assert custom_options.template == "alpaca"
        assert request.metrics.validation.frequency == 0

    def test_leaves_an_unset_file_type_to_the_files_extension(
        self, submit, mock_service
    ):
        response = submit({"train_dataset_path": "/datasets/train.csv"})

        assert response.status_code == 201
        request = mock_service.create_job.call_args.args[1]
        assert request.dataset.custom_options.file_type is None

    def test_rejects_validation_without_a_val_path(self, submit):
        response = submit(
            {"train_dataset_path": "/datasets/train.json"},
            metrics={"validation": {"frequency": 50}},
        )
        assert response.status_code == 422

    def test_rejects_a_save_frequency_that_is_not_a_multiple(
        self, submit, mock_service
    ):
        response = submit(
            {"train_dataset_path": "/datasets/train.json"},
            metrics={"train": {"frequency": 10}},
            checkpoint={"save_strategy": {"type": "step", "frequency": 25}},
        )
        assert response.status_code == 422
        assert "metrics.train.frequency" in response.text
        mock_service.create_job.assert_not_called()

    def test_rejects_a_custom_dataset_without_custom_options(self, submit):
        assert submit().status_code == 422

    def test_rejects_custom_options_for_a_built_in_dataset(self, submit):
        response = submit(
            dataset={
                "id": "sst2",
                "custom_options": {"train_dataset_path": "/datasets/train.json"},
            },
        )
        assert response.status_code == 422

    def test_rejects_a_custom_dataset_without_a_path(self, submit):
        assert submit({"file_type": "json", "template": "alpaca"}).status_code == 422

    def test_rejects_the_old_flat_fields(self, submit):
        response = submit(
            {"train_dataset_path": "/datasets/train.json"}, dataset_loader="Custom"
        )
        assert response.status_code == 422

    def test_returns_500_with_error_message_when_job_creation_fails(
        self, submit, mock_service
    ):
        mock_service.create_job.side_effect = RuntimeError("Job queue unavailable")

        response = submit({"train_dataset_path": "/datasets/train.json"})

        assert response.status_code == 500
        assert response.json()["detail"] == "Job queue unavailable"


class TestSubmitNonFiniteNumbers:
    """JSON has no inf or NaN, but Python's parser reads Infinity, NaN and 1e400 as
    such: a job that kept one could not be listed, and a 422 that echoed one could
    not be encoded."""

    @pytest.fixture
    def submit(self, client, mock_service):
        settings = MagicMock()
        settings.device = "p150"
        mock_service.create_job = AsyncMock(return_value={"id": "job-1"})

        def _submit(text):
            with patch("open_ai_api.fine_tuning.get_settings", return_value=settings):
                return client.post(
                    "/jobs", content=text, headers={"Content-Type": "application/json"}
                )

        return _submit

    @pytest.mark.parametrize(
        "body, loc, value",
        [
            # accepted by the field, which only asks for more than 0
            ('{"optimizer": {"lr": Infinity}}', ["optimizer", "lr"], "inf"),
            # refused by the field, which used to answer 500
            ('{"optimizer": {"lr": NaN}}', ["optimizer", "lr"], "nan"),
            ('{"batch_size": 1e400}', ["batch_size"], "inf"),
            (
                '{"optimizer": {"options": {"betas": [0.9, -Infinity]}}}',
                ["optimizer", "options", "betas", 1],
                "-inf",
            ),
        ],
    )
    def test_refuses_a_number_that_is_not_finite(
        self, submit, mock_service, body, loc, value
    ):
        response = submit(body)

        assert response.status_code == 422
        assert response.json()["detail"] == [
            {
                "type": "finite_number",
                "loc": ["body", *loc],
                "msg": "Input should be a finite number",
                "input": value,
            }
        ]
        mock_service.create_job.assert_not_called()

    def test_accepts_finite_numbers(self, submit, mock_service):
        response = submit('{"optimizer": {"lr": 1e-4, "options": {"eps": 1e-8}}}')

        assert response.status_code == 201
        assert mock_service.create_job.call_args.args[1].optimizer.lr == 1e-4


class TestGetCatalog:
    def test_returns_catalog_json(self, client):
        mock_settings = MagicMock()
        mock_settings.model_runner = "ttml-training"
        with patch("open_ai_api.fine_tuning.get_settings", return_value=mock_settings):
            response = client.get("/catalog")
        assert response.status_code == 200
        data = response.json()
        assert "models" in data
        assert "datasets" in data
        assert "trainers" in data
        assert "optimizers" in data
        assert "clusters" in data
        assert "supported" in data


class TestDeleteJob:
    def test_delete_terminal_job(self, client, mock_service):
        mock_service.delete_job.return_value = True

        response = client.delete("/jobs/job-1")

        assert response.status_code == 204
        mock_service.delete_job.assert_called_once_with("job-1", org_id="test-org")

    def test_force_delete_failure_returns_conflict(self, client, mock_service):
        mock_service.delete_job.side_effect = ValueError(
            "Could not force-delete job job-1"
        )

        response = client.delete("/jobs/job-1")

        assert response.status_code == 409

    def test_delete_missing_job_returns_404(self, client, mock_service):
        mock_service.delete_job.return_value = False

        response = client.delete("/jobs/missing")

        assert response.status_code == 404

    def test_delete_adapter_merge_job(self, client, mock_service):
        mock_service.delete_job.return_value = True

        response = client.delete("/jobs/merge-1")

        assert response.status_code == 204
        mock_service.delete_job.assert_called_once_with("merge-1", org_id="test-org")


class TestSubmitNonFiniteNumbers:
    """JSON has no inf or NaN, but Python's parser reads Infinity, NaN and 1e400 as
    such: a job that kept one could not be listed, and a 422 that echoed one could
    not be encoded."""

    @pytest.fixture
    def submit(self, client, mock_service):
        settings = MagicMock()
        settings.device = "p150"
        mock_service.create_job = AsyncMock(return_value={"id": "job-1"})

        def _submit(text):
            with patch("open_ai_api.fine_tuning.get_settings", return_value=settings):
                return client.post(
                    "/jobs", content=text, headers={"Content-Type": "application/json"}
                )

        return _submit

    @pytest.mark.parametrize(
        "body, loc, value",
        [
            ('{"optimizer": {"lr": Infinity}}', ["optimizer", "lr"], "inf"),
            ('{"optimizer": {"lr": NaN}}', ["optimizer", "lr"], "nan"),
            ('{"batch_size": 1e400}', ["batch_size"], "inf"),
            (
                '{"nested": {"betas": [0.9, -Infinity]}}',
                ["nested", "betas", 1],
                "-inf",
            ),
        ],
    )
    def test_refuses_a_number_that_is_not_finite(
        self, submit, mock_service, body, loc, value
    ):
        response = submit(body)

        assert response.status_code == 422
        assert response.json()["detail"] == [
            {
                "type": "finite_number",
                "loc": ["body", *loc],
                "msg": "Input should be a finite number",
                "input": value,
            }
        ]
        mock_service.create_job.assert_not_called()

    @pytest.mark.parametrize(
        "body",
        [
            '{"optimizer": {"lr": "Infinity"}}',
            '{"optimizer": {"lr": "NaN"}}',
            '{"optimizer": {"weight_decay": "Infinity"}}',
        ],
        ids=["str_inf_lr", "str_nan_lr", "str_inf_wd"],
    )
    def test_refuses_string_encoded_non_finite_floats(self, submit, mock_service, body):
        response = submit(body)

        assert response.status_code == 422
        mock_service.create_job.assert_not_called()

    def test_accepts_finite_numbers(self, submit, mock_service):
        response = submit('{"optimizer": {"lr": 1e-4}}')

        assert response.status_code == 201
        assert mock_service.create_job.call_args.args[1].optimizer.lr == 1e-4


class TestDownloadCheckpoint:
    def _download(self, client, mock_service, checkpoint):
        mock_service.get_checkpoint_download_path.return_value = str(checkpoint)
        return client.get(f"/jobs/job-1/checkpoints/{checkpoint.name}")

    def test_zips_a_lora_checkpoints_adapter(self, client, mock_service, tmp_path):
        checkpoint = tmp_path / "ckpt-step-10"
        checkpoint.mkdir()
        (checkpoint / "adapter_config.json").write_text("{}")
        # Resume DCP state/ must not be zipped into memory alongside the adapter.
        (checkpoint / "state").mkdir()
        (checkpoint / "state" / "huge.safetensors").write_bytes(b"state")

        response = self._download(client, mock_service, checkpoint)

        assert response.status_code == 200
        archive = zipfile.ZipFile(io.BytesIO(response.content))
        assert archive.namelist() == ["adapter_config.json"]

    def test_refuses_a_full_fine_tunes_checkpoint(self, client, mock_service, tmp_path):
        checkpoint = tmp_path / "ckpt-step-10"
        (checkpoint / "state").mkdir(parents=True)

        response = self._download(client, mock_service, checkpoint)

        assert response.status_code == 400
        assert "/checkpoints/ckpt-step-10/export" in response.json()["detail"]

    def test_refuses_an_hf_full_model_checkpoint(self, client, mock_service, tmp_path):
        checkpoint = tmp_path / "ckpt-step-20"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text('{"model_type": "llama"}')

        response = self._download(client, mock_service, checkpoint)

        assert response.status_code == 400
        assert "/checkpoints/ckpt-step-20/export" in response.json()["detail"]


class TestExportCheckpoint:
    def test_keeps_the_status_of_a_refusal(self, client, mock_service):
        mock_service.create_checkpoint_export_job = AsyncMock(
            side_effect=HTTPException(409, "a training job is queued or running")
        )

        response = client.post("/jobs/job-1/checkpoints/ckpt-step-10/export")

        assert response.status_code == 409
        assert response.json()["detail"] == "a training job is queued or running"

    def test_a_missing_checkpoint_is_not_found(self, client, mock_service):
        mock_service.create_checkpoint_export_job = AsyncMock(
            side_effect=ValueError("Checkpoint 'ckpt-step-10' not found")
        )

        response = client.post("/jobs/job-1/checkpoints/ckpt-step-10/export")

        assert response.status_code == 404

    def test_creates_export_job_on_happy_path(self, client, mock_service):
        mock_service.create_checkpoint_export_job = AsyncMock(
            return_value={"id": "exp-1", "status": "queued"}
        )

        response = client.post("/jobs/job-1/checkpoints/ckpt-step-10/export")

        assert response.status_code == 201
        assert response.json() == {"id": "exp-1", "status": "queued"}
        req = mock_service.create_checkpoint_export_job.call_args.args[0]
        assert req.source_job_id == "job-1" and req.checkpoint_id == "ckpt-step-10"
