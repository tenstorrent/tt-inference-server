#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import json
import os
import tempfile
from argparse import Namespace
from pathlib import Path
from unittest.mock import mock_open, patch

import pytest

from run import main
from workflows.model_spec import (
    MODEL_SPECS,
    get_model_id,
)
from workflows.setup_host import HostSetupManager
from workflows.utils import (
    ensure_readwriteable_dir,
    server_log_file_name,
)
from workflows.workflow_config import WORKFLOW_CONFIGS
from workflows.workflow_types import ModelSource, WorkflowType


class TestWorkflowUtils:
    """Test workflow utility functions without heavy mocking."""

    def test_get_model_id_construction(self):
        """Test model ID construction logic."""
        # Test valid case
        model_id = get_model_id("tt-transformers", "Llama-3.1-8B-Instruct", "n150")
        expected = "id_tt-transformers_Llama-3.1-8B-Instruct_n150"
        assert model_id == expected

        # Test validation - None device should raise AssertionError
        with pytest.raises(AssertionError, match="Device must be a string"):
            get_model_id("tt-transformers", "Llama-3.1-8B-Instruct", None)

        # Test validation - empty string device should raise AssertionError
        with pytest.raises(
            AssertionError, match="Device cannot be empty or whitespace-only"
        ):
            get_model_id("tt-transformers", "Llama-3.1-8B-Instruct", "")

        # Test validation - whitespace-only device should raise AssertionError
        with pytest.raises(
            AssertionError, match="Device cannot be empty or whitespace-only"
        ):
            get_model_id("tt-transformers", "Llama-3.1-8B-Instruct", "   ")

        # Test validation - None impl_name should raise AssertionError
        with pytest.raises(AssertionError, match="Impl name must be a string"):
            get_model_id(None, "Llama-3.1-8B-Instruct", "n150")

        # Test validation - empty model_name should raise AssertionError
        with pytest.raises(
            AssertionError, match="Model name cannot be empty or whitespace-only"
        ):
            get_model_id("tt-transformers", "", "n150")

    def test_ensure_readwriteable_dir_creation(self):
        """Test directory creation and permission checking."""
        with tempfile.TemporaryDirectory() as temp_dir:
            test_dir = Path(temp_dir) / "new_dir" / "nested"

            # Test directory creation
            result = ensure_readwriteable_dir(test_dir, raise_on_fail=False)
            assert result is True
            assert test_dir.exists()
            assert test_dir.is_dir()

    def test_ensure_readwriteable_dir_existing_file_error(self):
        """Test error when path exists but is not a directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            test_file = Path(temp_dir) / "existing_file"
            test_file.write_text("content")

            # Should return False when raise_on_fail=False
            result = ensure_readwriteable_dir(test_file, raise_on_fail=False)
            assert result is False

            # Should raise when raise_on_fail=True
            with pytest.raises(ValueError, match="exists but is not a directory"):
                ensure_readwriteable_dir(test_file, raise_on_fail=True)


class TestServerLogFileName:
    """The server log file name must stay one path component deep.

    ``runtime_config.model`` is the full HF repo id, so interpolating it raw
    turned the org prefix into a parent directory that nothing creates, and the
    server died on ``open()`` before it ever started.
    """

    def test_org_prefix_does_not_become_a_directory(self):
        name = server_log_file_name(
            "vllm",
            "2026-07-30_15-48-04",
            "meta-llama/Llama-3.1-8B-Instruct",
            "n150",
            "release",
        )
        assert name == (
            "vllm_2026-07-30_15-48-04_meta-llama__Llama-3.1-8B-Instruct"
            "_n150_release.log"
        )
        assert len(Path(name).parts) == 1

    def test_bare_model_id_is_unchanged(self):
        assert (
            server_log_file_name("media", "ts", "mobilenetv2", "n150", "release")
            == "media_ts_mobilenetv2_n150_release.log"
        )

    @pytest.mark.parametrize(
        "model", ["openai/whisper-large-v3", "microsoft/phi-1_5", "mobilenetv2"]
    )
    def test_log_file_opens_in_an_existing_dir(self, model, tmp_path):
        path = tmp_path / server_log_file_name("vllm", "ts", model, "n150", "release")
        assert path.parent == tmp_path
        with open(path, "w") as f:  # what run_docker_command does
            f.write("")


class TestWorkflowConfigurationValidation:
    """Test workflow configuration validation logic."""

    def test_workflow_config_consistency(self):
        """Test that workflow configurations are consistent without mocking."""
        # Verify all required workflow types have configurations
        required_workflows = [
            WorkflowType.BENCHMARKS,
            WorkflowType.EVALS,
            WorkflowType.SERVER,
        ]

        for workflow_type in required_workflows:
            assert workflow_type in WORKFLOW_CONFIGS
            config = WORKFLOW_CONFIGS[workflow_type]

            # Verify configuration is valid
            assert config.workflow_type == workflow_type
            assert config.run_script_path is not None
            assert isinstance(config.run_script_path, Path)
            assert config.name is not None

    def test_model_spec_data_integrity(self):
        """Test model configuration data integrity without mocking."""
        # Test that model configurations are properly structured
        for model_id, config in MODEL_SPECS.items():
            assert model_id.startswith("id_")
            assert config.model_name is not None
            assert config.impl is not None
            assert config.device_type is not None
            assert config.hf_model_repo is not None
            assert config.model_id == model_id


class TestWorkflowVenvValidation:
    """Test virtual environment configuration validation for different workflow types."""

    def test_workflows_that_require_venv(self):
        """Test that workflows requiring venv configs have them properly defined."""
        workflows_requiring_venv = [
            WorkflowType.BENCHMARKS,
            WorkflowType.EVALS,
        ]

        for workflow_type in workflows_requiring_venv:
            config = WORKFLOW_CONFIGS[workflow_type]
            assert config.workflow_run_script_venv_type is not None, (
                f"{workflow_type.name} workflow must have a venv configuration"
            )

    def test_server_workflow_is_special_case(self):
        """Document that server workflow intentionally has no venv config."""
        server_config = WORKFLOW_CONFIGS[WorkflowType.SERVER]

        # Document the current behavior: server workflow has None venv type
        assert server_config.workflow_run_script_venv_type is None

        # This test documents that server workflow is a special case
        # The code should be updated to handle this gracefully


class TestHostSetupIntegration:
    """Test host setup with strategic mocking for external dependencies."""

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for test files."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            yield Path(tmp_dir)

    @pytest.fixture
    def mock_env_vars(self, temp_dir):
        """Set up mock environment variables."""
        env_vars = {
            "HF_TOKEN": "hf_test_token_123456",
            "JWT_SECRET": "test_jwt_secret_123",
            "HF_HOME": str(temp_dir / "hf_home"),
            "SERVICE_PORT": "8000",
        }
        with patch.dict(os.environ, env_vars):
            yield env_vars

    @pytest.fixture
    def mock_system_calls(self):
        """Mock system calls that interact with external services."""
        with patch("subprocess.run") as mock_subprocess, patch(
            "subprocess.check_output"
        ) as mock_check_output, patch("shutil.disk_usage") as mock_disk_usage, patch(
            "workflows.setup_host.http_request"
        ) as mock_http_request:
            # Mock successful subprocess calls
            mock_subprocess.return_value.returncode = 0
            mock_check_output.return_value = b"abc123def456\n"  # Mock git commit SHA

            # Mock sufficient disk space (100GB free)
            mock_disk_usage.return_value = (
                1000 * 1024**3,
                500 * 1024**3,
                100 * 1024**3,
            )

            # Mock HuggingFace API responses
            def mock_hf_api(url, method="GET", headers=None):
                if "whoami-v2" in url:
                    return b'{"name": "test_user"}', 200, {}
                elif "api/models" in url:
                    return (
                        json.dumps(
                            {"siblings": [{"rfilename": "config.json"}]}
                        ).encode(),
                        200,
                        {},
                    )
                elif "resolve/main" in url:
                    return b"", 200, {}
                return b"", 404, {}

            mock_http_request.side_effect = mock_hf_api

            yield {
                "subprocess": mock_subprocess,
                "check_output": mock_check_output,
                "disk_usage": mock_disk_usage,
                "http_request": mock_http_request,
            }

    @pytest.fixture
    def mock_ram_check(self):
        """Mock RAM check to return sufficient memory."""
        mock_meminfo = "MemAvailable:    52428800 kB\n"  # 50GB in KB
        with patch("builtins.open", mock_open(read_data=mock_meminfo)) as mock_file:
            yield mock_file

    def test_setup_config_default_mode(self):
        """Test SetupConfig in default Docker volume mode (no host_volume, no host_hf_cache)."""
        model_id = "id_tt-transformers_Llama-3.1-8B-Instruct_n150"
        model_spec = MODEL_SPECS[model_id]

        manager = HostSetupManager(
            model_spec=model_spec,
            automatic=True,
            jwt_secret="test_jwt_secret",
            hf_token="hf_test_token_123456",
        )
        config = manager.setup_config

        assert config.docker_volume_name.startswith("volume_id_")
        assert config.host_model_volume_root is None
        assert config.host_model_weights_mount_dir is None
        assert config.container_model_weights_path == (
            config.cache_root / "weights" / model_spec.model_name
        )

    def test_setup_config_host_volume_mode(self, temp_dir):
        """Test SetupConfig with --host-volume."""
        model_id = "id_tt-transformers_Llama-3.1-8B-Instruct_n150"
        model_spec = MODEL_SPECS[model_id]

        host_volume = str(temp_dir / "persistent_volume")
        manager = HostSetupManager(
            model_spec=model_spec,
            automatic=True,
            jwt_secret="test_jwt_secret",
            hf_token="hf_test_token_123456",
            host_volume=host_volume,
        )
        config = manager.setup_config

        assert config.host_model_volume_root is not None
        assert config.persistent_volume_root.resolve() == Path(host_volume).resolve()
        assert config.host_tt_metal_cache_dir is not None

    def test_setup_config_host_hf_cache_mode(self, temp_dir):
        """Test SetupConfig with --host-hf-cache."""
        model_id = "id_tt-transformers_Llama-3.1-8B-Instruct_n150"
        model_spec = MODEL_SPECS[model_id]

        hf_cache = str(temp_dir / "hf_home")
        manager = HostSetupManager(
            model_spec=model_spec,
            automatic=True,
            jwt_secret="test_jwt_secret",
            hf_token="hf_test_token_123456",
            host_hf_cache=hf_cache,
        )
        config = manager.setup_config

        assert Path(config.host_hf_cache).resolve() == Path(hf_cache).resolve()
        assert config.container_readonly_model_weights_dir is not None
        assert config.container_model_weights_mount_dir is not None

    def test_setup_host_default_mode_skips_download(
        self, temp_dir, mock_env_vars, mock_system_calls, mock_ram_check
    ):
        """Test default Docker volume mode: check_setup returns True, no host download."""
        model_id = "id_tt-transformers_Llama-3.1-8B-Instruct_n150"
        model_spec = MODEL_SPECS[model_id]

        manager = HostSetupManager(
            model_spec=model_spec,
            automatic=True,
            jwt_secret="test_jwt_secret",
            hf_token="hf_test_token_123456",
        )

        # In default mode, check_setup should return True (container handles download)
        assert manager.check_setup() is True

    def test_setup_host_host_volume_mode(
        self, temp_dir, mock_env_vars, mock_system_calls, mock_ram_check
    ):
        """Test host setup with --host-volume."""
        model_id = "id_tt-transformers_Llama-3.1-8B-Instruct_n150"
        model_spec = MODEL_SPECS[model_id]

        host_volume = str(temp_dir / "persistent_volume")
        manager = HostSetupManager(
            model_spec=model_spec,
            automatic=True,
            jwt_secret="test_jwt_secret",
            hf_token="hf_test_token_123456",
            host_volume=host_volume,
        )

        with patch.object(manager, "check_setup", return_value=False), patch.object(
            manager, "setup_weights_huggingface"
        ) as mock_setup_weights:
            manager.run_setup()
            assert mock_setup_weights.called

        assert manager.setup_config.model_source == ModelSource.HUGGINGFACE.value
        assert manager.setup_config.host_model_volume_root is not None
        assert manager.setup_config.host_model_volume_root.exists()

    def test_error_handling_insufficient_resources(
        self, temp_dir, mock_env_vars, mock_system_calls, mock_ram_check
    ):
        """Test error handling when system resources are insufficient."""
        # Mock insufficient disk space
        mock_system_calls["disk_usage"].return_value = (
            1000 * 1024**3,
            995 * 1024**3,
            5 * 1024**3,
        )  # Only 5GB free

        model_id = "id_tt-transformers_Llama-3.1-8B-Instruct_n150"
        model_spec = MODEL_SPECS[model_id]

        host_volume = str(temp_dir / "persistent_volume")
        (temp_dir / "persistent_volume").mkdir(parents=True, exist_ok=True)
        manager = HostSetupManager(
            model_spec=model_spec,
            automatic=True,
            jwt_secret="test_jwt_secret",
            hf_token="hf_test_token_123456",
            host_volume=host_volume,
        )

        # Should raise assertion error due to insufficient disk space
        with pytest.raises(AssertionError, match="Insufficient disk space"):
            manager.setup_model_environment()

    def test_hf_token_validation_failure(
        self, temp_dir, mock_env_vars, mock_system_calls, mock_ram_check
    ):
        """Test handling of invalid HuggingFace token."""
        # Mock failed HF API response
        mock_system_calls["http_request"].side_effect = lambda url, **kwargs: (
            b"Unauthorized",
            401,
            {},
        )

        model_id = "id_tt-transformers_Llama-3.1-8B-Instruct_n150"
        model_spec = MODEL_SPECS[model_id]

        manager = HostSetupManager(
            model_spec=model_spec,
            automatic=True,
            jwt_secret="test_jwt_secret",
            hf_token="invalid_token",
        )

        # Should raise assertion error due to invalid token
        with pytest.raises(AssertionError, match="HF_TOKEN validation failed"):
            manager.setup_model_environment()


class _FakeEngineCommand:
    """Stand-in for a build_engine_commands() result: records whether the
    WorkflowRunner executed it and returns a chosen code."""

    def __init__(self, return_code=0):
        self.name = "fake-engine"
        self._return_code = return_code
        self.executed = False

    def execute(self):
        from workflow_module.commands import CommandResult

        self.executed = True
        return CommandResult(command_name=self.name, return_code=self._return_code)


class TestMainWorkflowIntegration:
    """Test main run.py integration with minimal mocking."""

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for test files."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            yield Path(tmp_dir)

    @pytest.fixture
    def mock_env_vars(self, temp_dir):
        """Set up mock environment variables."""
        env_vars = {
            "HF_TOKEN": "hf_test_token_123456",
            "JWT_SECRET": "test_jwt_secret_123",
            "HF_HOME": str(temp_dir / "hf_home"),
            "SERVICE_PORT": "8000",
            "AUTOMATIC_HOST_SETUP": "1",
        }
        with patch.dict(os.environ, env_vars):
            yield env_vars

    @pytest.fixture
    def mock_version_file(self):
        """Mock VERSION file read."""
        with patch("pathlib.Path.read_text", return_value="1.0.0-test"):
            yield

    def test_main_workflow_benchmarks_no_docker(
        self, temp_dir, mock_env_vars, mock_version_file
    ):
        """Test main run.py workflow for benchmarks without docker server.

        Uses a post-0.11 model — pre-0.11 specs are refused by
        validate_runtime_args (_check_image_version_supported). LLM benchmarks
        route to the v2 engine (dispatch_workflows), not the v1 run_workflows.
        """
        test_args = [
            "run.py",
            "--model",
            "Llama-3.2-1B-Instruct",
            "--device",
            "n150",
            "--workflow",
            "benchmarks",
        ]

        with patch("sys.argv", test_args), patch(
            "run.build_engine_commands",
            return_value=[_FakeEngineCommand(return_code=0)],
        ) as mock_build, patch(
            "workflows.utils.get_default_workflow_root_log_dir", return_value=temp_dir
        ), patch("workflows.log_setup.setup_run_logger"):
            # Run main
            result = main()

            assert mock_build.called
            assert result == 0

    def test_main_returns_one_when_any_workflow_fails(
        self, temp_dir, mock_env_vars, mock_version_file
    ):
        """Test main run.py returns failure when any workflow result is non-zero.

        Uses a post-0.11 model — pre-0.11 specs are refused by
        validate_runtime_args (_check_image_version_supported). LLM benchmarks
        route to the v2 engine (dispatch_workflows); main() propagates a non-zero
        return code from either dispatch path identically.
        """
        test_args = [
            "run.py",
            "--model",
            "Llama-3.2-1B-Instruct",
            "--device",
            "n150",
            "--workflow",
            "benchmarks",
        ]

        with patch("sys.argv", test_args), patch(
            "run.build_engine_commands",
            return_value=[_FakeEngineCommand(return_code=1)],
        ) as mock_build, patch(
            "workflows.utils.get_default_workflow_root_log_dir", return_value=temp_dir
        ), patch("workflows.log_setup.setup_run_logger"):
            result = main()

            assert mock_build.called
            assert result == 1

    def test_main_release_raises_when_validate_setup_fails(
        self, temp_dir, mock_env_vars, mock_version_file
    ):
        """Test release propagates setup validation exceptions."""
        test_args = [
            "run.py",
            "--model",
            "Llama-3.1-8B-Instruct",
            "--device",
            "n150",
            "--workflow",
            "release",
        ]

        with patch("sys.argv", test_args), patch(
            "run.validate_setup",
            side_effect=RuntimeError("validation failed"),
        ), patch("run.build_engine_commands") as mock_build, patch(
            "workflows.utils.get_default_workflow_root_log_dir", return_value=temp_dir
        ), patch("workflows.log_setup.setup_run_logger"):
            with pytest.raises(RuntimeError, match="validation failed"):
                main()

        assert not mock_build.called

    def test_main_release_raises_when_server_setup_fails(
        self, temp_dir, mock_env_vars, mock_version_file
    ):
        """Test release propagates host setup exceptions."""
        test_args = [
            "run.py",
            "--model",
            "Llama-3.1-8B-Instruct",
            "--device",
            "n150",
            "--workflow",
            "release",
            "--docker-server",
        ]

        with patch("sys.argv", test_args), patch("run.validate_setup"), patch(
            "run.setup_host",
            side_effect=RuntimeError("host setup failed"),
        ), patch("run.build_engine_commands") as mock_build, patch(
            "workflows.utils.get_default_workflow_root_log_dir", return_value=temp_dir
        ), patch("workflows.log_setup.setup_run_logger"):
            with pytest.raises(RuntimeError, match="host setup failed"):
                main()

        assert not mock_build.called

    def test_main_release_aborts_when_server_start_fails(
        self, temp_dir, mock_env_vars, mock_version_file
    ):
        """Server bring-up failure aborts the run before the workflow runs.

        The combined [ServerCommand, engine] list is driven by one
        WorkflowRunner; the ServerCommand catches the launcher exception and
        returns non-zero, so the runner stops and the engine command never
        executes. main() returns that non-zero code.
        """
        test_args = [
            "run.py",
            "--model",
            "Llama-3.1-8B-Instruct",
            "--device",
            "n150",
            "--workflow",
            "release",
            "--docker-server",
        ]

        engine_cmd = _FakeEngineCommand(return_code=0)
        with patch("sys.argv", test_args), patch("run.validate_setup"), patch(
            "run.setup_host",
            return_value=Namespace(),
        ), patch(
            "workflows.run_docker_server.run_docker_server",
            side_effect=RuntimeError("docker start failed"),
        ), patch("run.build_engine_commands", return_value=[engine_cmd]), patch(
            "workflows.utils.get_default_workflow_root_log_dir", return_value=temp_dir
        ), patch("workflows.log_setup.setup_run_logger"):
            assert main() != 0

        # Server command failed first, so the workflow command never ran.
        assert not engine_cmd.executed

    def test_main_release_raises_when_run_workflows_raises(
        self, temp_dir, mock_env_vars, mock_version_file
    ):
        """Test release propagates workflow orchestration exceptions."""
        test_args = [
            "run.py",
            "--model",
            "Llama-3.1-8B-Instruct",
            "--device",
            "n150",
            "--workflow",
            "release",
        ]

        with patch("sys.argv", test_args), patch(
            "run.build_engine_commands",
            side_effect=RuntimeError("venv setup failed"),
        ), patch(
            "run.validate_setup",
        ), patch(
            "workflows.utils.get_default_workflow_root_log_dir", return_value=temp_dir
        ), patch("workflows.log_setup.setup_run_logger"):
            with pytest.raises(RuntimeError, match="venv setup failed"):
                main()

    def test_main_release_ignores_docker_server_status_after_workflows(
        self, temp_dir, mock_env_vars, mock_version_file
    ):
        """Test release does not perform a Docker status post-check."""
        test_args = [
            "run.py",
            "--model",
            "Llama-3.1-8B-Instruct",
            "--device",
            "n150",
            "--workflow",
            "release",
            "--docker-server",
        ]

        mock_server_handle = {
            "container_name": "tt-inference-server-test",
            "container_id": "abc123",
            "docker_log_file_path": str(temp_dir / "docker.log"),
            "service_port": "8000",
        }

        with patch("sys.argv", test_args), patch(
            "run.validate_setup",
        ), patch(
            "run.setup_host",
            return_value=Namespace(),
        ), patch(
            "workflows.run_docker_server.run_docker_server",
            return_value=mock_server_handle,
        ), patch(
            "run.build_engine_commands",
            return_value=[_FakeEngineCommand(return_code=0)],
        ), patch("subprocess.run") as mock_subprocess_run, patch(
            "run.get_current_commit_sha", return_value="deadbeefdead"
        ), patch(
            "workflows.utils.get_default_workflow_root_log_dir", return_value=temp_dir
        ), patch("workflows.log_setup.setup_run_logger"):
            result = main()

        assert result == 0
        mock_subprocess_run.assert_not_called()

    def test_error_handling_invalid_model(self, mock_env_vars):
        """Test error handling for invalid model configuration."""
        test_args = [
            "run.py",
            "--model",
            "InvalidModel",
            "--device",
            "n150",
            "--workflow",
            "benchmarks",
        ]

        with patch("sys.argv", test_args):
            with pytest.raises(SystemExit):  # argparse should exit on invalid choice
                main()


class TestCheckHfAccessAnonymous:
    """check_hf_access with no token: the anonymous models-API lookup that
    decides public (usable) vs gated (actionable failure)."""

    @pytest.fixture
    def manager(self):
        model_id = "id_tt-transformers_Llama-3.1-8B-Instruct_n150"
        return HostSetupManager(model_spec=MODEL_SPECS[model_id], automatic=True)

    @staticmethod
    def _api_response(payload, status=200):
        return json.dumps(payload).encode(), status, {}

    def test_public_repo_passes(self, manager):
        with patch("workflows.setup_host.http_request") as mock_http:
            mock_http.return_value = self._api_response(
                {"gated": False, "siblings": [{"rfilename": "config.json"}]}
            )
            assert manager.check_hf_access("") is True

    def test_gated_repo_fails(self, manager):
        with patch("workflows.setup_host.http_request") as mock_http, patch(
            "workflows.setup_host.logger"
        ) as mock_logger:
            mock_http.return_value = self._api_response(
                {"gated": "manual", "siblings": [{"rfilename": "config.json"}]}
            )
            assert manager.check_hf_access("") is False
        errors = " ".join(str(c.args[0]) for c in mock_logger.error.call_args_list)
        assert "gated" in errors and "HF_TOKEN" in errors

    def test_non_200_reports_status_not_json_error(self, manager):
        """An HTML error body must report the HTTP status, not 'invalid JSON'."""
        with patch("workflows.setup_host.http_request") as mock_http, patch(
            "workflows.setup_host.logger"
        ) as mock_logger:
            mock_http.return_value = (b"<html>Too Many Requests</html>", 429, {})
            assert manager.check_hf_access("") is False
        errors = " ".join(str(c.args[0]) for c in mock_logger.error.call_args_list)
        assert "HTTP 429" in errors
        assert "Invalid JSON" not in errors

    def test_empty_siblings_fails(self, manager):
        with patch("workflows.setup_host.http_request") as mock_http:
            mock_http.return_value = self._api_response(
                {"gated": False, "siblings": []}
            )
            assert manager.check_hf_access("") is False

    def test_network_error_fails_cleanly(self, manager):
        """An offline/proxied host gets a clean failure, not a traceback."""
        with patch("workflows.setup_host.http_request") as mock_http, patch(
            "workflows.setup_host.logger"
        ) as mock_logger:
            mock_http.side_effect = Exception("connection refused")
            assert manager.check_hf_access("") is False
        errors = " ".join(str(c.args[0]) for c in mock_logger.error.call_args_list)
        assert "Could not reach Hugging Face" in errors

    def test_get_hf_env_vars_headless_never_prompts(self):
        """Non-automatic setup with no controlling terminal must not call
        getpass — it proceeds tokenless and check_hf_access decides."""
        model_id = "id_tt-transformers_Llama-3.1-8B-Instruct_n150"
        manager = HostSetupManager(model_spec=MODEL_SPECS[model_id], automatic=False)
        manager.setup_config.host_hf_cache = None
        with patch.dict(os.environ, {"HF_TOKEN": ""}), patch(
            "workflows.setup_host.can_prompt_interactively", return_value=False
        ), patch("getpass.getpass") as mock_getpass, patch.object(
            manager, "check_hf_access", return_value=True
        ) as mock_check:
            manager.get_hf_env_vars()
        mock_getpass.assert_not_called()
        mock_check.assert_called_once_with("")

    @pytest.mark.parametrize("typed", ["hf_typed", ""])
    def test_get_hf_env_vars_saves_prompted_token_to_dotenv(self, typed):
        """A token typed at the prompt must reach the container, which gets
        secrets only from .env; an empty answer (public model) writes nothing."""
        model_id = "id_tt-transformers_Llama-3.1-8B-Instruct_n150"
        manager = HostSetupManager(model_spec=MODEL_SPECS[model_id], automatic=False)
        manager.setup_config.host_hf_cache = None
        with patch.dict(os.environ, {"HF_TOKEN": ""}), patch(
            "workflows.setup_host.can_prompt_interactively", return_value=True
        ), patch("getpass.getpass", return_value=typed), patch.object(
            manager, "check_hf_access", return_value=True
        ), patch("workflows.setup_host.write_dotenv") as mock_write_dotenv:
            manager.get_hf_env_vars()
            assert os.environ["HF_TOKEN"] == typed
        if typed:
            mock_write_dotenv.assert_called_once_with({"HF_TOKEN": typed})
        else:
            mock_write_dotenv.assert_not_called()


if __name__ == "__main__":
    pytest.main([__file__])
