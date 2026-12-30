# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

"""Integration tests for setup_host volume/weight combinations.

Tests the full run.py code path: setup_host() -> SetupConfig -> generate_docker_run_command().
Each test verifies SetupConfig fields, setup_host() completion, and docker command output.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, mock_open, patch

import pytest

from workflows.utils import get_repo_root_path
from workflows.runtime_config import RuntimeConfig
from workflows.validate_setup import validate_custom_weights, validate_runtime_args
from workflows.model_spec import (
    DeviceModelSpec,
    ImplSpec,
    ModelSpec,
    derive_custom_weights_spec,
)
from workflows.run_docker_server import (
    generate_docker_run_command,
    generate_docker_volume_name,
    _vllm_override_cli_args,
    _RESERVED_WRAPPER_FLAGS,
)
from workflows.setup_host import HostSetupManager, SetupConfig, setup_host
from workflows.workflow_types import (
    DeviceTypes,
    InferenceEngine,
    ModelSource,
    ModelType,
)

# A tiny public HF model (~500KB, no auth required) for testing
TINY_HF_REPO = "hf-internal-testing/tiny-random-gpt2"
TINY_MODEL_NAME = "tiny-random-gpt2"
TINY_HF_CACHE_DIR = "models--hf-internal-testing--tiny-random-gpt2"
TINY_WEIGHT_FILES = ("config.json", "tokenizer.json", "model.safetensors")

# The real subprocess.run, kept before mock_system_calls patches it: the fake
# docker CLI in TestSetupHostRunSetup runs the volume listing script with it.
_REAL_SUBPROCESS_RUN = subprocess.run


def _write_files(root, names):
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("present")


def _hf_cache_snapshot(repo_dir, revision, files):
    """Lay out a Hugging Face cache entry: snapshot files link to blobs."""
    snapshot = repo_dir / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (repo_dir / "blobs").mkdir()
    for name, content in files.items():
        blob = repo_dir / "blobs" / f"blob-{name}"
        blob.write_text(content)
        (snapshot / name).symlink_to(Path("../..") / "blobs" / blob.name)
    return snapshot


@pytest.fixture
def tiny_impl():
    """Minimal ImplSpec for testing."""
    return ImplSpec(
        impl_id="tt-transformers",
        impl_name="tt-transformers",
        repo_url="https://github.com/test/repo",
        code_path="models/test",
    )


@pytest.fixture
def tiny_device_model_spec():
    """Minimal DeviceModelSpec for testing."""
    return DeviceModelSpec(
        device=DeviceTypes.N150,
        max_concurrency=16,
        max_context=4096,
        default_impl=True,
    )


@pytest.fixture
def tiny_model_spec(tiny_impl, tiny_device_model_spec):
    """A real ModelSpec using a tiny public HF model."""
    return ModelSpec(
        device_type=DeviceTypes.N150,
        impl=tiny_impl,
        hf_model_repo=TINY_HF_REPO,
        model_id=f"id_tt-transformers_{TINY_MODEL_NAME}_n150",
        model_name=TINY_MODEL_NAME,
        tt_metal_commit="v1.0.0",
        vllm_commit="abc123",
        inference_engine=InferenceEngine.VLLM.value,
        device_model_spec=tiny_device_model_spec,
        docker_image="test-image:latest",
        min_disk_gb=1,
        min_ram_gb=1,
    )


@pytest.fixture
def training_model_spec(tiny_impl, tiny_device_model_spec):
    return ModelSpec(
        device_type=DeviceTypes.N150,
        impl=tiny_impl,
        hf_model_repo=TINY_HF_REPO,
        model_id=f"id_tt-transformers_{TINY_MODEL_NAME}_n150",
        model_name=TINY_MODEL_NAME,
        model_type=ModelType.TRAINING,
        tt_metal_commit="v1.0.0",
        vllm_commit="abc123",
        inference_engine=InferenceEngine.MEDIA.value,
        device_model_spec=tiny_device_model_spec,
        docker_image="test-image:latest",
        min_disk_gb=1,
        min_ram_gb=1,
    )


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test artifacts."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


@pytest.fixture
def mock_env_vars(temp_dir):
    """Set up mock environment variables for setup_host."""
    env_vars = {
        "HF_TOKEN": "hf_test_token_123456",
        "JWT_SECRET": "test_jwt_secret_123",
        "HF_HOME": str(temp_dir / "hf_home"),
        "SERVICE_PORT": "8000",
    }
    with patch.dict(os.environ, env_vars):
        yield env_vars


@pytest.fixture
def mock_system_calls():
    """Mock external system calls: subprocess, disk, HF API."""
    with patch("subprocess.run") as mock_subprocess, patch(
        "subprocess.check_output"
    ) as mock_check_output, patch("shutil.disk_usage") as mock_disk_usage, patch(
        "workflows.setup_host.http_request"
    ) as mock_http_request:
        mock_subprocess.return_value.returncode = 0
        mock_check_output.return_value = b"abc123def456\n"

        # 100GB free
        mock_disk_usage.return_value = (
            1000 * 1024**3,
            500 * 1024**3,
            100 * 1024**3,
        )

        def mock_hf_api(url, method="GET", headers=None):
            if "whoami-v2" in url:
                return b'{"name": "test_user"}', 200, {}
            elif "api/models" in url:
                return (
                    json.dumps({"siblings": [{"rfilename": "config.json"}]}).encode(),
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
def mock_ram_check():
    """Mock RAM check to return sufficient memory (50GB)."""
    mock_meminfo = "MemAvailable:    52428800 kB\n"
    with patch("builtins.open", mock_open(read_data=mock_meminfo)):
        yield


@pytest.fixture
def mock_cli_args(tiny_model_spec):
    """Create minimal RuntimeConfig that generate_docker_run_command reads."""
    return RuntimeConfig(
        model=TINY_MODEL_NAME,
        device="n150",
        workflow="server",
        service_port="8000",
        interactive=False,
        dev_mode=False,
        device_id=None,
        image_user="1000",
        docker_server=True,
        local_server=False,
        no_auth=False,
        host_volume=None,
        host_hf_cache=None,
        host_weights_dir=None,
    )


def _join_docker_cmd(docker_command):
    """Join docker command list into a string for easier searching."""
    return " ".join(str(c) for c in docker_command)


def _find_env_var(docker_command, key):
    """Find an environment variable value in a docker command list."""
    for i, arg in enumerate(docker_command):
        if arg == "-e" and i + 1 < len(docker_command):
            val = str(docker_command[i + 1])
            if val.startswith(f"{key}="):
                return val[len(f"{key}=") :]
    return None


class TestSetupHostCombinations:
    """Test SetupConfig field population for each volume/weight mode."""

    def test_default_docker_volume_mode(self, tiny_model_spec):
        """Mode 1: No host mounts, container handles download via docker volume."""
        config = SetupConfig(model_spec=tiny_model_spec)

        assert config.host_model_volume_root is None
        assert config.host_model_weights_mount_dir is None
        assert config.container_readonly_model_weights_dir is None
        assert config.container_model_weights_path == (
            config.cache_root / "weights" / TINY_MODEL_NAME
        )
        assert config.docker_volume_name.startswith("volume_id_")

    def test_host_volume_mode(self, tiny_model_spec, temp_dir):
        """Mode 2: Host volume bind mount for entire cache_root."""
        host_volume = str(temp_dir / "persistent_volume")
        config = SetupConfig(
            model_spec=tiny_model_spec,
            host_volume=host_volume,
        )

        assert config.host_model_volume_root is not None
        assert config.persistent_volume_root.resolve() == Path(host_volume).resolve()
        assert config.host_tt_metal_cache_dir is not None
        # Weights still default to cache_root path (downloaded into host volume)
        assert config.container_model_weights_path == (
            config.cache_root / "weights" / TINY_MODEL_NAME
        )
        # No readonly weights mount (weights are in the bind-mounted cache_root)
        assert config.host_model_weights_mount_dir is None

    def test_host_hf_cache_mode(self, tiny_model_spec, temp_dir):
        """Mode 3: Host HF cache for readonly weights mount."""
        hf_cache = str(temp_dir / "hf_home")
        config = SetupConfig(
            model_spec=tiny_model_spec,
            host_hf_cache=hf_cache,
        )

        assert Path(config.host_hf_cache).resolve() == Path(hf_cache).resolve()
        assert config.container_readonly_model_weights_dir is not None
        assert config.container_model_weights_mount_dir is not None
        assert config.container_readonly_model_weights_dir == (
            Path("/home/container_app_user/readonly_weights_mount")
        )
        # host_model_weights_mount_dir depends on HF cache snapshot existing;
        # without an actual download it's None at config time
        assert config.host_model_volume_root is None

    def test_host_weights_dir_mode(self, tiny_model_spec, temp_dir):
        """Mode 4: Pre-downloaded weights directory bind mount."""
        weights_dir = temp_dir / "my_weights"
        weights_dir.mkdir()
        # Create a dummy weight file so it looks like a real weights dir
        (weights_dir / "config.json").write_text("{}")

        config = SetupConfig(
            model_spec=tiny_model_spec,
            host_weights_dir=str(weights_dir),
        )

        assert config.host_model_weights_mount_dir.resolve() == weights_dir.resolve()
        assert config.container_readonly_model_weights_dir == (
            Path("/home/container_app_user/readonly_weights_mount")
        )
        expected_container_mount = (
            config.container_readonly_model_weights_dir / weights_dir.name
        )
        assert config.container_model_weights_mount_dir == expected_container_mount
        assert config.container_model_weights_path == expected_container_mount
        # No host volume set
        assert config.host_model_volume_root is None

    def test_local_server_defaults_to_repo_persistent_volume(self, tiny_model_spec):
        """Local server always gets a host-backed cache root."""
        config = SetupConfig(model_spec=tiny_model_spec, local_server=True)

        assert config.host_volume is not None
        assert config.persistent_volume_root.name == "persistent_volume"
        assert config.host_model_volume_root is not None
        assert config.host_tt_metal_cache_dir is not None

    def test_local_server_hf_cache_still_uses_host_volume_for_cache(
        self, tiny_model_spec, temp_dir
    ):
        """Local server keeps host volume storage for cache/logs when using HF cache weights."""
        hf_cache = temp_dir / "hf_home"
        snapshot_dir = (
            hf_cache
            / "hub"
            / f"models--{TINY_HF_REPO.replace('/', '--')}"
            / "snapshots"
            / "abc123"
        )
        snapshot_dir.mkdir(parents=True)
        config = SetupConfig(
            model_spec=tiny_model_spec,
            host_hf_cache=str(hf_cache),
            local_server=True,
        )

        assert config.host_model_volume_root is not None
        assert config.host_hf_cache == str(hf_cache.resolve())
        assert (
            config.host_model_weights_snapshot_dir.resolve() == snapshot_dir.resolve()
        )

    def test_local_model_source_mode(self, tiny_model_spec, temp_dir):
        """Mode 5: MODEL_SOURCE=local with MODEL_WEIGHTS_DIR env var.

        Note: model_source default is evaluated at class definition time via os.getenv,
        so we must pass it explicitly here. In production, MODEL_SOURCE is set before
        the process starts.
        """
        weights_dir = temp_dir / "local_weights"
        weights_dir.mkdir()
        (weights_dir / "config.json").write_text("{}")

        with patch.dict(os.environ, {"MODEL_WEIGHTS_DIR": str(weights_dir)}):
            config = SetupConfig(
                model_spec=tiny_model_spec,
                model_source=ModelSource.LOCAL.value,
            )

        assert config.model_source == ModelSource.LOCAL.value
        assert config.container_readonly_model_weights_dir is not None
        assert config.host_model_weights_mount_dir.resolve() == weights_dir.resolve()
        assert config.container_model_weights_path == (
            config.container_readonly_model_weights_dir / weights_dir.name
        )

    def test_default_mode_check_setup_returns_true(self, tiny_model_spec):
        """Default mode: check_setup() returns True (container handles download)."""
        manager = HostSetupManager(
            model_spec=tiny_model_spec,
            automatic=True,
            jwt_secret="test_jwt",
            hf_token="hf_test_token",
        )
        assert manager.check_setup() is True

    def test_host_volume_mode_check_setup_returns_false(
        self, tiny_model_spec, temp_dir
    ):
        """Host volume mode: check_setup() returns False (needs host download)."""
        host_volume = str(temp_dir / "persistent_volume")
        manager = HostSetupManager(
            model_spec=tiny_model_spec,
            automatic=True,
            jwt_secret="test_jwt",
            hf_token="hf_test_token",
            host_volume=host_volume,
        )
        assert manager.check_setup() is False

    def test_training_host_volume_check_setup_returns_true(
        self, training_model_spec, temp_dir
    ):
        """Training + host volume: check_setup() returns True (the server's
        from_pretrained fetches into its own HF cache)."""
        manager = HostSetupManager(
            model_spec=training_model_spec,
            automatic=True,
            jwt_secret="test_jwt",
            hf_token="hf_test_token",
            host_volume=str(temp_dir / "persistent_volume"),
        )
        assert manager.check_setup() is True

    def test_host_weights_dir_check_setup_with_valid_weights(
        self, tiny_model_spec, temp_dir
    ):
        """Host weights dir: check_setup() returns True when HF-format weights exist."""
        weights_dir = temp_dir / "my_weights"
        weights_dir.mkdir()
        # Create minimal HF-format weight files
        (weights_dir / "config.json").write_text("{}")
        (weights_dir / "tokenizer.json").write_text("{}")
        (weights_dir / "model.safetensors").write_bytes(b"\x00" * 16)

        manager = HostSetupManager(
            model_spec=tiny_model_spec,
            automatic=True,
            jwt_secret="test_jwt",
            hf_token="hf_test_token",
            host_weights_dir=str(weights_dir),
        )
        assert manager.check_setup() is True

    def test_host_weights_dir_check_setup_with_empty_dir(
        self, tiny_model_spec, temp_dir
    ):
        """Host weights dir: check_setup() returns False when directory is empty."""
        weights_dir = temp_dir / "empty_weights"
        weights_dir.mkdir()

        manager = HostSetupManager(
            model_spec=tiny_model_spec,
            automatic=True,
            jwt_secret="test_jwt",
            hf_token="hf_test_token",
            host_weights_dir=str(weights_dir),
        )
        assert manager.check_setup() is False


class TestSetupHostRunSetup:
    """Test setup_host() / run_setup() for each mode using the same code path as run.py."""

    def test_default_mode_skips_host_download(
        self, tiny_model_spec, mock_env_vars, mock_system_calls, mock_ram_check
    ):
        """Default mode: run_setup() returns early because check_setup() is True."""
        setup_config = setup_host(
            model_spec=tiny_model_spec,
            jwt_secret="test_jwt_secret_123",
            hf_token="hf_test_token_123456",
            automatic_setup=True,
        )

        assert setup_config.host_model_volume_root is None
        assert setup_config.host_model_weights_mount_dir is None

    @staticmethod
    def _hf_models_api(gated):
        body = {"gated": gated, "siblings": [{"rfilename": "config.json"}]}
        return lambda url, **kwargs: (json.dumps(body).encode(), 200, {})

    @staticmethod
    def _docker_volume(mock_system_calls, volume_dir=None, run=None):
        """Stand in for the docker CLI. `docker volume inspect` finds the
        model's volume only when volume_dir is given. `docker run` raises or
        returns `run` when given; otherwise it runs the volume listing script
        with this Python, volume_dir standing in for the mounted cache_root."""

        def fake_run(cmd, *args, **kwargs):
            if cmd[:3] == ["docker", "volume", "inspect"]:
                return MagicMock(returncode=0 if volume_dir else 1)
            if cmd[:2] == ["docker", "run"]:
                if isinstance(run, BaseException):
                    raise run
                if run is not None:
                    return run
                script, _cache_root, *script_args = cmd[cmd.index("-c") + 1 :]
                return _REAL_SUBPROCESS_RUN(
                    [sys.executable, "-c", script, str(volume_dir), *script_args],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            return MagicMock(returncode=0)

        mock_system_calls["subprocess"].side_effect = fake_run

    @staticmethod
    def _docker_commands(mock_system_calls, *prefix):
        calls = mock_system_calls["subprocess"].call_args_list
        return [c.args[0] for c in calls if c.args[0][: len(prefix)] == list(prefix)]

    def test_default_mode_gated_repo_without_token_fails_early(
        self, tiny_model_spec, mock_system_calls
    ):
        """Default mode: the container downloads the weights, so a gated repo
        with no token must fail in setup_host, not at container startup."""
        self._docker_volume(mock_system_calls)
        mock_http = mock_system_calls["http_request"]
        mock_http.side_effect = self._hf_models_api(gated="manual")

        with patch.dict(os.environ, {"HF_TOKEN": ""}):
            with pytest.raises(AssertionError, match="HF_TOKEN validation failed"):
                setup_host(
                    model_spec=tiny_model_spec,
                    jwt_secret="test_jwt_secret_123",
                    hf_token="",
                    automatic_setup=True,
                )

        assert [c.args[0] for c in mock_http.call_args_list] == [
            f"https://huggingface.co/api/models/{tiny_model_spec.hf_weights_repo}"
        ]

    def test_default_mode_public_repo_without_token_passes(
        self, tiny_model_spec, mock_system_calls
    ):
        """Default mode: a public repo still deploys with no token."""
        self._docker_volume(mock_system_calls)
        mock_http = mock_system_calls["http_request"]
        mock_http.side_effect = self._hf_models_api(gated=False)

        with patch.dict(os.environ, {"HF_TOKEN": ""}):
            setup_config = setup_host(
                model_spec=tiny_model_spec,
                jwt_secret="test_jwt_secret_123",
                hf_token="",
                automatic_setup=True,
            )

        assert setup_config.host_model_volume_root is None
        assert mock_http.call_count == 1

    @pytest.mark.parametrize("hf_token", ["", "hf_fake_token_for_tests"])
    def test_default_mode_volume_with_weights_survives_hf_outage(
        self, tiny_model_spec, mock_system_calls, temp_dir, hf_token
    ):
        """Restart: the volume holds the complete weights an earlier launch
        downloaded, which the container falls back to when HF is unreachable,
        so an HF outage must not abort setup."""
        volume_dir = temp_dir / "volume"
        _write_files(volume_dir / "weights" / TINY_MODEL_NAME, TINY_WEIGHT_FILES)
        self._docker_volume(mock_system_calls, volume_dir=volume_dir)
        mock_http = mock_system_calls["http_request"]
        mock_http.side_effect = Exception("Hugging Face is unreachable")

        with patch.dict(os.environ, {"HF_TOKEN": hf_token}):
            setup_host(
                model_spec=tiny_model_spec,
                jwt_secret="test_jwt_secret_123",
                hf_token=hf_token,
                automatic_setup=True,
            )

        mock_http.assert_not_called()
        # The volume read is the one the container mounts as cache_root: read
        # only, offline, from the local model image, bounded by a timeout.
        volume = generate_docker_volume_name(tiny_model_spec)
        assert self._docker_commands(mock_system_calls, "docker", "volume") == [
            ["docker", "volume", "inspect", volume]
        ]
        (run,) = self._docker_commands(mock_system_calls, "docker", "run")
        assert f"{volume}:/home/container_app_user/cache_root:ro" in run
        assert tiny_model_spec.docker_image in run
        for flag, value in [("--pull", "never"), ("--network", "none")]:
            assert run[run.index(flag) + 1] == value
        assert "--rm" in run
        (run_call,) = [
            c
            for c in mock_system_calls["subprocess"].call_args_list
            if c.args[0] == run
        ]
        assert run_call.kwargs["timeout"] > 0

    @pytest.mark.parametrize(
        "weight_files",
        [
            pytest.param(None, id="empty-volume"),
            pytest.param([], id="empty-weights-dir"),
            pytest.param(
                [
                    "config.json",
                    "tokenizer.json",
                    ".cache/huggingface/download/model.safetensors.incomplete",
                ],
                id="interrupted-download",
            ),
            pytest.param(["config.json", "model.safetensors"], id="no-tokenizer"),
        ],
    )
    def test_default_mode_volume_without_usable_weights_keeps_hf_check(
        self, tiny_model_spec, mock_system_calls, temp_dir, weight_files
    ):
        """An existing volume is not a usable one: an --interactive launch or a
        failed startup leaves it empty or partial, and the container would then
        fail on a gated repo without credentials. The check still runs."""
        volume_dir = temp_dir / "volume"
        volume_dir.mkdir()
        if weight_files is not None:
            weights_dir = volume_dir / "weights" / TINY_MODEL_NAME
            weights_dir.mkdir(parents=True)
            _write_files(weights_dir, weight_files)
        self._docker_volume(mock_system_calls, volume_dir=volume_dir)
        mock_http = mock_system_calls["http_request"]
        mock_http.side_effect = self._hf_models_api(gated="manual")

        with patch.dict(os.environ, {"HF_TOKEN": ""}):
            with pytest.raises(AssertionError, match="HF_TOKEN validation failed"):
                setup_host(
                    model_spec=tiny_model_spec,
                    jwt_secret="test_jwt_secret_123",
                    hf_token="",
                    automatic_setup=True,
                )

        assert mock_http.call_count == 1
        assert len(self._docker_commands(mock_system_calls, "docker", "run")) == 1

    @pytest.mark.parametrize("shard_state", ["complete", "missing", "broken-link"])
    def test_pinned_volume_snapshot_needs_every_indexed_shard(
        self, tiny_model_spec, mock_system_calls, temp_dir, shard_state
    ):
        """A pinned checkpoint sits in the volume's HF cache (weights/hub),
        which the container uses offline. It counts only with every shard its
        index names, as for a pinned checkpoint on the host."""
        revision = "a" * 40
        tiny_model_spec.device_model_spec.vllm_args.update(
            revision=revision, tokenizer_revision=revision
        )
        shards = ["model-1.safetensors", "model-2.safetensors"]
        files = {name: "present" for name in ["config.json", "tokenizer.json", *shards]}
        files["model.safetensors.index.json"] = json.dumps(
            {"weight_map": {"a": shards[0], "b": shards[1]}}
        )
        if shard_state == "missing":
            del files[shards[1]]
        volume_dir = temp_dir / "volume"
        repo_dir = volume_dir / "weights" / "hub" / TINY_HF_CACHE_DIR
        _hf_cache_snapshot(repo_dir, revision, files)
        if shard_state == "broken-link":
            (repo_dir / "blobs" / f"blob-{shards[1]}").unlink()
        self._docker_volume(mock_system_calls, volume_dir=volume_dir)
        mock_http = mock_system_calls["http_request"]
        mock_http.side_effect = Exception("Hugging Face is unreachable")

        with patch.dict(os.environ, {"HF_TOKEN": ""}):
            if shard_state == "complete":
                setup_host(
                    model_spec=tiny_model_spec,
                    jwt_secret="test_jwt_secret_123",
                    hf_token="",
                    automatic_setup=True,
                )
            else:
                with pytest.raises(AssertionError, match="HF_TOKEN validation"):
                    setup_host(
                        model_spec=tiny_model_spec,
                        jwt_secret="test_jwt_secret_123",
                        hf_token="",
                        automatic_setup=True,
                    )

        assert mock_http.call_count == (0 if shard_state == "complete" else 1)

    @pytest.mark.parametrize("unfinished_blob", [False, True])
    def test_media_volume_hf_cache_decides_hf_check(
        self, training_model_spec, mock_system_calls, temp_dir, unfinished_blob
    ):
        """tt-media-server keeps weights in the volume's HF cache
        (cache_root/huggingface), and offline loads use the snapshot refs/main
        names. A blob still being downloaded means the check runs."""
        revision = "b" * 40
        volume_dir = temp_dir / "volume"
        repo_dir = volume_dir / "huggingface" / "hub" / TINY_HF_CACHE_DIR
        _hf_cache_snapshot(
            repo_dir, revision, {name: "present" for name in TINY_WEIGHT_FILES}
        )
        (repo_dir / "refs").mkdir()
        (repo_dir / "refs" / "main").write_text(revision)
        if unfinished_blob:
            (repo_dir / "blobs" / "0123abcd.incomplete").write_bytes(b"\0")
        self._docker_volume(mock_system_calls, volume_dir=volume_dir)
        mock_http = mock_system_calls["http_request"]
        mock_http.side_effect = Exception("Hugging Face is unreachable")

        with patch.dict(os.environ, {"HF_TOKEN": ""}):
            if unfinished_blob:
                with pytest.raises(AssertionError, match="HF_TOKEN validation"):
                    setup_host(
                        model_spec=training_model_spec,
                        jwt_secret="test_jwt_secret_123",
                        hf_token="",
                        automatic_setup=True,
                    )
            else:
                setup_host(
                    model_spec=training_model_spec,
                    jwt_secret="test_jwt_secret_123",
                    hf_token="",
                    automatic_setup=True,
                )

        assert mock_http.call_count == (1 if unfinished_blob else 0)

    @pytest.mark.parametrize(
        "docker_run",
        [
            pytest.param(PermissionError("docker"), id="docker-not-runnable"),
            pytest.param(subprocess.TimeoutExpired("docker", 30), id="timeout"),
            pytest.param(
                MagicMock(
                    returncode=125,
                    stdout="",
                    stderr="Unable to find image 'test-image:latest' locally",
                ),
                id="image-not-local",
            ),
            pytest.param(
                MagicMock(
                    returncode=1,
                    stdout="",
                    stderr="Cannot connect to the Docker daemon",
                ),
                id="daemon-unavailable",
            ),
            pytest.param(
                MagicMock(returncode=0, stdout="not json", stderr=""),
                id="unexpected-output",
            ),
        ],
    )
    def test_volume_read_failure_keeps_hf_check(
        self, tiny_model_spec, mock_system_calls, temp_dir, docker_run
    ):
        """If the volume cannot be read, its weights do not count, complete or
        not: the check runs as before."""
        volume_dir = temp_dir / "volume"
        _write_files(volume_dir / "weights" / TINY_MODEL_NAME, TINY_WEIGHT_FILES)
        self._docker_volume(mock_system_calls, volume_dir=volume_dir, run=docker_run)
        mock_http = mock_system_calls["http_request"]
        mock_http.side_effect = self._hf_models_api(gated="manual")

        with patch.dict(os.environ, {"HF_TOKEN": ""}):
            with pytest.raises(AssertionError, match="HF_TOKEN validation failed"):
                setup_host(
                    model_spec=tiny_model_spec,
                    jwt_secret="test_jwt_secret_123",
                    hf_token="",
                    automatic_setup=True,
                )

        assert mock_http.call_count == 1

    def test_default_mode_new_volume_hf_outage_fails_early(
        self, tiny_model_spec, mock_system_calls
    ):
        """First launch: the container has to download, so the early check
        still runs and an unreachable HF fails setup."""
        self._docker_volume(mock_system_calls)
        mock_http = mock_system_calls["http_request"]
        mock_http.side_effect = Exception("Hugging Face is unreachable")

        with patch.dict(os.environ, {"HF_TOKEN": ""}):
            with pytest.raises(AssertionError, match="HF_TOKEN validation failed"):
                setup_host(
                    model_spec=tiny_model_spec,
                    jwt_secret="test_jwt_secret_123",
                    hf_token="",
                    automatic_setup=True,
                )

        assert mock_http.call_count == 1
        # Nothing mounts the missing volume: `docker run` would create it.
        assert self._docker_commands(mock_system_calls, "docker", "run") == []

    @pytest.mark.parametrize(
        "error",
        [FileNotFoundError("docker"), subprocess.TimeoutExpired("docker", 5)],
    )
    def test_docker_volume_lookup_failure_keeps_hf_check(
        self, tiny_model_spec, mock_system_calls, error
    ):
        """If the volume cannot be looked up, assume a download is needed."""
        mock_system_calls["subprocess"].side_effect = error
        mock_http = mock_system_calls["http_request"]
        mock_http.side_effect = self._hf_models_api(gated="manual")

        with patch.dict(os.environ, {"HF_TOKEN": ""}):
            with pytest.raises(AssertionError, match="HF_TOKEN validation failed"):
                setup_host(
                    model_spec=tiny_model_spec,
                    jwt_secret="test_jwt_secret_123",
                    hf_token="",
                    automatic_setup=True,
                )

    @pytest.mark.parametrize("spec", ["tiny_model_spec", "training_model_spec"])
    def test_interactive_mode_skips_hf_check(self, request, spec, mock_system_calls):
        """--interactive starts the container for manual setup (`sleep infinity`
        for media models), so a gated repo without HF_TOKEN must not block it
        and nothing prompts for a token."""
        model_spec = request.getfixturevalue(spec)
        self._docker_volume(mock_system_calls)
        mock_http = mock_system_calls["http_request"]
        mock_http.side_effect = self._hf_models_api(gated="manual")

        with patch.dict(os.environ, {"HF_TOKEN": ""}), patch(
            "workflows.setup_host.can_prompt_interactively", return_value=True
        ), patch(
            "workflows.setup_host.getpass.getpass",
            side_effect=AssertionError("prompted for HF_TOKEN"),
        ):
            setup_host(
                model_spec=model_spec,
                jwt_secret="test_jwt_secret_123",
                hf_token="",
                interactive=True,
            )

        mock_http.assert_not_called()

    def test_weights_on_host_do_not_contact_hf(
        self, tiny_model_spec, temp_dir, mock_system_calls
    ):
        """Complete weights on the host need no download, so run_setup makes
        no HF call (restarts keep working offline)."""
        weights_dir = temp_dir / "pre_downloaded"
        weights_dir.mkdir()
        (weights_dir / "config.json").write_text("{}")
        (weights_dir / "tokenizer.json").write_text("{}")
        (weights_dir / "model.safetensors").write_bytes(b"\x00" * 16)

        with patch.dict(os.environ, {"HF_TOKEN": ""}):
            setup_host(
                model_spec=tiny_model_spec,
                jwt_secret="test_jwt_secret_123",
                hf_token="",
                automatic_setup=True,
                host_weights_dir=str(weights_dir),
            )

        mock_system_calls["http_request"].assert_not_called()

    def test_container_downloads_hf_weights_by_mode(
        self, tiny_model_spec, training_model_spec, temp_dir
    ):
        """The HF access check runs exactly when the container, not the
        host, fetches the weights."""

        def downloads(spec, **kwargs):
            manager = HostSetupManager(model_spec=spec, automatic=True, **kwargs)
            return manager._container_downloads_hf_weights()

        volume = str(temp_dir / "persistent_volume")
        assert downloads(tiny_model_spec)
        assert downloads(training_model_spec, host_volume=volume)
        assert not downloads(tiny_model_spec, host_volume=volume)
        assert not downloads(tiny_model_spec, host_hf_cache=str(temp_dir / "hf"))
        assert not downloads(tiny_model_spec, host_weights_dir=str(temp_dir / "w"))
        assert not downloads(tiny_model_spec, package_provides_weights=True)

    def test_admitted_package_skips_hf_weight_setup_and_ram_heuristic(
        self, tiny_model_spec, temp_dir
    ):
        """A package-backed launch uses package weights, not the HF host path."""
        with patch.object(
            HostSetupManager, "check_ram", side_effect=AssertionError("must not run")
        ), patch.object(
            HostSetupManager,
            "setup_weights_huggingface",
            side_effect=AssertionError("must not download"),
        ):
            setup_config = setup_host(
                model_spec=tiny_model_spec,
                jwt_secret="test_jwt_secret_123",
                hf_token="",
                automatic_setup=True,
                host_volume=str(temp_dir / "persistent_volume"),
                package_provides_weights=True,
            )

        assert setup_config.model_source == ModelSource.NOACTION.value
        assert setup_config.host_model_weights_mount_dir is None

    def test_native_host_volume_still_enforces_ram_heuristic(
        self, tiny_model_spec, temp_dir
    ):
        """The package exception must not weaken native/HF launch checks."""
        with patch.object(HostSetupManager, "check_ram", return_value=False):
            with pytest.raises(AssertionError, match="Insufficient host RAM"):
                setup_host(
                    model_spec=tiny_model_spec,
                    jwt_secret="test_jwt_secret_123",
                    hf_token="hf_test_token_123456",
                    automatic_setup=True,
                    host_volume=str(temp_dir / "persistent_volume"),
                )

    def test_host_volume_mode_calls_setup_weights(
        self,
        tiny_model_spec,
        temp_dir,
        mock_env_vars,
        mock_system_calls,
        mock_ram_check,
    ):
        """Host volume mode: run_setup() calls setup_weights_huggingface()."""
        host_volume = str(temp_dir / "persistent_volume")

        with patch("workflows.setup_host.VENV_CONFIGS") as mock_venv_configs:
            mock_venv = MagicMock()
            mock_venv.venv_path = temp_dir / "fake_venv"
            mock_venv.venv_path.mkdir(parents=True, exist_ok=True)
            hf_bin = mock_venv.venv_path / "bin"
            hf_bin.mkdir(parents=True, exist_ok=True)
            (hf_bin / "hf").write_text("#!/bin/bash")
            mock_venv_configs.__getitem__ = MagicMock(return_value=mock_venv)

            setup_config = setup_host(
                model_spec=tiny_model_spec,
                jwt_secret="test_jwt_secret_123",
                hf_token="hf_test_token_123456",
                automatic_setup=True,
                host_volume=host_volume,
            )

        assert setup_config.host_model_volume_root is not None
        assert setup_config.host_model_volume_root.exists()

    def test_host_weights_dir_mode_skips_download(
        self,
        tiny_model_spec,
        temp_dir,
        mock_env_vars,
        mock_system_calls,
        mock_ram_check,
    ):
        """Host weights dir mode: run_setup() skips download when weights are valid."""
        weights_dir = temp_dir / "pre_downloaded"
        weights_dir.mkdir()
        (weights_dir / "config.json").write_text("{}")
        (weights_dir / "tokenizer.json").write_text("{}")
        (weights_dir / "model.safetensors").write_bytes(b"\x00" * 16)

        setup_config = setup_host(
            model_spec=tiny_model_spec,
            jwt_secret="test_jwt_secret_123",
            hf_token="hf_test_token_123456",
            automatic_setup=True,
            host_weights_dir=str(weights_dir),
        )

        assert Path(setup_config.host_weights_dir).resolve() == weights_dir.resolve()
        assert (
            setup_config.host_model_weights_mount_dir.resolve() == weights_dir.resolve()
        )
        assert setup_config.container_model_weights_path is not None

    def test_host_weights_dir_mode_runs_setup_when_incomplete(
        self,
        tiny_model_spec,
        temp_dir,
        mock_env_vars,
        mock_system_calls,
        mock_ram_check,
    ):
        """Host weights dir mode: still runs setup_model_environment when weights are incomplete."""
        weights_dir = temp_dir / "incomplete_weights"
        weights_dir.mkdir()
        # Only create config.json, not enough for check_setup() to return True

        setup_config = setup_host(
            model_spec=tiny_model_spec,
            jwt_secret="test_jwt_secret_123",
            hf_token="hf_test_token_123456",
            automatic_setup=True,
            host_weights_dir=str(weights_dir),
        )

        # Should still complete without error; setup_weights_huggingface returns
        # early for host_weights_dir
        assert Path(setup_config.host_weights_dir).resolve() == weights_dir.resolve()

    def test_local_server_skips_image_user_permission_fixes(
        self, tiny_model_spec, temp_dir
    ):
        """Local server uses the invoking host user, not Docker UID fixes."""
        host_volume = str(temp_dir / "persistent_volume")

        with patch(
            "workflows.setup_host._try_fix_path_permissions_for_uid"
        ) as fix_permissions_mock:
            setup_config = setup_host(
                model_spec=tiny_model_spec,
                jwt_secret="test_jwt_secret_123",
                hf_token="hf_test_token_123456",
                automatic_setup=True,
                host_volume=host_volume,
                image_user="1000",
                local_server=True,
            )

        assert setup_config.host_model_volume_root is not None
        assert setup_config.host_model_volume_root.exists()
        fix_permissions_mock.assert_not_called()

    def test_local_source_mode(
        self, tiny_model_spec, temp_dir, mock_system_calls, mock_ram_check
    ):
        """Local source mode: uses MODEL_WEIGHTS_DIR env var.

        model_source default is evaluated at import time, so we create
        HostSetupManager directly and set model_source on its config.
        In production, MODEL_SOURCE is set before the process starts.
        """
        weights_dir = temp_dir / "local_model"
        weights_dir.mkdir()
        (weights_dir / "config.json").write_text("{}")
        (weights_dir / "tokenizer.json").write_text("{}")
        (weights_dir / "model.safetensors").write_bytes(b"\x00" * 16)

        env_vars = {
            "HF_TOKEN": "hf_test_token_123456",
            "JWT_SECRET": "test_jwt_secret_123",
            "MODEL_WEIGHTS_DIR": str(weights_dir),
        }
        with patch.dict(os.environ, env_vars):
            manager = HostSetupManager(
                model_spec=tiny_model_spec,
                automatic=True,
                jwt_secret="test_jwt_secret_123",
                hf_token="hf_test_token_123456",
            )
            # Set model_source explicitly (in production this is set before import)
            manager.setup_config.model_source = ModelSource.LOCAL.value
            manager.setup_config._infer_data()
            manager.run_setup()

        assert manager.setup_config.model_source == ModelSource.LOCAL.value
        assert (
            manager.setup_config.host_model_weights_mount_dir.resolve()
            == weights_dir.resolve()
        )


class TestSetupHostDockerCommand:
    """Test that generate_docker_run_command() produces correct mounts and env vars."""

    def _make_json_fpath(self, temp_dir):
        """Create a dummy model spec JSON file."""
        json_fpath = temp_dir / "model_spec.json"
        json_fpath.write_text("{}")
        return json_fpath

    def _generate_cmd(self, tiny_model_spec, runtime_config, config, json_fpath):
        """Helper to call generate_docker_run_command with standard mocks."""
        with patch(
            "workflows.run_docker_server.get_repo_root_path",
            return_value=Path("/tmp"),
        ), patch(
            "workflows.run_docker_server.DeviceTypes",
        ), patch("workflows.run_docker_server.short_uuid", return_value="test123"):
            return generate_docker_run_command(
                tiny_model_spec, runtime_config, config, json_fpath
            )

    # What run.py --dev-mode binds from the checkout into a vLLM container
    # (the helper above puts the checkout at /tmp).
    DEV_SOURCE_MOUNTS = (
        "src=/tmp/reference_config,dst=/home/container_app_user/app/reference_config",
        "src=/tmp/utils,dst=/home/container_app_user/app/utils",
        "src=/tmp/tests,dst=/home/container_app_user/app/tests",
        "src=/tmp/vllm-tt-metal/src,dst=/home/container_app_user/app/src",
    )

    def test_dev_mode_mounts_the_checkout_source_over_the_image(
        self, tiny_model_spec, mock_cli_args, temp_dir
    ):
        mock_cli_args.dev_mode = True
        config = SetupConfig(model_spec=tiny_model_spec)
        json_fpath = self._make_json_fpath(temp_dir)

        docker_command, _ = self._generate_cmd(
            tiny_model_spec, mock_cli_args, config, json_fpath
        )

        cmd_str = _join_docker_cmd(docker_command)
        for mount in self.DEV_SOURCE_MOUNTS:
            assert mount in cmd_str

    def test_dev_mode_without_source_mounts_runs_the_code_of_the_image(
        self, tiny_model_spec, mock_cli_args, temp_dir
    ):
        """An image that is tested as it will be published keeps its own server code.

        The exact spec still reaches the container: that part of dev mode stays.
        """
        mock_cli_args.dev_mode = True
        mock_cli_args.no_source_mounts = True
        config = SetupConfig(model_spec=tiny_model_spec)
        json_fpath = self._make_json_fpath(temp_dir)

        docker_command, _ = self._generate_cmd(
            tiny_model_spec, mock_cli_args, config, json_fpath
        )

        cmd_str = _join_docker_cmd(docker_command)
        assert "/home/container_app_user/app/" not in cmd_str
        assert (
            f"type=bind,src={json_fpath},"
            f"dst=/home/container_app_user/model_specs/{json_fpath.name},readonly"
        ) in cmd_str
        assert (
            _find_env_var(docker_command, "RUNTIME_MODEL_SPEC_JSON_PATH")
            == f"/home/container_app_user/model_specs/{json_fpath.name}"
        )

    def test_no_source_mounts_changes_nothing_outside_dev_mode(
        self, tiny_model_spec, mock_cli_args, temp_dir
    ):
        config = SetupConfig(model_spec=tiny_model_spec)
        json_fpath = self._make_json_fpath(temp_dir)

        plain, _ = self._generate_cmd(
            tiny_model_spec, mock_cli_args, config, json_fpath
        )
        mock_cli_args.no_source_mounts = True
        with_switch, _ = self._generate_cmd(
            tiny_model_spec, mock_cli_args, config, json_fpath
        )

        assert with_switch == plain

    def test_default_mode_docker_command(
        self, tiny_model_spec, mock_cli_args, temp_dir
    ):
        """Default mode: docker volume mount, no MODEL_WEIGHTS_DIR env var."""
        config = SetupConfig(model_spec=tiny_model_spec)
        json_fpath = self._make_json_fpath(temp_dir)

        docker_command, _ = self._generate_cmd(
            tiny_model_spec, mock_cli_args, config, json_fpath
        )

        assert "--volume" in docker_command
        assert _find_env_var(docker_command, "MODEL_WEIGHTS_DIR") is None
        assert _find_env_var(docker_command, "TT_CACHE_PATH") is None

    def test_host_volume_mode_docker_command(
        self, tiny_model_spec, mock_cli_args, temp_dir
    ):
        """Host volume mode: bind mount of cache_root, TT_CACHE_PATH set."""
        host_volume = str(temp_dir / "persistent_volume")
        config = SetupConfig(
            model_spec=tiny_model_spec,
            host_volume=host_volume,
        )
        json_fpath = self._make_json_fpath(temp_dir)

        docker_command, _ = self._generate_cmd(
            tiny_model_spec, mock_cli_args, config, json_fpath
        )

        cmd_str = _join_docker_cmd(docker_command)
        assert f"type=bind,src={config.host_model_volume_root}" in cmd_str
        assert _find_env_var(docker_command, "TT_CACHE_PATH") is not None
        # No separate readonly weights mount (weights in the cache_root volume)
        assert _find_env_var(docker_command, "MODEL_WEIGHTS_DIR") is None

    def test_host_hf_cache_mode_docker_command(
        self, tiny_model_spec, mock_cli_args, temp_dir
    ):
        """Host HF cache mode: readonly weights mount + MODEL_WEIGHTS_DIR when snapshot exists."""
        hf_cache = str(temp_dir / "hf_home")

        # Simulate an HF cache snapshot directory structure
        snapshot_hash = "abcdef1234567890"
        snapshot_dir = (
            temp_dir
            / "hf_home"
            / "hub"
            / f"models--{TINY_HF_REPO.replace('/', '--')}"
            / "snapshots"
            / snapshot_hash
        )
        snapshot_dir.mkdir(parents=True)
        (snapshot_dir / "config.json").write_text("{}")

        config = SetupConfig(
            model_spec=tiny_model_spec,
            host_hf_cache=hf_cache,
        )

        json_fpath = self._make_json_fpath(temp_dir)

        docker_command, _ = self._generate_cmd(
            tiny_model_spec, mock_cli_args, config, json_fpath
        )

        cmd_str = _join_docker_cmd(docker_command)
        # Readonly weights mount present
        assert "readonly" in cmd_str
        assert str(config.host_model_weights_mount_dir) in cmd_str
        # MODEL_WEIGHTS_DIR set because host weights are mounted
        assert _find_env_var(docker_command, "MODEL_WEIGHTS_DIR") is not None

    def test_host_weights_dir_mode_docker_command(
        self, tiny_model_spec, mock_cli_args, temp_dir
    ):
        """Host weights dir mode: readonly weights mount + MODEL_WEIGHTS_DIR."""
        weights_dir = temp_dir / "my_weights"
        weights_dir.mkdir()
        (weights_dir / "config.json").write_text("{}")

        config = SetupConfig(
            model_spec=tiny_model_spec,
            host_weights_dir=str(weights_dir),
        )
        json_fpath = self._make_json_fpath(temp_dir)

        docker_command, _ = self._generate_cmd(
            tiny_model_spec, mock_cli_args, config, json_fpath
        )

        cmd_str = _join_docker_cmd(docker_command)
        # Readonly weights mount present
        assert f"type=bind,src={weights_dir.resolve()}" in cmd_str
        assert "readonly" in cmd_str
        # MODEL_WEIGHTS_DIR set to container mount path
        model_weights_dir = _find_env_var(docker_command, "MODEL_WEIGHTS_DIR")
        assert model_weights_dir is not None
        assert "readonly_weights_mount" in model_weights_dir
        # Docker named volume used for cache_root (not host volume)
        assert "--volume" in docker_command

    def test_vllm_override_args_forwarded_as_passthrough(
        self, tiny_model_spec, mock_cli_args, temp_dir
    ):
        """vllm_override_args are appended to the docker command as vLLM
        passthrough CLI flags (so run_vllm_api_server forwards them to
        `vllm serve`)."""
        mock_cli_args.vllm_override_args = (
            '{"enable-auto-tool-choice": true, "tool-call-parser": "hermes"}'
        )
        config = SetupConfig(model_spec=tiny_model_spec)
        json_fpath = self._make_json_fpath(temp_dir)

        docker_command, _ = self._generate_cmd(
            tiny_model_spec, mock_cli_args, config, json_fpath
        )

        # tool-calling flags present as passthrough args
        assert "--enable-auto-tool-choice" in docker_command
        i = docker_command.index("--tool-call-parser")
        assert docker_command[i + 1] == "hermes"


class TestVllmOverrideCliArgs:
    """Unit tests for the --vllm-override-args -> CLI flag renderer."""

    def test_bool_true_renders_bare_flag(self):
        assert _vllm_override_cli_args('{"enable-auto-tool-choice": true}') == [
            "--enable-auto-tool-choice"
        ]

    def test_string_renders_flag_and_value(self):
        assert _vllm_override_cli_args('{"tool-call-parser": "hermes"}') == [
            "--tool-call-parser",
            "hermes",
        ]

    def test_snake_case_keys_are_normalized_to_kebab_case(self):
        assert _vllm_override_cli_args('{"max_model_len": 4096}') == [
            "--max-model-len",
            "4096",
        ]

    def test_false_and_null_omitted(self):
        assert _vllm_override_cli_args('{"a": false, "b": null}') == []

    def test_list_stays_a_single_json_token(self):
        # The host cannot see vLLM's nargs, so it never splits; the container
        # entrypoint does. --allowed-origins (nargs=None, type=json.loads) only
        # parses in this form.
        assert _vllm_override_cli_args(
            '{"allowed-origins": ["https://a.example", "https://b.example"]}'
        ) == [
            "--allowed-origins",
            '["https://a.example", "https://b.example"]',
        ]
        assert _vllm_override_cli_args(
            '{"served-model-name": ["Llama-3.1-8B-Instruct", "local-llm"]}'
        ) == [
            "--served-model-name",
            '["Llama-3.1-8B-Instruct", "local-llm"]',
        ]

    def test_dict_stays_a_single_json_token(self):
        assert _vllm_override_cli_args('{"hf-overrides": {"max_seq_len": 4096}}') == [
            "--hf-overrides",
            '{"max_seq_len": 4096}',
        ]

    def test_none_and_empty_and_malformed_return_empty(self):
        assert _vllm_override_cli_args(None) == []
        assert _vllm_override_cli_args("") == []
        assert _vllm_override_cli_args("not-json") == []
        assert _vllm_override_cli_args("[1, 2]") == []

    def test_reserved_wrapper_flags_are_rejected(self):
        """Keys that collide with run_vllm_api_server wrapper flags (esp.
        no-auth) must not pass through, while real vLLM args still do."""
        out = _vllm_override_cli_args(
            '{"no-auth": true, "model": "evil", "no_auth": true, '
            '"tool-call-parser": "hermes"}'
        )
        assert "--no-auth" not in out
        assert "--model" not in out
        assert out == ["--tool-call-parser", "hermes"]

    def test_port_and_host_are_rejected(self):
        """--port/--host are orchestrator-managed (Docker port mapping +
        0.0.0.0 bind); overriding them yields an unreachable server, so they
        must be filtered out."""
        assert _vllm_override_cli_args('{"port": 9000}') == []
        assert _vllm_override_cli_args('{"host": "127.0.0.1"}') == []

    def test_false_or_null_value_warns(self):
        """false/null emit no flag, but should warn (not silently no-op)."""
        with patch("workflows.run_docker_server.logger") as mock_logger:
            assert _vllm_override_cli_args('{"enable-prefix-caching": false}') == []
            assert mock_logger.warning.called

    def test_reserved_set_covers_wrapper_args_no_drift(self):
        """Guard against drift: every CLI flag run_vllm_api_server.parse_args()
        consumes as a wrapper arg must be in _RESERVED_WRAPPER_FLAGS, else it
        becomes silently overridable via --vllm-override-args. Scrapes the
        source so it tracks the actual parser without importing vLLM deps."""
        src_path = (
            get_repo_root_path() / "vllm-tt-metal" / "src" / "run_vllm_api_server.py"
        )
        if not src_path.exists():
            pytest.skip(f"run_vllm_api_server.py not found at {src_path}")
        src = src_path.read_text()
        start = src.index("def parse_args(")
        end = src.index("\ndef ", start + 1)
        wrapper_flags = {
            m.lstrip("-")
            for m in re.findall(
                r'add_argument\(\s*["\'](--[a-z0-9-]+)["\']', src[start:end]
            )
        }
        assert wrapper_flags, "failed to scrape wrapper flags from run_vllm_api_server"
        missing = wrapper_flags - _RESERVED_WRAPPER_FLAGS
        assert not missing, (
            "run_vllm_api_server wrapper flags missing from "
            f"_RESERVED_WRAPPER_FLAGS (drift!): {sorted(missing)}"
        )


class TestSetupHostValidation:
    """Test validation: which weight source options go together."""

    def _make_mock_model_spec_and_config(self, **cli_overrides):
        """Create a mock model_spec and RuntimeConfig for validate_runtime_args."""
        mock_spec = MagicMock()
        mock_spec.model_id = "id_tt-transformers_Llama-3.1-8B-Instruct_n150"
        mock_spec.model_name = "Llama-3.1-8B-Instruct"

        cli_defaults = {
            "workflow": "agentic",
            "device": "n150",
            "model": "Llama-3.1-8B-Instruct",
            "docker_server": False,
            "local_server": False,
            "interactive": False,
            "no_auth": False,
            "host_volume": None,
            "host_hf_cache": None,
            "host_weights_dir": None,
        }
        cli_defaults.update(cli_overrides)

        runtime_config = RuntimeConfig(**cli_defaults)
        return mock_spec, runtime_config

    WEIGHTS_DIR_ALONE = (
        "--host-weights-dir cannot be combined with --host-volume or --host-hf-cache"
    )

    def test_host_volume_and_hf_cache_pass_validation(self):
        """--host-volume with --host-hf-cache: weights from the cache, the volume as cache root."""
        mock_spec, runtime_config = self._make_mock_model_spec_and_config(
            host_volume="/tmp/vol",
            host_hf_cache="/tmp/hf",
        )
        with patch.dict(
            "workflows.validate_setup.MODEL_SPECS", {mock_spec.model_id: mock_spec}
        ):
            validate_runtime_args(mock_spec, runtime_config)

    def test_mutual_exclusivity_host_volume_and_weights_dir(self):
        """Setting both --host-volume and --host-weights-dir should raise."""
        mock_spec, runtime_config = self._make_mock_model_spec_and_config(
            host_volume="/tmp/vol",
            host_weights_dir="/tmp/weights",
        )
        with patch.dict(
            "workflows.validate_setup.MODEL_SPECS", {mock_spec.model_id: mock_spec}
        ):
            with pytest.raises(ValueError, match=self.WEIGHTS_DIR_ALONE):
                validate_runtime_args(mock_spec, runtime_config)

    def test_mutual_exclusivity_hf_cache_and_weights_dir(self):
        """Setting both --host-hf-cache and --host-weights-dir should raise."""
        mock_spec, runtime_config = self._make_mock_model_spec_and_config(
            host_hf_cache="/tmp/hf",
            host_weights_dir="/tmp/weights",
        )
        with patch.dict(
            "workflows.validate_setup.MODEL_SPECS", {mock_spec.model_id: mock_spec}
        ):
            with pytest.raises(ValueError, match=self.WEIGHTS_DIR_ALONE):
                validate_runtime_args(mock_spec, runtime_config)

    def test_all_three_set_raises(self):
        """Setting all three weight source options should raise."""
        mock_spec, runtime_config = self._make_mock_model_spec_and_config(
            host_volume="/tmp/vol",
            host_hf_cache="/tmp/hf",
            host_weights_dir="/tmp/weights",
        )
        with patch.dict(
            "workflows.validate_setup.MODEL_SPECS", {mock_spec.model_id: mock_spec}
        ):
            with pytest.raises(ValueError, match=self.WEIGHTS_DIR_ALONE):
                validate_runtime_args(mock_spec, runtime_config)

    def test_single_option_passes_validation(self):
        """Setting only --host-weights-dir should pass mutual exclusivity check."""
        mock_spec, runtime_config = self._make_mock_model_spec_and_config(
            host_weights_dir="/tmp/weights",
        )
        with patch.dict(
            "workflows.validate_setup.MODEL_SPECS", {mock_spec.model_id: mock_spec}
        ):
            validate_runtime_args(mock_spec, runtime_config)

    def test_no_options_passes_validation(self):
        """Setting none of the weight source options should pass."""
        mock_spec, runtime_config = self._make_mock_model_spec_and_config()
        with patch.dict(
            "workflows.validate_setup.MODEL_SPECS", {mock_spec.model_id: mock_spec}
        ):
            validate_runtime_args(mock_spec, runtime_config)

    def test_host_weights_dir_nonexistent_directory(self, tiny_model_spec):
        """check_setup() returns False when host_weights_dir does not exist."""
        manager = HostSetupManager(
            model_spec=tiny_model_spec,
            automatic=True,
            jwt_secret="test_jwt",
            hf_token="hf_test_token",
            host_weights_dir="/nonexistent/path/to/weights",
        )
        assert manager.check_setup() is False


class TestSetupWeightsHostVolumeResume:
    """setup_weights_huggingface (host-volume branch) must always invoke the
    resumable `hf download` and fall back to existing weights only when the hub
    is unreachable and the local copy is already complete."""

    @pytest.fixture
    def manager(self, tiny_model_spec, temp_dir):
        mgr = HostSetupManager(
            model_spec=tiny_model_spec,
            hf_token="hf_test_token_123456",
            host_volume=str(temp_dir / "persistent_volume"),
        )
        venv = MagicMock()
        venv.venv_path = temp_dir / "fake_venv"
        (venv.venv_path / "bin").mkdir(parents=True, exist_ok=True)
        (venv.venv_path / "bin" / "hf").write_text("#!/bin/bash")
        with patch("workflows.setup_host.VENV_CONFIGS") as mock_venv_configs:
            mock_venv_configs.__getitem__ = MagicMock(return_value=venv)
            yield mgr

    def test_downloads_even_when_weights_present(self, manager):
        """A complete-looking dir must not skip the download (it may be partial);
        hf download runs and resumes/verifies."""
        with patch.object(manager, "check_model_weights_dir", return_value=True), patch(
            "subprocess.run"
        ) as mock_run:
            mock_run.return_value.returncode = 0
            manager.setup_weights_huggingface()
        mock_run.assert_called_once()

    def test_falls_back_to_existing_when_hub_unreachable(self, manager):
        """hf download failure with complete local weights continues instead of
        raising."""
        with patch.object(manager, "check_model_weights_dir", return_value=True), patch(
            "subprocess.run"
        ) as mock_run:
            mock_run.return_value.returncode = 1
            manager.setup_weights_huggingface()  # must not raise
        mock_run.assert_called_once()

    def test_raises_when_hub_unreachable_and_incomplete(self, manager):
        """hf download failure without complete local weights must surface."""
        with patch.object(
            manager, "check_model_weights_dir", return_value=False
        ), patch("subprocess.run") as mock_run:
            mock_run.return_value.returncode = 1
            with pytest.raises(AssertionError):
                manager.setup_weights_huggingface()


CUSTOM_LABEL_HF = "myorg/llama-3.1-8b-finetune"
CUSTOM_LABEL_HF_NAME = "llama-3.1-8b-finetune"
CUSTOM_LABEL_LOCAL = "my-local-finetune"


class TestDeriveCustomWeightsSpec:
    """derive_custom_weights_spec re-keys a base spec onto a custom identity."""

    def test_identity_fields_overridden(self, tiny_model_spec):
        derived = derive_custom_weights_spec(tiny_model_spec, CUSTOM_LABEL_HF)

        assert derived.model_name == CUSTOM_LABEL_HF_NAME
        assert derived.hf_model_repo == CUSTOM_LABEL_HF
        assert derived.hf_weights_repo == CUSTOM_LABEL_HF
        assert derived.model_id == (
            f"id_{tiny_model_spec.impl.impl_name}_{CUSTOM_LABEL_HF_NAME}_n150"
        )
        # Custom-alone (no local path): vLLM --model is the label (a real HF repo),
        # and /v1/models reports the label via served_model_name.
        assert derived.device_model_spec.vllm_args["model"] == CUSTOM_LABEL_HF
        assert (
            derived.device_model_spec.vllm_args["served_model_name"] == CUSTOM_LABEL_HF
        )

    def test_local_model_path_points_vllm_model_at_mount(self, tiny_model_spec):
        """local_model_path sets vLLM --model to the mount; label stays the served name."""
        container_path = "/home/container_app_user/readonly_weights_mount/my_weights"
        derived = derive_custom_weights_spec(
            tiny_model_spec, CUSTOM_LABEL_LOCAL, local_model_path=container_path
        )
        assert derived.device_model_spec.vllm_args["model"] == container_path
        assert (
            derived.device_model_spec.vllm_args["served_model_name"]
            == CUSTOM_LABEL_LOCAL
        )
        # Identity/cache key is still the basename, independent of the model path.
        assert derived.model_name == CUSTOM_LABEL_LOCAL
        assert derived.hf_model_repo == CUSTOM_LABEL_LOCAL

    def test_inherits_base_fields(self, tiny_model_spec):
        derived = derive_custom_weights_spec(tiny_model_spec, CUSTOM_LABEL_HF)

        # impl / device / engine / image inherited from the base spec.
        assert derived.impl == tiny_model_spec.impl
        assert derived.device_type == tiny_model_spec.device_type
        assert derived.inference_engine == tiny_model_spec.inference_engine
        assert derived.docker_image == tiny_model_spec.docker_image
        assert (
            derived.device_model_spec.max_context
            == tiny_model_spec.device_model_spec.max_context
        )

    def test_base_spec_unmutated(self, tiny_model_spec):
        base_name = tiny_model_spec.model_name
        base_repo = tiny_model_spec.hf_model_repo
        base_model_arg = tiny_model_spec.device_model_spec.vllm_args["model"]

        derive_custom_weights_spec(tiny_model_spec, CUSTOM_LABEL_HF)

        assert tiny_model_spec.model_name == base_name
        assert tiny_model_spec.hf_model_repo == base_repo
        assert tiny_model_spec.device_model_spec.vllm_args["model"] == base_model_arg

    def test_bare_label_uses_basename(self, tiny_model_spec):
        derived = derive_custom_weights_spec(tiny_model_spec, CUSTOM_LABEL_LOCAL)
        assert derived.model_name == CUSTOM_LABEL_LOCAL
        assert derived.hf_model_repo == CUSTOM_LABEL_LOCAL

    def test_empty_label_raises(self, tiny_model_spec):
        with pytest.raises(ValueError, match="non-empty"):
            derive_custom_weights_spec(tiny_model_spec, "   ")


class TestCustomWeightsIdentitySeparation:
    """The derived model_name gives custom weights their own volume/cache subtree."""

    def test_distinct_volume_id_and_cache_dir_from_base(
        self, tiny_model_spec, temp_dir
    ):
        host_volume = str(temp_dir / "persistent_volume")
        base_config = SetupConfig(model_spec=tiny_model_spec, host_volume=host_volume)
        derived = derive_custom_weights_spec(tiny_model_spec, CUSTOM_LABEL_HF)
        custom_config = SetupConfig(model_spec=derived, host_volume=host_volume)

        assert base_config.docker_volume_name != custom_config.docker_volume_name
        assert CUSTOM_LABEL_HF_NAME in custom_config.docker_volume_name
        assert (
            base_config.container_tt_metal_cache_dir
            != custom_config.container_tt_metal_cache_dir
        )
        assert (
            base_config.host_tt_metal_cache_dir != custom_config.host_tt_metal_cache_dir
        )
        assert custom_config.container_tt_metal_cache_dir == (
            custom_config.cache_root
            / "tt_metal_cache"
            / f"cache_{CUSTOM_LABEL_HF_NAME}"
        )

    def test_two_labels_coexist_in_distinct_subtrees(self, tiny_model_spec, temp_dir):
        host_volume = str(temp_dir / "persistent_volume")
        spec_a = derive_custom_weights_spec(tiny_model_spec, "myorg/finetune-a")
        spec_b = derive_custom_weights_spec(tiny_model_spec, "myorg/finetune-b")
        config_a = SetupConfig(model_spec=spec_a, host_volume=host_volume)
        config_b = SetupConfig(model_spec=spec_b, host_volume=host_volume)

        assert config_a.docker_volume_name != config_b.docker_volume_name
        assert config_a.host_model_volume_root != config_b.host_model_volume_root
        assert config_a.host_tt_metal_cache_dir != config_b.host_tt_metal_cache_dir

    def test_custom_plus_host_weights_binds_local_and_skips_hf(
        self, tiny_model_spec, temp_dir
    ):
        """custom + --host-weights-dir loads local bytes (bind mount), never HF."""
        weights_dir = temp_dir / "custom_weights"
        weights_dir.mkdir()
        (weights_dir / "config.json").write_text("{}")

        derived = derive_custom_weights_spec(tiny_model_spec, CUSTOM_LABEL_LOCAL)
        config = SetupConfig(model_spec=derived, host_weights_dir=str(weights_dir))

        # Local bytes: bind mount, container path is the mount (not a HF snapshot).
        assert config.host_model_weights_mount_dir.resolve() == weights_dir.resolve()
        assert config.container_model_weights_path == (
            config.container_readonly_model_weights_dir / weights_dir.name
        )
        assert config.host_model_weights_snapshot_dir is None

    def test_custom_plus_host_weights_does_not_hit_hf(self, tiny_model_spec, temp_dir):
        """setup_weights_huggingface early-returns for host_weights_dir: no download."""
        weights_dir = temp_dir / "custom_weights"
        weights_dir.mkdir()
        (weights_dir / "config.json").write_text("{}")

        derived = derive_custom_weights_spec(tiny_model_spec, CUSTOM_LABEL_LOCAL)
        manager = HostSetupManager(
            model_spec=derived,
            automatic=True,
            jwt_secret="test_jwt",
            hf_token="hf_test_token",
            host_weights_dir=str(weights_dir),
        )
        with patch("subprocess.run") as mock_run:
            manager.setup_weights_huggingface()
        mock_run.assert_not_called()


class TestValidateCustomWeights:
    """validate_custom_weights fail-fast checks for source-of-bytes consistency."""

    def _config(self, **overrides):
        defaults = {
            "model": TINY_MODEL_NAME,
            "device": "n150",
            "workflow": "server",
            "docker_server": True,
            "custom_weights": None,
            "host_weights_dir": None,
        }
        defaults.update(overrides)
        return RuntimeConfig(**defaults)

    def test_noop_when_custom_weights_unset(self, tiny_model_spec):
        # Should not raise and not require any weights.
        validate_custom_weights(tiny_model_spec, self._config())

    def test_host_weights_valid_dir_passes(self, tiny_model_spec, temp_dir):
        weights_dir = temp_dir / "weights"
        weights_dir.mkdir()
        (weights_dir / "config.json").write_text("{}")
        (weights_dir / "tokenizer.json").write_text("{}")
        (weights_dir / "model.safetensors").write_bytes(b"\x00" * 8)

        derived = derive_custom_weights_spec(tiny_model_spec, CUSTOM_LABEL_LOCAL)
        cfg = self._config(
            custom_weights=CUSTOM_LABEL_LOCAL, host_weights_dir=str(weights_dir)
        )
        validate_custom_weights(derived, cfg)

    def test_host_weights_missing_dir_raises(self, tiny_model_spec):
        derived = derive_custom_weights_spec(tiny_model_spec, CUSTOM_LABEL_LOCAL)
        cfg = self._config(
            custom_weights=CUSTOM_LABEL_LOCAL,
            host_weights_dir="/nonexistent/weights/path",
        )
        with pytest.raises(ValueError, match="does not exist"):
            validate_custom_weights(derived, cfg)

    def test_host_weights_incomplete_dir_raises(self, tiny_model_spec, temp_dir):
        weights_dir = temp_dir / "empty_weights"
        weights_dir.mkdir()

        derived = derive_custom_weights_spec(tiny_model_spec, CUSTOM_LABEL_LOCAL)
        cfg = self._config(
            custom_weights=CUSTOM_LABEL_LOCAL, host_weights_dir=str(weights_dir)
        )
        with pytest.raises(ValueError, match="recognizable model weights layout"):
            validate_custom_weights(derived, cfg)

    def test_bare_label_without_host_weights_raises(self, tiny_model_spec):
        """A non-repo-like label with no --host-weights-dir cannot be an HF repo."""
        derived = derive_custom_weights_spec(tiny_model_spec, CUSTOM_LABEL_LOCAL)
        cfg = self._config(custom_weights=CUSTOM_LABEL_LOCAL, host_weights_dir=None)
        with pytest.raises(ValueError, match="form 'org/name'"):
            validate_custom_weights(derived, cfg)

    def test_repo_label_without_host_weights_passes(self, tiny_model_spec):
        """An org/name label is accepted as an HF repo id (Hub access checked later)."""
        derived = derive_custom_weights_spec(tiny_model_spec, CUSTOM_LABEL_HF)
        cfg = self._config(custom_weights=CUSTOM_LABEL_HF, host_weights_dir=None)
        validate_custom_weights(derived, cfg)


class TestCustomWeightsDockerCommand:
    """Custom-weights deploys mount the derived runtime spec into the container."""

    def _make_json_fpath(self, temp_dir):
        json_fpath = temp_dir / "runtime_model_spec.json"
        json_fpath.write_text("{}")
        return json_fpath

    def _generate_cmd(self, model_spec, runtime_config, config, json_fpath):
        with patch(
            "workflows.run_docker_server.get_repo_root_path",
            return_value=Path("/tmp"),
        ), patch("workflows.run_docker_server.DeviceTypes"), patch(
            "workflows.run_docker_server.short_uuid", return_value="test123"
        ):
            return generate_docker_run_command(
                model_spec, runtime_config, config, json_fpath
            )

    def test_runtime_spec_mounted_without_dev_mode(
        self, tiny_model_spec, mock_cli_args, temp_dir
    ):
        """Runtime spec is mounted even when dev_mode is off, so the container
        uses the derived spec instead of the (absent) label."""
        derived = derive_custom_weights_spec(tiny_model_spec, CUSTOM_LABEL_HF)
        mock_cli_args.custom_weights = CUSTOM_LABEL_HF
        mock_cli_args.dev_mode = False
        config = SetupConfig(model_spec=derived)
        json_fpath = self._make_json_fpath(temp_dir)

        docker_command, _ = self._generate_cmd(
            derived, mock_cli_args, config, json_fpath
        )

        cmd_str = _join_docker_cmd(docker_command)
        assert str(json_fpath) in cmd_str
        assert _find_env_var(docker_command, "RUNTIME_MODEL_SPEC_JSON_PATH") is not None
        # No dev source mounts when dev_mode is off.
        assert "/app/src" not in cmd_str


@pytest.mark.parametrize("storage", ["host_volume", "host_hf_cache"])
@pytest.mark.parametrize("shared", [False, True])
def test_pinned_host_download_mounts_exact_snapshot_readonly(
    storage, shared, tmp_path, mock_cli_args, monkeypatch, tiny_model_spec
):
    from workflows.workflow_types import WorkflowVenvType

    spec = tiny_model_spec
    spec.device_model_spec.vllm_args.update(
        revision="a" * 40, tokenizer_revision="a" * 40
    )
    spec.metadata["checkpoint_index"] = "model.safetensors.index.json"
    manager = HostSetupManager(
        model_spec=spec, hf_token="test-token", **{storage: str(tmp_path / "store")}
    )
    config = manager.setup_config
    revision = spec.device_model_spec.vllm_args["revision"]
    snapshot = config.host_model_weights_snapshot_dir
    assert snapshot.name == revision
    # An old mutable download cannot bypass the pinned checkpoint preparation.
    old = tmp_path / "store" / "weights" / spec.model_name
    old.mkdir(parents=True)
    for filename in ("model.safetensors", "config.json", "tokenizer.json"):
        (old / filename).write_text("old")
    assert not manager.check_setup()

    venv = MagicMock()
    venv.venv_path = tmp_path / "venv"
    (venv.venv_path / "bin").mkdir(parents=True)
    (venv.venv_path / "bin/hf").touch()
    commands = []

    def download(command):
        commands.append(command)
        snapshot.mkdir(parents=True, exist_ok=True)
        blobs = snapshot.parents[1] / "blobs"
        blobs.mkdir(exist_ok=True)
        for filename in ("model.safetensors", "config.json", "tokenizer.json"):
            if shared and filename == "model.safetensors":
                shared_file = snapshot.parents[2] / "blobs" / "ab" / "abcdef"
                shared_file.parent.mkdir(parents=True)
                shared_file.write_text("pinned")
                (blobs / filename).symlink_to("../../blobs/ab/abcdef")
            else:
                (blobs / filename).write_text("pinned")
            (snapshot / filename).symlink_to(Path("../../blobs") / filename)
        (snapshot / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"weight": "model.safetensors"}})
        )
        return MagicMock(returncode=0)

    monkeypatch.setenv("HF_TOKEN", "test-token")
    with patch(
        "workflows.setup_host.VENV_CONFIGS", {WorkflowVenvType.HF_SETUP: venv}
    ), patch("workflows.setup_host.subprocess.run", side_effect=download):
        manager.setup_weights_huggingface()
    command = commands[0]
    assert command[command.index("--revision") + 1] == revision
    assert command[command.index("--cache-dir") + 1] == str(snapshot.parents[2])
    assert "--local-dir" not in command
    assert (snapshot / "model.safetensors").read_text() == "pinned"
    assert not manager.check_setup()  # verify/resume even after an earlier download

    json_path = tmp_path / "model_spec.json"
    json_path.write_text("{}")
    docker, _ = TestSetupHostDockerCommand()._generate_cmd(
        spec, mock_cli_args, config, json_path
    )
    assert _find_env_var(docker, "MODEL_WEIGHTS_DIR") == str(
        config.container_model_weights_path
    )
    assert str(config.container_model_weights_path).endswith("/snapshots/" + revision)
    mount = f"type=bind,src={snapshot.parents[1]},dst={config.container_model_weights_mount_dir},readonly"
    assert mount in docker  # includes snapshot and its relative blob symlinks

    # Recreate only the generated read-only mounts under a fresh root. This
    # reproduces Docker's path visibility without requiring a Docker daemon.
    container_root = tmp_path / "container"
    for arg in docker:
        if (
            isinstance(arg, str)
            and arg.startswith("type=bind,")
            and arg.endswith(",readonly")
        ):
            fields = dict(part.split("=", 1) for part in arg.split(",") if "=" in part)
            source = Path(fields["src"])
            target = container_root / fields["dst"].lstrip("/")
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, target, symlinks=True)
            else:
                shutil.copy2(source, target)
    container_snapshot = container_root / str(
        config.container_model_weights_path
    ).lstrip("/")
    assert (container_snapshot / "model.safetensors").read_text() == "pinned"


@pytest.mark.parametrize("broken_symlink", [False, True])
def test_pinned_checkpoint_rejects_missing_indexed_shard(
    tmp_path, broken_symlink, tiny_model_spec
):

    spec = tiny_model_spec
    spec.device_model_spec.vllm_args.update(
        revision="a" * 40, tokenizer_revision="a" * 40
    )
    spec.metadata["checkpoint_index"] = "model.safetensors.index.json"
    manager = HostSetupManager(
        model_spec=spec, hf_token="test-token", host_volume=str(tmp_path)
    )
    for name in ("model-1.safetensors", "config.json", "tokenizer.json"):
        (tmp_path / name).write_text("present")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}}
        )
    )
    if broken_symlink:
        (tmp_path / "model-2.safetensors").symlink_to("missing-blob")
    assert not manager.check_model_weights_dir(tmp_path)


def test_pinned_failed_host_download_cannot_fall_back_to_other_weights(
    tmp_path, monkeypatch, tiny_model_spec
):
    from workflows.workflow_types import WorkflowVenvType

    spec = tiny_model_spec
    spec.device_model_spec.vllm_args.update(
        revision="a" * 40, tokenizer_revision="a" * 40
    )
    spec.metadata["checkpoint_index"] = "model.safetensors.index.json"
    manager = HostSetupManager(
        model_spec=spec, hf_token="test-token", host_volume=str(tmp_path)
    )
    venv = MagicMock()
    venv.venv_path = tmp_path / "venv"
    (venv.venv_path / "bin").mkdir(parents=True)
    (venv.venv_path / "bin/hf").touch()
    monkeypatch.setenv("HF_TOKEN", "test-token")
    with patch(
        "workflows.setup_host.VENV_CONFIGS", {WorkflowVenvType.HF_SETUP: venv}
    ), patch(
        "workflows.setup_host.subprocess.run", return_value=MagicMock(returncode=1)
    ), patch.object(manager, "check_model_weights_dir", return_value=True):
        with pytest.raises(RuntimeError, match="Pinned checkpoint download failed"):
            manager.setup_weights_huggingface()


@pytest.mark.parametrize("shared_blobs", [True, False])
def test_unpinned_host_hf_cache_mounts_shared_blobs_when_the_cache_has_them(
    tmp_path, tiny_model_spec, mock_cli_args, shared_blobs
):
    """A repo entry written by a newer hf client links its files into hub/blobs."""
    root = tmp_path / "cache"
    snapshot = (
        root
        / "hub"
        / "models--hf-internal-testing--tiny-random-gpt2"
        / "snapshots"
        / ("a" * 40)
    )
    snapshot.mkdir(parents=True)
    refs = snapshot.parents[1] / "refs"
    refs.mkdir()
    (refs / "main").write_text("a" * 40)
    shared = root / "hub" / "blobs"
    if shared_blobs:
        shared.mkdir()
    config = SetupConfig(model_spec=tiny_model_spec, host_hf_cache=str(root))
    assert config.host_model_weights_snapshot_dir == snapshot
    json_path = tmp_path / "model_spec.json"
    json_path.write_text("{}")
    docker, _ = TestSetupHostDockerCommand()._generate_cmd(
        tiny_model_spec, mock_cli_args, config, json_path
    )
    mount = (
        f"type=bind,src={shared},"
        "dst=/home/container_app_user/readonly_weights_mount/blobs,readonly"
    )
    assert (mount in docker) is shared_blobs
    assert not any("/blobs," in str(arg) for arg in docker if arg != mount)


def test_pinned_unsharded_checkpoint_uses_normal_format_validation(
    tmp_path, tiny_model_spec
):
    tiny_model_spec.device_model_spec.vllm_args.update(
        revision="a" * 40, tokenizer_revision="a" * 40
    )
    manager = HostSetupManager(model_spec=tiny_model_spec, host_volume=str(tmp_path))
    for name in ("model.safetensors", "config.json", "tokenizer.json"):
        (tmp_path / name).write_text("present")
    assert manager.check_model_weights_dir(tmp_path)


def test_pinned_checkpoint_accepts_legacy_safetensors_shard_prefix(
    tmp_path, tiny_model_spec
):
    """K2-Horizon-7B ships pytorch_model-*.safetensors shards with an HF index."""
    tiny_model_spec.device_model_spec.vllm_args.update(
        revision="a" * 40, tokenizer_revision="a" * 40
    )
    manager = HostSetupManager(model_spec=tiny_model_spec, host_volume=str(tmp_path))
    shards = [f"pytorch_model-0000{i}-of-00002.safetensors" for i in (1, 2)]
    for name in shards + ["config.json", "tokenizer.json"]:
        (tmp_path / name).write_text("present")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": shards[0], "b": shards[1]}})
    )
    assert manager.check_model_weights_dir(tmp_path)
    assert manager.setup_config.model_weights_format == "hf"


H3_LX2V_ADAPTER = "minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors"
H3_LX2V_METADATA = {
    "hf_download_excludes": ["FL2VA/*", "Ref2VA/*", "transformer_ref/*"],
    "hf_required_globs": ["transformer/config.json", "transformer/*.safetensors"],
    "hf_extra_files": [
        {
            "repo": "lightx2v/Minimax-h3-Turbo",
            "filename": H3_LX2V_ADAPTER,
            "local_subdir": "lightx2v",
        }
    ],
}


class TestSpecDrivenHfDownload:
    """A spec's metadata narrows the snapshot download, adds single-file downloads from
    other repos, and gates the completeness check on both."""

    @pytest.fixture
    def manager(self, tiny_model_spec, temp_dir):
        import dataclasses

        spec = dataclasses.replace(tiny_model_spec, metadata=H3_LX2V_METADATA)
        mgr = HostSetupManager(
            model_spec=spec,
            hf_token="hf_test_token_123456",
            host_volume=str(temp_dir / "persistent_volume"),
        )
        venv = MagicMock()
        venv.venv_path = temp_dir / "fake_venv"
        (venv.venv_path / "bin").mkdir(parents=True, exist_ok=True)
        (venv.venv_path / "bin" / "hf").write_text("#!/bin/bash")
        with patch("workflows.setup_host.VENV_CONFIGS") as mock_venv_configs:
            mock_venv_configs.__getitem__ = MagicMock(return_value=venv)
            yield mgr

    @staticmethod
    def _weights_dir(manager):
        return (
            manager.setup_config.host_model_volume_root
            / "weights"
            / manager.model_spec.model_name
        )

    @classmethod
    def _write_complete_snapshot(cls, manager):
        root = cls._weights_dir(manager)
        (root / "transformer").mkdir(parents=True)
        (root / "transformer" / "config.json").write_text("{}")
        (root / "transformer" / "model-00001.safetensors").write_text("w")
        (root / "model_index.json").write_text("{}")
        (root / "lightx2v").mkdir()
        (root / "lightx2v" / H3_LX2V_ADAPTER).write_text("w")
        return root

    def test_snapshot_download_adds_metadata_excludes(self, manager):
        with patch("subprocess.run") as mock_run:
            mock_run.return_value.returncode = 0
            manager.setup_weights_huggingface()
        snapshot_cmd = mock_run.call_args_list[0].args[0]
        excludes = [
            snapshot_cmd[i + 1]
            for i, arg in enumerate(snapshot_cmd)
            if arg == "--exclude"
        ]
        assert excludes == ["original/**", "FL2VA/*", "Ref2VA/*", "transformer_ref/*"]

    def test_extra_files_download_into_weights_subdir(self, manager):
        with patch("subprocess.run") as mock_run:
            mock_run.return_value.returncode = 0
            manager.setup_weights_huggingface()
        assert mock_run.call_count == 2
        extra_cmd = mock_run.call_args_list[1].args[0]
        assert extra_cmd[1:4] == [
            "download",
            "lightx2v/Minimax-h3-Turbo",
            H3_LX2V_ADAPTER,
        ]
        assert extra_cmd[extra_cmd.index("--local-dir") + 1] == str(
            self._weights_dir(manager) / "lightx2v"
        )

    def test_extra_file_download_failure_raises(self, manager):
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [
                MagicMock(returncode=0),
                MagicMock(returncode=1),
            ]
            with pytest.raises(AssertionError):
                manager.setup_weights_huggingface()

    def test_complete_snapshot_passes(self, manager):
        root = self._write_complete_snapshot(manager)
        assert manager.check_model_weights_dir(root) is True

    def test_missing_required_glob_is_incomplete(self, manager):
        root = self._write_complete_snapshot(manager)
        (root / "transformer" / "config.json").unlink()
        assert manager.check_model_weights_dir(root) is False

    def test_missing_extra_file_is_incomplete(self, manager):
        root = self._write_complete_snapshot(manager)
        (root / "lightx2v" / H3_LX2V_ADAPTER).unlink()
        assert manager.check_model_weights_dir(root) is False

    def test_interrupted_download_is_incomplete(self, manager):
        root = self._write_complete_snapshot(manager)
        partial = root / ".cache" / "huggingface" / "download" / "transformer"
        partial.mkdir(parents=True)
        (partial / "abc.incomplete").write_text("")
        assert manager.check_model_weights_dir(root) is False


H3_LX2V_ADAPTER_REPO = "lightx2v/Minimax-h3-Turbo"
H3_LX2V_ENV_VAR = "MINIMAX_H3_LORA_PATH"
# Where the spec says the server finds the adapter after a --host-volume download.
H3_LX2V_VOLUME_PATH = (
    f"/home/container_app_user/cache_root/weights/{TINY_MODEL_NAME}"
    f"/lightx2v/{H3_LX2V_ADAPTER}"
)
H3_LX2V_CACHE_METADATA = {
    **H3_LX2V_METADATA,
    "hf_extra_files": [
        {**H3_LX2V_METADATA["hf_extra_files"][0], "env_var": H3_LX2V_ENV_VAR}
    ],
}
H3_CHECKPOINT_FILES = (
    "model_index.json",
    "transformer/config.json",
    "transformer/model-00001.safetensors",
)
READONLY_MOUNT = "/home/container_app_user/readonly_weights_mount"


def _write_hf_cache_entry(hf_home, repo, files, commit="a" * 40):
    """A repo entry as `hf download` leaves it: blobs, and a snapshot of links to them.

    Returns the snapshot folder."""
    entry = hf_home / "hub" / ("models--" + repo.replace("/", "--"))
    snapshot = entry / "snapshots" / commit
    for number, name in enumerate(files):
        blob = entry / "blobs" / f"{commit[:4]}{number}"
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_text(name)
        link = snapshot / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(blob, link.parent))
    return snapshot


def _listing(root):
    """Every entry under root with its size and modification time."""
    return {
        str(path.relative_to(root)): (path.lstat().st_size, path.lstat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
    }


@pytest.fixture
def h3_spec(tiny_model_spec):
    """A media spec with an extra file whose path the server reads from a variable."""
    import dataclasses

    return dataclasses.replace(
        tiny_model_spec,
        inference_engine=InferenceEngine.MEDIA.value,
        model_type=ModelType.VIDEO,
        metadata=H3_LX2V_CACHE_METADATA,
        env_vars={H3_LX2V_ENV_VAR: H3_LX2V_VOLUME_PATH},
    )


@pytest.fixture
def h3_hf_home(temp_dir):
    """A Hugging Face home with the checkpoint and the adapter, each in its own entry."""
    hf_home = temp_dir / "hf_home"
    _write_hf_cache_entry(hf_home, TINY_HF_REPO, H3_CHECKPOINT_FILES)
    _write_hf_cache_entry(
        hf_home, H3_LX2V_ADAPTER_REPO, [H3_LX2V_ADAPTER], commit="b" * 40
    )
    return hf_home


@pytest.fixture
def hf_setup_venv(temp_dir):
    """Stands in for the venv with the `hf` CLI; yields the path of `hf`."""
    venv = MagicMock()
    venv.venv_path = temp_dir / "fake_venv"
    (venv.venv_path / "bin").mkdir(parents=True, exist_ok=True)
    (venv.venv_path / "bin" / "hf").write_text("#!/bin/bash")
    with patch("workflows.setup_host.VENV_CONFIGS") as mock_venv_configs, patch.dict(
        os.environ
    ):
        mock_venv_configs.__getitem__ = MagicMock(return_value=venv)
        yield str(venv.venv_path / "bin" / "hf")


def _hf_download_into(hf_home, repos):
    """Stands in for `hf download`: writes the entry of the repo a command names.

    repos maps a repo to the files a download of it leaves. Returns the commands run."""
    commands = []

    def download(command):
        commands.append(command)
        _write_hf_cache_entry(hf_home, command[2], repos.get(command[2], []))
        return MagicMock(returncode=0)

    return commands, download


class TestHfCacheExtraFiles:
    """--host-hf-cache reads each extra file of a spec from the file's own repo entry of
    the cache, mounts it alone and tells the server where it is."""

    def _manager(self, spec, hf_home, **storage):
        return HostSetupManager(
            model_spec=spec,
            automatic=True,
            hf_token="hf_test_token_123456",
            host_hf_cache=str(hf_home),
            **storage,
        )

    def test_extra_file_is_found_in_its_own_cache_entry(self, h3_spec, h3_hf_home):
        manager = self._manager(h3_spec, h3_hf_home)

        (extra,) = manager.setup_config.hf_cache_extra_files
        adapters = h3_hf_home.resolve() / "hub" / "models--lightx2v--Minimax-h3-Turbo"
        assert extra.host_snapshot_dir == adapters / "snapshots" / ("b" * 40)
        assert extra.host_path == extra.host_snapshot_dir / H3_LX2V_ADAPTER
        assert str(extra.container_path) == (
            f"{READONLY_MOUNT}/extra_files/lightx2v/{H3_LX2V_ADAPTER}"
        )
        assert manager.check_setup() is True

    @pytest.mark.parametrize("left", ["entry-without-the-file", "no-entry"])
    def test_missing_extra_file_is_incomplete(self, h3_spec, h3_hf_home, left):
        """Also when the checkpoint's snapshot holds a file at the host-volume path."""
        entry = h3_hf_home / "hub" / "models--lightx2v--Minimax-h3-Turbo"
        if left == "no-entry":
            shutil.rmtree(entry)
        else:
            (entry / "snapshots" / ("b" * 40) / H3_LX2V_ADAPTER).unlink()
        manager = self._manager(h3_spec, h3_hf_home)
        snapshot = manager.setup_config.host_model_weights_snapshot_dir
        (snapshot / "lightx2v").mkdir()
        (snapshot / "lightx2v" / H3_LX2V_ADAPTER).write_text("w")

        (extra,) = manager.setup_config.hf_cache_extra_files
        assert extra.host_path is None
        assert manager.check_setup() is False

    @pytest.mark.parametrize("newer_holds_the_file", [False, True])
    def test_extra_file_is_taken_from_the_newest_snapshot_that_holds_it(
        self, h3_spec, h3_hf_home, newer_holds_the_file
    ):
        """A later download of another file of the repo makes a snapshot without this one."""
        files = ["another_adapter.safetensors"]
        if newer_holds_the_file:
            files.append(H3_LX2V_ADAPTER)
        newer = _write_hf_cache_entry(
            h3_hf_home, H3_LX2V_ADAPTER_REPO, files, commit="c" * 40
        )
        older = newer.parent / ("b" * 40)
        os.utime(older, (1_000_000_000, 1_000_000_000))
        os.utime(newer, (1_000_000_001, 1_000_000_001))

        manager = self._manager(h3_spec, h3_hf_home)

        (extra,) = manager.setup_config.hf_cache_extra_files
        holds_it = newer if newer_holds_the_file else older
        assert extra.host_snapshot_dir == holds_it.resolve()
        assert extra.host_path == holds_it.resolve() / H3_LX2V_ADAPTER
        assert manager.check_setup() is True

    def test_extra_file_behind_a_dangling_link_is_incomplete(self, h3_spec, h3_hf_home):
        manager = self._manager(h3_spec, h3_hf_home)
        manager.setup_config.hf_cache_extra_files[0].host_path.resolve().unlink()

        manager = self._manager(h3_spec, h3_hf_home)

        assert manager.setup_config.hf_cache_extra_files[0].host_path is None
        assert manager.check_setup() is False

    def test_download_fetches_the_extra_file_into_its_own_cache_entry(
        self, h3_spec, temp_dir, hf_setup_venv
    ):
        hf_home = temp_dir / "empty_hf_home"
        manager = self._manager(h3_spec, hf_home)
        assert manager.check_setup() is False
        commands, download = _hf_download_into(
            hf_home.resolve(),
            {
                TINY_HF_REPO: H3_CHECKPOINT_FILES,
                H3_LX2V_ADAPTER_REPO: [H3_LX2V_ADAPTER],
            },
        )

        with patch("subprocess.run", side_effect=download):
            manager.setup_weights_huggingface()

        checkpoint_cmd, extra_cmd = commands
        assert checkpoint_cmd[:3] == [hf_setup_venv, "download", TINY_HF_REPO]
        # No --local-dir: the file goes where the check and the mounts look for it.
        assert extra_cmd == [
            hf_setup_venv,
            "download",
            H3_LX2V_ADAPTER_REPO,
            H3_LX2V_ADAPTER,
        ]
        assert "--local-dir" not in checkpoint_cmd
        assert os.environ["HF_HOME"] == str(hf_home.resolve())
        (extra,) = manager.setup_config.hf_cache_extra_files
        assert extra.host_path.is_file()
        assert manager.check_setup() is True

    def test_download_that_does_not_leave_the_extra_file_raises(
        self, h3_spec, temp_dir, hf_setup_venv
    ):
        hf_home = temp_dir / "empty_hf_home"
        manager = self._manager(h3_spec, hf_home)
        _, download = _hf_download_into(
            hf_home.resolve(), {TINY_HF_REPO: H3_CHECKPOINT_FILES}
        )

        with patch("subprocess.run", side_effect=download):
            with pytest.raises(AssertionError, match="Not in any snapshot"):
                manager.setup_weights_huggingface()

    def test_extra_file_download_failure_raises(self, h3_spec, temp_dir, hf_setup_venv):
        manager = self._manager(h3_spec, temp_dir / "empty_hf_home")

        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [MagicMock(returncode=0), MagicMock(returncode=1)]
            with pytest.raises(AssertionError, match=H3_LX2V_ADAPTER):
                manager.setup_weights_huggingface()

    def test_docker_command_mounts_the_extra_file_and_names_it_to_the_server(
        self, h3_spec, h3_hf_home, mock_cli_args, temp_dir
    ):
        """The variable of the entry overrides the spec's value, the host-volume path."""
        config = SetupConfig(model_spec=h3_spec, host_hf_cache=str(h3_hf_home))
        (extra,) = config.hf_cache_extra_files
        json_fpath = temp_dir / "model_spec.json"
        json_fpath.write_text("{}")

        docker_command, _ = TestSetupHostDockerCommand()._generate_cmd(
            h3_spec, mock_cli_args, config, json_fpath
        )

        container_path = f"{READONLY_MOUNT}/extra_files/lightx2v/{H3_LX2V_ADAPTER}"
        # The file behind the links of the cache, so no link dangles in the container.
        blob = extra.host_path.resolve()
        assert not blob.is_symlink() and blob.parent.name == "blobs"
        assert f"type=bind,src={blob},dst={container_path},readonly" in docker_command
        assert h3_spec.env_vars[H3_LX2V_ENV_VAR] == H3_LX2V_VOLUME_PATH
        assert _find_env_var(docker_command, H3_LX2V_ENV_VAR) == container_path
        assert _find_env_var(docker_command, "MODEL_WEIGHTS_DIR") == (
            f"{READONLY_MOUNT}/{TINY_MODEL_NAME}/snapshots/{'a' * 40}"
        )

    def test_extra_file_the_cache_lacks_is_not_mounted(
        self, h3_spec, h3_hf_home, mock_cli_args, temp_dir
    ):
        shutil.rmtree(h3_hf_home / "hub" / "models--lightx2v--Minimax-h3-Turbo")
        config = SetupConfig(model_spec=h3_spec, host_hf_cache=str(h3_hf_home))
        json_fpath = temp_dir / "model_spec.json"
        json_fpath.write_text("{}")

        docker_command, _ = TestSetupHostDockerCommand()._generate_cmd(
            h3_spec, mock_cli_args, config, json_fpath
        )

        assert "extra_files" not in _join_docker_cmd(docker_command)
        assert _find_env_var(docker_command, H3_LX2V_ENV_VAR) == H3_LX2V_VOLUME_PATH

    def test_entry_without_env_var_is_an_error_before_any_download(
        self, h3_spec, h3_hf_home
    ):
        import dataclasses

        spec = dataclasses.replace(h3_spec, metadata=H3_LX2V_METADATA)

        with patch("subprocess.run") as mock_run:
            with pytest.raises(ValueError, match="has no env_var") as error:
                setup_host(
                    model_spec=spec,
                    jwt_secret="test_jwt_secret_123",
                    hf_token="hf_test_token_123456",
                    automatic_setup=True,
                    host_hf_cache=str(h3_hf_home),
                )

        assert H3_LX2V_ADAPTER in str(error.value)
        mock_run.assert_not_called()

    def test_host_volume_fetches_the_extra_file_into_the_weights_folder(
        self, h3_spec, mock_cli_args, temp_dir, hf_setup_venv
    ):
        """Also for an entry with env_var: the server reads the path of the spec."""
        manager = HostSetupManager(
            model_spec=h3_spec,
            hf_token="hf_test_token_123456",
            host_volume=str(temp_dir / "persistent_volume"),
        )
        config = manager.setup_config
        assert config.hf_cache_extra_files is None
        weights_dir = config.host_model_volume_root / "weights" / TINY_MODEL_NAME

        with patch("subprocess.run") as mock_run:
            mock_run.return_value.returncode = 0
            manager.setup_weights_huggingface()

        extra_cmd = mock_run.call_args_list[1].args[0]
        assert extra_cmd[1:] == [
            "download",
            H3_LX2V_ADAPTER_REPO,
            H3_LX2V_ADAPTER,
            "--local-dir",
            str(weights_dir / "lightx2v"),
        ]
        for name in H3_CHECKPOINT_FILES:
            (weights_dir / name).parent.mkdir(parents=True, exist_ok=True)
            (weights_dir / name).write_text("w")
        assert manager.check_setup() is False
        (weights_dir / "lightx2v").mkdir()
        (weights_dir / "lightx2v" / H3_LX2V_ADAPTER).write_text("w")
        assert manager.check_setup() is True

        json_fpath = temp_dir / "model_spec.json"
        json_fpath.write_text("{}")
        docker_command, _ = TestSetupHostDockerCommand()._generate_cmd(
            h3_spec, mock_cli_args, config, json_fpath
        )
        assert "readonly_weights_mount" not in _join_docker_cmd(docker_command)
        assert _find_env_var(docker_command, H3_LX2V_ENV_VAR) == H3_LX2V_VOLUME_PATH
        assert _find_env_var(docker_command, "MODEL_WEIGHTS_DIR") is None


class TestHostVolumeWithHfCache:
    """--host-volume with --host-hf-cache: the weights are read from the cache and the
    host volume is the server's writable cache root."""

    def _manager(self, spec, hf_home, temp_dir):
        return HostSetupManager(
            model_spec=spec,
            automatic=True,
            hf_token="hf_test_token_123456",
            host_volume=str(temp_dir / "persistent_volume"),
            host_hf_cache=str(hf_home),
        )

    def test_paths(self, h3_spec, h3_hf_home, temp_dir):
        config = self._manager(h3_spec, h3_hf_home, temp_dir).setup_config

        volume = (temp_dir / "persistent_volume").resolve()
        assert config.host_model_volume_root.parent == volume
        assert config.host_tt_metal_cache_dir == (
            config.host_model_volume_root
            / "tt_metal_cache"
            / f"cache_{TINY_MODEL_NAME}"
        )
        entry = (
            h3_hf_home.resolve()
            / "hub"
            / "models--hf-internal-testing--tiny-random-gpt2"
        )
        assert config.host_model_weights_snapshot_dir == entry / "snapshots" / (
            "a" * 40
        )
        assert config.host_model_weights_mount_dir == entry
        assert str(config.container_model_weights_path) == (
            f"{READONLY_MOUNT}/{TINY_MODEL_NAME}/snapshots/{'a' * 40}"
        )

    def test_docker_command(self, h3_spec, h3_hf_home, mock_cli_args, temp_dir):
        config = self._manager(h3_spec, h3_hf_home, temp_dir).setup_config
        json_fpath = temp_dir / "model_spec.json"
        json_fpath.write_text("{}")

        docker_command, _ = TestSetupHostDockerCommand()._generate_cmd(
            h3_spec, mock_cli_args, config, json_fpath
        )

        assert (
            f"type=bind,src={config.host_model_volume_root},dst={config.cache_root}"
            in docker_command
        )
        assert "--volume" not in docker_command
        assert (
            f"type=bind,src={config.host_model_weights_mount_dir},"
            f"dst={READONLY_MOUNT}/{TINY_MODEL_NAME},readonly"
        ) in docker_command
        assert _find_env_var(docker_command, "MODEL_WEIGHTS_DIR") == str(
            config.container_model_weights_path
        )
        assert _find_env_var(docker_command, "TT_CACHE_PATH").startswith(
            f"{config.cache_root}/tt_metal_cache/cache_{TINY_MODEL_NAME}/"
        )
        assert _find_env_var(docker_command, H3_LX2V_ENV_VAR) == (
            f"{READONLY_MOUNT}/extra_files/lightx2v/{H3_LX2V_ADAPTER}"
        )

    def test_complete_cache_is_not_written_to_and_nothing_is_downloaded(
        self, h3_spec, h3_hf_home, temp_dir
    ):
        before = _listing(h3_hf_home)

        with patch("subprocess.run") as mock_run:
            config = setup_host(
                model_spec=h3_spec,
                jwt_secret="test_jwt_secret_123",
                hf_token="hf_test_token_123456",
                automatic_setup=True,
                host_volume=str(temp_dir / "persistent_volume"),
                host_hf_cache=str(h3_hf_home),
            )

        mock_run.assert_not_called()
        assert _listing(h3_hf_home) == before
        assert config.host_tt_metal_cache_dir.is_dir()
        assert not (config.host_model_volume_root / "weights").exists()

    def test_checkpoint_in_the_host_volume_is_not_looked_for(self, h3_spec, temp_dir):
        """A complete checkpoint in the weights folder of the volume does not make up
        for a cache without it. A check of that folder still answers about the folder."""
        manager = self._manager(h3_spec, temp_dir / "empty_hf_home", temp_dir)
        weights_dir = (
            manager.setup_config.host_model_volume_root / "weights" / TINY_MODEL_NAME
        )
        for name in (*H3_CHECKPOINT_FILES, f"lightx2v/{H3_LX2V_ADAPTER}"):
            (weights_dir / name).parent.mkdir(parents=True, exist_ok=True)
            (weights_dir / name).write_text("w")
        assert manager.check_model_weights_dir(weights_dir) is True

        assert manager.check_setup() is False

    def test_download_goes_into_the_cache(self, h3_spec, temp_dir, hf_setup_venv):
        hf_home = temp_dir / "empty_hf_home"
        manager = self._manager(h3_spec, hf_home, temp_dir)
        commands, download = _hf_download_into(
            hf_home.resolve(),
            {
                TINY_HF_REPO: H3_CHECKPOINT_FILES,
                H3_LX2V_ADAPTER_REPO: [H3_LX2V_ADAPTER],
            },
        )

        with patch("subprocess.run", side_effect=download):
            manager.setup_weights_huggingface()

        assert [command[2] for command in commands] == [
            TINY_HF_REPO,
            H3_LX2V_ADAPTER_REPO,
        ]
        assert not any("--local-dir" in command for command in commands)
        assert not (temp_dir / "persistent_volume").exists()
        assert manager.check_setup() is True

    def test_disk_space_is_asked_of_the_cache(self, h3_spec, h3_hf_home, temp_dir):
        """The download of an incomplete cache goes there."""
        manager = self._manager(h3_spec, h3_hf_home, temp_dir)

        with patch("shutil.disk_usage", return_value=(0, 0, 10 * 1024**3)) as usage:
            assert manager.check_disk_space() is True

        usage.assert_called_once_with(str(h3_hf_home.resolve()))
