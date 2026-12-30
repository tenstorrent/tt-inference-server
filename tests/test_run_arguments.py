#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import pytest
import argparse
import os
import sys
import subprocess
import tempfile
from unittest.mock import patch, MagicMock
from pathlib import Path

# Add the project root to the path so we can import from run.py
sys.path.insert(0, str(Path(__file__).parent.parent))

from run import (
    parse_arguments,
    handle_secrets,
    get_current_commit_sha,
    populate_model_spec_cli_args,
    resolve_runtime,
    should_mount_runtime_model_spec,
)
from workflows.validate_setup import (
    validate_runtime_args,
    validate_local_setup,
)
from workflows.device_utils import _get_tt_smi_board_type_counts, infer_default_device
from workflows.model_spec import get_runtime_model_spec
from workflows.run_docker_server import (
    _docker_ulimit_args,
    format_docker_command,
    generate_docker_run_command,
    get_dev_mode_media_server_env_vars,
    get_media_server_docker_env_vars,
)
from workflows.runtime_config import RuntimeConfig
from workflows.workflow_types import DeviceTypes


@pytest.fixture
def base_args():
    """Base valid arguments for testing."""
    return [
        "--model",
        "Mistral-7B-Instruct-v0.3",
        "--workflow",
        "benchmarks",
        "--tt-device",
        "n150",
    ]


@pytest.fixture
def mock_args():
    """Create a mock args object with default values for parse_arguments tests."""
    return argparse.Namespace(
        model="Mistral-7B-Instruct-v0.3",
        workflow="benchmarks",
        device="n150",
        tt_device="n150",
        engine=None,
        impl="tt-transformers",
        docker_server=False,
        local_server=False,
        interactive=False,
        workflow_args=None,
        override_docker_image=None,
        service_port="8000",
        disable_trace_capture=False,
        percentile_report=False,
        dev_mode=False,
        override_tt_config=None,
        vllm_override_args=None,
        device_id=None,
        reset_venvs=False,
        runtime_model_spec_json=None,
        tt_metal_python_venv_dir=None,
        tt_metal_home=None,
        vllm_dir=None,
        no_auth=False,
        print_docker_cmd=False,
        concurrency_sweeps=False,
        streaming=None,
        preprocessing=None,
        limit_samples_mode=None,
        sdxl_num_prompts="100",
        skip_system_sw_validation=False,
        tools="vllm",
        host_volume=None,
        host_hf_cache=None,
        host_weights_dir=None,
        image_user="1000",
    )


@pytest.fixture
def mock_runtime_config():
    return RuntimeConfig(
        model="Mistral-7B-Instruct-v0.3",
        workflow="benchmarks",
        device="n150",
    )


@pytest.fixture
def mock_model_spec():
    """Create a mock model_spec object with default values."""
    mock_spec = MagicMock()
    mock_spec.model_id = "id_tt-transformers_Mistral-7B-Instruct-v0.3_n150"
    mock_spec.model_name = "Mistral-7B-Instruct-v0.3"
    mock_spec.hf_model_repo = "mistralai/Mistral-7B-Instruct-v0.3"
    mock_spec.tt_metal_commit = "test-commit"
    mock_spec.vllm_commit = "test-vllm-commit"
    mock_spec.inference_engine = "vLLM"
    mock_spec.to_json.return_value = "/tmp/test-model-spec.json"

    return mock_spec


def test_quetzal_docker_always_mounts_resolved_runtime_spec(
    mock_model_spec, mock_runtime_config
):
    mock_model_spec.impl.impl_id = "quetzal"
    mock_runtime_config.dev_mode = False
    mock_runtime_config.custom_weights = None
    mock_runtime_config.runtime_model_spec_json = None

    assert should_mount_runtime_model_spec(mock_model_spec, mock_runtime_config)


def test_native_catalog_docker_can_use_baked_runtime_spec(
    mock_model_spec, mock_runtime_config
):
    mock_model_spec.impl.impl_id = "tt_transformers"
    mock_runtime_config.dev_mode = False
    mock_runtime_config.custom_weights = None
    mock_runtime_config.runtime_model_spec_json = None

    assert not should_mount_runtime_model_spec(mock_model_spec, mock_runtime_config)


def test_runtime_json_resolves_impl_and_engine_from_model_spec(
    mock_args, mock_model_spec
):
    mock_args.runtime_model_spec_json = "/tmp/runtime-model-spec.json"
    mock_args.impl = None
    mock_args.engine = None
    mock_model_spec.impl.impl_name = "quetzal"
    mock_model_spec.inference_engine = "vLLM"
    runtime_config = MagicMock()

    with patch("run.ModelSpec.from_json", return_value=mock_model_spec), patch(
        "run.RuntimeConfig.from_args", return_value=runtime_config
    ) as from_args, patch("run.populate_model_spec_cli_args"):
        resolved_runtime, resolved_spec = resolve_runtime(mock_args)

    from_args.assert_called_once_with(mock_args, impl="quetzal", engine="vLLM")
    assert resolved_runtime is runtime_config
    assert resolved_spec is mock_model_spec


@pytest.fixture
def mock_setup_config():
    """Mock setup configuration for docker server (default Docker volume mode)."""
    mock_config = MagicMock()
    mock_config.cache_root = Path("/tmp/cache")
    mock_config.container_model_spec_dir = Path("/home/container_app_user/model_spec")
    mock_config.container_tt_metal_cache_dir = Path("/container/cache")
    mock_config.container_model_weights_path = Path(
        "/tmp/cache/weights/Mistral-7B-Instruct-v0.3"
    )
    mock_config.container_model_weights_mount_dir = None
    mock_config.docker_volume_name = (
        "volume_id_tt-transformers-Mistral-7B-Instruct-v0.3"
    )
    mock_config.host_model_volume_root = None
    mock_config.host_model_weights_mount_dir = None
    mock_config.model_source = "huggingface"
    return mock_config


class TestArgumentParsing:
    """Compact tests for argument parsing and validation."""

    def test_required_args_success(self, base_args):
        """Test successful parsing of required arguments."""
        with patch("sys.argv", ["run.py"] + base_args):
            args = parse_arguments()
        assert args.model == "Mistral-7B-Instruct-v0.3"
        assert args.workflow == "benchmarks"
        assert args.device == "n150"
        assert args.tt_device == "n150"

    def test_ci_mode_keeps_an_explicit_limit_samples_mode(self, base_args):
        """--ci-mode supplies the ci-nightly default only; an explicit preset wins."""
        with patch("sys.argv", ["run.py"] + base_args + ["--ci-mode"]):
            args = parse_arguments()
        assert args.limit_samples_mode == "ci-nightly"
        assert args.skip_system_sw_validation is True
        with patch(
            "sys.argv",
            ["run.py"] + base_args + ["--ci-mode", "--limit-samples-mode", "ci-long"],
        ):
            args = parse_arguments()
        assert args.limit_samples_mode == "ci-long"
        assert args.skip_system_sw_validation is True

    def test_eval_shard_parses_and_composes_with_eval_tasks(self, base_args):
        argv = (
            ["run.py"] + base_args + ["--eval-tasks", "aime25", "--eval-shard", "1/3"]
        )
        with patch("sys.argv", argv):
            args = parse_arguments()
        assert args.eval_shard == "1/3"
        assert args.eval_tasks == "aime25"

    @pytest.mark.parametrize(
        "extra",
        [
            ["--eval-shard", "3/3"],
            ["--eval-shard", "0/1"],
            ["--eval-shard", "x"],
            ["--eval-shard", "0/2", "--eval-samples", '{"aime25": [0]}'],
            ["--eval-shard", "0/2", "--limit-samples-mode", "ci-nightly"],
        ],
    )
    def test_eval_shard_rejects_bad_values_and_subset_flags(self, base_args, extra):
        with patch("sys.argv", ["run.py"] + base_args + extra):
            with pytest.raises(SystemExit):
                parse_arguments()

    @pytest.mark.parametrize(
        "missing_arg,remaining_args",
        [
            ("--model", ["--workflow", "benchmarks"]),
            ("--workflow", ["--model", "Mistral-7B-Instruct-v0.3"]),
        ],
    )
    def test_missing_required_args(self, missing_arg, remaining_args, capsys):
        """Test that missing required arguments show proper error messages."""
        with patch("sys.argv", ["run.py"] + remaining_args):
            with pytest.raises(SystemExit):
                parse_arguments()
        captured = capsys.readouterr()
        assert f"the following arguments are required: {missing_arg}" in captured.err

    @pytest.mark.parametrize(
        "invalid_arg,invalid_value",
        [
            ("--model", "invalid-model"),
            ("--workflow", "invalid-workflow"),
            ("--tt-device", "invalid-device"),
        ],
    )
    def test_invalid_choices(self, base_args, invalid_arg, invalid_value):
        """Test that invalid choices raise SystemExit."""
        args = base_args.copy()
        idx = args.index(invalid_arg) + 1
        args[idx] = invalid_value
        with patch("sys.argv", ["run.py"] + args):
            with patch("sys.stderr") as mock_stderr:
                with pytest.raises(SystemExit) as exc_info:
                    parse_arguments()

                # Verify it's an error exit (code 2 for argparse errors)
                assert exc_info.value.code == 2

                # Verify error message was written to stderr
                stderr_calls = [str(call) for call in mock_stderr.write.call_args_list]
                stderr_output = "".join(stderr_calls)
                assert (
                    "invalid choice" in stderr_output.lower()
                    or "error" in stderr_output.lower()
                )

    @pytest.mark.parametrize(
        "invalid_value",
        [
            "not-a-real-tool",
            "VLLM",  # case-sensitive: uppercase variant should be rejected
            "guidellm ",  # trailing whitespace should be rejected
            "",  # empty string
        ],
    )
    def test_invalid_tools_choice(self, base_args, invalid_value):
        """--tools must be restricted to the documented choice set."""
        full_args = base_args + ["--tools", invalid_value]
        with patch("sys.argv", ["run.py"] + full_args):
            with patch("sys.stderr") as mock_stderr:
                with pytest.raises(SystemExit) as exc_info:
                    parse_arguments()

                assert exc_info.value.code == 2

                stderr_calls = [str(call) for call in mock_stderr.write.call_args_list]
                stderr_output = "".join(stderr_calls).lower()
                assert "--tools" in stderr_output
                assert "invalid choice" in stderr_output

    @pytest.mark.parametrize("workflow", ["agentic", "release"])
    def test_agentic_benchmark_allowed_for_agentic_and_release(self, workflow):
        """--agentic-benchmark narrows the agentic evals under --workflow agentic
        and under the agentic child of --workflow release."""
        args = [
            "--model",
            "Mistral-7B-Instruct-v0.3",
            "--workflow",
            workflow,
            "--tt-device",
            "n150",
            "--agentic-benchmark",
            "tb2.1,tau3",
        ]
        with patch("sys.argv", ["run.py"] + args):
            parsed = parse_arguments()
        assert parsed.agentic_benchmark == "tb2.1,tau3"

    def test_agentic_benchmark_rejected_for_other_workflows(self):
        """--agentic-benchmark has no meaning for a workflow without an agentic child."""
        args = [
            "--model",
            "Mistral-7B-Instruct-v0.3",
            "--workflow",
            "evals",
            "--tt-device",
            "n150",
            "--agentic-benchmark",
            "tau3",
        ]
        with patch("sys.argv", ["run.py"] + args):
            with patch("sys.stderr") as mock_stderr:
                with pytest.raises(SystemExit) as exc_info:
                    parse_arguments()
                assert exc_info.value.code == 2
                stderr_output = "".join(
                    str(c) for c in mock_stderr.write.call_args_list
                )
                assert "--agentic-benchmark" in stderr_output
                assert "--workflow agentic or --workflow release" in stderr_output


class TestModelSpecCliArgsCompatibility:
    def test_populate_model_spec_cli_args_uses_runtime_config_values(self):
        runtime_config = RuntimeConfig(
            model="Mistral-7B-Instruct-v0.3",
            workflow="benchmarks",
            device="n150",
            docker_server=True,
            override_docker_image="ghcr.io/example/image:latest",
            streaming="true",
            preprocessing="false",
            sdxl_num_prompts="42",
        )
        runtime_config.run_id = "run-123"

        model_spec = MagicMock()
        model_spec.cli_args = {"stale_key": "stale_value"}

        populate_model_spec_cli_args(model_spec, runtime_config)

        assert "stale_key" not in model_spec.cli_args
        assert model_spec.cli_args["model"] == "Mistral-7B-Instruct-v0.3"
        assert model_spec.cli_args["workflow"] == "benchmarks"
        assert model_spec.cli_args["device"] == "n150"
        assert model_spec.cli_args["tt_device"] == "n150"
        assert model_spec.cli_args["docker_server"] is True
        assert (
            model_spec.cli_args["override_docker_image"]
            == "ghcr.io/example/image:latest"
        )
        assert model_spec.cli_args["streaming"] == "true"
        assert model_spec.cli_args["preprocessing"] == "false"
        assert model_spec.cli_args["sdxl_num_prompts"] == "42"
        assert model_spec.cli_args["run_id"] == "run-123"

    @pytest.mark.parametrize(
        "device_ids,expected",
        [("0", [0]), ("0,1", [0, 1]), ("0,1,2,3", [0, 1, 2, 3]), ("0,3", [0, 3])],
    )
    def test_parse_device_ids_valid(self, base_args, device_ids, expected):
        """Test valid device-id values."""
        full_args = base_args.copy()
        full_args += ["--device-id", device_ids]
        with patch("sys.argv", ["run.py"] + full_args):
            args = parse_arguments()
        assert args.device_id == expected

    @pytest.mark.parametrize(
        "device_ids",
        [
            "0 1",  # space instead of comma
            "-1",  # negative value
            "1,-2,3",  # mixed negative
            "abc",  # non-integer
            "1,,2",  # empty entry
            "",  # empty string
        ],
    )
    def test_parse_device_ids_invalid(self, base_args, device_ids):
        """Test invalid device-id values raise the correct error."""
        full_args = base_args.copy()
        full_args += ["--device-id", device_ids]
        with patch("sys.argv", ["run.py"] + full_args):
            with patch("sys.stderr") as mock_stderr:
                with pytest.raises(SystemExit) as exc_info:
                    parse_arguments()

                # Verify it's an error exit (code 2 for argparse errors)
                assert exc_info.value.code == 2

                # Verify error message was written to stderr
                stderr_calls = [str(call) for call in mock_stderr.write.call_args_list]
                stderr_output = "".join(stderr_calls)
                assert (
                    "invalid choice" in stderr_output.lower()
                    or "error" in stderr_output.lower()
                )

    @pytest.mark.parametrize(
        "override_arg,test_value",
        [
            ("--override-tt-config", '{"data_parallel": 16}'),
            (
                "--vllm-override-args",
                '{"max_model_len": 4096, "enable_chunked_prefill": true}',
            ),
        ],
    )
    def test_override_args_parsing(self, base_args, override_arg, test_value):
        """Test parsing of override arguments."""
        args_with_override = base_args + [override_arg, test_value]

        with patch("sys.argv", ["run.py"] + args_with_override):
            args = parse_arguments()

        if override_arg == "--override-tt-config":
            assert args.override_tt_config == test_value
        else:
            assert args.vllm_override_args == test_value

    def test_agentic_traces_mode_defaults_to_full(self, base_args):
        with patch("sys.argv", ["run.py"] + base_args):
            args = parse_arguments()
        assert args.agentic_traces is False
        assert args.agentic_traces_mode == "full"
        assert args.agentic_traces_sources is None
        assert args.agentic_traces_duration is None
        assert args.agentic_traces_git_ref is None
        # Unset means AIPerf scrapes only the load target's own /metrics.
        assert args.agentic_traces_metrics_url is None

    def test_agentic_traces_metrics_url_is_repeatable(self, base_args):
        args = [a if a != "benchmarks" else "agentic_traces" for a in base_args]
        with patch(
            "sys.argv",
            ["run.py"]
            + args
            + [
                "--agentic-traces-metrics-url",
                "worker-a:9000",
                "--agentic-traces-metrics-url",
                "worker-b:9000/metrics",
            ],
        ):
            parsed = parse_arguments()
        assert parsed.agentic_traces_metrics_url == [
            "worker-a:9000",
            "worker-b:9000/metrics",
        ]

    def test_agentic_traces_opt_in_requires_release(self, base_args, capsys):
        # base_args uses --workflow benchmarks
        with patch("sys.argv", ["run.py"] + base_args + ["--agentic-traces"]):
            with pytest.raises(SystemExit):
                parse_arguments()
        assert "requires --workflow release" in capsys.readouterr().err

    def test_agentic_traces_opt_in_accepted_for_release(self, base_args):
        args = [a if a != "benchmarks" else "release" for a in base_args]
        with patch("sys.argv", ["run.py"] + args + ["--agentic-traces"]):
            parsed = parse_arguments()
        assert parsed.agentic_traces is True

    def test_agentic_traces_overrides_allowed_on_an_opted_in_release(self, base_args):
        """The release child runs the same sweep, so it takes the same overrides."""
        args = [a if a != "benchmarks" else "release" for a in base_args]
        with patch(
            "sys.argv",
            ["run.py"]
            + args
            + ["--agentic-traces", "--agentic-traces-sources", "inferencex_agentx"],
        ):
            parsed = parse_arguments()
        assert parsed.agentic_traces_sources == "inferencex_agentx"

    def test_agentic_traces_overrides_rejected_on_a_plain_release(
        self, base_args, capsys
    ):
        args = [a if a != "benchmarks" else "release" for a in base_args]
        with patch(
            "sys.argv", ["run.py"] + args + ["--agentic-traces-sources", "swarmone"]
        ):
            with pytest.raises(SystemExit):
                parse_arguments()
        assert "--workflow release --agentic-traces" in capsys.readouterr().err

    @pytest.mark.parametrize(
        "flag,value",
        [
            ("--agentic-traces-sources", "inferencex_agentx"),
            ("--agentic-traces-duration", "1800"),
            ("--agentic-traces-git-ref", "abc123"),
            ("--agentic-traces-metrics-url", "worker-a:9000"),
        ],
    )
    def test_agentic_traces_overrides_require_their_workflow(
        self, base_args, flag, value, capsys
    ):
        # base_args uses --workflow benchmarks
        with patch("sys.argv", ["run.py"] + base_args + [flag, value]):
            with pytest.raises(SystemExit):
                parse_arguments()
        assert "require --workflow agentic_traces" in capsys.readouterr().err

    def test_agentic_traces_duration_below_the_scenario_floor_is_rejected(
        self, base_args, capsys
    ):
        args = [a if a != "benchmarks" else "agentic_traces" for a in base_args]
        with patch("sys.argv", ["run.py"] + args + ["--agentic-traces-duration", "60"]):
            with pytest.raises(SystemExit):
                parse_arguments()
        assert "must be at least 900s" in capsys.readouterr().err

    def test_agentic_traces_duration_at_the_floor_is_accepted(self, base_args):
        args = [a if a != "benchmarks" else "agentic_traces" for a in base_args]
        with patch(
            "sys.argv",
            ["run.py"] + args + ["--agentic-traces-duration", "900"],
        ):
            parsed = parse_arguments()
        assert parsed.agentic_traces_duration == 900

    def test_optional_args_and_defaults(self, base_args):
        """Test optional arguments and default values."""
        # Test with all optional args
        full_args = base_args + [
            "--impl",
            "tt-transformers",
            "--local-server",
            "--docker-server",
            "--interactive",
            "--workflow-args",
            "param=value",
            "--service-port",
            "9000",
            "--disable-trace-capture",
            "--dev-mode",
            "--override-docker-image",
            "custom:latest",
            "--device-id",
            "1",
            "--override-tt-config",
            '{"data_parallel": 16}',
            "--vllm-override-args",
            '{"max_model_len": 4096}',
            "--no-auth",
            "--concurrency-sweeps",
            "--tt-metal-home",
            "/opt/tt-metal",
            "--vllm-dir",
            "/opt/vllm",
            "--tools",
            "guidellm",
        ]
        with patch("sys.argv", ["run.py"] + full_args):
            args = parse_arguments()

        assert args.impl == "tt-transformers"
        assert args.local_server is True
        assert args.docker_server is True
        assert args.interactive is True
        assert args.workflow_args == "param=value"
        assert args.service_port == "9000"
        assert args.disable_trace_capture is True
        assert args.dev_mode is True
        assert args.override_docker_image == "custom:latest"
        assert args.device_id == [1]
        assert args.override_tt_config == '{"data_parallel": 16}'
        assert args.vllm_override_args == '{"max_model_len": 4096}'
        assert args.no_auth is True
        assert args.concurrency_sweeps is True
        assert args.tt_metal_home == "/opt/tt-metal"
        assert args.vllm_dir == "/opt/vllm"
        assert args.tools == "guidellm"

        # Test defaults
        with patch("sys.argv", ["run.py"] + base_args):
            args = parse_arguments()

        assert args.local_server is False
        assert args.docker_server is False
        assert args.interactive is False
        assert args.workflow_args is None
        assert args.service_port == "8000"
        assert args.disable_trace_capture is False
        assert args.dev_mode is False
        assert args.override_docker_image is None
        assert args.override_tt_config is None
        assert args.vllm_override_args is None
        assert args.no_auth is False
        assert args.concurrency_sweeps is False
        assert args.host_volume is None
        assert args.host_hf_cache is None
        assert args.image_user == "1000"
        assert args.engine is None
        assert args.tt_metal_home is None
        assert args.vllm_dir is None

    def test_no_source_mounts_is_off_unless_asked(self, base_args):
        """--dev-mode alone keeps mounting the checkout's source into the container."""
        with patch("sys.argv", ["run.py"] + base_args + ["--dev-mode"]):
            args = parse_arguments()
        assert args.no_source_mounts is False
        assert RuntimeConfig.from_args(args).no_source_mounts is False
        # A caller that builds its own arguments and knows nothing of the switch.
        older = argparse.Namespace(**vars(args))
        del older.no_source_mounts
        assert RuntimeConfig.from_args(older).no_source_mounts is False

    def test_no_source_mounts_reaches_the_runtime_config(self, base_args):
        """What CI passes for an image it did not build: the image is tested as it is."""
        full_args = base_args + [
            "--docker-server",
            "--dev-mode",
            "--override-docker-image",
            "custom:latest",
            "--no-source-mounts",
        ]
        with patch("sys.argv", ["run.py"] + full_args):
            args = parse_arguments()
        assert args.dev_mode is True
        assert args.no_source_mounts is True
        assert RuntimeConfig.from_args(args).no_source_mounts is True

    def test_run_log_says_when_the_image_keeps_its_own_server_code(
        self, mock_runtime_config
    ):
        """The summary at the top of a run's log is where a reader checks how it ran."""
        from run import format_cli_args_summary

        assert "no_source_mounts" not in format_cli_args_summary(mock_runtime_config)
        mock_runtime_config.dev_mode = True
        mock_runtime_config.no_source_mounts = True
        summary = format_cli_args_summary(mock_runtime_config)
        assert "  no_source_mounts:           True" in summary.splitlines()

    def test_tt_metal_home_parsing(self, base_args):
        """Test --tt-metal-home parsing."""
        full_args = base_args + ["--local-server", "--tt-metal-home", "/srv/tt-metal"]
        with patch("sys.argv", ["run.py"] + full_args):
            args = parse_arguments()

        assert args.local_server is True
        assert args.tt_metal_home == "/srv/tt-metal"

    def test_tt_metal_home_defaults_from_env(self, base_args):
        """Test --tt-metal-home falls back to TT_METAL_HOME env var."""
        full_args = base_args + ["--local-server"]
        with patch.dict(os.environ, {"TT_METAL_HOME": "/env/tt-metal"}, clear=False):
            with patch("sys.argv", ["run.py"] + full_args):
                args = parse_arguments()

        assert args.tt_metal_home == "/env/tt-metal"

    def test_vllm_dir_still_accepted_from_env(self, base_args):
        """--vllm-dir is deprecated but still parsed, so old invocations and an
        exported vllm_dir do not become hard errors."""
        full_args = base_args + ["--local-server", "--tt-metal-home", "/srv/tt-metal"]
        with patch.dict(os.environ, {"vllm_dir": "/env/vllm"}, clear=False):
            with patch("sys.argv", ["run.py"] + full_args):
                args = parse_arguments()

        assert args.vllm_dir == "/env/vllm"

    def test_vllm_dir_is_not_derived_from_tt_metal_home(self, base_args):
        """No vLLM source tree is assumed any more.

        vLLM is an ordinary installed package in the tt-metal venv and the TT
        platform comes from the separately installed vllm-tt-plugin, so run.py
        must not synthesise a tt-metal-home/vllm path.
        """
        full_args = base_args + ["--local-server", "--tt-metal-home", "/srv/tt-metal"]
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("vllm_dir", None)
            with patch("sys.argv", ["run.py"] + full_args):
                args = parse_arguments()

        assert args.vllm_dir is None

    def test_host_hf_cache_bare_flag_defaults_from_env(self, base_args):
        """Test bare --host-hf-cache resolves via HOST_HF_HOME/HF_HOME defaults."""
        full_args = base_args + ["--host-hf-cache"]
        with patch.dict(
            os.environ,
            {
                "HOST_HF_HOME": "/host/hf-cache",
                "HF_HOME": "/env/hf-home",
            },
            clear=False,
        ):
            with patch("sys.argv", ["run.py"] + full_args):
                args = parse_arguments()

        assert args.host_hf_cache == "/host/hf-cache"

    def test_device_alias_compatibility(self):
        """Test --device alias remains supported."""
        with patch(
            "sys.argv",
            [
                "run.py",
                "--model",
                "Mistral-7B-Instruct-v0.3",
                "--workflow",
                "benchmarks",
                "--device",
                "n150",
            ],
        ):
            args = parse_arguments()

        assert args.device == "n150"
        assert args.tt_device == "n150"

    def test_engine_parsing(self, base_args):
        """Test --engine parsing and normalization."""
        with patch("sys.argv", ["run.py"] + base_args + ["--engine", "vllm"]):
            args = parse_arguments()
        assert args.engine == "vLLM"

    def test_docker_volume_args(self, base_args):
        """Test --host-volume, --host-hf-cache, --image-user parsing."""
        full_args = base_args + [
            "--host-volume",
            "/some/path",
            "--host-hf-cache",
            "/home/user/.cache/huggingface",
            "--image-user",
            "15863",
        ]
        with patch("sys.argv", ["run.py"] + full_args):
            args = parse_arguments()

        assert args.host_volume == "/some/path"
        assert args.host_hf_cache == "/home/user/.cache/huggingface"
        assert args.image_user == "15863"

    def test_quetzal_package_root_parsing(self, base_args):
        with patch(
            "sys.argv",
            ["run.py"]
            + base_args
            + ["--quetzal-package-root", "/mnt/models/sha256-package"],
        ):
            args = parse_arguments()

        assert args.quetzal_package_root == "/mnt/models/sha256-package"

    def test_kernel_cache_dir_parsing(self, base_args, tmp_path):
        """--kernel-cache-dir is off by default and stored as an absolute path."""
        with patch("sys.argv", ["run.py"] + base_args + ["--docker-server"]):
            args = parse_arguments()
        assert args.kernel_cache_dir is None

        cache_dir = tmp_path / "kernel_cache"
        relative = os.path.relpath(cache_dir)
        full_args = base_args + ["--docker-server", "--kernel-cache-dir", relative]
        with patch("sys.argv", ["run.py"] + full_args):
            args = parse_arguments()
        assert args.kernel_cache_dir == str(cache_dir.resolve())

    def test_kernel_cache_dir_requires_docker_server(self, base_args, capsys):
        full_args = base_args + ["--kernel-cache-dir", "/tmp/kernel_cache"]
        with patch("sys.argv", ["run.py"] + full_args):
            with pytest.raises(SystemExit):
                parse_arguments()
        assert "--kernel-cache-dir requires --docker-server" in capsys.readouterr().err

    def test_kernel_cache_dir_refuses_a_comma(
        self, base_args, tmp_path, monkeypatch, capsys
    ):
        """A comma in the resolved path is refused, also one the current directory adds."""
        folder = tmp_path / "a,b"
        folder.mkdir()
        monkeypatch.chdir(folder)
        for value in (str(folder / "kernel_cache"), "kernel_cache"):
            full_args = base_args + ["--docker-server", "--kernel-cache-dir", value]
            with patch("sys.argv", ["run.py"] + full_args):
                with pytest.raises(SystemExit):
                    parse_arguments()
            error = capsys.readouterr().err
            assert "docker --mount separates its fields with commas" in error

    def test_service_port_defaults_to_443_for_https_server_url(self, base_args):
        """--server-url https://host without a port targets 443 by default."""
        full_args = base_args + ["--server-url", "https://example.com"]
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SERVICE_PORT", None)
            with patch("sys.argv", ["run.py"] + full_args):
                args = parse_arguments()

        assert args.server_url == "https://example.com"
        assert args.service_port == "443"

    def test_explicit_service_port_wins_over_https_default(self, base_args):
        """An explicit --service-port is used even for https URLs."""
        full_args = base_args + [
            "--server-url",
            "https://example.com",
            "--service-port",
            "9000",
        ]
        with patch("sys.argv", ["run.py"] + full_args):
            args = parse_arguments()

        assert args.service_port == "9000"

    def test_service_port_env_wins_over_https_default(self, base_args):
        """SERVICE_PORT env var beats the https 443 default."""
        full_args = base_args + ["--server-url", "https://example.com"]
        with patch.dict(os.environ, {"SERVICE_PORT": "9001"}, clear=False):
            with patch("sys.argv", ["run.py"] + full_args):
                args = parse_arguments()

        assert args.service_port == "9001"

    def test_service_port_stays_8000_for_https_url_with_port(self, base_args):
        """A port in the URL wins downstream; service_port keeps the 8000 default."""
        full_args = base_args + ["--server-url", "https://example.com:8443"]
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SERVICE_PORT", None)
            with patch("sys.argv", ["run.py"] + full_args):
                args = parse_arguments()

        assert args.service_port == "8000"

    def test_service_port_stays_8000_for_http_server_url(self, base_args):
        """Plain http URLs keep the historical 8000 default."""
        full_args = base_args + ["--server-url", "http://example.com"]
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SERVICE_PORT", None)
            with patch("sys.argv", ["run.py"] + full_args):
                args = parse_arguments()

        assert args.service_port == "8000"


class TestArgsInference:
    """Tests for argument inference and validation."""

    @staticmethod
    def _build_spec(model_id, impl_name="tt-transformers", default_impl=True):
        spec = MagicMock()
        spec.model_id = model_id
        spec.model_name = "Mistral-7B-Instruct-v0.3"
        spec.hf_model_repo = "mistralai/Mistral-7B-Instruct-v0.3"
        spec.device_type = DeviceTypes.N150
        spec.inference_engine = "vLLM"
        spec.impl.impl_name = impl_name
        spec.device_model_spec.default_impl = default_impl
        spec.apply_overrides = MagicMock()
        return spec

    def test_infer_impl_success(self):
        """Test successful impl inference via get_runtime_model_spec."""
        mock_model_spec = self._build_spec(
            "id_tt-transformers_Mistral-7B-Instruct-v0.3_n150"
        )

        with patch.dict(
            "workflows.model_spec.MODEL_SPECS",
            {mock_model_spec.model_id: mock_model_spec},
        ):
            result, resolved_impl, resolved_engine = get_runtime_model_spec(
                model="Mistral-7B-Instruct-v0.3", device="n150"
            )

            assert resolved_impl == "tt-transformers"
            assert resolved_engine == "vLLM"
            assert result == mock_model_spec

    def test_infer_impl_already_set(self):
        """Test that existing impl is preserved."""
        mock_model_spec = self._build_spec(
            "id_tt-transformers_Mistral-7B-Instruct-v0.3_n150"
        )

        with patch.dict(
            "workflows.model_spec.MODEL_SPECS",
            {mock_model_spec.model_id: mock_model_spec},
        ):
            result, resolved_impl, _ = get_runtime_model_spec(
                model="Mistral-7B-Instruct-v0.3",
                device="n150",
                impl="tt-transformers",
            )

            assert resolved_impl == "tt-transformers"
            assert result == mock_model_spec

    def test_infer_impl_no_default(self):
        """Test error when no default impl available."""
        spec = self._build_spec(
            "id_tt-transformers_Mistral-7B-Instruct-v0.3_n150", default_impl=False
        )
        with patch.dict("workflows.model_spec.MODEL_SPECS", {spec.model_id: spec}):
            with pytest.raises(ValueError, match="does not have a default impl"):
                get_runtime_model_spec(model="Mistral-7B-Instruct-v0.3", device="n150")

    def test_engine_filters_selection(self):
        """Test --engine filters runtime model selection."""
        vllm_spec = self._build_spec(
            "id_tt-transformers_Mistral-7B-Instruct-v0.3_n150_vllm"
        )
        vllm_spec.inference_engine = "vLLM"
        media_spec = self._build_spec(
            "id_tt-transformers_Mistral-7B-Instruct-v0.3_n150_media"
        )
        media_spec.inference_engine = "media"

        with patch.dict(
            "workflows.model_spec.MODEL_SPECS",
            {
                vllm_spec.model_id: vllm_spec,
                media_spec.model_id: media_spec,
            },
        ):
            result, _, resolved_engine = get_runtime_model_spec(
                model="Mistral-7B-Instruct-v0.3", device="n150", engine="media"
            )
            assert result == media_spec
            assert resolved_engine == "media"

    def test_infer_default_device_uses_tt_smi_counts_for_n300(self):
        """Infer N300 from tt-smi board counts."""
        with patch(
            "workflows.device_utils._collect_supported_devices_for_model",
            return_value={DeviceTypes.N150, DeviceTypes.N300, DeviceTypes.T3K},
        ), patch(
            "workflows.device_utils._get_tt_smi_board_type_counts",
            return_value={"n300": 1},
        ):
            inferred = infer_default_device("Mistral-7B-Instruct-v0.3")
            assert inferred == "n300"

    def test_infer_default_device_uses_tt_smi_counts_for_t3k(self):
        """Infer T3K from tt-smi board counts."""
        with patch(
            "workflows.device_utils._collect_supported_devices_for_model",
            return_value={DeviceTypes.N300, DeviceTypes.T3K},
        ), patch(
            "workflows.device_utils._get_tt_smi_board_type_counts",
            return_value={"n300": 4},
        ):
            inferred = infer_default_device("Mistral-7B-Instruct-v0.3")
            assert inferred == "t3k"

    def test_infer_default_device_fails_for_unmapped_tt_smi_counts(self):
        """Raise when tt-smi board counts are unmapped."""
        with patch(
            "workflows.device_utils._collect_supported_devices_for_model",
            return_value={DeviceTypes.N300, DeviceTypes.T3K},
        ), patch(
            "workflows.device_utils._get_tt_smi_board_type_counts",
            return_value={"n300 l": 3, "n300 r": 3},
        ):
            with pytest.raises(ValueError, match="Unable to map tt-smi board counts"):
                infer_default_device("Mistral-7B-Instruct-v0.3")

    def test_tt_smi_counts_n300_chips_converted_to_boards(self):
        """n300 L/R chip entries are collapsed and halved to board count."""
        tt_smi_output = """{
            "device_info": [
                {"board_info": {"board_type": "n300 L"}},
                {"board_info": {"board_type": "n300 R"}}
            ]
        }"""
        with patch("workflows.device_utils._ensure_tt_smi_venv_setup"), patch(
            "subprocess.check_output", return_value=tt_smi_output
        ):
            counts = _get_tt_smi_board_type_counts()
        assert counts == {"n300": 1}

    def test_tt_smi_counts_n300_odd_chip_count_raises(self):
        """Odd n300 chip counts raise a validation error."""
        tt_smi_output = """{
            "device_info": [
                {"board_info": {"board_type": "n300 L"}},
                {"board_info": {"board_type": "n300 R"}},
                {"board_info": {"board_type": "n300 L"}}
            ]
        }"""
        with patch("workflows.device_utils._ensure_tt_smi_venv_setup"), patch(
            "subprocess.check_output", return_value=tt_smi_output
        ):
            with pytest.raises(ValueError, match="Expected an even number of chips"):
                _get_tt_smi_board_type_counts()

    def test_infer_default_device_tt_galaxy_wh_32_chips(self):
        """Galaxy WH boards map from 32 reported tt-galaxy-wh chips."""
        with patch(
            "workflows.device_utils._collect_supported_devices_for_model",
            return_value={DeviceTypes.T3K, DeviceTypes.GALAXY},
        ), patch(
            "workflows.device_utils._get_tt_smi_board_type_counts",
            return_value={"tt-galaxy-wh": 32},
        ):
            inferred = infer_default_device("Mistral-7B-Instruct-v0.3")
            assert inferred == "galaxy"


class TestRuntimeValidation:
    """Tests for runtime argument validation."""

    @pytest.mark.parametrize(
        "workflow,should_pass",
        [
            ("benchmarks", True),
            ("evals", True),  # Mistral-7B-Instruct-v0.3 is in EVAL_CONFIGS
            ("agentic", True),
            ("release", True),  # Mistral-7B-Instruct-v0.3 is in both configs
            ("stress_tests", True),
        ],
    )
    def test_workflow_validation(self, mock_runtime_config, workflow, should_pass):
        """Test validation for different workflows."""
        mock_runtime_config.workflow = workflow
        model_spec, _, _ = get_runtime_model_spec(
            model="Mistral-7B-Instruct-v0.3", device="n150"
        )
        with patch.dict(
            "workflows.validate_setup.MODEL_SPECS",
            {model_spec.model_id: model_spec},
        ):
            if should_pass:
                validate_runtime_args(model_spec, mock_runtime_config)
            else:
                with pytest.raises(AssertionError):
                    validate_runtime_args(model_spec, mock_runtime_config)

    def test_server_workflow_validation(self, mock_model_spec, mock_runtime_config):
        """Test server workflow specific validation."""
        mock_runtime_config.workflow = "server"

        with patch.dict(
            "workflows.validate_setup.MODEL_SPECS",
            {mock_model_spec.model_id: mock_model_spec},
        ):
            # Should fail without docker or local server
            with pytest.raises(
                ValueError, match="requires --docker-server or --local-server"
            ):
                validate_runtime_args(mock_model_spec, mock_runtime_config)

            # Should pass with docker server
            mock_runtime_config.docker_server = True
            validate_runtime_args(mock_model_spec, mock_runtime_config)

            # Should pass with local server when tt-metal home is provided
            mock_runtime_config.docker_server = False
            mock_runtime_config.local_server = True
            mock_runtime_config.tt_metal_home = "/opt/tt-metal"
            validate_runtime_args(mock_model_spec, mock_runtime_config)

    def test_conflicting_server_options(self, mock_model_spec, mock_runtime_config):
        """Test that both docker and local server raises error."""
        mock_runtime_config.docker_server = True
        mock_runtime_config.local_server = True
        with patch.dict(
            "workflows.validate_setup.MODEL_SPECS",
            {mock_model_spec.model_id: mock_model_spec},
        ):
            with pytest.raises(
                AssertionError, match="Cannot run --docker-server and --local-server"
            ):
                validate_runtime_args(mock_model_spec, mock_runtime_config)

    def test_external_runtime_model_spec_skips_catalog_membership(
        self, mock_model_spec, mock_runtime_config
    ):
        """A supplied runtime spec is the source of truth for model/device support."""
        mock_model_spec.model_id = "id_autoport_Mistral-7B-Instruct-v0.3_n150"
        mock_runtime_config.workflow = "agentic"
        mock_runtime_config.runtime_model_spec_json = "/tmp/custom-runtime-spec.json"

        with patch.dict("workflows.validate_setup.MODEL_SPECS", {}):
            validate_runtime_args(mock_model_spec, mock_runtime_config)

    def test_kernel_cache_dir_rejected_for_multihost_device(
        self, mock_model_spec, mock_runtime_config
    ):
        """The multi-host launch path does not mount the kernel cache."""
        mock_runtime_config.workflow = "server"
        mock_runtime_config.docker_server = True
        mock_runtime_config.kernel_cache_dir = "/tmp/kernel_cache"
        with patch.dict(
            "workflows.validate_setup.MODEL_SPECS",
            {mock_model_spec.model_id: mock_model_spec},
        ):
            validate_runtime_args(mock_model_spec, mock_runtime_config)

            mock_runtime_config.device = "dual_galaxy"
            with pytest.raises(ValueError, match="--kernel-cache-dir is not supported"):
                validate_runtime_args(mock_model_spec, mock_runtime_config)

    def test_host_volume_with_host_hf_cache_rejected_for_multihost_device(
        self, mock_model_spec, mock_runtime_config
    ):
        """The multi-host launch path gives the cache to the controller only."""
        mock_runtime_config.workflow = "server"
        mock_runtime_config.docker_server = True
        mock_runtime_config.host_volume = "/tmp/volume"
        mock_runtime_config.host_hf_cache = "/tmp/hf_home"
        with patch.dict(
            "workflows.validate_setup.MODEL_SPECS",
            {mock_model_spec.model_id: mock_model_spec},
        ):
            validate_runtime_args(mock_model_spec, mock_runtime_config)

            mock_runtime_config.device = "dual_galaxy"
            with pytest.raises(
                ValueError, match="--host-volume with --host-hf-cache is not supported"
            ):
                validate_runtime_args(mock_model_spec, mock_runtime_config)
            # Each of the two alone stays allowed there.
            mock_runtime_config.host_volume = None
            validate_runtime_args(mock_model_spec, mock_runtime_config)


class TestOverrideArgsIntegration:
    """Test override arguments integration with model_spec apply_runtime_args."""

    @pytest.mark.parametrize(
        "override_type,cli_arg_name,test_value",
        [
            ("tt_config", "override_tt_config", '{"data_parallel": 16}'),
            ("vllm_args", "vllm_override_args", '{"max_model_len": 4096}'),
        ],
    )
    def test_get_runtime_model_spec_selects_correct_spec(
        self, override_type, cli_arg_name, test_value
    ):
        """Test that get_runtime_model_spec selects the correct spec (caller applies overrides)."""
        mock_model_spec = MagicMock()
        mock_model_spec.model_id = "id_tt-transformers_Mistral-7B-Instruct-v0.3_n150"
        mock_model_spec.model_name = "Mistral-7B-Instruct-v0.3"
        mock_model_spec.hf_model_repo = "mistralai/Mistral-7B-Instruct-v0.3"
        mock_model_spec.device_type = DeviceTypes.N150
        mock_model_spec.inference_engine = "vLLM"
        mock_model_spec.impl.impl_name = "tt-transformers"
        mock_model_spec.device_model_spec.default_impl = True

        with patch.dict(
            "workflows.model_spec.MODEL_SPECS",
            {mock_model_spec.model_id: mock_model_spec},
        ):
            result, resolved_impl, resolved_engine = get_runtime_model_spec(
                model="Mistral-7B-Instruct-v0.3",
                device="n150",
                impl="tt-transformers",
            )

            assert result == mock_model_spec
            assert resolved_impl == "tt-transformers"
            assert resolved_engine == "vLLM"

    def _make_mock_model_spec(self):
        """Helper to create a mock model_spec for docker command tests."""
        mock_model_spec = MagicMock()
        mock_model_spec.model_id = "test-model-id"
        mock_model_spec.model_name = "Mistral-7B-Instruct-v0.3"
        mock_model_spec.hf_model_repo = "mistralai/Mistral-7B-Instruct-v0.3"
        mock_model_spec.device_type = "n150"
        mock_model_spec.docker_image = "test:image"
        mock_model_spec.impl.impl_name = "tt-transformers"
        mock_model_spec.impl.impl_id = "tt-transformers"
        mock_model_spec.hf_model_repo = "mistralai/Mistral-7B-Instruct-v0.3"
        mock_model_spec.subdevice_type = None
        mock_model_spec.inference_engine = "vLLM"
        mock_model_spec.device_model_spec.vllm_args = {}
        mock_model_spec.metadata = {}
        return mock_model_spec

    def _make_mock_runtime_config(self):
        return RuntimeConfig(
            model="Mistral-7B-Instruct-v0.3",
            workflow="server",
            device="n150",
            service_port="8000",
        )

    def test_generate_docker_run_command_mounts_runtime_spec_json(
        self, mock_setup_config
    ):
        """Test that generate_docker_run_command mounts the runtime spec JSON in dev mode."""
        mock_model_spec = self._make_mock_model_spec()
        mock_runtime_config = self._make_mock_runtime_config()
        mock_runtime_config.dev_mode = True

        with patch(
            "workflows.run_docker_server.get_repo_root_path", return_value=Path("/tmp")
        ), patch("workflows.run_docker_server.DeviceTypes"), patch(
            "workflows.run_docker_server.short_uuid", return_value="test123"
        ):
            json_fpath = Path("/tmp/test-model-spec.json")
            docker_command, container_name = generate_docker_run_command(
                mock_model_spec, mock_runtime_config, mock_setup_config, json_fpath
            )

            assert container_name == "tt-inference-server-test123"

            json_mount_found = False
            env_var_found = False

            for i, arg in enumerate(docker_command):
                if arg == "--mount" and i + 1 < len(docker_command):
                    mount_spec = docker_command[i + 1]
                    if (
                        "test-model-spec.json" in mount_spec
                        and "readonly" in mount_spec
                    ):
                        json_mount_found = True

                if arg == "-e" and i + 1 < len(docker_command):
                    env_setting = docker_command[i + 1]
                    if env_setting.startswith("RUNTIME_MODEL_SPEC_JSON_PATH="):
                        env_var_found = True
                        assert "test-model-spec.json" in env_setting

            assert json_mount_found, (
                f"JSON file mount not found in docker command: {docker_command}"
            )
            assert env_var_found, (
                f"RUNTIME_MODEL_SPEC_JSON_PATH not found in docker command: {docker_command}"
            )
            assert "TT_SUBMESH_ENGINE_HOST=0.0.0.0" not in docker_command

            # Submesh engines: each engine port is published on the host's loopback (vllm-router does not proxy
            # their /metrics), and the engines bind all of the container's interfaces.
            mock_model_spec.device_model_spec.vllm_args = {
                "data_parallel_size": 2,
                "data_parallel_external_lb": True,
            }
            docker_command, _ = generate_docker_run_command(
                mock_model_spec, mock_runtime_config, mock_setup_config, json_fpath
            )
            published = [
                docker_command[i + 1]
                for i, arg in enumerate(docker_command)
                if arg == "--publish"
            ]
            assert published == [
                "0.0.0.0:8000:8000",
                "127.0.0.1:8001:8001",
                "127.0.0.1:8002:8002",
            ]
            assert "TT_SUBMESH_ENGINE_HOST=0.0.0.0" in docker_command

    def test_default_mode_uses_docker_volume_and_user(self, mock_setup_config):
        """Test default mode emits type=volume mount and --user 1000."""
        mock_model_spec = self._make_mock_model_spec()
        mock_runtime_config = self._make_mock_runtime_config()

        with patch(
            "workflows.run_docker_server.get_repo_root_path", return_value=Path("/tmp")
        ), patch("workflows.run_docker_server.DeviceTypes"), patch(
            "workflows.run_docker_server.short_uuid", return_value="test123"
        ):
            json_fpath = Path("/tmp/test-model-spec.json")
            docker_command, _ = generate_docker_run_command(
                mock_model_spec, mock_runtime_config, mock_setup_config, json_fpath
            )

            assert "--volume" in docker_command, (
                "Default mode should use Docker named volume"
            )
            assert "--user" not in docker_command, (
                "Default image_user=1000 should not emit --user (Dockerfile default)"
            )
            # Should NOT have CACHE_ROOT env var (baked into Dockerfile)
            for i, arg in enumerate(docker_command):
                if arg == "-e" and i + 1 < len(docker_command):
                    assert not docker_command[i + 1].startswith("CACHE_ROOT="), (
                        "CACHE_ROOT should not be set as runtime env var"
                    )

    def test_host_volume_mode_uses_bind_mount(self):
        """Test --host-volume mode emits type=bind mount."""
        mock_model_spec = self._make_mock_model_spec()
        mock_runtime_config = self._make_mock_runtime_config()
        mock_config = MagicMock()
        mock_config.cache_root = Path("/tmp/cache")
        mock_config.container_model_spec_dir = Path(
            "/home/container_app_user/model_spec"
        )
        mock_config.container_tt_metal_cache_dir = Path("/container/cache")
        mock_config.container_model_weights_path = Path("/tmp/cache/weights/model")
        mock_config.container_model_weights_mount_dir = None
        mock_config.host_model_volume_root = Path("/host/volumes/cache")
        mock_config.host_model_weights_mount_dir = None
        mock_config.model_source = "huggingface"

        with patch(
            "workflows.run_docker_server.get_repo_root_path", return_value=Path("/tmp")
        ), patch("workflows.run_docker_server.DeviceTypes"), patch(
            "workflows.run_docker_server.short_uuid", return_value="test123"
        ):
            json_fpath = Path("/tmp/test-model-spec.json")
            docker_command, _ = generate_docker_run_command(
                mock_model_spec, mock_runtime_config, mock_config, json_fpath
            )

            cmd_str = " ".join(str(c) for c in docker_command)
            assert "type=bind,src=/host/volumes/cache" in cmd_str, (
                "Host volume mode should use bind mount"
            )

    def test_host_hf_cache_mode_mounts_weights_readonly(self):
        """Test --host-hf-cache mode emits separate readonly weights mount."""
        mock_model_spec = self._make_mock_model_spec()
        mock_runtime_config = self._make_mock_runtime_config()
        mock_config = MagicMock()
        mock_config.cache_root = Path("/tmp/cache")
        mock_config.container_model_spec_dir = Path(
            "/home/container_app_user/model_spec"
        )
        mock_config.container_tt_metal_cache_dir = Path("/container/cache")
        mock_config.container_model_weights_path = Path(
            "/container/readonly_weights_mount/model/snapshots/abc"
        )
        mock_config.container_model_weights_mount_dir = Path(
            "/container/readonly_weights_mount/model"
        )
        mock_config.host_model_volume_root = None
        mock_config.host_model_weights_mount_dir = Path(
            "/host/hf_cache/hub/models--meta-llama"
        )
        mock_config.model_source = "huggingface"

        with patch(
            "workflows.run_docker_server.get_repo_root_path", return_value=Path("/tmp")
        ), patch("workflows.run_docker_server.DeviceTypes"), patch(
            "workflows.run_docker_server.short_uuid", return_value="test123"
        ):
            json_fpath = Path("/tmp/test-model-spec.json")
            docker_command, _ = generate_docker_run_command(
                mock_model_spec, mock_runtime_config, mock_config, json_fpath
            )

            # Should have readonly weights mount
            weights_mount_found = False
            for i, arg in enumerate(docker_command):
                if arg == "--mount" and i + 1 < len(docker_command):
                    mount_spec = docker_command[i + 1]
                    if "models--meta-llama" in mount_spec and "readonly" in mount_spec:
                        weights_mount_found = True
            assert weights_mount_found, (
                "Host HF cache mode should mount weights readonly"
            )

    def test_default_mode_no_separate_weights_mount(self, mock_setup_config):
        """Test default mode (no --host-hf-cache) does NOT emit separate weights mount."""
        mock_model_spec = self._make_mock_model_spec()
        mock_runtime_config = self._make_mock_runtime_config()

        with patch(
            "workflows.run_docker_server.get_repo_root_path", return_value=Path("/tmp")
        ), patch("workflows.run_docker_server.DeviceTypes"), patch(
            "workflows.run_docker_server.short_uuid", return_value="test123"
        ):
            json_fpath = Path("/tmp/test-model-spec.json")
            docker_command, _ = generate_docker_run_command(
                mock_model_spec, mock_runtime_config, mock_setup_config, json_fpath
            )

            # Should NOT have readonly weights mount (host_model_weights_mount_dir is None)
            for i, arg in enumerate(docker_command):
                if arg == "--mount" and i + 1 < len(docker_command):
                    mount_spec = docker_command[i + 1]
                    assert "readonly_weights_mount" not in mount_spec, (
                        "Default mode should not have separate readonly weights mount"
                    )

    def test_dev_mode_does_not_duplicate_model_spec_mount(self, mock_setup_config):
        """Test dev mode mounts model_spec JSON exactly once."""
        mock_model_spec = self._make_mock_model_spec()
        mock_runtime_config = self._make_mock_runtime_config()
        mock_runtime_config.dev_mode = True

        with patch(
            "workflows.run_docker_server.get_repo_root_path", return_value=Path("/tmp")
        ), patch("workflows.run_docker_server.DeviceTypes"), patch(
            "workflows.run_docker_server.short_uuid", return_value="test123"
        ):
            json_fpath = Path("/tmp/test-model-spec.json")
            docker_command, _ = generate_docker_run_command(
                mock_model_spec, mock_runtime_config, mock_setup_config, json_fpath
            )

            json_mount_count = 0
            for i, arg in enumerate(docker_command):
                if arg == "--mount" and i + 1 < len(docker_command):
                    mount_spec = docker_command[i + 1]
                    if (
                        "test-model-spec.json" in mount_spec
                        and "readonly" in mount_spec
                    ):
                        json_mount_count += 1

            assert json_mount_count == 1, (
                "Dev mode should not duplicate model spec JSON mount"
            )

    def test_no_runtime_spec_mount_without_json_fpath(self, mock_setup_config):
        """Test that no runtime spec mount or env var is emitted when json_fpath is None."""
        mock_model_spec = self._make_mock_model_spec()
        mock_runtime_config = self._make_mock_runtime_config()

        with patch(
            "workflows.run_docker_server.get_repo_root_path", return_value=Path("/tmp")
        ), patch("workflows.run_docker_server.DeviceTypes"), patch(
            "workflows.run_docker_server.short_uuid", return_value="test123"
        ):
            docker_command, _ = generate_docker_run_command(
                mock_model_spec, mock_runtime_config, mock_setup_config
            )

            for i, arg in enumerate(docker_command):
                if arg == "--mount" and i + 1 < len(docker_command):
                    mount_spec = docker_command[i + 1]
                    assert (
                        "model_specs" not in mount_spec
                        or "default_model_spec" in mount_spec
                    ), "No runtime spec mount should be present without json_fpath"
                if arg == "-e" and i + 1 < len(docker_command):
                    env_setting = docker_command[i + 1]
                    assert not env_setting.startswith(
                        "RUNTIME_MODEL_SPEC_JSON_PATH="
                    ), (
                        "RUNTIME_MODEL_SPEC_JSON_PATH should not be set without json_fpath"
                    )

    def test_generate_docker_run_command_without_setup_config(self):
        """Test that generate_docker_run_command works without setup_config for --print-docker-cmd."""
        mock_model_spec = self._make_mock_model_spec()
        mock_runtime_config = self._make_mock_runtime_config()

        with patch(
            "workflows.run_docker_server.get_repo_root_path", return_value=Path("/tmp")
        ), patch("workflows.run_docker_server.DeviceTypes"), patch(
            "workflows.run_docker_server.short_uuid", return_value="test123"
        ):
            docker_command, container_name = generate_docker_run_command(
                mock_model_spec, mock_runtime_config
            )

            assert container_name == "tt-inference-server-test123"
            # Command should contain base elements
            assert "docker" in docker_command
            assert "run" in docker_command
            assert "--rm" in docker_command
            assert "test:image" in docker_command
            assert "--ipc" in docker_command
            assert "--tt-device" in docker_command
            tt_device_index = docker_command.index("--tt-device")
            assert docker_command[tt_device_index + 1] == "n150"
            # Should NOT contain setup_config-dependent mounts or env vars
            for i, arg in enumerate(docker_command):
                if arg == "-e" and i + 1 < len(docker_command):
                    env_setting = docker_command[i + 1]
                    assert not env_setting.startswith("CACHE_ROOT=")
                    assert not env_setting.startswith("TT_MODEL_SPEC_JSON_PATH=")
                    assert not env_setting.startswith("RUNTIME_MODEL_SPEC_JSON_PATH=")

    def test_kernel_cache_dir_mounts_host_dir_as_tt_metal_cache(
        self, mock_setup_config
    ):
        """--kernel-cache-dir adds a read-write bind mount and TT_METAL_CACHE; without it neither appears."""
        mock_model_spec = self._make_mock_model_spec()
        mock_runtime_config = self._make_mock_runtime_config()
        container_dir = "/home/container_app_user/tt_metal_kernel_cache"
        mount = f"type=bind,src=/host/kernel_cache,dst={container_dir}"
        env_setting = f"TT_METAL_CACHE={container_dir}"

        with patch(
            "workflows.run_docker_server.get_repo_root_path", return_value=Path("/tmp")
        ), patch("workflows.run_docker_server.DeviceTypes"), patch(
            "workflows.run_docker_server.short_uuid", return_value="test123"
        ):
            default_command, _ = generate_docker_run_command(
                mock_model_spec, mock_runtime_config, mock_setup_config
            )
            mock_runtime_config.kernel_cache_dir = "/host/kernel_cache"
            docker_command, _ = generate_docker_run_command(
                mock_model_spec, mock_runtime_config, mock_setup_config
            )

        assert not any(
            container_dir in arg or arg.startswith("TT_METAL_CACHE=")
            for arg in default_command
        )
        image_index = docker_command.index("test:image")
        mount_index = docker_command.index(mount)
        env_index = docker_command.index(env_setting)
        assert docker_command[mount_index - 1] == "--mount"
        assert docker_command[env_index - 1] == "-e"
        assert mount_index < image_index and env_index < image_index
        printed_command = format_docker_command(docker_command)
        assert f"--mount {mount}" in printed_command
        assert f"-e {env_setting}" in printed_command


class TestMediaServerDockerEnvVars:
    def test_single_runner_sdxl_uses_cpp_server(self):
        model_spec, _, _ = get_runtime_model_spec(
            model="stable-diffusion-xl-base-1.0",
            device="n150",
        )

        env_vars = get_media_server_docker_env_vars(model_spec)

        assert env_vars["SERVER_MODE"] == "cpp"
        assert env_vars["MODEL_SERVICE"] == "image"
        assert env_vars["MODEL_RUNNER_TYPE"] == "tt_sdxl_generate"
        assert env_vars["DEVICE_IDS"] == "(0)"

    @pytest.mark.parametrize("device", ["galaxy"])
    def test_multi_runner_sdxl_uses_cpp_server(self, device):
        model_spec, _, _ = get_runtime_model_spec(
            model="stable-diffusion-xl-base-1.0",
            device=device,
        )

        env_vars = get_media_server_docker_env_vars(model_spec)

        assert env_vars["SERVER_MODE"] == "cpp"
        assert env_vars["MODEL_SERVICE"] == "image"
        assert env_vars["MODEL_RUNNER_TYPE"] == "tt_sdxl_generate"
        assert env_vars["DEVICE_IDS"].replace(" ", "").count("(") > 1

    @pytest.mark.parametrize(
        "model",
        [
            "Qwen3-TTS-12Hz-1.7B-Base",
            "Qwen3-TTS-12Hz-1.7B-CustomVoice",
            "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            "Qwen3-TTS-12Hz-0.6B-Base",
            "Qwen3-TTS-12Hz-0.6B-CustomVoice",
        ],
    )
    @pytest.mark.parametrize("device", ["N150", "P150"])
    def test_qwen3_tts_uses_cpp_server(self, model, device):
        # Qwen3-TTS is in the dev catalog only.
        from workflows.model_spec import _MODEL_SPECS_DIR, load_templates_from_yaml

        (model_spec,) = [
            spec
            for template in load_templates_from_yaml(
                _MODEL_SPECS_DIR / "dev" / "audio_tts.yaml", env="dev"
            )
            for spec in template.expand_to_specs()
            if spec.model_name == model and spec.device_type.name == device
        ]

        env_vars = get_media_server_docker_env_vars(model_spec)

        assert env_vars["SERVER_MODE"] == "cpp"
        assert env_vars["MODEL_SERVICE"] == "tts"
        assert env_vars["MODEL_RUNNER_TYPE"] == "tt_qwen3_tts"
        # The release (Base vs CustomVoice) is derived from the checkpoint id.
        assert env_vars["HF_MODEL"] == f"Qwen/{model}"
        assert env_vars["DEVICE_IDS"] == "(0)"
        # Reproducible audio for the evals, and small /dev/shm queues.
        assert env_vars["TTS_QWEN3_SEED"] == "0"
        assert int(env_vars["TTS_TASK_QUEUE_CAPACITY"]) <= 64
        assert int(env_vars["TTS_AUDIO_QUEUE_CAPACITY"]) <= 64
        # The C++ parent throws on a non-LLM MODEL value.
        assert "MODEL" not in env_vars

    @staticmethod
    def _dev_video_spec(model_name, device_name):
        from workflows.model_spec import _MODEL_SPECS_DIR, load_templates_from_yaml

        (model_spec,) = [
            spec
            for template in load_templates_from_yaml(
                _MODEL_SPECS_DIR / "dev" / "video.yaml", env="dev"
            )
            for spec in template.expand_to_specs()
            if spec.model_name == model_name and spec.device_type.name == device_name
        ]
        return model_spec

    @pytest.mark.parametrize(
        "model_name,runner",
        [
            ("Wan2.2-T2V-A14B-Diffusers", "tt-wan2.2"),
            ("Wan2.2-I2V-A14B-Diffusers", "tt-wan2.2-i2v"),
            ("Wan2.2-I2V-AniSora-V3.2", "tt-wan2.2-i2v-anisora"),
            ("Wan2.2-I2V-Distill-LightX2V", "tt-wan2.2-i2v-distill"),
            ("Wan2.2-I2V-LoRA", "tt-wan2.2-i2v-lora"),
            ("Wan2.2-I2V-Lightning", "tt-wan2.2-i2v-lightning"),
        ],
    )
    def test_wan_i2v_variants_use_cpp_server(self, model_name, runner):
        model_spec = self._dev_video_spec(model_name, "BLACKHOLE_GALAXY")

        env_vars = get_media_server_docker_env_vars(model_spec)

        assert env_vars["SERVER_MODE"] == "cpp"
        assert env_vars["MODEL_SERVICE"] == "video"
        assert env_vars["MODEL_RUNNER"] == runner
        assert env_vars["DEVICE"] == "bh-galaxy"
        assert env_vars["DEVICE_IDS"] == "(" + ",".join(str(i) for i in range(32)) + ")"
        assert env_vars["TT_DIT_CACHE_DIR"].startswith(env_vars["CACHE_ROOT"])
        # The C++ parent throws on the Python server's model name.
        assert "MODEL" not in env_vars

    def test_ltx_uses_cpp_server(self):
        # LTX-2.3 is in the dev catalog only.
        model_spec = self._dev_video_spec("LTX-2.3-distilled", "BLACKHOLE_GALAXY")

        env_vars = get_media_server_docker_env_vars(model_spec)

        assert env_vars["SERVER_MODE"] == "cpp"
        assert env_vars["MODEL_SERVICE"] == "video"
        assert env_vars["MODEL_RUNNER"] == "tt-ltx-2.3-distilled"
        assert env_vars["DEVICE"] == "bh-galaxy"
        assert env_vars["DEVICE_IDS"] == "(" + ",".join(str(i) for i in range(32)) + ")"
        assert env_vars["TT_DIT_CACHE_DIR"].startswith(env_vars["CACHE_ROOT"])
        # The C++ parent throws on the Python server's model name.
        assert "MODEL" not in env_vars

    @pytest.mark.parametrize("device", ["t3k", "galaxy", "p150x8"])
    def test_mochi_stays_on_python_server_off_blackhole_galaxy(self, device):
        model_spec, _, _ = get_runtime_model_spec(
            model="mochi-1-preview",
            device=device,
        )

        env_vars = get_media_server_docker_env_vars(model_spec)

        assert env_vars.get("SERVER_MODE") != "cpp"
        assert _docker_ulimit_args(model_spec) == []

    def test_mochi_on_a_blackhole_galaxy_uses_cpp_server(self):
        model_spec = self._dev_video_spec("mochi-1-preview", "BLACKHOLE_GALAXY")

        env_vars = get_media_server_docker_env_vars(model_spec)

        assert env_vars["SERVER_MODE"] == "cpp"
        assert env_vars["MODEL_SERVICE"] == "video"
        assert env_vars["MODEL_RUNNER"] == "tt-mochi-1"
        assert env_vars["DEVICE"] == "bh-galaxy"
        assert env_vars["DEVICE_IDS"] == "(" + ",".join(str(i) for i in range(32)) + ")"
        # The C++ parent throws on the Python server's model name.
        assert "MODEL" not in env_vars

    def test_mochi_container_gets_no_weight_cache_from_its_spec(self):
        # Mochi-1 makes noise when its weights come from the tt_dit cache, and its
        # spec names one for the Python server.
        model_spec = self._dev_video_spec("mochi-1-preview", "BLACKHOLE_GALAXY")
        assert "TT_DIT_CACHE_DIR" in model_spec.env_vars
        runtime_config = RuntimeConfig(
            model="mochi-1-preview",
            workflow="server",
            device="blackhole_galaxy",
            docker_server=True,
        )

        with patch(
            "workflows.run_docker_server.get_repo_root_path", return_value=Path("/tmp")
        ), patch("workflows.run_docker_server.short_uuid", return_value="test123"):
            docker_command, _ = generate_docker_run_command(model_spec, runtime_config)

        env_settings = [
            docker_command[i + 1]
            for i, arg in enumerate(docker_command[:-1])
            if arg == "-e"
        ]
        assert "SERVER_MODE=cpp" in env_settings
        assert not any(e.startswith("TT_DIT_CACHE_DIR=") for e in env_settings)

    def test_cpp_video_server_gets_a_high_open_file_limit(self):
        model_spec = self._dev_video_spec("LTX-2.3-distilled", "BLACKHOLE_GALAXY")

        assert _docker_ulimit_args(model_spec) == ["--ulimit", "nofile=1048576:1048576"]

    def test_lora_spec_downloads_a_public_adapter(self, monkeypatch):
        for name in ("LORA_HIGH_PATH", "LORA_LOW_PATH"):
            monkeypatch.delenv(name, raising=False)
        model_spec = self._dev_video_spec("Wan2.2-I2V-LoRA", "BLACKHOLE_GALAXY")

        env_vars = get_media_server_docker_env_vars(model_spec)

        assert env_vars["LORA_DOWNLOAD_REPO"] == "lightx2v/Wan2.2-Lightning"
        assert env_vars["LORA_DOWNLOAD_HIGH"].endswith("high_noise_model.safetensors")
        assert env_vars["LORA_DOWNLOAD_LOW"].endswith("low_noise_model.safetensors")

    @pytest.mark.parametrize(
        "model, spec_device, device, cached",
        [
            ("Wan2.2-T2V-A14B-Diffusers", "QUAD_GALAXY", "quad_galaxy", True),
            ("mochi-1-preview", "BLACKHOLE_GALAXY", "blackhole_galaxy", False),
        ],
    )
    def test_host_tt_dit_cache_replaces_the_volume_cache(
        self, tmp_path, monkeypatch, model, spec_device, device, cached
    ):
        from workflows.run_docker_server import HOST_TT_DIT_CACHE_CONTAINER_DIR

        monkeypatch.setenv("HOST_TT_DIT_CACHE_DIR", str(tmp_path))
        model_spec = self._dev_video_spec(model, spec_device)
        runtime_config = RuntimeConfig(
            model=model, workflow="server", device=device, docker_server=True
        )

        with patch(
            "workflows.run_docker_server.get_repo_root_path", return_value=Path("/tmp")
        ), patch("workflows.run_docker_server.short_uuid", return_value="test123"):
            docker_command, _ = generate_docker_run_command(model_spec, runtime_config)

        mount = (
            f"type=bind,src={tmp_path.resolve()},dst={HOST_TT_DIT_CACHE_CONTAINER_DIR}"
        )
        cache_env = f"TT_DIT_CACHE_DIR={HOST_TT_DIT_CACHE_CONTAINER_DIR}"
        # Mochi converts its weights on every start, so it gets neither.
        assert (mount in docker_command) is cached
        assert (cache_env in docker_command) is cached

    @pytest.mark.parametrize(
        "model, runner",
        [
            ("Wan2.2-T2V-A14B-Diffusers", "tt-wan2.2"),
            ("Wan2.2-I2V-A14B-Diffusers", "tt-wan2.2-i2v"),
            ("Wan2.2-I2V-AniSora-V3.2", "tt-wan2.2-i2v-anisora"),
            ("Wan2.2-I2V-Distill-LightX2V", "tt-wan2.2-i2v-distill"),
            ("Wan2.2-I2V-LoRA", "tt-wan2.2-i2v-lora"),
            ("Wan2.2-I2V-Lightning", "tt-wan2.2-i2v-lightning"),
        ],
    )
    def test_dit_video_on_the_quad_uses_cpp_server(self, model, runner):
        model_spec = self._dev_video_spec(model, "QUAD_GALAXY")

        env_vars = get_media_server_docker_env_vars(model_spec)

        assert env_vars["SERVER_MODE"] == "cpp"
        assert env_vars["MODEL_RUNNER"] == runner
        assert env_vars["DEVICE"] == "galaxy_quad"
        assert env_vars["DEVICE_IDS"] == "(" + ",".join(str(i) for i in range(32)) + ")"

    @pytest.mark.parametrize(
        "missing",
        [
            ("LORA_DOWNLOAD_REPO", "LORA_DOWNLOAD_HIGH", "LORA_DOWNLOAD_LOW"),
            ("LORA_DOWNLOAD_HIGH", "LORA_DOWNLOAD_LOW"),
            ("LORA_DOWNLOAD_REPO",),
            ("LORA_DOWNLOAD_HIGH",),
            ("LORA_DOWNLOAD_LOW",),
        ],
    )
    def test_lora_without_an_adapter_source_fails_before_the_container_starts(
        self, monkeypatch, missing
    ):
        for name in ("LORA_HIGH_PATH", "LORA_LOW_PATH", *missing):
            monkeypatch.delenv(name, raising=False)
        model_spec = self._dev_video_spec("Wan2.2-I2V-LoRA", "BLACKHOLE_GALAXY")
        for name in missing:
            monkeypatch.delitem(model_spec.env_vars, name)

        with pytest.raises(
            ValueError, match="LORA_HIGH_PATH or LORA_LOW_PATH or LORA_DOWNLOAD_REPO"
        ):
            get_media_server_docker_env_vars(model_spec)

    def test_weight_switches_reach_the_container(self, monkeypatch):
        monkeypatch.delenv("LORA_HIGH_PATH", raising=False)
        monkeypatch.setenv("LORA_LOW_PATH", "/cache_root/lora/low.safetensors")
        monkeypatch.setenv("LIGHTX2V_LOCAL_DIR", "/cache_root/lightx2v")
        model_spec = self._dev_video_spec("Wan2.2-I2V-LoRA", "BLACKHOLE_GALAXY")

        env_vars = get_media_server_docker_env_vars(model_spec)

        assert env_vars["LORA_LOW_PATH"] == "/cache_root/lora/low.safetensors"
        assert env_vars["LIGHTX2V_LOCAL_DIR"] == "/cache_root/lightx2v"
        assert "LORA_HIGH_PATH" not in env_vars

    def test_variants_with_a_default_weight_source_start_without_switches(
        self, monkeypatch
    ):
        for name in ("LORA_HIGH_PATH", "LORA_LOW_PATH", "LIGHTX2V_LOCAL_DIR"):
            monkeypatch.delenv(name, raising=False)
        model_spec = self._dev_video_spec("Wan2.2-I2V-Lightning", "BLACKHOLE_GALAXY")

        env_vars = get_media_server_docker_env_vars(model_spec)

        assert env_vars["MODEL_RUNNER"] == "tt-wan2.2-i2v-lightning"
        assert "LORA_HIGH_PATH" not in env_vars

    @pytest.mark.parametrize(
        "model, runner",
        [
            ("MiniMax-H3-FL2VA", "tt-minimax-h3-fl2va"),
            ("MiniMax-H3-Ref2VA", "tt-minimax-h3-ref2va"),
            ("MiniMax-H3-FL2VA-LightX2V", "tt-minimax-h3-fl2va-lightx2v"),
            ("MiniMax-H3-Ref2VA-LightX2V", "tt-minimax-h3-ref2va-lightx2v"),
        ],
    )
    def test_minimax_h3_uses_cpp_server(self, model, runner):
        model_spec = self._dev_video_spec(model, "BLACKHOLE_GALAXY")

        env_vars = get_media_server_docker_env_vars(model_spec)

        assert env_vars["SERVER_MODE"] == "cpp"
        assert env_vars["MODEL_RUNNER"] == runner
        assert env_vars["DEVICE"] == "bh-galaxy"

    def test_non_cpp_media_persists_hf_cache_on_cache_root(self):
        """Whisper (uvicorn media server) must place HF_HOME on the cache_root
        volume so weights survive container restarts."""
        model_spec, _, _ = get_runtime_model_spec(
            model="whisper-large-v3",
            device="n150",
        )

        env_vars = get_media_server_docker_env_vars(model_spec)

        assert env_vars.get("SERVER_MODE") != "cpp"
        assert env_vars["HF_HOME"] == "/home/container_app_user/cache_root/huggingface"

    @pytest.mark.parametrize("dev_mode", [True, False])
    def test_only_dev_mode_fetches_media_urls_from_public_hosts(self, dev_mode):
        runtime_config = RuntimeConfig(
            model="Wan2.2-I2V-A14B-Diffusers",
            workflow="spec_tests",
            device="blackhole_galaxy",
            dev_mode=dev_mode,
        )

        env_vars = get_dev_mode_media_server_env_vars(runtime_config)

        if dev_mode:
            assert env_vars == {"MEDIA_URL_ALLOW_PUBLIC_HOSTS": "true"}
        else:
            assert env_vars == {}

    @pytest.mark.parametrize("dev_mode", [True, False])
    def test_cpp_dev_mode_fetches_media_urls_from_invalid_names_only(self, dev_mode):
        model_spec, _, _ = get_runtime_model_spec(
            model="stable-diffusion-xl-base-1.0",
            device="n150",
        )
        runtime_config = RuntimeConfig(
            model="stable-diffusion-xl-base-1.0",
            workflow="spec_tests",
            device="n150",
            dev_mode=dev_mode,
        )

        env_vars = get_dev_mode_media_server_env_vars(runtime_config, model_spec)

        if dev_mode:
            assert env_vars == {"MEDIA_URL_ALLOWED_DOMAINS": "*.invalid"}
        else:
            assert env_vars == {}


class TestSecretsHandling:
    """Tests for secrets handling functionality."""

    @pytest.mark.parametrize(
        "workflow,docker_server,interactive,no_auth,jwt_required,hf_required",
        [
            ("benchmarks", False, False, False, False, False),  # Client-side
            ("evals", False, False, False, False, False),  # Client-side
            ("server", True, False, False, True, True),  # Server with docker
            ("server", False, False, False, False, True),  # Server without docker
            ("server", True, True, False, False, False),  # Interactive mode
            ("server", True, False, True, False, True),  # Server with docker + no-auth
            ("release", False, False, False, False, True),  # Non-client workflow
            ("agentic", False, False, False, False, True),  # Non-client workflow
        ],
    )
    def test_secrets_requirements(
        self,
        mock_runtime_config,
        workflow,
        docker_server,
        interactive,
        no_auth,
        jwt_required,
        hf_required,
    ):
        """Test secret requirements for different configurations."""
        mock_runtime_config.workflow = workflow
        mock_runtime_config.docker_server = docker_server
        mock_runtime_config.interactive = interactive
        mock_runtime_config.no_auth = no_auth

        env_vars = {}
        if jwt_required:
            env_vars["JWT_SECRET"] = "test-jwt"
        if hf_required:
            env_vars["HF_TOKEN"] = "test-hf"

        with patch("run.load_dotenv", return_value=True):
            with patch.dict(os.environ, env_vars, clear=True):
                if jwt_required or hf_required:
                    if not env_vars:
                        with pytest.raises(
                            AssertionError, match="is not set in .env file"
                        ):
                            handle_secrets(mock_runtime_config)
                    else:
                        handle_secrets(mock_runtime_config)
                else:
                    handle_secrets(mock_runtime_config)

    @patch("run.load_dotenv")
    @patch("run.write_dotenv")
    @patch("getpass.getpass")
    def test_secrets_prompting(
        self, mock_getpass, mock_write_dotenv, mock_load_dotenv, mock_runtime_config
    ):
        """On a real controlling terminal, missing required secrets are
        prompted for. HF_TOKEN is never prompted here — check_hf_access is the
        authority on HF access."""
        mock_runtime_config.workflow = "server"
        mock_runtime_config.docker_server = True
        mock_runtime_config.interactive = False

        mock_load_dotenv.side_effect = [False, True]
        mock_getpass.side_effect = ["test-jwt"]

        with patch.dict(os.environ, {}, clear=True):
            with patch("run.can_prompt_interactively", return_value=True):
                handle_secrets(mock_runtime_config)

        assert mock_getpass.call_count == 1
        assert mock_getpass.call_args[0][0] == "Enter your JWT_SECRET: "
        mock_write_dotenv.assert_called_once_with({"JWT_SECRET": "test-jwt"})

    @patch("run.load_dotenv")
    @patch("run.write_dotenv")
    @patch("getpass.getpass")
    def test_hf_token_never_prompted(
        self, mock_getpass, mock_write_dotenv, mock_load_dotenv, mock_runtime_config
    ):
        """A missing HF_TOKEN must never prompt, even interactively: public
        models deploy anonymously and setup_host prompts (at most) once."""
        mock_runtime_config.workflow = "server"
        mock_runtime_config.docker_server = True
        mock_runtime_config.interactive = False

        mock_load_dotenv.side_effect = [False, True]

        with patch.dict(os.environ, {"JWT_SECRET": "test-jwt"}, clear=True):
            with patch("run.can_prompt_interactively", return_value=True):
                handle_secrets(mock_runtime_config)

        mock_getpass.assert_not_called()
        mock_write_dotenv.assert_called_once_with({"JWT_SECRET": "test-jwt"})

    @patch("getpass.getpass")
    def test_available_hf_token_written_to_new_dotenv(
        self, mock_getpass, mock_runtime_config, tmp_path
    ):
        """HF_TOKEN is optional, but an exported token must land in a newly
        created .env: the container reads secrets only via --env-file .env."""
        from workflows.utils import load_dotenv, write_dotenv

        mock_runtime_config.workflow = "server"
        mock_runtime_config.docker_server = True
        mock_runtime_config.interactive = False
        dotenv = tmp_path / ".env"

        env = {"JWT_SECRET": "test-jwt", "HF_TOKEN": "hf_exported"}
        with patch("run.load_dotenv", lambda: load_dotenv(dotenv)), patch(
            "run.write_dotenv", lambda env_vars: write_dotenv(env_vars, dotenv)
        ), patch.dict(os.environ, env, clear=True):
            handle_secrets(mock_runtime_config)

        mock_getpass.assert_not_called()
        assert dotenv.read_text().splitlines() == [
            "JWT_SECRET=test-jwt",
            "HF_TOKEN=hf_exported",
        ]

    @patch("run.load_dotenv")
    @patch("run.write_dotenv")
    @patch("getpass.getpass")
    def test_headless_missing_secret_fails_cleanly(
        self, mock_getpass, mock_write_dotenv, mock_load_dotenv, mock_runtime_config
    ):
        """With no controlling terminal, a missing required secret must raise
        an actionable error instead of blocking on getpass()."""
        mock_runtime_config.workflow = "server"
        mock_runtime_config.docker_server = True
        mock_runtime_config.interactive = False

        mock_load_dotenv.return_value = False

        with patch.dict(os.environ, {}, clear=True):
            with patch("run.can_prompt_interactively", return_value=False):
                with pytest.raises(RuntimeError, match="JWT_SECRET"):
                    handle_secrets(mock_runtime_config)

        mock_getpass.assert_not_called()
        mock_write_dotenv.assert_not_called()

    @patch("run.logger")
    def test_hf_token_optional_with_dotenv_loaded(
        self, mock_logger, mock_runtime_config
    ):
        """A .env without HF_TOKEN must not fail a headless run — it proceeds
        with a warning about anonymous access."""
        mock_runtime_config.workflow = "server"
        mock_runtime_config.docker_server = True
        mock_runtime_config.interactive = False

        with patch("run.load_dotenv", return_value=True):
            with patch.dict(os.environ, {"JWT_SECRET": "test-jwt"}, clear=True):
                handle_secrets(mock_runtime_config)

        warnings = [str(c.args[0]) for c in mock_logger.warning.call_args_list]
        assert any("HF_TOKEN is not set" in w for w in warnings)


class TestUtilityFunctions:
    """Tests for utility functions."""

    @patch("subprocess.check_output")
    def test_get_commit_sha(self, mock_check_output):
        """Test git commit SHA retrieval."""
        mock_check_output.return_value = b"abc123def456\n"
        result = get_current_commit_sha()
        assert result == "abc123def456"

        # Test error handling
        mock_check_output.side_effect = subprocess.CalledProcessError(1, "git")
        with pytest.raises(subprocess.CalledProcessError):
            get_current_commit_sha()

    @patch("workflows.validate_setup.ensure_readwriteable_dir")
    @patch("workflows.validate_setup.get_default_workflow_root_log_dir")
    def test_validate_local_setup(
        self,
        mock_get_log_dir,
        mock_ensure_dir,
        mock_model_spec,
        mock_runtime_config,
    ):
        """Test local setup validation."""
        mock_log_dir = Path("/tmp/test_logs")
        mock_get_log_dir.return_value = mock_log_dir

        # Create a temporary directory for the model spec JSON
        with patch.dict(
            "workflows.validate_setup.MODEL_SPECS",
            {mock_model_spec.model_id: mock_model_spec},
        ), tempfile.TemporaryDirectory() as tempdir:
            # dump the ModelSpec to a tempdir
            model_spec_path = mock_model_spec.to_json(run_id="temp", output_dir=tempdir)
            validate_local_setup(mock_model_spec, mock_runtime_config, model_spec_path)

        mock_get_log_dir.assert_called_once()
        mock_ensure_dir.assert_called_once_with(mock_log_dir)


@pytest.mark.parametrize("local_server", [False, True])
@pytest.mark.parametrize("selection", ["selected", "absent", "native", "rejected"])
def test_main_forwards_validated_package_weight_source(
    monkeypatch, tmp_path, local_server, selection
):
    """Exercise main's real host-setup call; stop before launching a server."""
    import run as entrypoint

    args = argparse.Namespace(requirements_doc=None)
    runtime = MagicMock(
        docker_server=not local_server,
        local_server=local_server,
        host_volume=str(tmp_path / "storage"),
        host_hf_cache=None,
        host_weights_dir=None,
        image_user="1000",
        workflow="server",
        interactive=True,
    )
    model = MagicMock(model_id="test-model")
    model.impl.impl_id = "tt_transformers" if selection == "native" else "quetzal"
    monkeypatch.setattr(entrypoint, "parse_arguments", lambda: args)
    monkeypatch.setattr(entrypoint, "resolve_runtime", lambda _: (runtime, model))
    for name in (
        "handle_maintenance_args",
        "export_model_specs_json",
        "bootstrap_uv",
        "handle_secrets",
        "setup_run_logger",
        "ensure_readwriteable_dir",
    ):
        monkeypatch.setattr(entrypoint, name, MagicMock())
    monkeypatch.setattr(entrypoint, "get_current_commit_sha", lambda: "a" * 40)
    monkeypatch.setattr(
        entrypoint, "get_default_workflow_root_log_dir", lambda: tmp_path
    )
    monkeypatch.setattr(entrypoint, "format_cli_args_summary", lambda _: "test")
    validation = MagicMock()
    monkeypatch.setattr(entrypoint, "validate_setup", validation)

    selected_mount = object() if selection == "selected" else None

    def resolve(spec, config):
        validation.assert_called_once()
        assert spec is model and config is runtime
        if selection == "rejected":
            raise ValueError("package selection rejected")
        return selected_mount

    resolver = MagicMock(side_effect=resolve)
    monkeypatch.setattr(entrypoint, "resolve_quetzal_package_mount", resolver)

    class SetupReached(Exception):
        pass

    setup = MagicMock(side_effect=SetupReached)
    monkeypatch.setattr(entrypoint, "setup_host", setup)
    if selection == "rejected":
        with pytest.raises(ValueError, match="package selection rejected"):
            entrypoint.main()
        setup.assert_not_called()
    else:
        with pytest.raises(SetupReached):
            entrypoint.main()
        setup.assert_called_once()
        kwargs = setup.call_args.kwargs
        assert kwargs["package_provides_weights"] is (selection == "selected")
        assert kwargs["model_spec"] is model
        assert kwargs["host_volume"] == runtime.host_volume
        assert kwargs["host_weights_dir"] is None
        assert kwargs["local_server"] is local_server
        assert kwargs["interactive"] is True
        assert kwargs["image_user"] == (None if local_server else "1000")
    resolver.assert_called_once_with(model, runtime)


if __name__ == "__main__":
    pytest.main([__file__])
