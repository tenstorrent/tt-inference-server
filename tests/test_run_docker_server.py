# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from workflows.model_spec import DeviceModelSpec, load_templates_from_yaml
from workflows.run_docker_server import (
    docker_stop_command,
    generate_docker_run_command,
    run_docker_command,
)
from workflows.runtime_config import RuntimeConfig
from workflows.utils import get_repo_root_path
from workflows.workflow_types import DeviceTypes


def test_run_docker_command_retains_foreground_process(monkeypatch, tmp_path):
    process = SimpleNamespace(poll=lambda: None)
    callbacks = []
    monkeypatch.setattr(
        "workflows.run_docker_server.subprocess.Popen", lambda *args, **kwargs: process
    )
    monkeypatch.setattr(
        "workflows.run_docker_server.subprocess.check_output",
        lambda *args, **kwargs: "container-id\n",
    )
    monkeypatch.setattr("workflows.run_docker_server.atexit.register", callbacks.append)

    payload = run_docker_command(
        ["docker", "run", "image"],
        "container-name",
        SimpleNamespace(workflow="server", service_port="8000"),
        SimpleNamespace(docker_image="image"),
        tmp_path / "docker.log",
    )

    assert payload["process"] is process
    callbacks[0]()


def _hy4_preview_spec():
    """The Blackhole Galaxy entry of tencent/Hy4-preview: the one entry with a stop timeout."""
    template = next(
        t
        for t in load_templates_from_yaml(
            get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
        )
        if t.impl.impl_id == "hy4_preview"
    )
    (spec,) = template.expand_to_specs()
    return spec


def _teardown_stop_command(monkeypatch, tmp_path, model_spec):
    """What the teardown registered by run_docker_command runs to stop the container."""
    callbacks = []
    commands = []
    monkeypatch.setattr(
        "workflows.run_docker_server.subprocess.Popen",
        lambda *args, **kwargs: SimpleNamespace(poll=lambda: None),
    )
    monkeypatch.setattr(
        "workflows.run_docker_server.subprocess.check_output",
        lambda *args, **kwargs: "container-id\n",
    )
    monkeypatch.setattr(
        "workflows.run_docker_server.subprocess.run",
        lambda command, *args, **kwargs: commands.append(command),
    )
    monkeypatch.setattr("workflows.run_docker_server.clean_log_file", lambda path: None)
    monkeypatch.setattr("workflows.run_docker_server.atexit.register", callbacks.append)
    run_docker_command(
        ["docker", "run", "image"],
        "container-name",
        SimpleNamespace(workflow="benchmarks", service_port="8000"),
        model_spec,
        tmp_path / "docker.log",
    )
    callbacks[0]()
    (command,) = commands
    return command


def test_teardown_stops_a_container_with_dockers_default_timeout(monkeypatch, tmp_path):
    model_spec = SimpleNamespace(
        docker_image="image",
        device_model_spec=SimpleNamespace(docker_stop_timeout=None),
    )
    assert _teardown_stop_command(monkeypatch, tmp_path, model_spec) == [
        "docker",
        "stop",
        "container-name",
    ]
    assert docker_stop_command("c") == ["docker", "stop", "c"]
    assert docker_stop_command("c", SimpleNamespace()) == ["docker", "stop", "c"]


def test_teardown_gives_hy4_preview_its_stop_timeout(monkeypatch, tmp_path):
    """The engine closes the mesh itself on SIGTERM: docker must not SIGKILL it after
    10 s, nor before vLLM's own wait for its engine process is over."""
    spec = _hy4_preview_spec()
    stop_timeout = spec.device_model_spec.docker_stop_timeout
    assert stop_timeout == 960
    assert stop_timeout > int(spec.env_vars["VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"])
    assert _teardown_stop_command(monkeypatch, tmp_path, spec) == [
        "docker",
        "stop",
        "-t",
        "960",
        "container-name",
    ]


def _docker_run_command(model_spec, device):
    runtime_config = RuntimeConfig(
        model=model_spec.model_name,
        workflow="server",
        device=device,
        service_port="8000",
    )
    with patch("workflows.run_docker_server.short_uuid", return_value="test123"), patch(
        "workflows.run_docker_server.resolve_quetzal_package_mount"
    ) as quetzal:
        quetzal.return_value = None
        command, _ = generate_docker_run_command(model_spec, runtime_config)
    return command


def test_docker_run_carries_the_stop_timeout_only_for_an_entry_that_sets_one():
    spec = _hy4_preview_spec()
    command = _docker_run_command(spec, "blackhole_galaxy")
    assert command[command.index("--stop-timeout") + 1] == "960"

    other = next(
        other_spec
        for template in load_templates_from_yaml(
            get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
        )
        if template.impl.impl_id != "hy4_preview"
        for other_spec in template.expand_to_specs()
        if other_spec.device_type == DeviceTypes.BLACKHOLE_GALAXY
    )
    assert other.device_model_spec.docker_stop_timeout is None
    assert "--stop-timeout" not in _docker_run_command(other, "blackhole_galaxy")


@pytest.mark.parametrize("stop_timeout", [0, -5, "900", 900.0, True])
def test_docker_stop_timeout_must_be_a_positive_number_of_seconds(stop_timeout):
    with pytest.raises(ValueError, match="docker_stop_timeout"):
        DeviceModelSpec(
            device=DeviceTypes.BLACKHOLE_GALAXY,
            max_concurrency=1,
            max_context=1024,
            docker_stop_timeout=stop_timeout,
        )
