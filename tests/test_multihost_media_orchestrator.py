# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""The multi-host orchestrator's commands for a media server on the quad."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from workflows import multihost_orchestrator
from workflows.model_spec import InferenceEngine
from workflows.multihost_orchestrator import MultiHostOrchestrator

HOSTS = ["host-0", "host-1", "host-2", "host-3"]
IMAGE = "ghcr.io/example/tt-media-inference-server:tag"
# What generate_docker_run_command makes for one host: the image is last.
SINGLE_HOST_COMMAND = [
    "docker", "run", "--rm", "--name", "tt-inference-server-abc",
    "--env-file", "/repo/.env",
    "--ipc", "host",
    "--device", "/dev/tenstorrent:/dev/tenstorrent",
    "--publish", "127.0.0.1:8000:8000",
    "-e", "MODEL=Wan2.2-T2V-A14B-Diffusers",
    "-e", "DEVICE=quad_galaxy",
    IMAGE,
]  # fmt: skip


def _orchestrator(tmp_path, device="quad_galaxy", engine=InferenceEngine.MEDIA.value):
    orchestrator = MultiHostOrchestrator(
        hosts=HOSTS,
        mpi_interface="cnx1",
        shared_storage_root="/mnt/shared",
        config_pkl_dir="/mnt/shared/pkl",
        docker_image=IMAGE,
        runtime_config=SimpleNamespace(device=device, service_port="8000"),
        model_spec=SimpleNamespace(inference_engine=engine),
        setup_config=None,
    )
    orchestrator.setup = SimpleNamespace(config_dir=tmp_path)
    return orchestrator


@pytest.fixture
def single_host_command():
    with patch(
        "workflows.run_docker_server.generate_docker_run_command",
        return_value=(list(SINGLE_HOST_COMMAND), "tt-inference-server-abc"),
    ):
        yield


@pytest.fixture
def dotenv(tmp_path):
    path = tmp_path / ".env"
    path.write_text("API_KEY=do-not-print\nHF_TOKEN=\n# comment\n")
    with patch.object(multihost_orchestrator, "default_dotenv_path", path):
        yield path


@pytest.mark.parametrize("mount_spec", [True, False])
def test_multihost_launch_forwards_runtime_spec(tmp_path, mount_spec, dotenv):
    from workflows import run_docker_server as launcher

    spec = tmp_path / "run.json" if mount_spec else None
    model = SimpleNamespace(
        docker_image=IMAGE, inference_engine=InferenceEngine.MEDIA.value
    )
    runtime = SimpleNamespace(device="quad_galaxy", service_port="8000")
    config = SimpleNamespace(
        deepseek_cache=None,
        mpi_interface="cnx1",
        shared_storage_root="/mnt/shared",
        config_pkl_dir="/mnt/shared/pkl",
        tt_smi_path=None,
    )
    # Capture the real orchestrator before it sets up SSH or starts containers.
    with (
        patch.object(launcher, "get_expected_num_hosts", return_value=len(HOSTS)),
        patch.object(launcher, "setup_multihost_config", return_value=config),
        patch.object(
            launcher, "run_multihost_validation_subprocess", return_value=HOSTS
        ),
        patch.object(launcher, "ensure_docker_image", return_value=True),
        patch.object(MultiHostOrchestrator, "prepare", autospec=True) as prepare,
    ):
        prepare.side_effect = RuntimeError("stop before SSH")
        with pytest.raises(RuntimeError, match="stop before SSH"):
            launcher.run_multihost_server(model, runtime, None, spec)

    orchestrator = prepare.call_args.args[0]
    orchestrator.setup = SimpleNamespace(config_dir=tmp_path)
    with patch.object(launcher, "generate_docker_run_command") as generate:
        generate.return_value = (SINGLE_HOST_COMMAND, "tt-inference-server-abc")
        orchestrator.generate_worker_docker_command(HOSTS[0], rank=0)
        generate.assert_called_once_with(model, runtime, None, spec)
        generate.reset_mock()
        orchestrator.generate_controller_docker_command()
        generate.assert_called_once_with(model, runtime, None, spec)


def test_worker_runs_sshd_with_the_media_container_options(
    tmp_path, single_host_command, dotenv
):
    command, name = _orchestrator(tmp_path).generate_worker_docker_command(
        "host-1", rank=1
    )

    assert command[:3] == ["docker", "run", "-d"]
    assert command[command.index("--name") + 1] == name
    assert name.startswith("tt-worker-1-")
    assert "--publish" not in command
    assert command[command.index("--net") + 1] == "host"
    assert "MULTIHOST_ROLE=worker" in command
    assert "DEVICE=quad_galaxy" in command
    assert command[-3:-1] == [IMAGE, "-c"]
    assert command[-1].endswith("exec /usr/local/bin/multihost_entrypoint.sh")


def test_worker_saves_the_rank_variables_its_ranks_source(
    tmp_path, single_host_command, dotenv
):
    orchestrator = _orchestrator(tmp_path)
    worker, _ = orchestrator.generate_worker_docker_command("host-1", rank=1)
    controller, _ = orchestrator.generate_controller_docker_command()
    save_env = worker[-1]
    names = save_env.split("for n in ")[1].split("; do")[0].split()

    for name in ("MODEL", "DEVICE", "API_KEY", "HF_TOKEN", "PYTHON_ENV_DIR"):
        assert name in names
    assert f"> {multihost_orchestrator.RANK_ENV_FILE})" in save_env
    assert "umask 077" in save_env
    assert "do-not-print" not in " ".join(worker)
    rank_command = controller[-1].split(" bash -c ")[-1]
    assert f". {multihost_orchestrator.RANK_ENV_FILE};" in rank_command


def test_every_container_owns_its_cache_root_before_the_entrypoint(
    tmp_path, single_host_command, dotenv
):
    orchestrator = _orchestrator(tmp_path)
    worker, _ = orchestrator.generate_worker_docker_command("host-1", rank=1)
    controller, _ = orchestrator.generate_controller_docker_command()

    for command in (worker, controller):
        assert command[command.index("--entrypoint") + 1] == "bash"
        assert command[-1].startswith(multihost_orchestrator.OWN_CACHE_ROOT)


def test_controller_starts_every_rank_under_tt_run(
    tmp_path, single_host_command, dotenv
):
    command, name = _orchestrator(tmp_path).generate_controller_docker_command()

    assert name.startswith("tt-controller-")
    assert "MULTIHOST_ROLE=controller" in command
    assert command[-3:-1] == [IMAGE, "-c"]
    assert "exec /usr/local/bin/multihost_entrypoint.sh bash -c " in command[-1]
    launch = command[-1]
    assert "tt-run" in launch
    assert "32x4_quad_bh_galaxy_torus_xy_graph_descriptor.textproto" in launch
    assert "--hosts host-0,host-1,host-2,host-3" in launch
    assert "--tcp-interface cnx1" in launch
    assert "uvicorn main:app" in launch


def test_ranks_get_their_variables_by_name_not_by_value(
    tmp_path, single_host_command, dotenv
):
    command, _ = _orchestrator(tmp_path).generate_controller_docker_command()
    launch = command[-1]
    names = launch.split("for n in ")[1].split("; do")[0].split()

    for name in ("MODEL", "DEVICE", "API_KEY", "HF_TOKEN", "PYTHON_ENV_DIR"):
        assert name in names
    assert '--mpi-args "--bind-to none --tag-output$MPI_X"' in launch
    assert "--prefix" in launch
    assert "do-not-print" not in " ".join(command)


def test_media_server_spans_only_the_quad(tmp_path, single_host_command, dotenv):
    orchestrator = _orchestrator(tmp_path, device="dual_galaxy")

    with pytest.raises(ValueError, match="QUAD_GALAXY"):
        orchestrator.generate_controller_docker_command()


def test_vllm_server_keeps_its_own_controller(tmp_path):
    orchestrator = _orchestrator(tmp_path, engine=InferenceEngine.VLLM.value)

    assert orchestrator._is_media() is False


@pytest.fixture
def cpp_single_host_command():
    command = SINGLE_HOST_COMMAND[:-1] + ["-e", "SERVER_MODE=cpp", IMAGE]
    with patch(
        "workflows.run_docker_server.generate_docker_run_command",
        return_value=(command, "tt-inference-server-abc"),
    ):
        yield


def test_cpp_server_ranks_run_the_cpp_binary(tmp_path, cpp_single_host_command, dotenv):
    command, _ = _orchestrator(tmp_path).generate_controller_docker_command()
    launch = command[-1]

    assert "cpp_server && exec ./build/tt_media_server_cpp -p 8000" in launch
    assert "uvicorn" not in launch
    assert "SERVER_MODE" in launch.split("for n in ")[1].split("; do")[0].split()


def test_http_is_on_the_rank_of_the_first_sorted_host(tmp_path):
    orchestrator = _orchestrator(tmp_path)
    orchestrator.hosts = ["host-c", "host-a", "host-d", "host-b"]

    assert orchestrator.media_rank0_host() == "host-a"


def test_cpp_server_stops_through_rank_0_only(tmp_path, cpp_single_host_command):
    orchestrator = _orchestrator(tmp_path)
    orchestrator.hosts = ["host-1", "host-0", "host-2", "host-3"]
    orchestrator.setup.worker_container_ids = {h: f"worker-{h}" for h in HOSTS}

    with patch.object(multihost_orchestrator.subprocess, "run") as run:
        orchestrator.controller_name = "tt-controller-x"
        orchestrator.stop_all_workers()

    pkill, wait, controller, *workers = (c.args[0] for c in run.call_args_list)
    assert pkill[:6] == ["ssh", "-p", "22", "host-0", "docker", "exec"]
    assert pkill[6] == "worker-host-0"
    assert pkill[7:10] == ["pkill", "-TERM", "-f"]
    assert wait == ["docker", "wait", "tt-controller-x"]
    assert controller == ["docker", "stop", "tt-controller-x"]
    assert [cmd[-3:] for cmd in workers] == [
        ["docker", "stop", f"worker-{host}"] for host in HOSTS
    ]
    assert orchestrator.controller_name is None


def test_python_media_server_is_not_stopped_through_rank_0(
    tmp_path, single_host_command
):
    orchestrator = _orchestrator(tmp_path)
    orchestrator.setup.worker_container_ids = {h: f"worker-{h}" for h in HOSTS}

    with patch.object(multihost_orchestrator.subprocess, "run") as run:
        orchestrator.stop_cpp_media_server("tt-controller-x")

    run.assert_not_called()
