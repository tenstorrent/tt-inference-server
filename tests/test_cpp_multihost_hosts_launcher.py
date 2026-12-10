# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""The cross-host block of tt-media-server/run_cpp.sh (TT_VIDEO_MULTIHOST_HOSTS), in dry-run mode:
no tt-run, no ssh, no device."""

import shlex
import subprocess
from pathlib import Path

RUN_CPP = Path(__file__).resolve().parent.parent / "tt-media-server" / "run_cpp.sh"
HOSTS = "bh-glx-110-c09u02,bh-glx-110-c09u08,bh-glx-110-c09u14,bh-glx-110-c09u20"
QUAD_MGD = (
    "/home/container_app_user/tt-metal/tt_metal/fabric/mesh_graph_descriptors/"
    "32x4_quad_bh_galaxy_torus_xy_graph_descriptor.textproto"
)


def _run(**env):
    return subprocess.run(
        ["bash", "-c", f"source {RUN_CPP}"],
        env={"PATH": "/usr/bin:/bin", "TT_VIDEO_MULTIHOST_DRY_RUN": "1", **env},
        capture_output=True,
        text=True,
        cwd=RUN_CPP.parent,
    )


def _command(result):
    """The dry-run line as the words tt-run would get."""
    (line,) = [
        entry
        for entry in result.stderr.splitlines()
        if entry.startswith("multihost (dry run):")
    ]
    return shlex.split(line.removeprefix("multihost (dry run):"))


def test_four_hosts_are_the_quad_and_use_the_32x4_descriptor():
    result = _run(TT_VIDEO_MULTIHOST_HOSTS=HOSTS)

    assert result.returncode == 0, result.stderr
    command = _command(result)
    assert command[0] == "tt-run"
    assert command[command.index("-m") + 1] == QUAD_MGD
    assert command[command.index("--hosts") + 1] == HOSTS
    # rank 0 serves HTTP and the other ranks follow, all from the same binary
    assert command[-3:-1] == ["bash", "-c"]
    assert "exec ./build/tt_media_server_cpp -p 8000" in command[-1]


def test_spaces_in_the_host_list_are_dropped():
    result = _run(TT_VIDEO_MULTIHOST_HOSTS=HOSTS.replace(",", ", "))

    assert result.returncode == 0, result.stderr
    assert _command(result)[_command(result).index("--hosts") + 1] == HOSTS


def test_another_number_of_hosts_needs_a_descriptor():
    result = _run(TT_VIDEO_MULTIHOST_HOSTS="a,b")

    assert result.returncode == 2
    assert "TT_VIDEO_MULTIHOST_MGD is required" in result.stderr
    assert "dry run" not in result.stderr


def test_the_descriptor_can_be_chosen():
    result = _run(
        TT_VIDEO_MULTIHOST_HOSTS="a,b", TT_VIDEO_MULTIHOST_MGD="/x/two.textproto"
    )

    assert result.returncode == 0, result.stderr
    command = _command(result)
    assert command[command.index("-m") + 1] == "/x/two.textproto"
    assert command[command.index("--hosts") + 1] == "a,b"


def test_the_interface_and_extra_mpi_arguments_reach_tt_run():
    result = _run(
        TT_VIDEO_MULTIHOST_HOSTS=HOSTS,
        TT_VIDEO_MULTIHOST_TCP_INTERFACE="ens5f0np0",
        TT_VIDEO_MULTIHOST_MPI_ARGS="--prefix /opt/openmpi",
    )

    command = _command(result)
    assert command[command.index("--tcp-interface") + 1] == "ens5f0np0"
    assert (
        command[command.index("--mpi-args") + 1] == "--prefix /opt/openmpi --tag-output"
    )


def test_without_an_interface_tt_run_picks_its_own():
    command = _command(_run(TT_VIDEO_MULTIHOST_HOSTS=HOSTS))

    assert "--tcp-interface" not in command
    assert command[command.index("--mpi-args") + 1] == "--tag-output"


def test_the_servers_environment_is_handed_to_every_rank():
    """A rank is started by sshd and inherits nothing from the container."""
    result = _run(
        TT_VIDEO_MULTIHOST_HOSTS=HOSTS,
        MODEL_SERVICE="video",
        MODEL_RUNNER="tt-wan2.2",
        DEVICE="galaxy_quad",
        MODEL_WEIGHTS_DIR="/weights/with space",
    )

    script = _command(result)[-1]
    assert "export MODEL_SERVICE=video;" in script
    assert "export MODEL_RUNNER=tt-wan2.2;" in script
    assert "export DEVICE=galaxy_quad;" in script
    assert "export MODEL_WEIGHTS_DIR=/weights/with\\ space;" in script
    # what is not set is not exported as an empty value
    assert "export HF_HOME" not in script


def test_a_secret_is_handed_over_only_when_it_is_named():
    secret = {"OPENAI_API_KEY": "s3cret", "HF_TOKEN": "hf_x"}

    plain = _command(_run(TT_VIDEO_MULTIHOST_HOSTS=HOSTS, **secret))[-1]
    named = _command(
        _run(
            TT_VIDEO_MULTIHOST_HOSTS=HOSTS,
            TT_VIDEO_MULTIHOST_ENV="OPENAI_API_KEY",
            **secret,
        )
    )[-1]

    assert "s3cret" not in plain and "hf_x" not in plain
    assert "export OPENAI_API_KEY=s3cret;" in named
    assert "hf_x" not in named
