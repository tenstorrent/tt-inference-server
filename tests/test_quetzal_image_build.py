# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_single_docker.sh"
DOCKERFILE = REPO_ROOT / "vllm-tt-metal" / "vllm.tt-metal.src.dev.Dockerfile"


def _run_builder(
    cwd: Path, *args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(BUILD_SCRIPT), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def _builder_worktree(tmp_path: Path) -> Path:
    worktree = tmp_path / "tt-inference-server"
    worktree.mkdir()
    subprocess.run(["git", "init", "-q", str(worktree)], check=True)
    (worktree / "VERSION").write_text("0.0.0\n")
    (worktree / "scripts").symlink_to(REPO_ROOT / "scripts", target_is_directory=True)
    (worktree / "workflows").symlink_to(
        REPO_ROOT / "workflows", target_is_directory=True
    )
    return worktree


@pytest.mark.parametrize("bad_ref", ["main", "A" * 40, "a" * 39])
def test_build_script_is_valid_bash_and_rejects_unpinned_quetzal_ref(tmp_path, bad_ref):
    subprocess.run(["bash", "-n", str(BUILD_SCRIPT)], check=True)

    result = _run_builder(
        _builder_worktree(tmp_path),
        "--quetzal-commit",
        bad_ref,
        "--quetzal-source-dir",
        str(REPO_ROOT),
    )

    assert result.returncode != 0
    assert "lowercase 40-hex commit" in result.stdout


def test_build_script_rejects_source_head_mismatch(tmp_path):
    result = _run_builder(
        _builder_worktree(tmp_path),
        "--quetzal-commit",
        "0" * 40,
        "--quetzal-source-dir",
        str(REPO_ROOT),
    )

    assert result.returncode != 0
    assert "source HEAD does not match" in result.stdout


def test_build_script_requires_external_source_with_pinned_commit(tmp_path):
    source_head = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()

    result = _run_builder(_builder_worktree(tmp_path), "--quetzal-commit", source_head)

    assert result.returncode != 0
    assert "--quetzal-source-dir is required" in result.stdout


def test_quetzal_rebuild_pushes_when_remote_tag_already_exists(tmp_path):
    worktree = _builder_worktree(tmp_path)
    source_head = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    docker_log = tmp_path / "docker.log"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_docker = fake_bin / "docker"
    fake_docker.write_text(
        '#!/bin/bash\nprintf \'%s\\n\' "$*" >> "$DOCKER_LOG"\n'
        'if [ "$1 $2" = "build --help" ]; then echo --build-context; fi\n'
    )
    fake_docker.chmod(0o755)
    env = {
        **os.environ,
        "DOCKER_LOG": str(docker_log),
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
    }

    result = _run_builder(
        worktree,
        "--push",
        "--quetzal-commit",
        source_head,
        "--quetzal-source-dir",
        str(REPO_ROOT),
        env=env,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    docker_commands = docker_log.read_text().splitlines()
    quetzal_builds = [
        line
        for line in docker_commands
        if line.startswith("build ") and line != "build --help"
    ]
    assert len(quetzal_builds) == 1
    assert "--build-context quetzal_source=" in quetzal_builds[0]
    assert "--secret" not in quetzal_builds[0]
    pushes = [line for line in docker_commands if line.startswith("push ")]
    builds = [
        line for line in docker_commands if line.startswith(("build ", "buildx bake "))
    ]
    assert builds
    assert len(pushes) == 1
    assert docker_commands.index(builds[-1]) < docker_commands.index(pushes[0])
    assert f"-qz-{source_head[:12]}" in pushes[0]

    docker_log.write_text("")
    native = _run_builder(worktree, "--push", env=env)
    assert native.returncode == 0, native.stdout + native.stderr
    native_commands = docker_log.read_text().splitlines()
    assert not any(line.startswith("push ") for line in native_commands)
    assert not any(
        "--build-context quetzal_source=" in line for line in native_commands
    )


def test_quetzal_image_build_contract_is_minimal_and_credential_free():
    build_script = BUILD_SCRIPT.read_text()
    dockerfile = DOCKERFILE.read_text()

    assert 'git -C "$TT_QUETZAL_SOURCE_DIR" archive --format=tar' in build_script
    assert '| tar -xf - -C "$QUETZAL_SOURCE_CONTEXT"' in build_script
    assert '--build-context "quetzal_source=${QUETZAL_SOURCE_CONTEXT}"' in build_script
    assert 'QUETZAL_IMAGE_SUFFIX="-qz-${TT_QUETZAL_COMMIT_SHA:0:12}"' in build_script
    assert "DOCKER_BUILDKIT=1 docker build --help" in build_script
    assert "export DOCKER_BUILDKIT=1" in build_script
    assert 'if [[ -n "$TT_QUETZAL_COMMIT_SHA" ]]; then' in build_script
    assert "forcing an exact image rebuild" in build_script
    assert "build=true" in build_script
    assert "force_push=true" in build_script

    assert "FROM scratch AS quetzal_source" in dockerfile
    assert "RUN --mount=type=bind,from=quetzal_source" in dockerfile
    assert "target=/tmp/quetzal-source-ro,ro" in dockerfile
    assert "cp -a /tmp/quetzal-source-ro/. /tmp/quetzal-source/" in dockerfile
    assert "uv build --wheel --out-dir /tmp/quetzal-wheel" in dockerfile
    assert 'uv pip install --no-cache-dir --no-deps "$1"' in dockerfile
    assert "import serving.artifact_discovery" in dockerfile
    assert "import tt_quetzalcoatlus.vllm_plugin" in dockerfile
    assert 'e.name == "quetzal_model_registry"' in dockerfile
    assert dockerfile.count("import serving.artifact_discovery") == 2
    assert (
        "org.opencontainers.image.quetzal.revision=${TT_QUETZAL_COMMIT_SHA}"
        in dockerfile
    )
    assert "TT_QUETZAL_COMMIT_SHA=${TT_QUETZAL_COMMIT_SHA}" in dockerfile

    combined = build_script + dockerfile
    assert "--secret" not in combined
    assert "type=secret" not in combined
    assert "tt-quetzalcoatlus.git" not in combined
    assert "mesh_graph_descriptor" not in combined
    assert "PATCHSET" not in combined


# --- a plugin repository the build cannot clone (--vllm-plugin-source-dir) ---


def _plugin_checkout(
    tmp_path: Path, with_install_script: bool = True
) -> tuple[Path, str]:
    """A Git checkout that looks like a repository carrying the plugin; returns it and its HEAD."""
    checkout = tmp_path / "plugin-checkout"
    checkout.mkdir()
    git = [
        "git",
        "-C",
        str(checkout),
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.com",
    ]
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    (checkout / "pyproject.toml").write_text("[project]\nname = 'vllm-tt-plugin'\n")
    if with_install_script:
        (checkout / "docs").mkdir()
        (checkout / "docs" / "install-vllm-tt.sh").write_text("uv pip install -e .\n")
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "plugin"], check=True)
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    # Something that is not committed must not reach the build.
    (checkout / "not-committed.txt").write_text("local only\n")
    return checkout, head


def _fake_docker_env(tmp_path: Path) -> tuple[dict[str, str], Path]:
    """A docker that logs its command lines and, for a build, the files of a plugin source context."""
    docker_log = tmp_path / "docker.log"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_docker = fake_bin / "docker"
    fake_docker.write_text(
        "#!/bin/bash\n"
        'printf \'%s\\n\' "$*" >> "$DOCKER_LOG"\n'
        'if [ "$1 $2" = "build --help" ]; then echo --build-context; fi\n'
        'for arg in "$@"; do case "$arg" in vllm_plugin_source=*)\n'
        '    (cd "${arg#vllm_plugin_source=}" && find . -type f | sort) > "$DOCKER_LOG.context";;\n'
        "esac; done\n"
    )
    fake_docker.chmod(0o755)
    env = {
        **os.environ,
        "DOCKER_LOG": str(docker_log),
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
    }
    return env, docker_log


def _image_builds(docker_log: Path) -> list[str]:
    return [
        line
        for line in docker_log.read_text().splitlines()
        if line.startswith("build ") and line != "build --help"
    ]


def test_plugin_source_dir_reaches_the_build_as_a_named_context(tmp_path):
    worktree = _builder_worktree(tmp_path)
    checkout, head = _plugin_checkout(tmp_path)
    env, docker_log = _fake_docker_env(tmp_path)
    env["TMPDIR"] = str(tmp_path / "tmp")
    (tmp_path / "tmp").mkdir()

    result = _run_builder(
        worktree,
        "--force-build",
        "--vllm-commit",
        head,
        "--vllm-plugin-source-dir",
        str(checkout),
        env=env,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    (build,) = _image_builds(docker_log)
    assert "--build-context vllm_plugin_source=" in build
    assert f"--build-arg TT_VLLM_COMMIT_SHA_OR_TAG={head}" in build
    assert "--secret" not in build
    assert "quetzal_source=" not in build
    # The context is the commit's tree, nothing else of the checkout, and is removed afterwards.
    context_files = Path(str(docker_log) + ".context").read_text().split()
    assert context_files == ["./docs/install-vllm-tt.sh", "./pyproject.toml"]
    assert list((tmp_path / "tmp").iterdir()) == []
    assert not any(
        line.startswith("push ") for line in docker_log.read_text().splitlines()
    )

    # A build without the option clones the public plugin: no context.
    docker_log.write_text("")
    native = _run_builder(worktree, "--force-build", "--vllm-commit", head, env=env)
    assert native.returncode == 0, native.stdout + native.stderr
    (native_build,) = _image_builds(docker_log)
    assert "vllm_plugin_source=" not in native_build


def test_plugin_source_dir_must_have_the_commit_and_be_a_plugin_tree(tmp_path):
    worktree = _builder_worktree(tmp_path)
    checkout, head = _plugin_checkout(tmp_path, with_install_script=False)
    env, docker_log = _fake_docker_env(tmp_path)

    missing = _run_builder(
        worktree,
        "--force-build",
        "--vllm-commit",
        "0" * 40,
        "--vllm-plugin-source-dir",
        str(checkout),
        env=env,
    )
    assert missing.returncode != 0
    assert "must be a Git checkout that has --vllm-commit" in missing.stdout

    not_a_checkout = _run_builder(
        worktree,
        "--force-build",
        "--vllm-commit",
        head,
        "--vllm-plugin-source-dir",
        str(tmp_path / "bin"),
        env=env,
    )
    assert not_a_checkout.returncode != 0
    assert "must be a Git checkout that has --vllm-commit" in not_a_checkout.stdout

    not_a_plugin = _run_builder(
        worktree,
        "--force-build",
        "--vllm-commit",
        head,
        "--vllm-plugin-source-dir",
        str(checkout),
        env=env,
    )
    assert not_a_plugin.returncode != 0
    assert "not a plugin tree" in not_a_plugin.stdout
    assert not docker_log.exists() or _image_builds(docker_log) == []


def test_plugin_source_context_contract_is_credential_free():
    build_script = BUILD_SCRIPT.read_text()
    dockerfile = DOCKERFILE.read_text()

    assert 'git -C "$TT_VLLM_PLUGIN_SOURCE_DIR" archive --format=tar' in build_script
    assert (
        '--build-context "vllm_plugin_source=${VLLM_PLUGIN_SOURCE_CONTEXT}"'
        in build_script
    )
    assert "FROM scratch AS vllm_plugin_source" in dockerfile
    assert "RUN --mount=type=bind,from=vllm_plugin_source" in dockerfile
    assert "target=/tmp/vllm-plugin-source-ro,ro" in dockerfile
    # With a context the plugin is installed from it; without one it is the public clone.
    supplied = dockerfile.index(
        "cp -a /tmp/vllm-plugin-source-ro/. ${vllm_tt_plugin_dir}/"
    )
    clone = dockerfile.index(
        "git clone https://github.com/tenstorrent/vllm-tt-plugin.git"
    )
    install = dockerfile.index("source docs/install-vllm-tt.sh")
    assert supplied < clone < install
    assert dockerfile.count("source docs/install-vllm-tt.sh") == 1

    combined = build_script + dockerfile
    assert "--secret" not in combined
    assert "type=secret" not in combined
