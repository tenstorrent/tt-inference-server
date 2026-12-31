# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

import json
import runpy
import shutil
import subprocess
import sys
import tomllib
import types
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

import pytest

from llm_module import DriverContext, ServerConnection
from llm_module.agentic import harbor, task_git_reset
from llm_module.agentic.task_git_reset import (
    GIT_ANSWER_TASKS,
    _check_docker_wait,
    add_git_reset,
    agent_offline,
    block_listed_agent_network,
    check_environment,
    compose_override,
    prepare_task_git_reset_dataset,
    reset_command,
)
from llm_module.drivers import agentic
from llm_module.drivers.agentic import _task_git_reset_config, build_harbor_config
from reference_config.evals.eval_config import (
    _qb2_terminal_bench_2_1_task,
    _QB2Sampling,
)

_REF = "sha256:" + "7" * 64
_FCV = "terminal-bench/fix-code-vulnerability"
_NAMES = ["terminal-bench/fix-git", _FCV]
_GIT = shutil.which("git")


def _git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout


def _planted_repo(tmp_path):
    """The fix-code-vulnerability shape: HEAD holds the fix, an older commit added it,
    and the planted problem is an uncommitted edit of the working tree."""
    repo = tmp_path / "app"
    repo.mkdir()
    ident = ["-c", "user.name=u", "-c", "user.email=u@x", "-c", "commit.gpgsign=false"]
    _git(repo, "init", "-q")
    _git(repo, "symbolic-ref", "HEAD", "refs/heads/master")
    (repo / ".gitignore").write_text("build/\n")
    (repo / "app.py").write_text("def check(v):\n    return v\n")
    _git(repo, "add", "-A")
    _git(repo, *ident, "commit", "-q", "-m", "base")
    (repo / "app.py").write_text(
        "def check(v):\n    if '\\n' in v:\n        raise ValueError(v)\n    return v\n"
    )
    _git(repo, *ident, "commit", "-q", "-am", "fix: reject control characters")
    _git(repo, "tag", "v1")
    (repo / "app.py").write_text("def check(v):\n    return v\n")  # the planted problem
    (repo / "build").mkdir()
    (repo / "build" / "out.txt").write_text("ignored\n")
    return repo


@pytest.mark.skipif(_GIT is None, reason="needs git")
def test_reset_keeps_the_planted_tree_and_removes_the_fix_from_git(tmp_path):
    repo = _planted_repo(tmp_path)
    fix = _git(repo, "log", "--format=%H", "-1", "HEAD").strip()
    before = {p.name: p.read_bytes() for p in repo.glob("*.py")}

    subprocess.run(["sh", "-c", reset_command(str(repo), "master")], check=True)

    assert {p.name: p.read_bytes() for p in repo.glob("*.py")} == before
    assert (repo / "build" / "out.txt").read_text() == "ignored\n"
    assert _git(repo, "rev-list", "--all", "--count").strip() == "1"
    assert _git(repo, "status", "--porcelain") == ""
    assert _git(repo, "diff", "HEAD") == ""
    assert _git(repo, "symbolic-ref", "HEAD").strip() == "refs/heads/master"
    assert _git(repo, "tag", "-l") == ""
    assert "ValueError" not in _git(repo, "log", "--all", "-p")
    objects = _git(
        repo, "cat-file", "--batch-all-objects", "--batch-check=%(objecttype)"
    )
    assert objects.split().count("commit") == 1
    assert (
        subprocess.run(["git", "-C", str(repo), "cat-file", "-e", fix]).returncode != 0
    )


@pytest.mark.skipif(_GIT is None, reason="needs git")
def test_reset_fails_loudly_outside_a_repository_path(tmp_path):
    missing = tmp_path / "nope"
    r = subprocess.run(["sh", "-c", reset_command(str(missing), "master")])
    assert r.returncode != 0


def test_compose_runs_the_reset_before_the_service_is_healthy():
    main = compose_override("/app", "master")["services"]["main"]
    sh, flag, script = main["command"]
    assert (sh, flag) == ("sh", "-c")
    # compose interpolates $VAR: every $ of the shell command is doubled
    assert script.replace("$$", "$").startswith(
        f"( {reset_command('/app', 'master')} )"
    )
    assert "$(" not in script.replace("$$(", "")
    reset_at = script.index("rm -rf .git")
    assert reset_at < script.index("touch /tmp/tt-task-git-reset.done")
    assert script.index("touch /tmp/tt-task-git-reset.done") < script.index(
        "exec sleep infinity"
    )
    assert main["healthcheck"]["test"] == [
        "CMD",
        "test",
        "-f",
        "/tmp/tt-task-git-reset.done",
    ]


def test_the_known_leaky_task_is_listed():
    assert GIT_ANSWER_TASKS[_FCV] == ("/app", "master")


def test_override_goes_into_the_task_environment_and_never_over_a_task_file(tmp_path):
    task = tmp_path / "fix-code-vulnerability"
    (task / "environment").mkdir(parents=True)
    add_git_reset(task, _FCV)
    written = json.loads((task / "environment" / "docker-compose.yaml").read_text())
    assert written == compose_override("/app", "master")
    with pytest.raises(RuntimeError, match="exists"):
        add_git_reset(task, _FCV)
    with pytest.raises(RuntimeError, match="environment"):
        add_git_reset(tmp_path / "other", _FCV)


_TASK_TOML = """schema_version = "1.1"

[task]
name = "{name}"

[agent]
timeout_sec = 900.0

[environment]
docker_image = "example/{local}:1"
allow_internet = true
"""


def _write_task(out, name):
    local = name.rsplit("/", 1)[-1]
    task = out / local
    (task / "environment").mkdir(parents=True)
    (task / "task.toml").write_text(_TASK_TOML.format(name=name, local=local))
    return task


def _fake_harbor_download(calls, skip=(), block=True):
    """Stands in for the Harbor-interpreter subprocess: download, then block."""

    def run(cmd, **kwargs):
        calls.append(cmd)
        out = Path(cmd[5])
        for name in cmd[6:]:
            if name not in skip:
                _write_task(out, name)
        if block:
            block_listed_agent_network(out, cmd[6:])

    return run


def test_downloads_once_and_patches_only_the_listed_task(tmp_path):
    python = tmp_path / "venv" / "bin" / "python"
    calls = []
    fake = _fake_harbor_download(calls)
    with patch.object(task_git_reset.subprocess, "run", side_effect=fake):
        first, names = prepare_task_git_reset_dataset(
            "terminal-bench/terminal-bench-2-1", _REF, _NAMES, python
        )
        second, _ = prepare_task_git_reset_dataset(
            "terminal-bench/terminal-bench-2-1", _REF, list(reversed(_NAMES)), python
        )

    assert first == second and len(calls) == 1
    (cmd,) = calls
    assert cmd[:3] == [str(python), "-I", task_git_reset.__file__]
    assert cmd[3:5] == ["terminal-bench/terminal-bench-2-1", _REF]
    assert cmd[6:] == sorted(_NAMES)
    assert first.parent.parent == tmp_path / "venv" / "harbor-datasets"
    assert sorted(names) == ["fix-code-vulnerability", "fix-git"]
    assert (
        first / "fix-code-vulnerability" / "environment" / "docker-compose.yaml"
    ).exists()
    assert not (first / "fix-git" / "environment" / "docker-compose.yaml").exists()
    assert agent_offline(first / "fix-code-vulnerability" / "task.toml")
    assert not agent_offline(first / "fix-git" / "task.toml")
    assert not list(first.parent.parent.glob("*.tmp-*"))


def test_a_listed_task_whose_agent_network_is_open_fails_the_copy(tmp_path):
    fake = _fake_harbor_download([], block=False)
    with patch.object(task_git_reset.subprocess, "run", side_effect=fake):
        with pytest.raises(RuntimeError, match="agent network"):
            prepare_task_git_reset_dataset(
                "terminal-bench/terminal-bench-2-1", _REF, _NAMES, tmp_path / "python"
            )
    assert not list(tmp_path.glob("harbor-datasets/*-git-reset-*/*"))


def test_listed_tasks_run_the_agent_offline_and_nothing_else_changes(tmp_path):
    fcv, other = (_write_task(tmp_path, n) for n in (_FCV, "terminal-bench/fix-git"))
    before = {t: tomllib.loads((t / "task.toml").read_text()) for t in (fcv, other)}
    other_text = (other / "task.toml").read_text()

    block_listed_agent_network(tmp_path, _NAMES)

    after = tomllib.loads((fcv / "task.toml").read_text())
    assert after["agent"] == {"timeout_sec": 900.0, "network_mode": "no-network"}
    assert {k: v for k, v in after.items() if k != "agent"} == {
        k: v for k, v in before[fcv].items() if k != "agent"
    }
    assert (other / "task.toml").read_text() == other_text
    assert agent_offline(fcv / "task.toml") and not agent_offline(other / "task.toml")


def test_the_block_works_when_this_file_runs_as_harbors_script(tmp_path):
    # In CI the download and the block run as ``python -I task_git_reset.py ...``,
    # where the package is not importable.
    script = runpy.run_path(task_git_reset.__file__, run_name="tt_script")
    fcv = _write_task(tmp_path, _FCV)
    script["block_listed_agent_network"](tmp_path, [_FCV])
    assert tomllib.loads((fcv / "task.toml").read_text())["agent"]["network_mode"] == (
        "no-network"
    )


def test_agent_offline_reads_only_the_agent_table(tmp_path):
    toml = tmp_path / "task.toml"
    toml.write_text('[agent]\nnetwork_mode = "no-network"  # offline\n')
    assert agent_offline(toml)
    toml.write_text('[agent]\n# network_mode = "no-network"\n[environment]\n')
    assert not agent_offline(toml)
    toml.write_text('[environment]\nnetwork_mode = "no-network"\n[agent]\n')
    assert not agent_offline(toml)


def test_a_missing_task_fails_the_copy(tmp_path):
    fake = _fake_harbor_download([], skip={"terminal-bench/fix-git"})
    with patch.object(task_git_reset.subprocess, "run", side_effect=fake):
        with pytest.raises(RuntimeError, match="expected"):
            prepare_task_git_reset_dataset(
                "terminal-bench/terminal-bench-2-1", _REF, _NAMES, tmp_path / "python"
            )


@pytest.mark.parametrize(
    "ref, names",
    [(None, _NAMES), (_REF, []), (_REF, ["terminal-bench/fix-git"])],
)
def test_needs_a_pinned_ref_exact_tasks_and_a_listed_task(tmp_path, ref, names):
    with pytest.raises(ValueError):
        prepare_task_git_reset_dataset(
            "terminal-bench/terminal-bench-2-1", ref, names, tmp_path / "python"
        )


def _tb_run_config(tmp_path, **cfg_changes):
    task = _qb2_terminal_bench_2_1_task(
        sampling=_QB2Sampling(temperature=1.0, top_p=1.0),
        max_input_tokens=1024,
        max_output_tokens=512,
        task_subset=tuple(_NAMES),
        min_solved=1,
    )
    task = replace(
        task, agentic_eval_config=replace(task.agentic_eval_config, **cfg_changes)
    )
    server = ServerConnection(
        base_url="http://127.0.0.1", service_port=8000, model="org/model"
    )
    return build_harbor_config(
        task, server, DriverContext(output_dir=tmp_path, device="P300X2")
    )


def test_off_by_default():
    task = _qb2_terminal_bench_2_1_task(
        sampling=_QB2Sampling(temperature=1.0, top_p=1.0),
        max_input_tokens=1024,
        max_output_tokens=512,
    )
    assert task.agentic_eval_config.task_git_reset is False


@patch.object(harbor, "_docker_host_address", return_value="172.17.0.1")
def test_runs_the_reset_copy_of_the_pinned_tasks(_host, tmp_path):
    cfg = _tb_run_config(
        tmp_path, dataset_ref=_REF, task_git_reset=True, allow_agent_endpoint=True
    )
    assert cfg.task_git_reset and not cfg.agent_no_network
    local = tmp_path / "copy" / "terminal-bench-2-1"
    local_names = [n.rsplit("/", 1)[-1] for n in cfg.task_names]
    with patch.object(agentic, "check_harbor_docker_waits") as waits, patch.object(
        agentic, "prepare_task_git_reset_dataset", return_value=(local, local_names)
    ) as prepare:
        cfg = _task_git_reset_config(cfg, None)

    waits.assert_called_once()
    prepare.assert_called_once()
    assert prepare.call_args.args[:3] == (
        "terminal-bench/terminal-bench-2-1",
        _REF,
        list(_NAMES),
    )
    path = harbor._write_harbor_config(cfg)
    try:
        job = json.loads(Path(path).read_text())
    finally:
        Path(path).unlink()
    (dataset,) = job["datasets"]
    assert dataset["path"] == str(local)
    assert dataset["task_names"] == local_names
    assert "extra_docker_compose" not in job["environment"]
    # the offline tasks' agent reaches the server; public tasks ignore the allowlist
    host = urlsplit(harbor._get_task_side_endpoint(cfg)).hostname
    assert host and job["agents"][0]["extra_allowed_hosts"] == [host]


def test_refuses_a_run_whose_agent_cannot_reach_the_server_offline(tmp_path):
    cfg = _tb_run_config(tmp_path, dataset_ref=_REF, task_git_reset=True)
    with patch.object(agentic, "check_harbor_docker_waits") as waits, patch.object(
        agentic, "prepare_task_git_reset_dataset"
    ) as prepare:
        with pytest.raises(ValueError, match="allow_agent_endpoint"):
            _task_git_reset_config(cfg, None)
    waits.assert_not_called()
    prepare.assert_not_called()


def test_refuses_a_generated_dataset_excludes_or_the_network_block(tmp_path):
    cfg = _tb_run_config(tmp_path, dataset_ref=_REF, task_git_reset=True)
    with pytest.raises(ValueError, match="generated"):
        _task_git_reset_config(cfg, tmp_path)
    with pytest.raises(ValueError, match="excludes"):
        _task_git_reset_config(replace(cfg, exclude_task_names=["x"]), None)
    with pytest.raises(ValueError, match="combined"):
        _task_git_reset_config(replace(cfg, agent_no_network=True), None)


@pytest.mark.parametrize("env_type", ["kubernetes", "podman", "modal", "gke"])
def test_refuses_every_environment_but_docker_before_anything_runs(tmp_path, env_type):
    # Kubernetes pods rejects the main.command override, Kubernetes dind marks main
    # ready on an exec of `true`, Podman has no healthcheck gating: none of them
    # holds the agent until the reset is done.
    cfg = _tb_run_config(
        tmp_path, dataset_ref=_REF, task_git_reset=True, allow_agent_endpoint=True
    )
    cfg = replace(cfg, environment_type=env_type)
    with patch.object(agentic, "check_harbor_docker_waits") as waits, patch.object(
        agentic, "prepare_task_git_reset_dataset"
    ) as prepare:
        with pytest.raises(ValueError, match="does not guarantee that ordering"):
            _task_git_reset_config(cfg, None)
    waits.assert_not_called()
    prepare.assert_not_called()


def test_docker_is_the_only_supported_environment():
    check_environment("docker")
    with pytest.raises(ValueError):
        check_environment("kubernetes")


def test_a_harbor_without_compose_wait_stops_before_the_download(tmp_path):
    cfg = _tb_run_config(
        tmp_path, dataset_ref=_REF, task_git_reset=True, allow_agent_endpoint=True
    )
    failed = subprocess.CalledProcessError(1, ["python", "--check-docker-wait"])
    with patch.object(
        agentic, "check_harbor_docker_waits", side_effect=failed
    ), patch.object(agentic, "prepare_task_git_reset_dataset") as prepare:
        with pytest.raises(subprocess.CalledProcessError):
            _task_git_reset_config(cfg, None)
    prepare.assert_not_called()


def _fake_harbor(monkeypatch, wait):
    runtime = types.SimpleNamespace(
        supports_compose_wait=wait,
        up_args=["--detach", "--wait"] if wait else ["--detach"],
    )
    docker_cls = types.SimpleNamespace(runtime=lambda: runtime)
    calls = []

    class EnvironmentFactory:
        @classmethod
        def get_environment_class(cls, environment_type):
            calls.append(environment_type)
            return docker_cls

    factory = types.ModuleType("harbor.environments.factory")
    factory.EnvironmentFactory = EnvironmentFactory
    env_type = types.ModuleType("harbor.models.environment_type")
    env_type.EnvironmentType = types.SimpleNamespace(DOCKER="docker")
    monkeypatch.setitem(sys.modules, "harbor.environments.factory", factory)
    monkeypatch.setitem(sys.modules, "harbor.models.environment_type", env_type)
    return calls


def test_harbor_side_check_needs_up_wait_on_the_docker_environment(monkeypatch):
    calls = _fake_harbor(monkeypatch, wait=True)
    _check_docker_wait()
    assert calls == ["docker"]
    _fake_harbor(monkeypatch, wait=False)
    with pytest.raises(SystemExit, match="without --wait"):
        _check_docker_wait()


def test_check_harbor_docker_waits_runs_the_check_in_harbors_interpreter(tmp_path):
    with patch.object(task_git_reset.subprocess, "run") as run:
        task_git_reset.check_harbor_docker_waits(tmp_path / "bin" / "python")
    argv = run.call_args.args[0]
    assert argv[0] == str(tmp_path / "bin" / "python")
    assert argv[1] == "-I"
    assert argv[2].endswith("task_git_reset.py")
    assert argv[3:] == ["--check-docker-wait"]
    assert run.call_args.kwargs["check"] is True
