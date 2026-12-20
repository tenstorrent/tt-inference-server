# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Tests for ``workflow_module.commands`` command wrappers.

The workflow class lookup and summary generation are patched so the
command control-flow (return-code propagation, continue-on-failure,
error handling) is tested without running a real workflow.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from workflow_module import workflows as workflows_mod
from workflow_module.commands import (
    CommandResult,
    ServerCommand,
    ServerLaunchSpec,
    ServerMode,
    SummaryCommand,
    VenvCommand,
    WorkflowCommand,
    _server_is_alive,
)
from workflow_module.execution import OrchestratorMetadata, WorkflowResult


class TestCommandResult:
    def test_succeeded_on_zero(self):
        assert CommandResult("c", 0).succeeded is True
        assert CommandResult("c", 1, error="x").succeeded is False


def _patch_workflow(monkeypatch, *, return_code, error=None):
    class FakeWorkflow:
        def __init__(self, ctx, orchestrator_metadata=None):
            self.ctx = ctx

        def run(self):
            return WorkflowResult("fake", return_code=return_code, error=error)

    monkeypatch.setattr(workflows_mod, "get_workflow_class", lambda name: FakeWorkflow)


def _workflow_command(**kwargs) -> WorkflowCommand:
    return WorkflowCommand(
        ctx=SimpleNamespace(),
        workflow_name="benchmarks",
        orchestrator_metadata=OrchestratorMetadata(),
        **kwargs,
    )


class TestWorkflowCommand:
    def test_propagates_success(self, monkeypatch):
        _patch_workflow(monkeypatch, return_code=0)
        result = _workflow_command().execute()
        assert result.return_code == 0
        assert result.succeeded is True
        assert isinstance(result.payload, WorkflowResult)

    def test_propagates_failure(self, monkeypatch):
        _patch_workflow(monkeypatch, return_code=1, error="boom")
        result = _workflow_command().execute()
        assert result.return_code == 1
        assert result.error == "boom"

    def test_continue_on_failure_masks_nonzero_return(self, monkeypatch):
        _patch_workflow(monkeypatch, return_code=1, error="boom")
        result = _workflow_command(continue_on_failure=True).execute()
        # rc is forced to 0 so a --repeat sweep keeps going...
        assert result.return_code == 0
        # ...but the original error is still surfaced for logging.
        assert result.error == "boom"


def _install_fake_launchers(monkeypatch, *, docker=None, local=None):
    """Stand in fake launcher modules so ServerCommand's lazy imports resolve
    to them without pulling the real docker/local server stack into the test.
    """
    docker_mod = ModuleType("workflows.run_docker_server")
    docker_mod.run_docker_server = docker or (lambda *a, **k: {"ok": "docker"})
    local_mod = ModuleType("workflows.run_local_server")
    local_mod.run_local_server = local or (lambda *a, **k: {"ok": "local"})
    monkeypatch.setitem(sys.modules, "workflows.run_docker_server", docker_mod)
    monkeypatch.setitem(sys.modules, "workflows.run_local_server", local_mod)


class TestServerCommand:
    def test_docker_mode_invokes_docker_launcher(self, monkeypatch):
        calls = {}

        def fake_docker(model_spec, runtime_config, setup_config, json_fpath):
            calls["args"] = (model_spec, runtime_config, setup_config, json_fpath)
            return {"container_id": "abc"}

        _install_fake_launchers(monkeypatch, docker=fake_docker)
        spec = ServerLaunchSpec(
            mode=ServerMode.DOCKER,
            model_spec="ms",
            runtime_config="rc",
            setup_config="sc",
            json_fpath="/j.json",
        )
        result = ServerCommand(spec).execute()
        assert result.return_code == 0
        assert result.payload == {"container_id": "abc"}
        assert calls["args"] == ("ms", "rc", "sc", "/j.json")

    def test_local_mode_uses_local_launcher_arg_order(self, monkeypatch):
        # run_local_server takes (model_spec, runtime_config, json_fpath,
        # setup_config) -- json_fpath/setup_config are swapped vs the docker
        # launcher, so this guards ServerCommand's per-mode arg wiring.
        calls = {}

        def fake_local(model_spec, runtime_config, json_fpath, setup_config):
            calls["args"] = (model_spec, runtime_config, json_fpath, setup_config)
            return {"port": 8000}

        _install_fake_launchers(monkeypatch, local=fake_local)
        spec = ServerLaunchSpec(
            mode=ServerMode.LOCAL,
            model_spec="ms",
            runtime_config="rc",
            setup_config="sc",
            json_fpath="/j.json",
        )
        result = ServerCommand(spec).execute()
        assert result.return_code == 0
        assert calls["args"] == ("ms", "rc", "/j.json", "sc")

    def test_string_mode_is_coerced_to_enum(self):
        spec = ServerLaunchSpec(
            mode="docker",
            model_spec=None,
            runtime_config=None,
            setup_config=None,
        )
        assert spec.mode is ServerMode.DOCKER

    def test_unknown_mode_raises_at_construction(self):
        with pytest.raises(ValueError, match="unknown server mode"):
            ServerLaunchSpec(
                mode="bogus",
                model_spec=None,
                runtime_config=None,
                setup_config=None,
            )

    def test_launcher_exception_is_caught(self, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("no device")

        _install_fake_launchers(monkeypatch, docker=boom)
        spec = ServerLaunchSpec(
            mode=ServerMode.DOCKER,
            model_spec=None,
            runtime_config=None,
            setup_config=None,
        )
        result = ServerCommand(spec).execute()
        assert result.return_code == 1
        assert "no device" in result.error


def _install_fake_venv_stack(
    monkeypatch,
    *,
    venv_type,
    venv_python="/venv/bin/python",
    setup_ok=True,
    run_rc=0,
    recorder=None,
):
    """Register a fake ``VenvProvisioner`` and stub ``proc.run_command`` so
    VenvCommand resolves a venv + runs a subprocess without touching the disk.
    """

    class _FakeProvisioner:
        def __init__(self):
            self.setup_calls = []

        def has_venv(self, vt):
            return vt == venv_type

        def venv_path(self, vt):
            return Path(venv_python).parent.parent

        def venv_python(self, vt):
            return venv_python

        def provision(self, vt, model_spec=None):
            self.setup_calls.append(model_spec)
            return setup_ok

    provisioner = _FakeProvisioner()

    def _run_command(command, logger=None, env=None, **kwargs):
        if recorder is not None:
            recorder["command"] = command
            recorder["env"] = env
        return run_rc

    monkeypatch.setattr("workflow_module.venv_provisioner._provisioner", provisioner)
    monkeypatch.setattr("workflow_module.proc.run_command", _run_command)
    return provisioner


class TestVenvCommand:
    def test_runs_argv_in_resolved_venv_python(self, monkeypatch):
        from workflows.workflow_types import WorkflowVenvType

        rec = {}
        config = _install_fake_venv_stack(
            monkeypatch,
            venv_type=WorkflowVenvType.WORKFLOW_RUN_SCRIPT,
            venv_python="/venv/bin/python",
            recorder=rec,
        )
        cmd = VenvCommand(
            WorkflowVenvType.WORKFLOW_RUN_SCRIPT,
            ["run_workflows.py", "--workflow", "release"],
            model_spec="ms",
        )
        result = cmd.execute()
        assert result.return_code == 0
        assert rec["command"] == [
            "/venv/bin/python",
            "run_workflows.py",
            "--workflow",
            "release",
        ]
        # venv provisioned with the forwarded model_spec before running.
        assert config.setup_calls == ["ms"]

    def test_default_name_reflects_venv_type(self):
        from workflows.workflow_types import WorkflowVenvType

        cmd = VenvCommand(WorkflowVenvType.WORKFLOW_RUN_SCRIPT, ["x.py"])
        assert cmd.name == "venv[WORKFLOW_RUN_SCRIPT]"
        assert (
            VenvCommand(WorkflowVenvType.WORKFLOW_RUN_SCRIPT, ["x.py"], label="w").name
            == "w"
        )

    def test_env_is_merged_over_os_environ(self, monkeypatch):
        from workflows.workflow_types import WorkflowVenvType

        monkeypatch.setenv("PATH", "/usr/bin")
        rec = {}
        _install_fake_venv_stack(
            monkeypatch,
            venv_type=WorkflowVenvType.WORKFLOW_RUN_SCRIPT,
            recorder=rec,
        )
        VenvCommand(
            WorkflowVenvType.WORKFLOW_RUN_SCRIPT,
            ["x.py"],
            env={"TT_RUN_COMMAND": "python run.py"},
        ).execute()
        assert rec["env"]["TT_RUN_COMMAND"] == "python run.py"
        assert rec["env"]["PATH"] == "/usr/bin"  # inherited

    def test_setup_failure_skips_run(self, monkeypatch):
        from workflows.workflow_types import WorkflowVenvType

        rec = {}
        _install_fake_venv_stack(
            monkeypatch,
            venv_type=WorkflowVenvType.WORKFLOW_RUN_SCRIPT,
            setup_ok=False,
            recorder=rec,
        )
        result = VenvCommand(WorkflowVenvType.WORKFLOW_RUN_SCRIPT, ["x.py"]).execute()
        assert result.return_code == 1
        assert "provision" in result.error
        assert rec == {}  # run_command never reached

    def test_nonzero_exit_code_propagates(self, monkeypatch):
        from workflows.workflow_types import WorkflowVenvType

        _install_fake_venv_stack(
            monkeypatch,
            venv_type=WorkflowVenvType.WORKFLOW_RUN_SCRIPT,
            run_rc=2,
        )
        result = VenvCommand(WorkflowVenvType.WORKFLOW_RUN_SCRIPT, ["x.py"]).execute()
        assert result.return_code == 2
        assert not result.succeeded

    def test_none_venv_type_runs_current_interpreter(self, monkeypatch):
        import sys

        rec = {}
        # Only workflows.utils is needed; VENV_CONFIGS must NOT be touched.
        _install_fake_venv_stack(
            monkeypatch,
            venv_type="unused",
            recorder=rec,
        )
        cmd = VenvCommand(None, ["run_agentic.py", "--workflow", "agentic"])
        result = cmd.execute()
        assert result.return_code == 0
        # Runs in the current interpreter, no venv provisioning.
        assert rec["command"] == [
            sys.executable,
            "run_agentic.py",
            "--workflow",
            "agentic",
        ]
        assert cmd.name == "venv[current]"

    def test_unknown_venv_type_returns_error(self, monkeypatch):
        from workflows.workflow_types import WorkflowVenvType

        # Fake stack only registers WORKFLOW_RUN_SCRIPT; ask for a different type.
        _install_fake_venv_stack(
            monkeypatch,
            venv_type=WorkflowVenvType.WORKFLOW_RUN_SCRIPT,
        )
        result = VenvCommand(WorkflowVenvType.EVALS_COMMON, ["x.py"]).execute()
        assert result.return_code == 1
        assert "no venv config" in result.error


class TestSummaryCommand:
    def test_success_returns_payload(self, monkeypatch, tmp_path):
        import workflow_module.summary_report as sr

        fake_result = SimpleNamespace(markdown_path=tmp_path / "summary.md")
        monkeypatch.setattr(sr, "summarize_container", lambda c, o: fake_result)
        cmd = SummaryCommand(container_dir=tmp_path, summary_output_dir=tmp_path / "s")
        result = cmd.execute()
        assert result.return_code == 0
        assert result.payload is fake_result

    def test_no_reports_returns_error(self, monkeypatch):
        import workflow_module.summary_report as sr

        monkeypatch.setattr(sr, "summarize_container", lambda c, o: None)
        cmd = SummaryCommand(container_dir="/x", summary_output_dir="/y")
        result = cmd.execute()
        assert result.return_code == 1
        assert result.error == "no_run_reports"

    def test_exception_is_caught(self, monkeypatch):
        import workflow_module.summary_report as sr

        def _boom(c, o):
            raise RuntimeError("disk full")

        monkeypatch.setattr(sr, "summarize_container", _boom)
        cmd = SummaryCommand(container_dir="/x", summary_output_dir="/y")
        result = cmd.execute()
        assert result.return_code == 1
        assert "disk full" in result.error


def _startup_failed(error, startup_error=None):
    """tt-media-server's /health body after a failed startup."""
    body = {
        "detail": "Model startup failed",
        "status": "unhealthy",
        "ever_ready": False,
        "startup_failed": True,
        "startup_seconds": 12.0,
        "error": error,
    }
    if startup_error is not None:
        body["startup_error"] = startup_error
    return body


class TestServerCommandBootRetry:
    """TT_SERVER_BOOT_ATTEMPTS opt-in retry for intermittent bring-up failures.

    Galaxy bring-up can hit an intermittent device stall during the model's prefill
    warmup sweep; a single stall otherwise fails a whole release run. Retry is opt-in
    so the default path keeps launching exactly once and never polls.
    """

    def test_healthy_launch_is_not_retried(self, monkeypatch):
        monkeypatch.delenv("TT_SERVER_BOOT_ATTEMPTS", raising=False)
        attempts = []

        def fake_local(model_spec, runtime_config, json_fpath, setup_config):
            attempts.append(1)
            # Names a port but no existing log file: the handle is unobservable, so
            # readiness is skipped rather than polled to the timeout.
            return {"pid": 1, "service_port": "8000"}

        _install_fake_launchers(monkeypatch, local=fake_local)
        spec = ServerLaunchSpec(
            mode=ServerMode.LOCAL,
            model_spec="ms",
            runtime_config="rc",
            setup_config="sc",
            json_fpath="/j.json",
        )
        result = ServerCommand(spec).execute()
        assert result.return_code == 0
        assert len(attempts) == 1

    def test_retry_is_on_by_default(self, monkeypatch):
        monkeypatch.delenv("TT_SERVER_BOOT_ATTEMPTS", raising=False)
        attempts = []

        def flaky_local(model_spec, runtime_config, json_fpath, setup_config):
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("device hang during warmup")
            return {"ok": "local"}

        _install_fake_launchers(monkeypatch, local=flaky_local)
        spec = ServerLaunchSpec(
            mode=ServerMode.LOCAL,
            model_spec="ms",
            runtime_config="rc",
            setup_config="sc",
            json_fpath="/j.json",
        )
        result = ServerCommand(spec).execute()
        assert result.return_code == 0
        assert len(attempts) == 2

    def test_attempts_can_be_forced_back_to_one(self, monkeypatch):
        monkeypatch.setenv("TT_SERVER_BOOT_ATTEMPTS", "1")
        attempts = []

        def always_fails(model_spec, runtime_config, json_fpath, setup_config):
            attempts.append(1)
            raise RuntimeError("device hang during warmup")

        _install_fake_launchers(monkeypatch, local=always_fails)
        spec = ServerLaunchSpec(
            mode=ServerMode.LOCAL,
            model_spec="ms",
            runtime_config="rc",
            setup_config="sc",
            json_fpath="/j.json",
        )
        result = ServerCommand(spec).execute()
        assert result.return_code == 1
        assert len(attempts) == 1

    def test_retries_launcher_exception_then_succeeds(self, monkeypatch):
        monkeypatch.setenv("TT_SERVER_BOOT_ATTEMPTS", "2")
        attempts = []

        def flaky_local(model_spec, runtime_config, json_fpath, setup_config):
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("device hang during warmup")
            # No pid/port -> unobservable handle -> readiness wait is skipped.
            return {"ok": "local"}

        _install_fake_launchers(monkeypatch, local=flaky_local)
        spec = ServerLaunchSpec(
            mode=ServerMode.LOCAL,
            model_spec="ms",
            runtime_config="rc",
            setup_config="sc",
            json_fpath="/j.json",
        )
        result = ServerCommand(spec).execute()
        assert result.return_code == 0
        assert len(attempts) == 2

    def test_gives_up_after_configured_attempts(self, monkeypatch):
        monkeypatch.setenv("TT_SERVER_BOOT_ATTEMPTS", "3")
        attempts = []

        def always_fails(model_spec, runtime_config, json_fpath, setup_config):
            attempts.append(1)
            raise RuntimeError("device hang during warmup")

        _install_fake_launchers(monkeypatch, local=always_fails)
        spec = ServerLaunchSpec(
            mode=ServerMode.LOCAL,
            model_spec="ms",
            runtime_config="rc",
            setup_config="sc",
            json_fpath="/j.json",
        )
        result = ServerCommand(spec).execute()
        assert result.return_code == 1
        assert len(attempts) == 3
        assert "device hang during warmup" in result.error

    @pytest.mark.parametrize("mode", [ServerMode.DOCKER, ServerMode.LOCAL])
    @pytest.mark.parametrize(("return_code", "expected"), [(None, True), (17, False)])
    def test_process_handle_reports_server_liveness(self, mode, return_code, expected):
        process = SimpleNamespace(poll=lambda: return_code)
        spec = ServerLaunchSpec(
            mode=mode,
            model_spec=None,
            runtime_config=None,
            setup_config=None,
        )

        assert _server_is_alive(spec, {"process": process}) is expected

    def test_exited_docker_process_retries_without_waiting_for_timeout(
        self, monkeypatch, tmp_path
    ):
        import urllib.error
        import urllib.request
        import workflow_module.commands as commands

        monkeypatch.setenv("TT_SERVER_BOOT_ATTEMPTS", "2")
        log_path = tmp_path / "server.log"
        log_path.write_text("fatal startup error\n")
        attempts = []

        def exited_docker(*args, **kwargs):
            attempts.append(1)
            return {
                "process": SimpleNamespace(poll=lambda: 1),
                "service_port": "8000",
                "docker_log_file_path": str(log_path),
            }

        def unavailable(*args, **kwargs):
            raise urllib.error.URLError("not listening")

        _install_fake_launchers(monkeypatch, docker=exited_docker)
        monkeypatch.setattr(urllib.request, "urlopen", unavailable)
        monkeypatch.setattr(commands, "_teardown_server", lambda *args: None)
        monkeypatch.setattr(
            "time.sleep",
            lambda seconds: pytest.fail("dead process must not sleep until timeout"),
        )
        spec = ServerLaunchSpec(
            mode=ServerMode.DOCKER,
            model_spec="ms",
            runtime_config="rc",
            setup_config="sc",
            json_fpath="/j.json",
        )

        result = ServerCommand(spec).execute()

        assert result.return_code == 1
        assert len(attempts) == 2
        assert result.error.endswith("server process exited during startup")

    def test_fatal_warmup_log_marker_fails_without_waiting_for_timeout(
        self, monkeypatch, tmp_path
    ):
        import urllib.error
        import urllib.request
        import workflow_module.commands as commands

        monkeypatch.setenv("TT_SERVER_BOOT_ATTEMPTS", "2")
        log_path = tmp_path / "server.log"
        log_path.write_text(
            "[WorkerManager] Worker warmup failed; stopping all spawned workers\n"
        )
        attempts = []

        def running_docker(*args, **kwargs):
            attempts.append(1)
            return {
                "process": SimpleNamespace(poll=lambda: None),
                "service_port": "8000",
                "docker_log_file_path": str(log_path),
            }

        def unavailable(*args, **kwargs):
            raise urllib.error.URLError("503 Service Unavailable")

        _install_fake_launchers(monkeypatch, docker=running_docker)
        monkeypatch.setattr(urllib.request, "urlopen", unavailable)
        monkeypatch.setattr(commands, "_teardown_server", lambda *args: None)
        monkeypatch.setattr(
            "time.sleep",
            lambda seconds: pytest.fail(
                "fatal warmup failure must not sleep until timeout"
            ),
        )
        spec = ServerLaunchSpec(
            mode=ServerMode.DOCKER,
            model_spec="ms",
            runtime_config="rc",
            setup_config="sc",
            json_fpath="/j.json",
        )

        result = ServerCommand(spec).execute()

        assert result.return_code == 1
        assert len(attempts) == 2
        assert "worker warmup failed during startup" in result.error

    @pytest.mark.parametrize(
        "body, reason",
        [
            pytest.param(
                {"status": "unhealthy", "error": "worker 0 is dead"},
                "worker 0 is dead",
                id="dead_worker",
            ),
            pytest.param(
                {"status": "unhealthy", "error": "no workers are alive"},
                "no workers are alive",
                id="no_workers_alive",
            ),
            pytest.param(
                _startup_failed(
                    "no workers are alive", "[Errno 13] Permission denied: 'd'"
                ),
                "[Errno 13] Permission denied: 'd'",
                id="startup_failed",
            ),
            pytest.param(
                _startup_failed(
                    "startup timed out",
                    "not ready after 600 seconds (startup_timeout_seconds)",
                ),
                "not ready after 600 seconds (startup_timeout_seconds)",
                id="startup_timed_out",
            ),
            pytest.param(
                _startup_failed("no workers are alive", "device error\n  at open\n"),
                "device error at open",
                id="reason_on_one_line",
            ),
            pytest.param(
                _startup_failed("startup timed out"),
                "startup timed out",
                id="startup_failed_without_reason",
            ),
        ],
    )
    def test_fatal_health_error_payload_fails_without_waiting_for_timeout(
        self, monkeypatch, tmp_path, body, reason
    ):
        import io
        import json
        import urllib.error
        import urllib.request
        import workflow_module.commands as commands

        monkeypatch.setenv("TT_SERVER_BOOT_ATTEMPTS", "2")
        log_path = tmp_path / "server.log"
        log_path.write_text("starting server\n")
        attempts = []

        def running_docker(*args, **kwargs):
            attempts.append(1)
            return {
                "process": SimpleNamespace(poll=lambda: None),
                "service_port": "8000",
                "docker_log_file_path": str(log_path),
            }

        def fatal_503(*args, **kwargs):
            raise urllib.error.HTTPError(
                "http://127.0.0.1:8000/health",
                503,
                "Service Unavailable",
                {},
                io.BytesIO(json.dumps(body).encode()),
            )

        _install_fake_launchers(monkeypatch, docker=running_docker)
        monkeypatch.setattr(urllib.request, "urlopen", fatal_503)
        monkeypatch.setattr(commands, "_teardown_server", lambda *args: None)
        monkeypatch.setattr(
            "time.sleep",
            lambda seconds: pytest.fail(
                "fatal health response must not sleep until timeout"
            ),
        )
        spec = ServerLaunchSpec(
            mode=ServerMode.DOCKER,
            model_spec="ms",
            runtime_config="rc",
            setup_config="sc",
            json_fpath="/j.json",
        )

        result = ServerCommand(spec).execute()

        assert result.return_code == 1
        assert len(attempts) == 2
        assert f"server reported fatal health error ({reason})" in result.error


# tt-media-server's /health body while the model is loading.
_LOADING = {
    "detail": "Model is not ready",
    "ever_ready": False,
    "startup_failed": False,
    "startup_seconds": 1500.0,
}


def _health_error(code, body):
    import io
    import json
    import urllib.error

    if not isinstance(body, bytes):
        body = json.dumps(body).encode()
    return urllib.error.HTTPError(
        "http://127.0.0.1:8000/health", code, "", {}, io.BytesIO(body)
    )


class TestNotReadyAnswersKeepTheWaitGoing:
    """/health answers that say "not ready" without saying the startup failed."""

    @pytest.mark.parametrize(
        "code, body",
        [
            pytest.param(405, _LOADING, id="loading"),
            pytest.param(405, {"detail": "Model is not ready"}, id="older_server"),
            # Once a worker was ready the server restarts failed ones itself.
            pytest.param(
                503,
                {
                    "detail": "Service unavailable: No workers available.",
                    "ever_ready": True,
                    "startup_failed": False,
                    "startup_seconds": 600.0,
                },
                id="worker_lost_after_ready",
            ),
            pytest.param(503, b"Service Unavailable", id="not_json"),
        ],
    )
    def test_answer_is_not_fatal(self, code, body):
        from workflow_module.commands import _fatal_health_error

        assert _fatal_health_error(_health_error(code, body)) is None

    def test_wait_goes_on_while_the_model_is_loading(self, monkeypatch, tmp_path):
        import urllib.request
        from workflow_module.commands import _wait_until_ready

        monkeypatch.setenv("TT_SERVER_BOOT_ATTEMPTS", "2")
        log_path = tmp_path / "server.log"
        log_path.write_text("starting server\n")
        payload = {
            "process": SimpleNamespace(poll=lambda: None),
            "service_port": "8000",
            "docker_log_file_path": str(log_path),
        }
        polls = []

        class Ready:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def health(*args, **kwargs):
            polls.append(1)
            if len(polls) <= 3:
                raise _health_error(405, _LOADING)
            return Ready()

        monkeypatch.setattr(urllib.request, "urlopen", health)
        monkeypatch.setattr("time.sleep", lambda seconds: None)
        spec = ServerLaunchSpec(
            mode=ServerMode.DOCKER,
            model_spec="ms",
            runtime_config="rc",
            setup_config="sc",
        )

        assert _wait_until_ready(spec, payload) is None
        assert len(polls) == 4


def _llm_spec(*, version="0.16.0", tensor_cache_timeout=5400.0, engine="vLLM"):
    return SimpleNamespace(
        version=version,
        inference_engine=engine,
        device_model_spec=SimpleNamespace(tensor_cache_timeout=tensor_cache_timeout),
    )


def _docker_setup(**host_storage):
    fields = dict.fromkeys(
        (
            "host_model_volume_root",
            "host_hf_cache",
            "host_weights_dir",
            "host_model_weights_mount_dir",
        )
    )
    fields.update(host_storage)
    return SimpleNamespace(**fields)


class TestReadinessTimeout:
    """The readiness wait honours the model's own first-boot budget (#5363)."""

    def test_uses_tensor_cache_timeout_plus_boot_overhead(self, monkeypatch):
        from workflow_module.commands import _readiness_timeout

        monkeypatch.delenv("TT_SERVER_READY_TIMEOUT_SECONDS", raising=False)
        # Same deadline the Helm chart gives the deployment.
        assert _readiness_timeout(_llm_spec(tensor_cache_timeout=5400.0)) == 7200.0

    def test_env_override_wins(self, monkeypatch):
        from workflow_module.commands import _readiness_timeout

        monkeypatch.setenv("TT_SERVER_READY_TIMEOUT_SECONDS", "900")
        assert _readiness_timeout(_llm_spec()) == 900.0

    def test_invalid_env_falls_back_to_model_budget(self, monkeypatch):
        from workflow_module.commands import _readiness_timeout

        monkeypatch.setenv("TT_SERVER_READY_TIMEOUT_SECONDS", "soon")
        assert _readiness_timeout(_llm_spec(tensor_cache_timeout=3600.0)) == 5400.0

    @pytest.mark.parametrize(
        "model_spec", ["ms", None, _llm_spec(tensor_cache_timeout=0)]
    )
    def test_falls_back_to_one_hour_without_a_usable_budget(
        self, monkeypatch, model_spec
    ):
        from workflow_module.commands import _readiness_timeout

        monkeypatch.delenv("TT_SERVER_READY_TIMEOUT_SECONDS", raising=False)
        assert _readiness_timeout(model_spec) == 3600.0


class TestNoRetryAfterTimeoutOnNonResumableDownload:
    """A pre-v0.19.0 vLLM image skips the download when the weights dir is
    non-empty, so retrying a boot the timeout cut off fails on incomplete weights."""

    def _run(self, monkeypatch, *, model_spec, setup_config, ready_error):
        from workflow_module import commands

        monkeypatch.setenv("TT_SERVER_BOOT_ATTEMPTS", "2")
        attempts = []

        def launch(*args, **kwargs):
            attempts.append(1)
            return {"container_name": None}

        _install_fake_launchers(monkeypatch, docker=launch)
        monkeypatch.setattr(commands, "_wait_until_ready", lambda *a: ready_error)
        monkeypatch.setattr(commands, "_teardown_server", lambda *a: None)
        spec = ServerLaunchSpec(
            mode=ServerMode.DOCKER,
            model_spec=model_spec,
            runtime_config="rc",
            setup_config=setup_config,
            json_fpath="/j.json",
        )
        return ServerCommand(spec).execute(), attempts

    def test_timeout_on_old_image_with_container_download_is_not_retried(
        self, monkeypatch
    ):
        result, attempts = self._run(
            monkeypatch,
            model_spec=_llm_spec(version="0.16.0"),
            setup_config=_docker_setup(),
            ready_error="timed out after 7200s waiting for http://127.0.0.1:8000/health",
        )
        assert result.return_code == 1
        assert len(attempts) == 1
        assert result.error.startswith("server bring-up failed after 1 attempt(s)")

    @pytest.mark.parametrize(
        "model_spec,setup_config",
        [
            # Weights downloaded on the host: resumable, so a retry can succeed.
            (_llm_spec(version="0.16.0"), _docker_setup(host_model_volume_root="/v")),
            (_llm_spec(version="0.16.0"), _docker_setup(host_hf_cache="/hf")),
            # Existing weights mounted read-only (MODEL_SOURCE=local with
            # MODEL_WEIGHTS_DIR): the container gets MODEL_WEIGHTS_DIR, no download.
            (
                _llm_spec(version="0.16.0"),
                _docker_setup(host_model_weights_mount_dir="/weights"),
            ),
            # Images from v0.19.0 on resume the download themselves.
            (_llm_spec(version="0.19.0"), _docker_setup()),
            # Media images use a different launcher.
            (_llm_spec(version="0.16.0", engine="media"), _docker_setup()),
        ],
    )
    def test_timeout_is_still_retried_when_the_download_can_resume(
        self, monkeypatch, model_spec, setup_config
    ):
        result, attempts = self._run(
            monkeypatch,
            model_spec=model_spec,
            setup_config=setup_config,
            ready_error="timed out after 7200s waiting for http://127.0.0.1:8000/health",
        )
        assert result.return_code == 1
        assert len(attempts) == 2

    def test_timeout_with_local_model_source_weights_is_still_retried(
        self, monkeypatch, tmp_path
    ):
        # MODEL_SOURCE=local + MODEL_WEIGHTS_DIR sets none of --host-volume,
        # --host-hf-cache or --host-weights-dir, but the container gets the
        # mounted weights through MODEL_WEIGHTS_DIR and downloads nothing.
        from workflows.setup_host import SetupConfig

        weights_dir = tmp_path / "local_weights"
        weights_dir.mkdir()
        monkeypatch.setenv("MODEL_WEIGHTS_DIR", str(weights_dir))
        model_spec = _llm_spec(version="0.16.0")
        model_spec.impl = SimpleNamespace(impl_id="tt_transformers")
        model_spec.model_name = "Llama-3.1-70B-Instruct"
        setup_config = SetupConfig(model_spec=model_spec, model_source="local")
        assert setup_config.host_model_weights_mount_dir == weights_dir

        result, attempts = self._run(
            monkeypatch,
            model_spec=model_spec,
            setup_config=setup_config,
            ready_error="timed out after 7200s waiting for http://127.0.0.1:8000/health",
        )
        assert len(attempts) == 2

    def test_device_hang_on_old_image_is_still_retried(self, monkeypatch):
        result, attempts = self._run(
            monkeypatch,
            model_spec=_llm_spec(version="0.16.0"),
            setup_config=_docker_setup(),
            ready_error="device hang detected during startup ('Timeout detected')",
        )
        assert len(attempts) == 2


class TestTeardownStopTimeout:
    """`docker stop` at teardown takes the entry's own stop timeout, if it sets one."""

    def _stop_call(self, monkeypatch, model_spec, payload):
        import subprocess

        import workflow_module.commands as commands

        calls = []
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda command, **kwargs: calls.append((command, kwargs)),
        )
        commands._teardown_server(
            ServerLaunchSpec(
                mode=ServerMode.DOCKER,
                model_spec=model_spec,
                runtime_config=None,
                setup_config=None,
            ),
            payload,
        )
        (call,) = calls
        return call

    @pytest.mark.parametrize(
        "model_spec",
        [
            None,
            "ms",
            SimpleNamespace(device_model_spec=SimpleNamespace()),
            SimpleNamespace(
                device_model_spec=SimpleNamespace(docker_stop_timeout=None)
            ),
        ],
    )
    def test_default_is_dockers_own_timeout(self, monkeypatch, model_spec):
        command, kwargs = self._stop_call(
            monkeypatch, model_spec, {"container_name": "server-1"}
        )
        assert command == ["docker", "stop", "server-1"]
        assert kwargs["timeout"] == 120

    def test_entry_with_a_stop_timeout_gets_it_and_time_to_use_it(self, monkeypatch):
        model_spec = SimpleNamespace(
            device_model_spec=SimpleNamespace(docker_stop_timeout=960)
        )
        command, kwargs = self._stop_call(
            monkeypatch, model_spec, {"container_id": "abc123"}
        )
        assert command == ["docker", "stop", "-t", "960", "abc123"]
        # `docker stop` must not be given up on before the container's own timeout.
        assert kwargs["timeout"] == 960 + 120

    def test_local_server_gets_the_entrys_stop_timeout_between_its_signals(
        self, monkeypatch
    ):
        """A local server that needs a second to stop is not killed 5 s later when its
        entry names a stop timeout, and is not waited for once it is gone."""
        import subprocess
        import sys
        import time

        import workflow_module.commands as commands

        code = (
            "import signal, sys, time\n"
            "def stop(*_):\n"
            "    time.sleep(1.0)\n"
            "    sys.exit(0)\n"
            "signal.signal(signal.SIGTERM, stop)\n"
            "print('up', flush=True)\n"
            "time.sleep(60)\n"
        )
        process = subprocess.Popen(
            [sys.executable, "-c", code], start_new_session=True, stdout=subprocess.PIPE
        )
        assert process.stdout.readline().strip() == b"up"
        # Reap it as soon as it ends, as the launcher that owns it would: /proc/<pid>
        # stays while a zombie is left.
        import threading

        threading.Thread(target=process.wait, daemon=True).start()
        started = time.monotonic()
        commands._teardown_server(
            ServerLaunchSpec(
                mode=ServerMode.LOCAL,
                model_spec=SimpleNamespace(
                    device_model_spec=SimpleNamespace(docker_stop_timeout=960)
                ),
                runtime_config=None,
                setup_config=None,
            ),
            {"pid": process.pid},
        )
        elapsed = time.monotonic() - started
        process.wait(timeout=10)
        process.stdout.close()
        assert process.returncode == 0
        assert elapsed < 30
