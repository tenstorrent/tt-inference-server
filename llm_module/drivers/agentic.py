# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

"""Driver adapters for v2 agentic eval harnesses."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional

from utils.model_naming import slugify_model_id
from workflow_module.engine_types import EvalLimitMode

from llm_module.request_overrides import (
    agent_kwargs_with_request_body,
    resolve_request_body,
)
from ..agentic import automation_bench
from ..agentic.harbor import HarborRunConfig, harbor_python, run as run_harbor
from ..agentic.agent_no_network import prepare_agent_no_network_dataset
from ..agentic.task_git_reset import (
    check_environment,
    check_harbor_docker_waits,
    prepare_task_git_reset_dataset,
)
from ..agentic.solve_audit import SolveAudit
from ..agentic.dataset_task_names import TaskNamesNotFoundError, check_task_names
from ..agentic.local_datasets import prepare_local_dataset
from ..config import DriverContext, LLMRunConfig, ServerConnection
from ..parsers.agentic import AgenticEvalParser
from .base import DriverResult, LLMDriver

logger = logging.getLogger(__name__)

# Return code of a run that stopped before Harbor because requested task names
# are not in the dataset (score_requested_tasks).
TASK_NAMES_NOT_FOUND_RC = 2


def _openai_model_name(model: str, provider: str = "openai") -> str:
    """Add the provider prefix to the server's model ID.

    The default selects LiteLLM's OpenAI provider. The server model ID may
    itself begin with ``openai/``; then ``openai/openai/...`` is intentional:
    the first segment selects the provider and the remainder is sent unchanged
    to the server.
    """
    return f"{provider}/{model}"


def _runtime_environment_env(configured_env: dict[str, str]) -> dict[str, str]:
    """Add runtime credentials only for compose tasks that need interpolation."""
    environment_env = dict(configured_env)
    if "TAU2_USER_MODEL" not in environment_env:
        return environment_env
    for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
        value = os.getenv(key)
        if value:
            environment_env.setdefault(key, value)
    return environment_env


def _solve_audit(cfg: Any) -> Optional[SolveAudit]:
    """HarborEvalConfig.audit_solves: what the agent could reach, for the audit."""
    if not getattr(cfg, "audit_solves", False):
        return None
    return SolveAudit(
        agent_network=not getattr(cfg, "agent_no_network", False),
        future_history=getattr(cfg, "dataset", None) == "scale-ai/swe-bench-pro"
        and not getattr(cfg, "swe_bench_pro_history_cut", False),
    )


class AgenticEvalDriver(LLMDriver):
    """Base adapter for one configured agentic eval task."""

    name = "agentic"

    def __init__(self, task: Any, *, runtime_config: Any = None) -> None:
        self.task = task
        self.runtime_config = runtime_config
        self.venv_python = _agentic_venv_python()
        # Set at the start of run(); stamped onto the harness job/output folder
        # so a re-run into the same logs dir does not collide with the previous
        # run's folder (harbor/sweagent refuse to start in an existing one).
        self._run_stamp: Optional[str] = None
        # score_requested_tasks: the trials the run was asked for (the score's
        # denominator), and why the run failed before it started.
        self._n_expected_trials: Optional[int] = None
        self._failure_error: Optional[str] = None
        self._parser = AgenticEvalParser(
            task_name=task.task_name,
            score=task.score,
            limit_mode=_get_limit_mode(runtime_config),
            priority=getattr(task, "priority", "must"),
        )

    def result_path(self, server: ServerConnection, context: DriverContext) -> Path:
        output_dir = _agentic_output_dir(
            context.output_dir,
            server.model,
            self.task,
            release_layout=context.agentic_release_layout,
            run_stamp=self._run_stamp,
        )
        return output_dir / "result.json"

    def failure_block(self, *, return_code: int, device: str = ""):
        return self._parser.failure_block(
            return_code=return_code, device=device, error=self._failure_error
        )

    def _load_result(
        self,
        rc: int,
        result_path: Path,
    ) -> DriverResult:
        if rc != 0:
            return DriverResult(return_code=rc, raw=None, raw_path=None)
        if not result_path.exists():
            raise RuntimeError(
                f"Result JSON not found at {result_path} after rc=0 for "
                f"task {self.task.task_name!r}."
            )
        with result_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        self._parser = AgenticEvalParser(
            task_name=self.task.task_name,
            score=self.task.score,
            result_path=result_path,
            limit_mode=_get_limit_mode(self.runtime_config),
            priority=getattr(self.task, "priority", "must"),
            score_all_trials=getattr(
                getattr(self.task, "agentic_eval_config", None),
                "score_all_trials",
                False,
            ),
            n_expected_trials=self._n_expected_trials,
            solve_audit=_solve_audit(getattr(self.task, "agentic_eval_config", None)),
        )
        return DriverResult(return_code=rc, raw=raw, raw_path=result_path)


class HarborAgenticDriver(AgenticEvalDriver):
    """Runs one agentic eval task through Harbor.

    One driver for every agentic benchmark: terminal-bench, tau3-bench, and
    SWE-bench differ only in the dataset/agent/environment Harbor is pointed at.
    """

    name = "harbor"

    def run(
        self,
        config: LLMRunConfig,
        server: ServerConnection,
        context: DriverContext,
    ) -> DriverResult:
        n_tasks = resolve_n_tasks(self.task, self.runtime_config)
        if n_tasks == 0:
            logger.info(
                "Skipping agentic task %s: n_tasks=0 for this limit mode",
                self.task.task_name,
            )
            return DriverResult(return_code=0, raw=None, raw_path=None)
        self._run_stamp = _run_timestamp()
        _cfg = self.task.agentic_eval_config
        logger.info(
            "[agentic] starting %r: n_tasks=%s n_concurrent=%s agent=%s dataset=%s model=%s",
            self.task.task_name,
            n_tasks,
            _n_concurrent_trials(_cfg),
            getattr(_cfg, "agent", "?"),
            getattr(_cfg, "dataset", "?"),
            getattr(_cfg, "model", None),
        )
        run_config = build_harbor_config(
            self.task,
            server,
            context,
            runtime_config=self.runtime_config,
            n_tasks=n_tasks,
            venv_python=self.venv_python,
            run_stamp=self._run_stamp,
        )
        if getattr(_cfg, "score_requested_tasks", False):
            self._n_expected_trials = requested_trials(run_config)
            try:
                check_task_names(
                    run_config.dataset,
                    run_config.dataset_ref,
                    run_config.task_names,
                    harbor_python(run_config),
                )
            except TaskNamesNotFoundError as e:
                logger.error("[agentic] %r not run: %s", self.task.task_name, e)
                self._failure_error = str(e)
                return DriverResult(
                    return_code=TASK_NAMES_NOT_FOUND_RC, raw=None, raw_path=None
                )
        dataset_path = prepare_local_dataset(
            run_config.dataset, harbor_python(run_config)
        )
        if dataset_path is not None:
            logger.info(
                "[agentic] %r runs %s from the local copy at %s",
                self.task.task_name,
                run_config.dataset,
                dataset_path,
            )
            run_config = replace(run_config, dataset_path=dataset_path)
        if run_config.agent_no_network:
            run_config = _agent_no_network_config(run_config, dataset_path)
        if run_config.task_git_reset:
            run_config = _task_git_reset_config(run_config, dataset_path)
        rc = run_harbor(run_config)
        return self._load_result(rc, self.result_path(server, context))


class AutomationBenchAgenticDriver(AgenticEvalDriver):
    """Runs zapier/AutomationBench's ``auto-bench`` CLI against the endpoint.

    Its tools are simulated in-process, so there is no Harbor job: the driver
    provisions the AUTOMATION_BENCH venv on first use, runs one auto-bench
    process, and the runner rewrites its export as a Harbor-shaped
    ``result.json`` for :class:`AgenticEvalParser`.
    """

    name = "automation_bench"

    def run(
        self,
        config: LLMRunConfig,
        server: ServerConnection,
        context: DriverContext,
    ) -> DriverResult:
        n_tasks = resolve_n_tasks(self.task, self.runtime_config)
        if n_tasks == 0:
            logger.info(
                "Skipping agentic task %s: n_tasks=0 for this limit mode",
                self.task.task_name,
            )
            return DriverResult(return_code=0, raw=None, raw_path=None)
        self._run_stamp = _run_timestamp()
        run_config = build_automation_bench_config(
            self.task,
            server,
            context,
            runtime_config=self.runtime_config,
            n_tasks=n_tasks,
            run_stamp=self._run_stamp,
        )
        logger.info(
            "[agentic] starting %r: domains=%s n_tasks=%s max_concurrent=%s model=%s",
            self.task.task_name,
            run_config.domains,
            n_tasks,
            run_config.max_concurrent,
            run_config.model_name,
        )
        rc = automation_bench.run(run_config)
        return self._load_result(rc, self.result_path(server, context))


def build_automation_bench_config(
    task: Any,
    server: ServerConnection,
    context: DriverContext,
    *,
    runtime_config: Any = None,
    n_tasks: Optional[int] = None,
    run_stamp: Optional[str] = None,
) -> automation_bench.AutomationBenchRunConfig:
    from workflow_module.engine_types import WorkflowVenvType
    from workflow_module.venv_provisioner import get_venv_provisioner
    from workflows.workflow_venvs import AUTOMATION_BENCH_DIR_NAME

    provisioner = get_venv_provisioner()
    if not provisioner.provision(WorkflowVenvType.AUTOMATION_BENCH):
        raise RuntimeError("Failed to provision the AUTOMATION_BENCH venv.")
    cfg = task.agentic_eval_config
    agent_kwargs = cfg.agent_kwargs or {}
    return automation_bench.AutomationBenchRunConfig(
        task_name=task.task_name,
        # auto-bench talks to the server directly (no LiteLLM), so the model ID
        # goes out unprefixed.
        model_name=server.model,
        api_base=f"{server.url_with_port}/v1",
        job_dir=_agentic_output_dir(
            context.output_dir,
            server.model,
            task,
            release_layout=context.agentic_release_layout,
            run_stamp=run_stamp,
        ),
        venv_python=Path(provisioner.venv_python(WorkflowVenvType.AUTOMATION_BENCH)),
        checkout_dir=provisioner.venv_path(WorkflowVenvType.AUTOMATION_BENCH)
        / AUTOMATION_BENCH_DIR_NAME,
        domains=list(cfg.domains),
        toolset=cfg.toolset,
        max_steps=cfg.max_steps,
        max_concurrent=_n_concurrent_trials(cfg),
        n_tasks=n_tasks if n_tasks is not None else cfg.n_tasks,
        task_names=resolve_task_names(task, runtime_config),
        reasoning_effort=agent_kwargs.get("reasoning_effort"),
        extra_body=dict(agent_kwargs.get("extra_body") or {}),
        timeout_sec=cfg.timeout_sec,
    )


def _agentic_venv_python() -> Optional[Path]:
    """Interpreter of the EVALS_AGENTIC venv whose bin/ holds harbor/sweagent.

    Returned to the harness so it can locate its CLI even when the agentic
    driver runs as a child of the WORKFLOW_RUN_SCRIPT engine (release path) rather
    than after ``run_agentic.py`` re-execs into the agentic venv. Resolution
    failures fall back to ``None`` (current interpreter), preserving standalone
    behavior.
    """
    try:
        from workflow_module.engine_types import WorkflowVenvType
        from workflow_module.venv_provisioner import get_venv_provisioner

        return Path(get_venv_provisioner().venv_python(WorkflowVenvType.EVALS_AGENTIC))
    except Exception as e:  # pragma: no cover - defensive
        logger.warning("Could not resolve EVALS_AGENTIC venv python (%s).", e)
        return None


def make_agentic_driver(task: Any, *, runtime_config: Any = None) -> AgenticEvalDriver:
    if task.agentic_eval_config is None:
        raise RuntimeError(
            f"EVALS_AGENTIC task {task.task_name!r} has no agentic_eval_config set."
        )
    from reference_config.evals.eval_config import AutomationBenchEvalConfig

    if isinstance(task.agentic_eval_config, AutomationBenchEvalConfig):
        return AutomationBenchAgenticDriver(task, runtime_config=runtime_config)
    return HarborAgenticDriver(task, runtime_config=runtime_config)


def _n_concurrent_trials(cfg: Any) -> int:
    """``cfg.n_concurrent_trials``, capped by ``AGENTIC_MAX_CONCURRENT_TRIALS`` when set.

    Docker environments create one bridge network per trial, and a runner on
    the default address pools runs out after ~31; the excess trials then fail
    before the agent starts. The cap lets a dispatch stay under that limit
    without changing the configured value.
    """
    cap = os.environ.get("AGENTIC_MAX_CONCURRENT_TRIALS")
    if not cap:
        return cfg.n_concurrent_trials
    try:
        cap_value = int(cap)
    except ValueError:
        cap_value = 0
    if cap_value < 1:
        raise ValueError(
            f"AGENTIC_MAX_CONCURRENT_TRIALS must be an integer >= 1, got {cap!r}"
        )
    capped = min(cfg.n_concurrent_trials, cap_value)
    if capped != cfg.n_concurrent_trials:
        logger.info(
            "[agentic] n_concurrent_trials %s -> %s (AGENTIC_MAX_CONCURRENT_TRIALS)",
            cfg.n_concurrent_trials,
            capped,
        )
    return capped


def build_harbor_config(
    task: Any,
    server: ServerConnection,
    context: DriverContext,
    *,
    runtime_config: Any = None,
    n_tasks: Optional[int] = None,
    venv_python: Optional[Path] = None,
    run_stamp: Optional[str] = None,
) -> HarborRunConfig:
    cfg = task.agentic_eval_config
    task_output_dir = _agentic_output_dir(
        context.output_dir,
        server.model,
        task,
        release_layout=context.agentic_release_layout,
        run_stamp=run_stamp,
    )
    return HarborRunConfig(
        task_name=task_output_dir.name,
        dataset=cfg.dataset,
        dataset_ref=getattr(cfg, "dataset_ref", None),
        agent=cfg.agent,
        model_name=_openai_model_name(
            cfg.model or server.model, getattr(cfg, "model_provider", "openai")
        ),
        jobs_dir=task_output_dir.parent,
        api_base=f"{server.url_with_port}/v1",
        n_concurrent_trials=_n_concurrent_trials(cfg),
        n_attempts=cfg.n_attempts,
        environment_type=cfg.environment_type,
        agent_kwargs=agent_kwargs_with_request_body(
            cfg.agent, cfg.agent_kwargs, resolve_request_body(task)
        ),
        n_tasks=n_tasks if n_tasks is not None else cfg.n_tasks,
        override_cpus=cfg.override_cpus,
        override_memory_mb=cfg.override_memory_mb,
        cpu_enforcement_policy=cfg.cpu_enforcement_policy,
        memory_enforcement_policy=cfg.memory_enforcement_policy,
        timeout_multiplier=cfg.timeout_multiplier,
        agent_timeout_sec=cfg.agent_timeout_sec,
        agent_setup_timeout_multiplier=cfg.agent_setup_timeout_multiplier,
        task_names=resolve_task_names(task, runtime_config),
        exclude_task_names=cfg.exclude_task_names,
        quiet=cfg.quiet,
        yes=cfg.yes,
        agent_import_path=cfg.agent_import_path,
        agent_env=cfg.agent_env,
        environment_env=_runtime_environment_env(cfg.environment_env),
        verifier_env=cfg.verifier_env,
        environment_kwargs=(
            cfg.environment_kwargs if cfg.environment_type == "kubernetes" else {}
        ),
        harbor_timeout_sec=cfg.harbor_timeout_sec,
        llm_timeout_sec=cfg.llm_timeout_sec,
        per_task_overhead_sec=cfg.per_task_overhead_sec,
        startup_grace_sec=cfg.startup_grace_sec,
        stall_grace_sec=cfg.stall_grace_sec,
        progress_log_interval_sec=cfg.progress_log_interval_sec,
        enforce_agent_deadline=cfg.enforce_agent_deadline,
        allow_agent_endpoint=getattr(cfg, "allow_agent_endpoint", False),
        swe_bench_pro_history_cut=getattr(cfg, "swe_bench_pro_history_cut", False),
        agent_no_network=getattr(cfg, "agent_no_network", False),
        task_git_reset=getattr(cfg, "task_git_reset", False),
        prepull_images=list(getattr(cfg, "prepull_images", [])),
        venv_python=venv_python,
    )


def requested_trials(run_config: HarborRunConfig) -> int:
    """Trials *run_config* asks for: its task names, capped by n_tasks, times attempts."""
    if not run_config.task_names:
        raise ValueError("score_requested_tasks needs explicit task_names")
    if run_config.exclude_task_names:
        raise ValueError("score_requested_tasks takes exact task_names, no excludes")
    n_tasks = len(dict.fromkeys(run_config.task_names))
    if run_config.n_tasks is not None:
        n_tasks = min(n_tasks, run_config.n_tasks)
    return n_tasks * run_config.n_attempts


def _agent_no_network_config(
    run_config: HarborRunConfig, generated: Optional[Path]
) -> HarborRunConfig:
    """*run_config* on a local copy of its tasks with the agent phase offline."""
    if generated is not None:
        raise ValueError(
            f"agent_no_network is not supported for the generated dataset {run_config.dataset}"
        )
    if not run_config.allow_agent_endpoint:
        raise ValueError(
            "agent_no_network needs allow_agent_endpoint: the agent must reach the server"
        )
    if run_config.exclude_task_names:
        raise ValueError("agent_no_network takes exact task_names, no excludes")
    dataset_path, local_names = prepare_agent_no_network_dataset(
        run_config.dataset,
        run_config.dataset_ref,
        run_config.task_names,
        harbor_python(run_config),
    )
    logger.info(
        "[agentic] %r runs %s@%s with the agent offline, from %s",
        run_config.task_name,
        run_config.dataset,
        run_config.dataset_ref,
        dataset_path,
    )
    return replace(run_config, dataset_path=dataset_path, task_names=local_names)


def _task_git_reset_config(
    run_config: HarborRunConfig, generated: Optional[Path]
) -> HarborRunConfig:
    """*run_config* on a local copy of its tasks whose listed tasks reset their git."""
    if generated is not None:
        raise ValueError(
            f"task_git_reset is not supported for the generated dataset {run_config.dataset}"
        )
    if run_config.agent_no_network:
        # Both build a local copy of the tasks; one copy with both patches is not
        # implemented, so refuse instead of silently dropping one of them.
        raise ValueError("task_git_reset and agent_no_network cannot be combined")
    if run_config.exclude_task_names:
        raise ValueError("task_git_reset takes exact task_names, no excludes")
    if not run_config.allow_agent_endpoint:
        raise ValueError(
            "task_git_reset needs allow_agent_endpoint: its listed tasks run the agent "
            "offline, and the agent must reach the server"
        )
    # Before any download or trial: only an environment that starts the agent
    # after main's healthcheck keeps the reset ahead of the agent.
    check_environment(run_config.environment_type)
    check_harbor_docker_waits(harbor_python(run_config))
    dataset_path, local_names = prepare_task_git_reset_dataset(
        run_config.dataset,
        run_config.dataset_ref,
        run_config.task_names,
        harbor_python(run_config),
    )
    logger.info(
        "[agentic] %r runs %s@%s from %s (git answers removed, agent offline in those tasks)",
        run_config.task_name,
        run_config.dataset,
        run_config.dataset_ref,
        dataset_path,
    )
    return replace(run_config, dataset_path=dataset_path, task_names=local_names)


def resolve_task_names(task: Any, runtime_config: Any = None) -> List[str]:
    agentic_config = task.agentic_eval_config
    if agentic_config is None:
        return []
    limit_mode = _get_limit_mode(runtime_config)
    if limit_mode is not None and limit_mode in agentic_config.task_names_map:
        return agentic_config.task_names_map[limit_mode]
    return agentic_config.task_names


def resolve_n_tasks(task: Any, runtime_config: Any = None) -> Optional[int]:
    agentic_config = task.agentic_eval_config
    limit_mode = _get_limit_mode(runtime_config)
    if limit_mode is None:
        return agentic_config.n_tasks if agentic_config else None

    limit_arg = task.limit_samples_map.get(limit_mode)
    if limit_arg is None:
        return agentic_config.n_tasks if agentic_config else None
    if isinstance(limit_arg, float) and limit_arg < 1:
        logger.warning(
            "Agentic eval limits are task counts, not fractions; using one task for %s",
            task.task_name,
        )
        return 1
    return int(limit_arg)


def _get_limit_mode(runtime_config: Any = None) -> Optional[EvalLimitMode]:
    if runtime_config is None or not getattr(
        runtime_config, "limit_samples_mode", None
    ):
        return None
    return EvalLimitMode.from_string(runtime_config.limit_samples_mode)


def _run_timestamp() -> str:
    """Filesystem-safe per-run stamp, e.g. ``20260813T120000``."""
    return datetime.now().strftime("%Y%m%dT%H%M%S")


def _agentic_output_dir(
    output_root: Path,
    model_id: str,
    task: Any,
    *,
    release_layout: bool = False,
    run_stamp: Optional[str] = None,
) -> Path:
    safe_model_id = slugify_model_id(model_id)
    task_dir = task.task_name if not run_stamp else f"{task.task_name}_{run_stamp}"
    if release_layout:
        # release run: group all agentic results under a single top-level
        # ``agentic/`` dir (sibling of ``llm/`` / ``prefix_cache/``) so the
        # tree mirrors the LLM layout: agentic/eval_<hf>/<task>.
        return Path(output_root) / "agentic" / f"eval_{safe_model_id}" / task_dir
    # standalone agentic run: eval_<hf>/agentic/<task>.
    return Path(output_root) / f"eval_{safe_model_id}" / "agentic" / task_dir


__all__ = [
    "AgenticEvalDriver",
    "AutomationBenchAgenticDriver",
    "HarborAgenticDriver",
    "build_automation_bench_config",
    "build_harbor_config",
    "make_agentic_driver",
    "resolve_n_tasks",
    "resolve_task_names",
]
