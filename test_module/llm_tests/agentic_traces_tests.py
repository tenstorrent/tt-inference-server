# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

"""Orchestrator for the agentic trace-replay benchmark.

Bridges ``test_module`` to ``llm_module``: resolves the per-ModelSpec config,
expands it into runs for the requested :class:`AgenticTracesMode`, dispatches
each run to the driver for its :class:`TraceSource`, converts each payload into
a :class:`report_module.schema.Block` via that source's parser, and forwards the
Blocks to ``workflow_module.accept_blocks`` so the unified report generator
picks them up.

Modeled on :mod:`test_module.llm_tests.prefix_cache_tests`. The one structural
difference is the timeout: a full-length agentic run profiles for an hour after
warming the cache, which comfortably exceeds the 2h default in
:class:`llm_module.config.DriverContext`, so each run's timeout is derived from
its own entry in the plan instead of left at the default. Deriving it per run
rather than once for the sweep keeps a short run's hang short even when a
long-running source is planned alongside it.
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from llm_module import ServerConnection
from llm_module.agentic_traces import (
    build_runs,
    estimated_run_seconds,
    summarize_runs,
    total_planned_seconds,
)
from llm_module.agentic_traces.sweep_export import write_agentic_sweep
from llm_module.config import DriverContext
from llm_module.drivers.aiperf_agentic_traces import (
    AgenticTracesDriverResult,
    AIPerfAgenticTracesDriver,
)
from llm_module.drivers.swo_bench_agentic_traces import SwoBenchAgenticTracesDriver
from llm_module.parsers.aiperf_agentic_traces import (
    AIPerfAgenticTracesParser,
    build_targets_blocks,
)
from llm_module.parsers.swo_bench_agentic_traces import SwoBenchAgenticTracesParser
from llm_module.runner import RunnerResult
from llm_module.server_control import ServerController
from llm_module.agentic_traces.schema import TraceSource
from workflow_module import accept_blocks
from workflow_module.engine_types import AgenticTracesMode
from workflow_module.target_pack import get_target_pack

from .._test_common import report_model_fields
from ..context import MediaContext

logger = logging.getLogger(__name__)

# Head-room over the planned warmup + profiling window. Dataset download,
# tokenization of ~400 long traces, and the scenario's own configuration phase
# all happen before the clock starts, and AIPerf needs time to drain in-flight
# trajectories after it stops.
_TIMEOUT_HEADROOM_SECONDS = 3600


def run_agentic_traces(
    ctx: MediaContext,
    *,
    mode: str = "full",
    trace_sources: Optional[str] = None,
    duration_override: Optional[int] = None,
    git_ref_override: Optional[str] = None,
    metrics_urls: Sequence[str] = (),
    delta_bodies: bool = False,
    auth_token: str = "",
    venv_python: Optional[Path] = None,
    server_controller: Optional[ServerController] = None,
    output_subdir: str = "agentic_traces",
    inter_run_sleep_s: float = 2.0,
) -> RunnerResult:
    """Run the agentic trace-replay sweep end-to-end.

    Parameters
    ----------
    ctx:
        Workflow-engine :class:`MediaContext`. Provides ``model_spec``,
        ``device``, the server URL/port, and ``output_path``.
    mode:
        :class:`AgenticTracesMode` name (``full`` / ``ci``) selecting the
        duration profile from the model's config.
    trace_sources:
        Comma-separated :class:`TraceSource` names narrowing which configured
        runs execute. ``None`` runs every configured run.
    duration_override / git_ref_override:
        Ad-hoc overrides for the mode's ``benchmark_duration`` and the config's
        pinned InferenceX revision.
    metrics_urls:
        Extra Prometheus ``/metrics`` endpoints holding the prefix-cache
        counters, for a deployment whose load target does not expose them.
        AIPerf scrapes the load target's own ``/metrics`` either way.
    delta_bodies:
        Send request bodies as gzip deltas through a local proxy
        (:mod:`llm_module.agentic_traces.delta_bodies`); the server must run
        the gate.
    auth_token:
        Bearer token sent to the inference server. Empty disables auth.
    venv_python:
        Interpreter whose environment holds the InferenceX AIPerf fork. Falls
        back to ``sys.executable`` (correct for the launcher path, which already
        re-exec'd into the AGENTIC_TRACES venv).
    server_controller:
        Optional health protocol; polled before the sweep and between runs.

    Returns
    -------
    RunnerResult
        ``blocks`` holds one Block per successful run (kind ``agentic_traces``);
        ``return_codes`` records every planned run's exit code so a partial
        failure does not read as success.
    """
    result = RunnerResult()
    spec = ctx.model_spec

    config = get_target_pack().agentic_traces_config(spec)
    if config is None:
        logger.error(
            "No agentic-traces config registered for model_id=%s. Add an entry to "
            "reference_config/agentic_traces/agentic_traces_config.py.",
            getattr(spec, "model_id", "<unknown>"),
        )
        result.return_codes.append(1)
        return result

    try:
        traces_mode = AgenticTracesMode.from_string(mode) or AgenticTracesMode.FULL
        selected_sources = _parse_trace_sources(trace_sources)
        effective_config, run_specs = get_target_pack().resolve_agentic_run_specs(
            config,
            trace_sources=selected_sources,
            git_ref_override=git_ref_override,
        )
        runs = build_runs(
            effective_config,
            spec,
            mode=traces_mode,
            run_specs=run_specs,
            duration_override=duration_override,
        )
    except (ValueError, NotImplementedError) as exc:
        logger.error("[agentic-traces] Could not plan the sweep: %s", exc)
        result.return_codes.append(1)
        return result

    if not runs:
        logger.error(
            "[agentic-traces] No runs planned for model_id=%s mode=%s",
            getattr(spec, "model_id", "<unknown>"),
            mode,
        )
        result.return_codes.append(1)
        return result

    logger.info(summarize_runs(runs))
    # The pinned InferenceX ref only matters when an InferenceX run is planned;
    # a swarmone-only sweep never clones it.
    if any(run.trace_source is TraceSource.INFERENCEX_AGENTX for run in runs):
        logger.info(
            "[agentic-traces] InferenceX client pinned at %s",
            effective_config.inferencex_git_ref,
        )

    output_root = Path(ctx.output_path) / output_subdir
    output_root.mkdir(parents=True, exist_ok=True)

    model_repo = getattr(spec, "hf_model_repo", "") or ""
    model_id = getattr(spec, "model_id", "") or model_repo
    device_label = ctx.device.name if hasattr(ctx.device, "name") else str(ctx.device)
    resolved_venv_python = Path(venv_python) if venv_python else Path(sys.executable)

    # One driver per trace source, each writing under its own artifact subtree so
    # a mixed sweep keeps AIPerf and swo-bench artifacts separate.
    aiperf_driver = AIPerfAgenticTracesDriver(
        venv_python=resolved_venv_python,
        artifact_root=output_root / "aiperf_artifacts",
        model_repo=model_repo,
        model_id=model_id,
        output_dir=output_root,
        delta_bodies=delta_bodies,
        # Chart links are relative to where the markdown report lands.
        report_dir=Path(ctx.output_path).parent,
    )
    swo_bench_driver = SwoBenchAgenticTracesDriver(
        venv_python=resolved_venv_python,
        artifact_root=output_root / "swo_bench_artifacts",
        model_repo=model_repo,
        model_id=model_id,
        output_dir=output_root,
    )
    drivers = {
        TraceSource.INFERENCEX_AGENTX: aiperf_driver,
        TraceSource.SWARMONE: swo_bench_driver,
    }
    parsers = {
        TraceSource.INFERENCEX_AGENTX: AIPerfAgenticTracesParser(),
        TraceSource.SWARMONE: SwoBenchAgenticTracesParser(),
    }

    server = ServerConnection(
        base_url=ctx.server_host,
        service_port=ctx.server_port,
        model=model_repo,
        tokenizer=model_repo,
        auth_token=auth_token,
        # The scenario's own --tokenizer-trust-remote-code flag covers AIPerf,
        # but ServerConnection carries it too so the field stays consistent with
        # the other AIPerf drivers.
        tokenizer_trust_remote_code=any(
            run.tokenizer_trust_remote_code for run in runs
        ),
        prefix_cache_metrics_urls=tuple(metrics_urls or ()),
    )
    # Timeouts are sized per run rather than once for the sweep: a mixed sweep
    # spans very different shapes (a swarmone replay is allowed hours, an
    # InferenceX profile is a fixed window), and a sweep-wide maximum would let
    # a hung short run hold the cluster for the longest run's allowance.
    base_context = DriverContext(output_dir=output_root, device=device_label)
    logger.info(
        "[agentic-traces] Planned sweep wall-clock: %ds", total_planned_seconds(runs)
    )

    if server_controller is not None and not server_controller.wait_for_healthy():
        logger.error("Inference server not healthy; aborting agentic-traces sweep.")
        result.return_codes.append(1)
        return result

    payloads: List[Dict[str, Any]] = []
    for i, run in enumerate(runs, 1):
        if server_controller is not None and not _server_still_healthy(
            server_controller, result
        ):
            break

        # The estimate is source-aware: InferenceX profiles for a fixed window
        # (its request-bounded warmup has no wall-clock cap, so
        # warmup_grace_period is the allowance, not a guarantee) while swo-bench
        # replays a request-count-driven scenario (see ``estimated_run_seconds``).
        run_timeout_s = float(estimated_run_seconds(run) + _TIMEOUT_HEADROOM_SECONDS)
        logger.info(
            "[agentic-traces] Running %d/%d: %s (timeout %.0fs)",
            i,
            len(runs),
            run.label,
            run_timeout_s,
        )
        if i > 1 and inter_run_sleep_s:
            time.sleep(inter_run_sleep_s)

        driver = drivers[run.trace_source]
        parser = parsers[run.trace_source]
        context = replace(base_context, per_run_timeout_s=run_timeout_s)
        outcome: AgenticTracesDriverResult = driver.run(run, server, context)
        result.return_codes.append(outcome.return_code)
        if outcome.return_code != 0 or outcome.payload is None:
            logger.error(
                "[agentic-traces] %s failed (rc=%d); continuing.",
                run.label,
                outcome.return_code,
            )
            continue

        # InferenceX only, matching the driver's per-run file and the report
        # section. ``agenticSweep`` is defined over AIPerf's metric set, and
        # swo-bench measures a different one: no TPOT (its inter-token latency
        # is unusable -- see the note in its driver), no p95s, no goodput. A
        # swo-bench point would be half-empty in ways that read as measured
        # zeroes against a document's expectations.
        if run.trace_source is TraceSource.INFERENCEX_AGENTX:
            payloads.append(outcome.payload)
        result.blocks.append(parser.parse(outcome.payload, device=device_label))

    # The sweep as the requirements document states one: every point measured,
    # ordered by concurrency. Written from whatever succeeded, so a sweep that
    # lost a point still yields the rest rather than nothing.
    if payloads and output_root is not None:
        write_agentic_sweep(payloads, Path(output_root))

    # The sweep-level grading block: the measured points graded against the
    # document's expected ones, precomputed so the report renderer and the
    # acceptance criteria read the same verdicts. None for catalog runs,
    # which carry no expectations.
    if payloads:
        result.blocks.extend(build_targets_blocks(payloads, device=device_label))

    if not result.blocks:
        logger.error("[agentic-traces] No blocks produced -- sweep had zero successes.")
        return result

    accept_blocks(
        result.blocks,
        envelope={
            **report_model_fields(spec),
            "device": device_label,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )
    logger.info(
        "[agentic-traces] Sweep complete: %d successful run(s) / %d planned (ok=%s)",
        len(result.blocks),
        len(runs),
        result.ok,
    )
    return result


def _parse_trace_sources(raw: Optional[str]):
    """Parse a comma-separated ``--agentic-traces-sources`` value."""
    if not raw:
        return None
    names = [part.strip() for part in raw.split(",") if part.strip()]
    if not names:
        return None
    return tuple(TraceSource.from_string(name) for name in names)


def _server_still_healthy(
    server_controller: ServerController, result: RunnerResult
) -> bool:
    """Health gate between runs; records a failure code when unhealthy."""
    try:
        health = server_controller.get_health()
    except Exception as exc:  # noqa: BLE001 -- log and abort
        logger.error("Health check raised: %s -- aborting sweep.", exc)
        result.return_codes.append(1)
        return False
    if getattr(health, "status_code", 200) != 200:
        logger.error(
            "Server unhealthy mid-sweep (status %s); aborting.",
            getattr(health, "status_code", "?"),
        )
        result.return_codes.append(1)
        return False
    return True


__all__ = ["run_agentic_traces"]
