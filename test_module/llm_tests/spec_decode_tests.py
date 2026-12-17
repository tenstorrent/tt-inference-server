# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Orchestrator for the AIPerf speculative-decoding benchmark sweep.

Bridges ``test_module`` to ``llm_module``: builds the sweep plan from
``llm_module.spec_decode``, runs one :class:`AIPerfSpecDecodeDriver`
invocation per :class:`SpecDecodeRun`, converts each driver payload into
a :class:`report_module.schema.Block` via :class:`AIPerfSpecDecodeParser`,
and forwards the Blocks to ``workflow_module.accept_blocks`` so the
unified report generator picks them up alongside any other workflow
output.

Designed for **sequential, one-server-at-a-time** use (same as v1's
``benchmarking/run_spec_decode_benchmarks.py``): one invocation runs the
sweep against whatever server it is pointed at. Server-side speculative
config is out of scope — it belongs to whoever launched the server,
before the benchmark starts.
"""

from __future__ import annotations

import os
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence

from llm_module import ServerConnection
from llm_module.config import DriverContext
from llm_module.drivers.aiperf_spec_decode import (
    AIPerfSpecDecodeDriver,
    SpecDecodeDriverResult,
)
from llm_module.parsers.aiperf_spec_decode import AIPerfSpecDecodeParser
from llm_module.spec_decode import (
    build_runs as build_spec_decode_runs,
    summarize_runs as summarize_spec_decode_runs,
)
from report_module.schema import Block
from workflow_module import accept_blocks

from .._test_common import report_model_fields
from ..context import MediaContext

logger = logging.getLogger(__name__)

DEFAULT_WARMUP_REQUESTS = 4


# TEST ONLY: model_id -> throughput concurrencies (comma-separated, as SPEC_DECODE_CONCURRENCIES).
_SPEC_DECODE_CONCURRENCIES_BY_MODEL_ID = {
    "id_qwen4-35b-a3b-qb2-or1m-spec_Qwen4-35B-A3B_p300x2": "1,2,4",
}

# TEST ONLY: per-run floors, model_id -> run slug -> {metric: floor}. A run below a floor fails the spec_decode
# task (exit 1, blocks still reported); None = report-only. Set from the p06t05 SPEED-Bench ON vs OFF arms.
#   coding c1: output tok/s (one user) and acceptance rate floors (spec speculates solo, SPEC_USERS=1).
#   32k c2/c4: output tok/s >= the OFF arm (minus noise): spec must not slow the batch down.
_SPEC_DECODE_TARGETS_BY_MODEL_ID = {
    "id_qwen4-35b-a3b-qb2-or1m-spec_Qwen4-35B-A3B_p300x2": {
        "speed_bench_coding_maxcon-1_n-80": {"output_throughput": None, "acceptance_rate": None},
        "speed_bench_throughput_32k_maxcon-1_n-32": {"output_throughput": None},
        "speed_bench_throughput_32k_maxcon-2_n-32": {"output_throughput": None},
        "speed_bench_throughput_32k_maxcon-4_n-32": {"output_throughput": None},
    },
}


def _grade_spec_decode_block(block, floors):
    """Annotate one block with its floors and PASS/FAIL; return False on a miss (None floors are not graded)."""
    graded = {m: f for m, f in (floors or {}).items() if f is not None}
    if not graded:
        return True
    misses = []
    for metric, floor in graded.items():
        value = block.data.get(metric)
        if value is None or value < floor:
            misses.append(f"{metric} {value} < {floor}")
    block.data["target"] = ", ".join(f"{m}>={f}" for m, f in graded.items())
    block.data["target_check"] = "FAIL: " + "; ".join(misses) if misses else "PASS"
    return not misses


def run_spec_decode(
    ctx: MediaContext,
    *,
    preset: str = "full",
    warmup_requests: int = DEFAULT_WARMUP_REQUESTS,
    auth_token: str = "",
    metrics_urls: Sequence[str] = (),
    venv_python: Optional[Path] = None,
    output_subdir: str = "spec_decode",
    inter_run_sleep_s: float = 2.0,
    health_timeout_s: float = 600.0,
) -> List[Block]:
    """Run the spec-decode sweep end-to-end.

    Parameters
    ----------
    ctx:
        v2 :class:`MediaContext` (same one ``run.py`` uses for the media
        workflows). Provides ``model_spec``, ``device``, ``service_port``,
        and ``output_path``.
    preset:
        Sweep preset (``--spec-decode-preset``). ``full`` (default) runs
        every SPEED-Bench qualitative category plus the whole throughput
        ISL x concurrency grid; ``ci`` runs only the ``coding``
        qualitative category plus ``speed_bench_throughput_32k`` at
        concurrency 1/16/64; ``throughput`` runs only the throughput grid.
        The ``SPEC_DECODE_ISLS`` / ``SPEC_DECODE_CONCURRENCIES`` env vars
        replace the preset's throughput ISLs / concurrencies (see
        :func:`llm_module.spec_decode.build_runs`).
    warmup_requests:
        Short chat-completion requests sent before the sweep (matches v1
        behavior; 0 disables).
    auth_token:
        Bearer token sent to the inference server (JWT, OPENAI_API_KEY).
        Empty string disables auth.
    metrics_urls:
        Worker Prometheus ``/metrics`` endpoints holding the
        ``vllm:spec_decode_*`` counters (``--spec-decode-metrics-url``),
        scraped by the driver before/after each AIPerf run instead of the
        load target. Repeatable for multi-worker (KV-routed) deployments;
        before/after deltas are summed across endpoints. Empty scrapes
        ``ctx.server_host`` — in a Dynamo deployment that is the
        spec-decode-unaware frontend, which does not expose the counters.
    venv_python:
        Python interpreter that has ``aiperf`` installed. Falls back to
        ``sys.executable``.
    output_subdir:
        Sub-directory of ``ctx.output_path`` where the per-run JSONs and
        AIPerf artifacts go.
    inter_run_sleep_s:
        Seconds to sleep between runs so ``/metrics`` ticks settle
        (matches v1 behavior).

    Returns
    -------
    list[Block]
        One Block per successful run (kind ``aiperf_spec_decode``). The
        same Blocks are also forwarded to
        :func:`workflow_module.accept_blocks` so the unified report
        generator picks them up.
    """
    # Concurrency above the server's user slots measures rejected requests,
    # not throughput, so the preset's sweep is capped at the spec's slots.
    device_spec = getattr(ctx.model_spec, "device_model_spec", None)
    # TEST ONLY: per-model throughput concurrencies when SPEC_DECODE_CONCURRENCIES is unset
    # (CI dispatches cannot set env), ci preset only. The Qwen4 spec row has 4 seats and speculates solo, so 1/2/4.
    model_concurrencies = None
    if preset == "ci" and not os.environ.get("SPEC_DECODE_CONCURRENCIES"):
        model_concurrencies = _SPEC_DECODE_CONCURRENCIES_BY_MODEL_ID.get(
            getattr(ctx.model_spec, "model_id", None)
        )
    runs = build_spec_decode_runs(
        preset,
        concurrencies=model_concurrencies,
        max_concurrency=getattr(device_spec, "max_concurrency", None),
    )
    if not runs:
        logger.error("Spec-decode sweep is empty (preset=%s); nothing to run.", preset)
        return []
    logger.info(summarize_spec_decode_runs(runs))

    output_root = Path(ctx.output_path) / output_subdir
    artifact_root = output_root / "aiperf_artifacts"
    artifact_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    spec = ctx.model_spec
    model_repo = getattr(spec, "hf_model_repo", "") or ""
    model_id = getattr(spec, "model_id", "") or model_repo
    device_label = ctx.device.name if hasattr(ctx.device, "name") else str(ctx.device)
    # Models whose HF repo ships a custom tokenizer (e.g. Kimi) need
    # AIPerf's tokenizer load to trust remote code; opt in per model via
    # spec metadata so we don't execute Hub code for every model.
    tokenizer_trust_remote_code = bool(
        getattr(spec, "metadata", {}).get("tokenizer_trust_remote_code", False)
    )

    driver = AIPerfSpecDecodeDriver(
        venv_python=Path(venv_python) if venv_python else Path(sys.executable),
        artifact_root=artifact_root,
        model_repo=model_repo,
        model_id=model_id,
        tokenizer=model_repo,
        output_dir=output_root,
    )

    server = ServerConnection(
        base_url=ctx.server_host,
        service_port=ctx.server_port,
        model=model_repo,
        tokenizer=model_repo,
        auth_token=auth_token,
        tokenizer_trust_remote_code=tokenizer_trust_remote_code,
        spec_decode_metrics_urls=tuple(metrics_urls or ()),
    )
    context = DriverContext(output_dir=output_root, device=device_label)

    url = server.url_with_port
    if not _wait_for_url_healthy(url, auth_token=auth_token, timeout=health_timeout_s):
        logger.error("[spec-decode] endpoint not healthy at %s; aborting sweep.", url)
        return []

    _warmup_endpoint(
        url, model_repo, auth_token=auth_token, num_requests=warmup_requests
    )

    parser = AIPerfSpecDecodeParser()
    blocks: List[Block] = []
    model_targets = _SPEC_DECODE_TARGETS_BY_MODEL_ID.get(getattr(spec, "model_id", None), {})
    target_misses: List[str] = []
    sweep_start = time.monotonic()
    failed: List[str] = []
    for i, run in enumerate(runs, 1):
        logger.info(
            "[spec-decode] Running %d/%d: %s (sweep elapsed %.0f min)",
            i,
            len(runs),
            run.slug,
            (time.monotonic() - sweep_start) / 60,
        )
        if i > 1 and inter_run_sleep_s:
            time.sleep(inter_run_sleep_s)

        outcome: SpecDecodeDriverResult = driver.run(run, server, context)
        if outcome.return_code != 0 or outcome.payload is None:
            failed.append(run.slug)
            logger.error(
                "[spec-decode] %s failed (rc=%d); continuing.",
                run.slug,
                outcome.return_code,
            )
            continue

        block = parser.parse(outcome.payload, device=device_label)
        if not _grade_spec_decode_block(block, model_targets.get(run.slug)):
            target_misses.append(run.slug)
        blocks.append(block)

    logger.info(
        "[spec-decode] Sweep finished in %.0f min: %d ok, %d failed%s",
        (time.monotonic() - sweep_start) / 60,
        len(blocks),
        len(failed),
        f" ({', '.join(failed)})" if failed else "",
    )

    if not blocks:
        logger.error("[spec-decode] No blocks produced -- sweep had zero successes.")
        return []

    accept_blocks(
        blocks,
        envelope={
            **report_model_fields(spec),
            "device": device_label,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )
    logger.info(
        "[spec-decode] Sweep complete: %d successful run(s) / %d planned",
        len(blocks),
        len(runs),
    )
    # TEST ONLY: planned runs that produced no block, or missed a floor, fail the task (blocks stay reported).
    graded_slugs = {slug for slug, floors in model_targets.items() if any(f is not None for f in floors.values())}
    unmeasured = sorted(graded_slugs & set(failed))
    if target_misses or unmeasured:
        logger.error(
            "[spec-decode] targets missed: %s; graded runs without a result: %s",
            target_misses or "none",
            unmeasured or "none",
        )
        raise SpecDecodeTargetsMissed(blocks, target_misses + unmeasured)
    return blocks


class SpecDecodeTargetsMissed(RuntimeError):
    """TEST ONLY: the sweep ran (``blocks`` were reported) but missed a per-model floor."""

    def __init__(self, blocks, slugs):
        super().__init__(f"spec-decode targets missed: {slugs}")
        self.blocks = blocks
        self.slugs = slugs


def _wait_for_url_healthy(
    base_url: str,
    *,
    auth_token: str = "",
    timeout: float = 600.0,
    interval: float = 5.0,
    log_every: float = 30.0,
) -> bool:
    """Poll until the endpoint is ready or the deadline expires.

    Ready means ``/health`` returns 200 and ``/v1/models`` lists at least one
    model. A Dynamo frontend answers ``/health`` with 200 before any worker
    registers, and lists no models until one does. Gateways in front of the
    server (e.g. tt-console) may not expose ``/health``, so an absent one
    (404, 405 or 501) leaves the model listing to decide. Any other
    ``/health`` status keeps waiting: vLLM answers 503 once its engine has
    died but still lists the model. The last probe results are logged every
    ``log_every`` seconds so a stuck wait is visible in CI logs.
    """
    headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
    root = base_url.rstrip("/")
    health_url, models_url = root + "/health", root + "/v1/models"
    last_seen = {}
    logger.info("[spec-decode] waiting up to %.0fs for %s to be healthy", timeout, root)
    start = last_log = time.time()
    while time.time() < start + timeout:
        if _probe_ready(health_url, models_url, headers, last_seen):
            logger.info(
                "[spec-decode] %s ready after %.0fs: %s",
                root,
                time.time() - start,
                last_seen,
            )
            return True
        if time.time() - last_log >= log_every:
            last_log = time.time()
            logger.info(
                "[spec-decode] still waiting for %s (%.0fs): %s",
                root,
                last_log - start,
                last_seen,
            )
        time.sleep(interval)
    logger.error(
        "[spec-decode] %s not healthy after %.0fs: %s", root, timeout, last_seen
    )
    return False


_HEALTH_ABSENT_STATUSES = (404, 405, 501)


def _probe_ready(
    health_url: str, models_url: str, headers: dict, last_seen: dict
) -> bool:
    """One round of the health wait; records each probe's result in ``last_seen``."""
    import requests

    try:
        response = requests.get(health_url, headers=headers, timeout=10)
    except requests.exceptions.RequestException as exc:
        last_seen[health_url] = f"{type(exc).__name__}: {exc}"
        return False
    last_seen[health_url] = f"HTTP {response.status_code}"
    if response.status_code not in (200, *_HEALTH_ABSENT_STATUSES):
        return False
    try:
        response = requests.get(models_url, headers=headers, timeout=10)
    except requests.exceptions.RequestException as exc:
        last_seen[models_url] = f"{type(exc).__name__}: {exc}"
        return False
    last_seen[models_url] = f"HTTP {response.status_code}"
    if response.status_code != 200:
        return False
    try:
        models = response.json().get("data")
    except (ValueError, AttributeError):
        models = None
    if not models:
        last_seen[models_url] = "HTTP 200, no models listed"
        return False
    return True


def _warmup_endpoint(
    base_url: str,
    hf_model_repo: str,
    *,
    auth_token: str = "",
    num_requests: int = DEFAULT_WARMUP_REQUESTS,
    max_tokens: int = 32,
    timeout: float = 120.0,
) -> int:
    """Send ``num_requests`` identical short chat-completion requests.

    Returns the number of successful warmup requests (0 to num_requests).
    """
    import requests

    if num_requests <= 0:
        return 0
    headers = {"Content-Type": "application/json"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": hf_model_repo,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Briefly summarize the following sentence: "
                    "Speculative decoding lets a small draft model propose "
                    "tokens that the larger target model verifies in parallel."
                ),
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    successes = 0
    for i in range(num_requests):
        try:
            response = requests.post(
                url, headers=headers, json=payload, timeout=timeout
            )
            response.raise_for_status()
            successes += 1
        except requests.exceptions.RequestException as exc:
            logger.warning("warmup request %d/%d failed: %s", i + 1, num_requests, exc)
    logger.info(
        "warmup: %d/%d requests succeeded at %s", successes, num_requests, base_url
    )
    return successes


__all__ = ["run_spec_decode"]
