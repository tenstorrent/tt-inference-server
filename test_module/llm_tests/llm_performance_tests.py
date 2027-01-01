# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

"""LLM performance test caller.

Bridges ``test_module`` to ``llm_module``: builds an
``LLMPerformanceRunner`` from a (driver, server_controller) pair,
executes the sweep defined by ``configs``, and forwards each resulting
``Block`` to ``workflow_module`` as it is produced -- each accept
checkpoints the report (``WorkflowExecution``'s accumulator hook), so a
sweep killed mid-flight still leaves a report for the points that finished. The driver carries its own parser, so
command-build, execute, and parse stay selected as one unit.

The caller is the only place in test_module that knows about
llm_module's internals; everything else (drivers, runner
orchestration) stays inside llm_module.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from llm_module import (
    DriverContext,
    HttpServerController,
    LLMDriver,
    LLMPerformanceRunner,
    LLMRunConfig,
    RemoteOpenAIController,
    ServerConnection,
    ServerController,
)
from llm_module.runner import RunnerResult
from utils.pinned_artifacts import get_pinned_revision, resolve_tokenizer
from workflow_module import accept_blocks

from .._test_common import report_model_fields
from ..context import MediaContext

logger = logging.getLogger(__name__)


def _pinned_benchmark_tokenizer(model_spec, driver: LLMDriver, output_dir: Path) -> str:
    """Opt-in ``metadata.benchmark_tokenizer_files``: a local directory with these
    files of the pinned checkpoint revision, for the vLLM benchmark client's
    ``--tokenizer``. Without the key: "" (the client loads the tokenizer by repo
    name). Needs matching checkpoint/tokenizer revision pins."""
    names = (getattr(model_spec, "metadata", {}) or {}).get("benchmark_tokenizer_files")
    if names is None:
        return ""
    if (
        not isinstance(names, list)
        or not names
        or not all(
            isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_][\w.-]*", name)
            for name in names
        )
    ):
        raise ValueError(
            f"metadata.benchmark_tokenizer_files must be a non-empty list of file names, got {names!r}"
        )
    if driver.name != "vllm":
        raise ValueError("metadata.benchmark_tokenizer_files requires the vLLM client")
    try:
        revision = get_pinned_revision(model_spec, required=True)
    except ValueError as exc:
        raise ValueError(
            "metadata.benchmark_tokenizer_files requires matching checkpoint/tokenizer revision pins"
        ) from exc
    from huggingface_hub import snapshot_download

    path = Path(
        snapshot_download(
            repo_id=model_spec.hf_model_repo,
            revision=revision,
            allow_patterns=sorted(names),
        )
    )
    # The same evidence record as utils.pinned_artifacts.resolve_tokenizer.
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "tokenizer_identity.json").write_text(
        json.dumps(
            {
                "repo": model_spec.hf_model_repo,
                "revision": revision,
                "path": str(path),
                "sha256": {
                    name: hashlib.sha256((path / name).read_bytes()).hexdigest()
                    for name in sorted(names)
                },
            },
            indent=2,
        )
        + "\n"
    )
    return str(path)


def run_llm_performance(
    ctx: MediaContext,
    *,
    driver: LLMDriver,
    configs: Sequence[LLMRunConfig],
    server_controller: Optional[ServerController] = None,
    output_subdir: str = "llm",
    auth_token: str = "",
    goodput: Optional[str] = None,
) -> RunnerResult:
    """Run an LLM perf sweep and forward the Blocks to workflow_module.

    Returns the :class:`RunnerResult` so callers see per-sweep-point exit
    codes (``return_codes``/``ok``), not just the Blocks — a partial sweep
    failure must not read as success.

    ``auth_token`` is sent to the inference server (e.g. a minted JWT
    exported as the bearer token); empty string disables auth.
    """
    server_base_url = ctx.server_url if ctx.remote_server else ctx.server_host
    metadata = getattr(ctx.model_spec, "metadata", {}) or {}
    tokenizer_trust_remote_code = bool(
        metadata.get("tokenizer_trust_remote_code", False)
    )

    output_dir = Path(ctx.output_path) / output_subdir
    tokenizer = ""
    if any(getattr(config, "token_timing", False) for config in configs):
        if driver.name != "vllm":
            raise ValueError("Fixed token-timing references require the vLLM client")
        tokenizer = resolve_tokenizer(ctx.model_spec, output_dir, require_hashes=True)
    benchmark_tokenizer = _pinned_benchmark_tokenizer(
        ctx.model_spec, driver, output_dir
    )

    server = ServerConnection(
        base_url=server_base_url,
        service_port=ctx.server_port,
        model=ctx.model_spec.hf_model_repo,
        tokenizer=tokenizer,
        auth_token=auth_token,
        is_remote=ctx.remote_server,
        tokenizer_trust_remote_code=tokenizer_trust_remote_code,
        benchmark_tokenizer=benchmark_tokenizer,
    )
    device_label = ctx.device.name if hasattr(ctx.device, "name") else str(ctx.device)
    context = DriverContext(output_dir=output_dir, device=device_label, goodput=goodput)

    if server_controller is None:
        if ctx.remote_server:
            server_controller = RemoteOpenAIController(
                base_url=server.url_with_port,
                auth_token=auth_token,
            )
        else:
            server_controller = HttpServerController(
                base_url=ctx.server_host,
                service_port=ctx.server_port,
                auth_token=auth_token,
            )

    runner = LLMPerformanceRunner(
        driver=driver,
        server_controller=server_controller,
    )

    # Built before the sweep: `generated_at` is recorded once and synthesises
    # the report_id that names the report files, so the checkpoints and the
    # final report overwrite one another.
    envelope = {
        **report_model_fields(ctx.model_spec),
        "device": device_label,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    def _persist(block) -> None:
        accept_blocks([block], envelope=envelope)

    result = runner.run(configs, server, context, on_block=_persist)

    if result.return_codes and not result.ok:
        logger.warning(
            "LLM sweep finished with non-zero exits: %s", result.return_codes
        )
    else:
        logger.info(
            "LLM sweep produced %d Block(s) over %d sweep point(s)",
            len(result.blocks),
            len(result.return_codes),
        )

    return result


__all__ = ["run_llm_performance"]
