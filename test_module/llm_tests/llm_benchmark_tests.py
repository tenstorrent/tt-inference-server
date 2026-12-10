# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""LLM benchmark caller — select a perf-tool driver and run the sweep.

Bridges ``test_module`` to ``llm_module`` for the standard LLM performance
benchmark. The ``--tools`` value picks one driver; the sweep is
``BENCHMARK_CONFIGS`` matrix; the run is delegated to the existing
``run_llm_performance`` orchestrator, which forwards the resulting Blocks to
``workflow_module`` for the unified report.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

from llm_module import (
    AIPerfDriver,
    GenAIPerfDriver,
    GuideLLMDriver,
    LLMDriver,
    VLLMBenchDriver,
)
from llm_module.runner import RunnerResult
from report_module.schema import Block

from ..context import MediaContext
from .llm_performance_tests import run_llm_performance

logger = logging.getLogger(__name__)


def _make_driver(tools: str, venv_python: Optional[Path]) -> LLMDriver:
    """Instantiate the driver for ``tools``, wiring its interpreter/binary."""
    py = Path(venv_python) if venv_python else Path(sys.executable)
    if tools == "vllm":
        return VLLMBenchDriver(vllm_binary=str(py.parent / "vllm"))
    if tools == "aiperf":
        return AIPerfDriver(venv_python=py)
    if tools == "guidellm":
        # Pin the venv's guidellm; os.execv doesn't put the venv bin on PATH,
        # so shutil.which would otherwise pick up a stray ~/.local install.
        return GuideLLMDriver(
            venv_python=py, guidellm_binary=str(py.parent / "guidellm")
        )
    if tools in ("genai", "genai_perf"):
        # genai-perf runs via the NVIDIA Triton SDK Docker image, not a venv.
        return GenAIPerfDriver()
    raise ValueError(
        f"Unknown LLM benchmark tool {tools!r}. Expected one of: "
        "vllm, aiperf, genai, guidellm."
    )


def run_llm_bench(
    ctx: MediaContext,
    *,
    tools: str = "vllm",
    auth_token: str = "",
    venv_python: Optional[Path] = None,
    goodput: Optional[str] = None,
) -> RunnerResult:
    """Run the LLM performance sweep for ``tools`` and emit Blocks.

    The launcher (``run_llm_bench.py``) has already put us inside the
    tool-specific venv, so ``sys.executable`` is the right interpreter and
    ``<venv>/bin/vllm`` is the right ``vllm`` CLI when ``venv_python`` is not
    given explicitly.

    ``goodput`` is the AIPerf ``--goodput`` SLO string; only the ``aiperf``
    driver consumes it, so a warning is logged if it is set for another tool.
    """
    metadata = getattr(ctx.model_spec, "metadata", None) or {}
    from llm_module.benchmark_protocol import uses_fixed_workload

    if uses_fixed_workload(metadata):
        if tools != "vllm":
            raise ValueError("Fixed token-timing references require --tools vllm")
        # Keep the frozen client dependencies separate from newer tokenizer
        # requirements used by other models, including the release child path.
        from workflow_module.engine_types import WorkflowVenvType
        from workflow_module.venv_provisioner import get_venv_provisioner

        provisioner = get_venv_provisioner()
        venv_type = WorkflowVenvType.LLM_VLLM_TOKEN_TIMING
        if not provisioner.provision(venv_type, ctx.model_spec):
            raise RuntimeError("Failed to provision the fixed token-timing client")
        venv_python = Path(provisioner.venv_python(venv_type))
    driver = _make_driver(tools, venv_python)

    if goodput and tools != "aiperf":
        logger.warning(
            "--goodput is only supported by --tools aiperf; ignoring for tool=%s.",
            tools,
        )
        goodput = None

    if tools == "guidellm":
        #  --tools guidellm runs the dataset-driven scenario set
        # (multi_turn_chat / custom_dataset / omni_modal) Selection + per-scenario knobs ride on --workflow-args.
        from llm_module import build_guidellm_scenarios

        configs = build_guidellm_scenarios(
            ctx.model_spec,
            ctx.runtime_config,
            output_root=Path(ctx.output_path),
            auth_token=auth_token,
        )
    else:
        # NOTE: vllm (default) / aiperf / genai use the text-only sweep. For a
        # VLM this benchmarks the model as a text LLM — image params are dropped
        # by get_llm_configs. To exercise the vision path (omni_modal_image),
        # run --tools guidellm.
        limit_samples_mode = getattr(ctx.runtime_config, "limit_samples_mode", None)
        from llm_module.benchmark_configs import get_llm_configs

        configs = get_llm_configs(
            ctx.model_spec,
            ctx.device,
            limit_samples_mode=limit_samples_mode,
            concurrency_sweeps=bool(
                getattr(ctx.runtime_config, "concurrency_sweeps", False)
            ),
        )
    if not configs:
        logger.error(
            "No LLM benchmark configs for model=%s device=%s; nothing to run.",
            ctx.model_spec.model_name,
            getattr(ctx.device, "name", ctx.device),
        )
        return RunnerResult()

    logger.info(
        "Running LLM benchmark: tool=%s over %d sweep point(s)",
        driver.name,
        len(configs),
    )
    result = run_llm_performance(
        ctx,
        driver=driver,
        configs=configs,
        auth_token=auth_token,
        goodput=goodput,
    )
    grid_block = benchmark_grid_block(ctx.model_spec)
    if grid_block is not None:
        result.blocks.append(grid_block)
    return result


def benchmark_grid_block(model_spec) -> Optional[Block]:
    """Release grid table: every (ISL, OSL, concurrency) cell with run / N/A.

    Only models with an entry in MODEL_BENCHMARK_GRIDS get this block. Cells
    that do not fit (context, seats or KV pool) are listed as N/A with the
    reason, so the report shows the whole grid and not only the runnable part.
    """
    from reference_config.benchmarking.benchmark_config import benchmark_grid_cells

    cells = benchmark_grid_cells(model_spec)
    if not cells:
        return None
    records = [
        {
            "isl": c["isl"],
            "osl": c["osl"],
            "concurrency": c["concurrency"],
            "status": "run" if c["fits"] else "N/A",
            "reason": c.get("reason") or "",
        }
        for c in cells
    ]
    return Block(
        kind="benchmark_grid",
        data={"records": records},
        title="Benchmark grid (release)",
        task_type="benchmark",
        id="release_grid",
    )


__all__ = ["run_llm_bench"]
