# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Build the LLM benchmark sweep from the model spec."""

from __future__ import annotations

import logging
import os
from dataclasses import replace
from pathlib import Path
from typing import List, Optional

from .config import LLMRunConfig, ServerConnection
from .benchmark_protocol import fixed_workload_repetitions, uses_fixed_workload

logger = logging.getLogger(__name__)

# What the text sweep sends. ``random`` (the default) is ``vllm bench serve``'s
# token salad. ``speed_bench`` sends nvidia/SPEED-Bench text cut to exactly each
# point's ISL (``speed_bench_prompts``): the construction block-granular models
# always use, here on request for any model. A speculative decoder accepts
# drafts on language and rejects them on token salad, so the two measure
# different things. An unknown value fails the run.
BENCHMARK_PROMPTS_ENV = "BENCHMARK_PROMPTS"
BENCHMARK_PROMPT_SOURCES = ("random", "speed_bench")


def requested_prompt_source() -> str:
    """``BENCHMARK_PROMPTS`` as one of ``BENCHMARK_PROMPT_SOURCES``."""
    value = (os.environ.get(BENCHMARK_PROMPTS_ENV) or "random").strip().lower()
    if value not in BENCHMARK_PROMPT_SOURCES:
        raise ValueError(
            f"Invalid {BENCHMARK_PROMPTS_ENV}={os.environ.get(BENCHMARK_PROMPTS_ENV)!r}. "
            f"Expected one of {list(BENCHMARK_PROMPT_SOURCES)}."
        )
    return value


def get_llm_configs(
    model_spec,
    device,
    *,
    limit_samples_mode: Optional[str] = None,
) -> List[LLMRunConfig]:
    """Return the text-benchmark sweep for ``model_spec`` on ``device``.

    ``device`` is a ``DeviceTypes`` value (``ctx.device``). Structured-output
    and media (CNN/image/VLM) params are skipped — the LLM runner is
    text-only, so any param without both ``isl`` and ``osl`` is dropped.
    ``limit_samples_mode`` honours v1's smoke-test selection when set.
    """
    from workflow_module.engine_types import EvalLimitMode
    from workflow_module.target_pack import get_target_pack

    pack = get_target_pack()
    benchmark_config = pack.benchmark_config(model_spec)

    if (
        limit_samples_mode
        and EvalLimitMode.from_string(limit_samples_mode) == EvalLimitMode.SMOKE_TEST
    ):
        benchmark_config = pack.smoke_test_benchmark_config(benchmark_config, device)

    configured_devices = {
        dev for task in benchmark_config.tasks for dev in task.param_map
    }
    if device not in configured_devices:
        available = sorted(getattr(dev, "name", str(dev)) for dev in configured_devices)
        raise ValueError(
            f"No benchmark params for device={getattr(device, 'name', device)!r} "
            f"for model_id={model_spec.model_id!r}. Configured devices: {available}."
        )

    text_params = [
        params
        for task in benchmark_config.tasks
        for params in task.param_map.get(device, [])
        if params.isl is not None
        and params.osl is not None
        and params.task_type == "text"
    ]

    metadata = getattr(model_spec, "metadata", None) or {}
    token_timing = uses_fixed_workload(metadata)
    repetitions = fixed_workload_repetitions(metadata) if token_timing else 1
    require_complete_metrics = bool(
        metadata.get("benchmark_require_complete_metrics", False)
    )

    def target_key(params):
        shape = (params.isl, params.osl, params.max_concurrency)
        return (*shape, params.num_prompts) if token_timing else shape

    targets_by_shape = {
        target_key(params): params.targets for params in text_params if params.targets
    }
    priority_by_shape = {
        (params.isl, params.osl, params.max_concurrency): params.priority
        for params in text_params
        if getattr(params, "priority", None)
    }
    target_priorities_by_shape = {
        (params.isl, params.osl, params.max_concurrency): params.target_priorities
        for params in text_params
        if getattr(params, "target_priorities", None)
    }
    goodput_by_shape = {
        (params.isl, params.osl, params.max_concurrency): params.goodput
        for params in text_params
        if getattr(params, "goodput", None)
    }

    output_block_size = int(metadata.get("output_block_size", 1) or 1)
    speed_bench_text = (
        output_block_size > 1 or requested_prompt_source() == "speed_bench"
    )
    configs: List[LLMRunConfig] = []
    seen = set()
    for params in text_params:
        key = (params.isl, params.osl, params.max_concurrency, params.num_prompts)
        if key in seen:
            continue
        seen.add(key)
        shape = (params.isl, params.osl, params.max_concurrency)
        targets = dict(targets_by_shape.get(target_key(params), {}))
        has_targets = bool(targets)
        configs.append(
            LLMRunConfig(
                isl=params.isl,
                osl=params.osl,
                max_concurrency=params.max_concurrency,
                num_prompts=params.num_prompts,
                targets=targets,
                output_block_size=output_block_size,
                token_timing=token_timing,
                require_complete_metrics=require_complete_metrics,
                full_workload_warmup=token_timing and has_targets,
                repetitions=repetitions if token_timing and has_targets else 1,
                custom_dataset_path=(
                    Path(
                        f"speed_bench_prompts_isl-{params.isl}_n-{params.num_prompts}.jsonl"
                    )
                    if speed_bench_text
                    else None
                ),
                priority=priority_by_shape.get(shape),
                target_priorities=target_priorities_by_shape.get(shape),
                goodput=goodput_by_shape.get(shape),
            )
        )

    if not configs:
        logger.warning(
            "No text benchmark params for model_id=%s on device=%s",
            model_spec.model_id,
            getattr(device, "name", device),
        )
    return configs


def ensure_custom_dataset(
    config: LLMRunConfig,
    server: ServerConnection,
    output_dir: Path,
) -> LLMRunConfig:
    """Materialize a configured custom dataset and resolve its path."""
    path = config.custom_dataset_path
    if path is None:
        return config
    resolved = path if path.is_absolute() else output_dir / path
    if not resolved.exists():
        from .speed_bench_prompts import write_speed_bench_prompt_file

        try:
            write_speed_bench_prompt_file(
                output_path=resolved,
                model=server.model,
                target_isl=config.isl,
                num_prompts=config.num_prompts,
                trust_remote_code=server.tokenizer_trust_remote_code,
            )
        except Exception as build_error:
            raise RuntimeError(
                "SPEED-Bench prompt construction failed for "
                f"{server.model} isl={config.isl}; refusing to run a mislabeled "
                "random-input benchmark"
            ) from build_error
    if resolved != path:
        return replace(config, custom_dataset_path=resolved)
    return config


__all__ = ["ensure_custom_dataset", "get_llm_configs"]
