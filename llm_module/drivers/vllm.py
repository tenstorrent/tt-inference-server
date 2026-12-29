# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

"""``vllm bench serve`` driver.

Self-contained port of the v1 ``benchmarking/run_benchmarks.py`` command
build + invocation: assumes the ``vllm`` CLI is available on PATH (or
provided via ``vllm_binary``) and writes ``--save-result`` JSON into the
sweep output dir.
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import secrets
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from utils.url_helpers import uses_remote_base_url

from ..config import DriverContext, LLMRunConfig, ServerConnection
from ..goodput import VLLM_GOODPUT_KEYS, render_goodput
from ..parsers.vllm import VLLMBenchParser
from ..fixed_workload_protocol import validate_fixed_workload
from ._subprocess import load_json, run_command, safe_filename_part
from .base import DriverResult, LLMDriver

logger = logging.getLogger(__name__)


def _resolve_auth_token(server: ServerConnection) -> str:
    return (
        server.auth_token or os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY") or ""
    )


def benchmark_cache_salt(config: LLMRunConfig) -> str:
    """A prefix-cache salt unique to this sweep point and driver invocation."""
    return f"bench-isl{config.isl}-osl{config.osl}-c{config.max_concurrency}-{uuid.uuid4().hex[:12]}"


# vllm bench serve (--backend, --endpoint) per LLMRunConfig.endpoint (mirrors
# workflows.model_spec.BENCHMARK_ENDPOINTS; llm_module does not import workflows).
VLLM_BENCH_ENDPOINTS = {
    "chat": ("openai-chat", "/v1/chat/completions"),
    "completions": ("openai", "/v1/completions"),
}


def build_vllm_bench_serve_argv(
    *,
    vllm_binary: str,
    config: LLMRunConfig,
    server: ServerConnection,
    result_filename: Path,
    dataset_seed: int = 0,
) -> Tuple[List[str], str]:
    """Build the ``vllm bench serve`` argv list.

    ``dataset_seed`` is the random dataset's ``--seed``; use a distinct one per
    invocation (see ``VLLMBenchDriver``) so prompts don't hit the prefix cache.

    Local servers use ``--host``/``--port`` and vLLM-specific ``extra_body``.
    Remote OpenAI-compatible endpoints (e.g. the Tenstorrent console) need
    ``--base-url`` with TLS and vLLM's internal ready check disabled after
    ``RemoteOpenAIController`` has already probed ``/v1/models``.

    The endpoint key is returned, never put on the argv: the caller passes it
    as ``OPENAI_API_KEY``, which vLLM sends as the bearer token.
    ``vllm bench serve`` prints its parsed arguments at startup, and that
    output is in the run log uploaded with the CI artifact.
    """
    auth_token = _resolve_auth_token(server)
    headers = ["Accept-Encoding=identity"]
    if config.endpoint not in VLLM_BENCH_ENDPOINTS:
        raise ValueError(
            f"Unknown benchmark endpoint {config.endpoint!r}; "
            f"expected one of {sorted(VLLM_BENCH_ENDPOINTS)}"
        )
    if config.endpoint != "chat" and (
        config.custom_dataset_path is not None or config.token_timing
    ):
        # The custom dataset holds chat content sized for one chat-template
        # application, and the token-timing client times chat content deltas.
        raise ValueError(
            "benchmark endpoint 'completions' supports only the random dataset "
            "without token timing"
        )
    backend, endpoint = VLLM_BENCH_ENDPOINTS[config.endpoint]

    cmd: List[str] = [
        vllm_binary,
        "bench",
        "serve",
        "--backend",
        backend,
        "--endpoint",
        endpoint,
        "--model",
        server.model,
        "--max-concurrency",
        str(config.max_concurrency),
        "--num-prompts",
        str(config.num_prompts),
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--save-result",
        "--save-detailed",
        "--result-filename",
        str(result_filename),
        "--seed",
        str(dataset_seed),
    ]

    goodput = render_goodput(config.goodput, VLLM_GOODPUT_KEYS)
    if goodput:
        # --goodput takes space-separated KEY:VALUE SLO pairs as separate
        # argv tokens (nargs="+"; keys ttft/tpot/e2el, milliseconds). With
        # it the result JSON gains request_goodput (good requests/sec).
        cmd.extend(["--goodput", *goodput.split()])

    if config.token_timing:
        cmd.extend(
            [
                "--ignore-eos",
                "--tokenizer",
                server.tokenizer,
                "--random-range-ratio",
                "0.0",
                "--request-rate",
                "inf",
                "--num-warmups",
                "0",
            ]
        )
    elif server.benchmark_tokenizer:
        cmd.extend(["--tokenizer", server.benchmark_tokenizer])

    if config.custom_dataset_path is not None:
        cmd.extend(
            [
                "--dataset-name",
                "custom",
                "--dataset-path",
                str(config.custom_dataset_path),
                "--custom-output-len",
                str(config.osl),
                "--disable-shuffle",
                # The custom file contains raw chat content sized so the server's
                # single template application reaches the requested ISL.
                "--skip-chat-template",
            ]
        )
    else:
        cmd.extend(
            [
                "--dataset-name",
                "random",
                "--random-input-len",
                str(config.isl),
                "--random-output-len",
                str(config.osl),
            ]
        )

    is_remote_base_url = uses_remote_base_url(
        server.url_with_port,
        server.is_remote,
    )
    if server.tokenizer_trust_remote_code or is_remote_base_url:
        cmd.append("--trust-remote-code")

    extra_body = {"seed": 42} if config.token_timing else {}
    # Benchmarks run with the prefix cache effectively off for their own
    # requests (see LLMRunConfig.cache_salt); the server keeps its default.
    extra_body["cache_salt"] = config.cache_salt or benchmark_cache_salt(config)
    if is_remote_base_url:
        cmd.extend(["--base-url", server.url_with_port])
        cmd.extend(["--ready-check-timeout-sec", "0"])
    else:
        cmd.extend(["--host", server.host, "--port", str(server.service_port)])
        extra_body["truncate_prompt_tokens"] = config.isl

    if extra_body:
        cmd.extend(["--extra-body", json.dumps(extra_body)])

    # vllm bench serve defines --header with nargs="*"; pass all headers on one flag.
    cmd.extend(["--header", *headers])
    return cmd, auth_token


class VLLMBenchDriver(LLMDriver):
    name = "vllm"
    _parser = VLLMBenchParser()

    def __init__(self, vllm_binary: Optional[str] = None) -> None:
        self.vllm_binary = vllm_binary or shutil.which("vllm") or "vllm"
        # One seed per invocation: with a shared seed, request i at a longer
        # ISL extends request i at a shorter one and hits the prefix cache.
        # Random base so a rerun against a live server gets fresh prompts.
        self._dataset_seeds = itertools.count(secrets.randbelow(2**31))

    def run(
        self,
        config: LLMRunConfig,
        server: ServerConnection,
        context: DriverContext,
    ) -> DriverResult:
        context.output_dir.mkdir(parents=True, exist_ok=True)
        run_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        result_filename = context.output_dir / (
            f"benchmark_{safe_filename_part(server.model)}_{run_ts}"
            f"_isl-{config.isl}_osl-{config.osl}"
            f"_maxcon-{config.max_concurrency}_n-{config.num_prompts}.json"
        )

        dataset_seed = next(self._dataset_seeds)
        logger.info("vllm bench serve dataset seed: %d", dataset_seed)
        cmd, auth_token = build_vllm_bench_serve_argv(
            vllm_binary=self.vllm_binary,
            config=config,
            server=server,
            result_filename=result_filename,
            dataset_seed=dataset_seed,
        )

        binary = Path(shutil.which(self.vllm_binary) or self.vllm_binary)
        if config.token_timing:
            cmd = [
                str(binary.parent / "python"),
                str(Path(__file__).parents[1] / "vllm_token_timing.py"),
                *cmd[1:],
            ]
        else:
            # Every request gets its own prefix-cache salt (LLMRunConfig.cache_salt +
            # llm_module/vllm_bench_cache_off.py): vllm bench serve sends an untimed
            # test request with the first prompt, and under one per-invocation salt
            # the measured prompt 0 would hit the blocks that request just filled.
            cmd = [
                str(binary.parent / "python"),
                str(Path(__file__).parents[1] / "vllm_bench_cache_off.py"),
                *cmd[1:],
            ]

        env = dict(context.extra_env)
        if auth_token:
            env["OPENAI_API_KEY"] = auth_token

        rc = run_command(cmd, env=env, timeout_s=context.per_run_timeout_s)
        raw = load_json(result_filename) if rc == 0 else None
        if raw is not None and config.token_timing:
            raw["tt_timing_protocol"] = "first-to-last-nonempty-content"
            try:
                validate_fixed_workload(raw, config)
            except (ValueError, KeyError, TypeError) as exc:
                logger.error(
                    "Invalid fixed-workload evidence in %s: %s", result_filename, exc
                )
                rc = 1
        if raw is not None and config.output_block_size > 1:
            raw["tt_output_block_size"] = config.output_block_size
        if raw is not None and config.endpoint != "chat":
            raw["tt_endpoint"] = VLLM_BENCH_ENDPOINTS[config.endpoint][1]
        return DriverResult(return_code=rc, raw=raw, raw_path=result_filename)


__all__ = ["VLLMBenchDriver", "build_vllm_bench_serve_argv"]
