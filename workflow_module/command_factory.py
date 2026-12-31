# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from workflows.runtime_config import RuntimeConfig

from utils.model_naming import slugify_model_id
from utils.url_helpers import build_base_url, is_remote_server, resolve_deploy_url

from test_module import MediaContext

from .commands import (
    Command,
    ServerCommand,
    ServerLaunchSpec,
    SummaryCommand,
    WorkflowCommand,
)
from .device_catalog import get_device_catalog
from .execution import (
    AgenticTracesOptions,
    LLMBenchOptions,
    LLMEvalOptions,
    OrchestratorMetadata,
    PrefixCacheOptions,
    ServingBenchOptions,
    SpecDecodeOptions,
)
from .engine_types import WorkflowVenvType
from .model_catalog import ModelSpecLike, get_model_spec_provider
from .server_lifecycle import get_server_lifecycle
from .venv_provisioner import get_venv_provisioner

# Workflows whose LLM path runs the standard-eval / perf-benchmark child.
_LLM_BENCH_WORKFLOWS = frozenset({"benchmarks", "release"})
_LLM_EVAL_WORKFLOWS = frozenset({"evals", "release"})

logger = logging.getLogger(__name__)


class CommandFactory:
    """Builds the list of commands a WorkflowRunner will execute.

    Emits the workflow command(s) for ``args`` and, when ``server_launch`` is
    supplied, prepends a :class:`ServerCommand` so the runner brings the server
    up before running any workflow.
    """

    @staticmethod
    def build(
        args: argparse.Namespace,
        *,
        server_launch: Optional[ServerLaunchSpec] = None,
    ) -> List[Command]:
        commands = CommandFactory._workflow_commands(args)
        if server_launch is not None:
            commands.insert(0, ServerCommand(server_launch))
        return commands

    @staticmethod
    def _workflow_commands(args: argparse.Namespace) -> List[Command]:
        _canonicalize_cli_model(args)
        metadata = _build_orchestrator_metadata(args)
        repeat = max(1, int(getattr(args, "repeat", 1) or 1))
        if repeat == 1:
            return [_workflow_command(args, _build_context(args), metadata)]
        return _build_repeated_commands(args, metadata, repeat)


def _workflow_command(
    args: argparse.Namespace,
    ctx: MediaContext,
    metadata: OrchestratorMetadata,
    *,
    continue_on_failure: bool = False,
) -> WorkflowCommand:
    return WorkflowCommand(
        ctx=ctx,
        workflow_name=args.workflow,
        orchestrator_metadata=metadata,
        num_prompts=args.num_prompts,
        continue_on_failure=continue_on_failure,
    )


def _output_leaf(args: argparse.Namespace, timestamp: Optional[str] = None) -> str:
    """Directory name for this run's output, stamped with its start time so
    reruns don't write into the same folder."""
    timestamp = timestamp or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return f"{slugify_model_id(args.model)}_{args.device}_{args.workflow}_{timestamp}"


def _build_repeated_commands(
    args: argparse.Namespace,
    metadata: OrchestratorMetadata,
    repeat: int,
) -> List[Command]:
    """N per-run workflows into ``run_NN/`` subfolders + a final summary."""
    leaf = _output_leaf(args)
    container = Path(args.output_dir) / leaf
    commands: List[Command] = []
    for run_index in range(1, repeat + 1):
        run_output = container / f"run_{run_index:02d}" / leaf
        ctx = _build_context(args, output_path=run_output)
        commands.append(
            _workflow_command(args, ctx, metadata, continue_on_failure=True)
        )
    commands.append(
        SummaryCommand(
            container_dir=container,
            summary_output_dir=container / "summary",
        )
    )
    return commands


def _load_model_spec_override(path: Optional[str]) -> Optional[ModelSpecLike]:
    """Prefer the already-resolved runtime spec over re-resolving from the catalog.

    run.py resolves --impl/--engine and any CLI overrides into this JSON before
    dispatching here. Re-resolving fresh from the catalog by (model, device)
    alone silently drops that resolution whenever more than one impl targets
    the same model+device: it always falls back to whichever device_model_spec
    has default_impl=True, ignoring the impl that was actually selected.
    """
    if not path:
        return None
    return get_model_spec_provider().load_runtime_spec(path)


def _canonicalize_cli_model(args: argparse.Namespace) -> None:
    """Rewrite bare ``--model`` to the catalog HF identity when resolvable.

    Input dual-accept (basename or full repo id) stays for CLI compat; after
    this point ``args.model`` is the identity used for eval lookup, output
    dirs, and report metadata.
    """
    override = _load_model_spec_override(getattr(args, "runtime_model_spec_json", None))
    if override is not None and override.hf_model_repo:
        args.model = override.hf_model_repo
        return
    try:
        model_spec = get_model_spec_provider().resolve(
            model=args.model, device=args.device
        )
    except (ValueError, AssertionError, KeyError):
        return
    if model_spec.hf_model_repo:
        args.model = model_spec.hf_model_repo


def _build_context(
    args: argparse.Namespace, output_path: Optional[Path] = None
) -> MediaContext:
    model_spec = _load_model_spec_override(
        getattr(args, "runtime_model_spec_json", None)
    )
    if model_spec is None:
        model_spec = get_model_spec_provider().resolve(
            model=args.model, device=args.device
        )
    model_spec.cli_args["device"] = args.device
    if args.num_prompts is not None:
        model_spec.cli_args["sdxl_num_prompts"] = max(2, args.num_prompts)

    device = get_device_catalog().from_string(args.device)
    runtime_config = _load_runtime_config(args.runtime_model_spec_json)
    # An explicit --agentic-benchmark on the engine command line overrides the
    # value carried in the runtime_config JSON, so a direct run_workflows.py
    # invocation (or a stale JSON) still honors the flag.
    cli_agentic_benchmark = getattr(args, "agentic_benchmark", None)
    if cli_agentic_benchmark and runtime_config is not None:
        runtime_config.agentic_benchmark = cli_agentic_benchmark

    if output_path is None:
        output_path = args.output_dir / _output_leaf(args)
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    eval_cfg = _resolve_eval_config(model_spec)
    all_params = eval_cfg if eval_cfg is not None else []

    return MediaContext(
        all_params=all_params,
        model_spec=model_spec,
        device=device,
        output_path=str(output_path),
        service_port=args.service_port,
        spec_tests_num_prompts_cap=args.num_prompts,
        runtime_config=runtime_config,
        server_url=_resolve_server_url(args, runtime_config),
        remote_server=is_remote_server(runtime_config, args),
    )


def _resolve_server_url(
    args: argparse.Namespace, runtime_config: Optional[RuntimeConfig]
) -> str:
    """Pick the inference-server URL to target an already-running server.

    Prefers the explicit ``--server-url`` CLI flag (merging ``--service-port``
    when no port is present on the URL), then delegates to the shared
    :func:`resolve_deploy_url` (``RuntimeConfig.server_url`` propagated
    through the workflow dispatch, then the ``DEPLOY_URL`` env var, then the localhost
    default). This routes the workflow engine through the same single source of truth as every
    v1 workflow rather than re-deriving the precedence here.
    """
    explicit = getattr(args, "server_url", None)
    if explicit:
        port = getattr(args, "service_port", None)
        if port is not None:
            return build_base_url(explicit, port)
        return explicit
    return resolve_deploy_url(runtime_config)


def _resolve_eval_config(model_spec):
    from .target_pack import eval_config_for_spec

    cfg = eval_config_for_spec(model_spec)
    if cfg is None:
        logger.warning(
            "No EvalConfig registered for model=%r; eval task metadata will be empty.",
            model_spec.hf_model_repo,
        )
    return cfg


def _build_orchestrator_metadata(args: argparse.Namespace) -> OrchestratorMetadata:
    runtime_config = _load_runtime_config(args.runtime_model_spec_json)
    server_mode = _resolve_server_mode(args, runtime_config)
    return OrchestratorMetadata(
        server_mode=server_mode,
        run_command=_resolve_run_command(),
        runtime_model_spec_json=args.runtime_model_spec_json,
        prefix_cache=_build_prefix_cache_options(args),
        spec_decode=_build_spec_decode_options(args),
        serving_bench=_build_serving_bench_options(args),
        llm_bench=_build_llm_bench_options(args),
        llm_eval=_build_llm_eval_options(args),
        agentic_traces=_build_agentic_traces_options(args),
    )


def _build_llm_bench_options(args: argparse.Namespace) -> Optional[LLMBenchOptions]:
    """Translate ``--tools`` into ``LLMBenchOptions`` for the LLM perf benchmark.

    Built for ``--workflow benchmarks`` and ``--workflow release`` (whose
    benchmark child runs the same sweep). The prefix-cache / spec-decode
    variants have their own options and are excluded.
    """
    if getattr(args, "workflow", None) not in _LLM_BENCH_WORKFLOWS:
        return None
    if getattr(args, "workflow", None) == "benchmarks" and getattr(
        args, "prefix_cache", False
    ):
        return None
    if getattr(args, "workflow", None) == "benchmarks" and getattr(
        args, "spec_decode", False
    ):
        return None
    return LLMBenchOptions(
        tools=getattr(args, "tools", None) or "vllm",
        auth_token=_resolve_auth_token(args),
        venv_python=_release_bench_venv_python(args),
        goodput=getattr(args, "goodput", None),
    )


def _release_bench_venv_python(args: argparse.Namespace) -> Optional[str]:
    """Tool-venv interpreter for the release benchmark child.

    A standalone benchmarks run is already inside the tool venv (run_llm_bench.py
    re-execs there), so its driver uses ``sys.executable`` — return ``None``.
    A release run executes in the WORKFLOW_RUN_SCRIPT venv, so pin the default
    perf-tool venv (LLM_VLLM); the workflow dispatch provisions it before run.py.
    """
    return _release_venv_python(args, WorkflowVenvType.LLM_VLLM)


def _release_venv_python(args: argparse.Namespace, venv_type) -> Optional[str]:
    """Interpreter pinned for release children that need a tool venv."""
    if getattr(args, "workflow", None) != "release":
        return None
    return get_venv_provisioner().venv_python(venv_type)


def _build_llm_eval_options(args: argparse.Namespace) -> Optional[LLMEvalOptions]:
    """Bearer-token plumbing for the LLM standard-eval child (evals/release)."""
    if getattr(args, "workflow", None) not in _LLM_EVAL_WORKFLOWS:
        return None
    return LLMEvalOptions(
        auth_token=_resolve_auth_token(args),
    )


def _build_agentic_traces_options(
    args: argparse.Namespace,
) -> Optional[AgenticTracesOptions]:
    """Translate the ``--agentic-traces-*`` CLI flags into options.

    Built for ``--workflow agentic_traces`` and for ``--workflow release
    --agentic-traces``, whose release child runs the same sweep; ``None`` for
    every other workflow, which is also what keeps ``ReleaseWorkflow`` from
    adding the child.

    ``venv_python`` is only pinned for the release path. A standalone run is
    already inside the AGENTIC_TRACES venv (``launchers/run_agentic_traces.py``
    re-execs there), so the driver's ``sys.executable`` fallback is the
    interpreter that owns the InferenceX AIPerf fork; a release child instead
    runs in WORKFLOW_RUN_SCRIPT and would otherwise invoke an ``aiperf`` that
    isn't the fork.
    """
    workflow = getattr(args, "workflow", None)
    is_release_child = workflow == "release" and getattr(args, "agentic_traces", False)
    if workflow != "agentic_traces" and not is_release_child:
        return None

    return AgenticTracesOptions(
        mode=getattr(args, "agentic_traces_mode", None) or "full",
        trace_sources=getattr(args, "agentic_traces_sources", None),
        duration_override=getattr(args, "agentic_traces_duration", None),
        git_ref_override=getattr(args, "agentic_traces_git_ref", None),
        metrics_urls=tuple(getattr(args, "agentic_traces_metrics_url", None) or ()),
        auth_token=_resolve_auth_token(args),
        venv_python=(
            _release_venv_python(args, WorkflowVenvType.AGENTIC_TRACES)
            if is_release_child
            else None
        ),
    )


def _build_serving_bench_options(
    args: argparse.Namespace,
) -> Optional[ServingBenchOptions]:
    if getattr(args, "workflow", None) != "serving_bench":
        return None
    return ServingBenchOptions(suites=getattr(args, "serving_bench_suites", None))


def _build_prefix_cache_options(
    args: argparse.Namespace,
) -> Optional[PrefixCacheOptions]:
    """Translate the ``--prefix-cache*`` CLI flags into ``PrefixCacheOptions``.

    Returns ``None`` (the default) for every non-prefix-cache run, leaving
    ``BenchmarksWorkflow`` on its normal media-task dispatch. The flags are
    only present when ``run.py`` registered them, so ``getattr`` guards keep
    this safe for the image-model entry path that never adds them.
    """
    if not getattr(args, "prefix_cache", False):
        return None

    return PrefixCacheOptions(
        preset=args.prefix_cache_preset,
        scenarios=args.prefix_cache_scenarios,
        arrival_pattern=args.prefix_cache_arrival,
        request_rate=args.prefix_cache_request_rate,
        scenarios_json=args.prefix_cache_scenarios_json,
        trace_path=args.prefix_cache_trace,
        goodput=getattr(args, "prefix_cache_goodput", None),
        auth_token=_resolve_auth_token(args),
        metrics_urls=tuple(getattr(args, "prefix_cache_metrics_url", None) or ()),
        venv_python=_release_venv_python(args, WorkflowVenvType.PREFIX_CACHE),
    )


def _build_spec_decode_options(
    args: argparse.Namespace,
) -> Optional[SpecDecodeOptions]:
    """Translate the ``--spec-decode*`` CLI flags into ``SpecDecodeOptions``.

    Returns ``None`` (the default) for every non-spec-decode run, leaving
    ``BenchmarksWorkflow`` on its normal media-task dispatch. The flags are
    only present when ``run.py`` registered them, so ``getattr`` guards keep
    this safe for the image-model entry path that never adds them.
    """
    if not getattr(args, "spec_decode", False):
        return None

    return SpecDecodeOptions(
        preset=args.spec_decode_preset,
        warmup_requests=args.spec_decode_warmup_requests,
        auth_token=_resolve_auth_token(args),
        metrics_urls=tuple(getattr(args, "spec_decode_metrics_url", None) or ()),
        venv_python=_release_venv_python(args, WorkflowVenvType.SPEC_DECODE),
    )


def _engine_from_runtime_spec_json(path: Optional[str]) -> Optional[str]:
    """``inference_engine`` (adapter value form, e.g. ``"forge"``) from the runtime spec JSON."""
    if not path:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            engine = (json.load(f).get("runtime_model_spec") or {}).get(
                "inference_engine"
            )
    except (OSError, ValueError):
        return None
    # Serialized as the enum value ("forge"/"media"/"vLLM"); the adapter
    # tolerates the name form too.
    return get_server_lifecycle().normalize_engine_value(engine)


def _resolve_auth_token(args: argparse.Namespace) -> str:
    """Resolve the bearer token the eval/benchmark clients send.

    Forge/media servers check a *literal* ``Bearer $API_KEY`` and never decode
    JWTs; only vLLM/tt-metal validates a JWT (a JWT to a forge/media server
    401s). Take the engine from the ``--runtime-model-spec-json`` v1 already
    resolved (via ``--impl``) -- re-resolving from the catalog picks the default
    spec, which is wrong for dual-catalog models (e.g. Llama-3.1-8B-Instruct is
    both FORGE and vLLM). Fall back to the catalog only when no JSON is present.
    """
    engine = _engine_from_runtime_spec_json(
        getattr(args, "runtime_model_spec_json", None)
    )
    if engine is None:
        try:
            spec = get_model_spec_provider().resolve(
                model=args.model, device=args.device
            )
            engine = getattr(spec.inference_engine, "value", spec.inference_engine)
        except Exception:  # pragma: no cover - defensive
            engine = None
    if get_server_lifecycle().uses_literal_api_key(engine):
        return os.getenv("VLLM_API_KEY") or os.getenv("API_KEY") or "your-secret-key"
    return _mint_jwt_if_secret(getattr(args, "jwt_secret", None))


def _mint_jwt_if_secret(jwt_secret_arg: Optional[str]) -> str:
    """Resolve the bearer token used by OpenAI-compatible benchmark clients.

    Looks at the ``--jwt-secret`` arg first, then ``$JWT_SECRET``. When no
    secret is supplied, falls back to literal ``API_KEY`` / ``OPENAI_API_KEY``
    for remote console endpoints. Matches the inference server's expected
    debug token for JWT auth when a secret is present. Used for the vLLM
    (tt-metal) server; forge/media servers go through the literal-key branch
    in :func:`_resolve_auth_token`.
    """
    secret = jwt_secret_arg or os.getenv("JWT_SECRET", "")
    if not secret:
        literal_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY", "")
        if literal_key:
            os.environ["OPENAI_API_KEY"] = literal_key
        return literal_key
    try:
        import jwt as _jwt
    except ImportError:
        logger.warning(
            "PyJWT is not installed; --jwt-secret was supplied but no token "
            "will be minted. Install pyjwt to enable JWT-protected servers."
        )
        return ""
    # NOTE: the payload must match the server's get_encoded_api_key()
    # (utils/vllm_run_utils.py) byte-for-byte. vLLM sets VLLM_API_KEY to that
    # token and authorizes by exact string comparison, not JWT validation, so
    # any extra claim (e.g. "exp") produces a different signature and a 401 on
    # every request. Keep this to {team_id, token_id} only, matching the server
    # and the in-container reference client (example_requests_client.py).
    # Keep only team_id and token_id (drop exp) so this minted key matches the
    # payload used by get_encoded_api_key.
    payload = {
        "team_id": "tenstorrent",
        "token_id": "debug-test",
    }
    encoded = _jwt.encode(payload, secret, algorithm="HS256")
    os.environ["OPENAI_API_KEY"] = encoded
    logger.info("Minted debug-test JWT and exported as OPENAI_API_KEY.")
    return encoded


def _load_runtime_config(path: Optional[str]) -> Optional[RuntimeConfig]:
    if not path:
        return None
    try:
        return RuntimeConfig.from_json(path)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as e:
        logger.warning(
            "Could not load runtime_model_spec_json=%r (%s); "
            "falling back to CLI flags for server_mode.",
            path,
            e,
        )
        return None


def _resolve_server_mode(
    args: argparse.Namespace, runtime_config: Optional[RuntimeConfig]
) -> str:
    if runtime_config is not None:
        return "docker" if runtime_config.docker_server else "API"
    return "docker" if args.docker_server else "API"


_RUN_COMMAND_ENV = "TT_RUN_COMMAND"
# Pre-rename env name; still honored so older callers keep working.
_LEGACY_RUN_COMMAND_ENV = "TT_V1_RUN_COMMAND"


def _resolve_run_command() -> str:
    """Resolve the ``run_command`` recorded in the report metadata."""
    propagated = os.environ.get(_RUN_COMMAND_ENV) or os.environ.get(
        _LEGACY_RUN_COMMAND_ENV
    )
    if propagated:
        return propagated
    return "python " + shlex.join(sys.argv)


__all__ = ["CommandFactory"]
