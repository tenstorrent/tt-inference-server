#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import os
import sys

# Pre-argparse: translate --dev-mode to MODEL_SPECS_ENV=dev before importing
# workflows.model_spec, which builds MODEL_SPECS at module import time.
# This keeps every consumer of MODEL_SPECS (argparse choices, eval_config,
# stress_tests, subprocess inheritance) on the same catalog as the resolver.
if "--dev-mode" in sys.argv[1:]:
    os.environ["MODEL_SPECS_ENV"] = "dev"

import argparse  # noqa: E402
import getpass  # noqa: E402
import logging  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

from workflows.bootstrap_uv import bootstrap_uv  # noqa: E402
from workflows.device_utils import infer_default_device  # noqa: E402
from workflows.log_setup import setup_run_logger  # noqa: E402
from workflows.model_spec import (  # noqa: E402
    MODEL_SPECS,
    ModelSpec,
    derive_custom_weights_spec,
    export_model_specs_json,
    get_runtime_model_spec,
)
from workflows.multihost_orchestrator import (
    MultiHostOrchestrator,
    get_expected_num_hosts,
    is_multihost_deployment,
    setup_multihost_config,
)
from workflows.quetzal_package import resolve_quetzal_package_mount  # noqa: E402
from workflows.requirements_cli import (
    add_requirements_argument,
    apply_requirements,
    register_requirements_providers,
    requirements_mode_in_argv,
)
from workflows.run_docker_server import (
    collect_tt_triage_logs,
    format_docker_command,
    generate_docker_run_command,
)
from workflows.runtime_config import RuntimeConfig
from workflows.eval_shard import parse_eval_shard  # noqa: E402
from workflows.setup_host import setup_host
from workflows.utils import (
    can_prompt_interactively,
    ensure_readwriteable_dir,
    get_default_hf_home_path,
    get_default_workflow_root_log_dir,
    get_run_id,
    load_dotenv,
    write_dotenv,
)
from workflows.workflow_dispatch import build_engine_commands, can_dispatch_to_engine
from workflows.validate_setup import run_multihost_validation_subprocess, validate_setup
from workflows.workflow_types import (
    DeviceTypes,
    InferenceEngine,
    ModelType,
    WorkflowType,
)

logger = logging.getLogger("run_log")


def parse_device_ids(value):
    try:
        # Split input by commas
        parts = value.split(",")
        # Convert to int and ensure all are non-negative
        device_ids = [int(p) for p in parts]
        if any(d < 0 for d in device_ids):
            raise ValueError
        return device_ids
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Invalid device-id list: '{value}'. Must be comma-separated non-negative integers (e.g. '0' or '0,1,2')"
        )


def _placeholder_llm(device):
    llms = [s for s in MODEL_SPECS.values() if s.model_type == ModelType.LLM]
    if not llms:
        return None
    if device:
        want = device.lower()
        match = next((s for s in llms if s.device_type.name.lower() == want), None)
        return (match.hf_model_repo, device) if match else None
    spec = llms[0]
    return spec.hf_model_repo, spec.device_type.name.lower()


def parse_arguments():
    valid_workflows = {w.name.lower() for w in WorkflowType}
    valid_devices = {device.name.lower() for device in DeviceTypes}
    valid_engines = {engine.to_string() for engine in InferenceEngine}

    # Build valid models set. The canonical model identifier is the full HF
    # repo id (e.g. "meta-llama/Llama-3.1-8B-Instruct"); the bare basename
    # (e.g. "Llama-3.1-8B-Instruct") is still accepted for backwards
    # compatibility. Only full repo ids are listed as "Available models".
    full_repo_models = set()
    valid_models = set()
    for _, config in MODEL_SPECS.items():
        full_repo_models.add(config.hf_model_repo)
        valid_models.add(config.hf_model_repo)
        valid_models.add(config.model_name)

    valid_impls = {config.impl.impl_name for _, config in MODEL_SPECS.items()}

    # A requirements-driven run supplies the model from the document, which may
    # name a model the catalog has never heard of, so the ``choices`` gate is
    # dropped when --requirements-json is present.
    requirements_mode = requirements_mode_in_argv()

    # required
    parser = argparse.ArgumentParser(
        description="A CLI for running workflows with optional docker, device, and workflow-args.",
        epilog="\nAvailable models:\n  " + "\n  ".join(sorted(full_repo_models)),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    # Not required at the argparse level: prefill_decode serves a mock stack
    # chosen by --served-model and only needs a placeholder spec. Every other
    # workflow still requires it -- enforced after parsing, where the
    # workflow is known.
    parser.add_argument(
        "--model",
        required=False,
        default=None,
        choices=None if requirements_mode else valid_models,
        # metavar because `choices` holds every full HF repo id; without it
        # argparse prints all of them in the usage line.
        metavar="MODEL",
        help="Model to run (full HF repo id, e.g. meta-llama/Llama-3.1-8B-Instruct). "
        "Required for every workflow except prefill_decode, which serves a mock "
        "stack chosen by --served-model and only needs a placeholder spec "
        "(auto-picked when --model is omitted). Defaults from the document "
        "when --requirements-json is given.",
    )
    add_requirements_argument(parser)
    parser.add_argument(
        "--workflow",
        required=True,
        choices=valid_workflows,
        help=f"Workflow to run (choices: {', '.join(valid_workflows)})",
    )
    parser.add_argument(
        "--tt-device",
        required=False,
        choices=valid_devices,
        help=f"Tenstorrent device option (choices: {', '.join(valid_devices)}). "
        "Defaults to the largest supported device available on the host.",
    )
    parser.add_argument(
        "--device",
        required=False,
        choices=valid_devices,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--impl",
        required=False,
        choices=valid_impls,
        help=f"Implementation option (choices: {', '.join(valid_impls)})",
    )
    parser.add_argument(
        "--engine",
        required=False,
        choices=valid_engines,
        help=f"Inference engine override (choices: {', '.join(valid_engines)}). "
        "Defaults to the model spec default inference_engine.",
    )
    # optional
    parser.add_argument(
        "--local-server", action="store_true", help="Run inference server on localhost"
    )
    parser.add_argument(
        "--docker-server",
        action="store_true",
        help="Run inference server in Docker container",
    )
    parser.add_argument(
        "-it",
        "--interactive",
        action="store_true",
        help="Run docker in interactive mode",
    )
    parser.add_argument(
        "--workflow-args",
        help="Additional workflow arguments (e.g., 'param1=value1 param2=value2')",
    )
    parser.add_argument(
        "--service-port",
        type=str,
        default=None,
        help="SERVICE_PORT. Defaults to the SERVICE_PORT env var, then 443 when "
        "--server-url is an https URL without an explicit port, else 8000.",
    )
    parser.add_argument(
        "--server-url",
        type=str,
        default=None,
        help="Base URL of an already-running inference server to target (e.g. 'http://192.168.1.10'). "
        "Overrides the default http://127.0.0.1. Use together with --service-port when not using --docker-server or --local-server. "
        "An explicit port in the URL wins; an https URL without a port defaults to 443 unless --service-port is given.",
    )
    parser.add_argument(
        "--bind-host",
        type=str,
        default="0.0.0.0",
        help="Host interface to bind published docker service port to (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--disable-trace-capture",
        action="store_true",
        help="Disables trace capture requests, use to speed up execution if inference server already runnning and traces captured.",
    )
    parser.add_argument(
        "--disable-metal-timeout",
        action="store_true",
        help="Disable tt-metal operation timeout and auto-triage on hang.",
    )
    parser.add_argument(
        "--percentile-report",
        action="store_true",
        help="Generate detailed percentile reports for stress tests (includes p05, p25, p50, p95, p99 for TTFT, TPOT, ITL, E2EL)",
    )
    parser.add_argument(
        "--dev-mode",
        action="store_true",
        help=(
            "Resolve the model spec from the dev catalog "
            "(workflows/model_specs/dev/) and forward it into the Docker "
            "container, overriding its prebuilt prod catalog. Also bind-mounts "
            "host source dirs (reference_config/, utils/, tests/, plus "
            "vllm-tt-metal/src or tt-media-server/) so live host edits are "
            "picked up. Has no effect when --runtime-model-spec-json is given."
        ),
    )
    parser.add_argument(
        "--no-source-mounts",
        action="store_true",
        help=(
            "With --dev-mode and --docker-server: do not bind-mount the host "
            "source dirs, so the container runs the server code of its image. "
            "The spec is still resolved from the dev catalog and forwarded. For "
            "an image that is tested as it will be published, one that was not "
            "built from this checkout."
        ),
    )
    parser.add_argument(
        "--override-docker-image",
        type=str,
        help="Override the Docker image used by --docker-server, ignoring the model config",
    )
    parser.add_argument(
        "--device-id",
        type=parse_device_ids,
        help="Tenstorrent device IDs, integer or comma-separated list of non-negative PCI indices (e.g. '0' for /dev/tenstorrent/0)",
    )
    parser.add_argument(
        "--override-tt-config",
        type=str,
        help="Override TT config as JSON string (e.g., '{\"data_parallel\": 16}')",
    )
    parser.add_argument(
        "--vllm-override-args",
        type=str,
        help='Override vLLM arguments as JSON string (e.g., \'{"max_model_len": 4096, "enable_chunked_prefill": true}\')',
    )
    parser.add_argument(
        "--reset-venvs",
        action="store_true",
        help="If there are Python dependency issues, remove .workflow_venvs/ directory so it can be automatically recreated.",
    )
    parser.add_argument(
        "--runtime-model-spec-json",
        type=str,
        help="Use runtime model specification from JSON file",
    )
    parser.add_argument(
        "--tt-metal-python-venv-dir",
        type=str,
        help="[for --local-server] TT-Metal python venv directory, PYTHON_ENV_DIR in tt-metal usage, must be pre-built with python_env setup and vLLM installed.",
    )
    parser.add_argument(
        "--tt-metal-home",
        type=str,
        default=os.getenv("TT_METAL_HOME"),
        help="[for --local-server] Host path to a built tt-metal repo containing python_env/ and build/lib/. "
        "Defaults to TT_METAL_HOME from the environment when set.",
    )
    parser.add_argument(
        "--vllm-dir",
        type=str,
        default=os.getenv("vllm_dir"),
        help="[DEPRECATED, ignored] Formerly the host path to a vLLM source tree, exported "
        "as vllm_dir and appended to PYTHONPATH. vLLM is now an ordinary installed package "
        "in the tt-metal venv and the TT platform comes from the separately installed "
        "vllm-tt-plugin, so no source tree is needed. Accepted for backwards compatibility; "
        "will be removed in a future release.",
    )
    parser.add_argument(
        "--limit-samples-mode",
        type=str,
        help="Predefined eval dataset limit mappings: ['ci-nightly', 'ci-long', 'ci-commit', 'smoke-test']",
    )
    parser.add_argument(
        "--eval-samples",
        type=str,
        default=None,
        help="Per-task doc_id filter passed to lm-eval as --samples. "
        "Accepts a JSON string '{\"task_name\": [int, ...]}' or a path to a JSON file. "
        "Indices are zero-based. Mutually exclusive with --limit-samples-mode. "
        "Text/LLM evals only.",
    )
    parser.add_argument(
        "--eval-tasks",
        type=str,
        default=None,
        help="Comma-separated eval task names: run only these of the model's eval "
        "tasks, every sample of each (no --samples filter). For splitting a long eval "
        "set across separate runs. Mutually exclusive with --eval-samples.",
    )
    parser.add_argument(
        "--eval-shard",
        type=str,
        default=None,
        help="Run shard i of N (0-based, 'i/N') of each selected eval task: every "
        "N-th doc, from position i, of each leaf task's doc set (its configured "
        "doc_ids, else the whole dataset), with no sample caps. The N shards are "
        "disjoint and cover exactly that set; only `python -m "
        "report_module.merge_eval_shards` over all N can grade a task PASS. "
        "Mutually exclusive with --eval-samples and --limit-samples-mode.",
    )
    parser.add_argument(
        "--repeat-evals",
        type=int,
        default=1,
        metavar="N",
        help="Run --workflow evals N times, keeping each run's report under "
        "run_NN/ and writing an aggregated summary/ (reuses the workflow engine's "
        "--repeat). Default 1 (no summary).",
    )
    parser.add_argument(
        "--skip-system-sw-validation",
        action="store_true",
        help="Skips the system software validation step (no tt-smi or tt-topology verification)",
    )
    parser.add_argument(
        "--ci-mode",
        action="store_true",
        help="Enables CI-mode, which indirectly sets other flags to facilitate CI environments",
    )
    parser.add_argument(
        "--streaming",
        type=str,
        help="Enable or disable streaming for evals and benchmarks (true/false). Default is false.",
    )
    parser.add_argument(
        "--preprocessing",
        type=str,
        help="Enable or disable preprocessing for evals and benchmarks (true/false). Default is false.",
    )
    parser.add_argument(
        "--sdxl_num_prompts",
        type=str,
        help="Number of prompts to use for SDXL (default: 1)",
        default="100",
    )
    parser.add_argument(
        "--tools",
        type=str,
        choices=["vllm", "genai", "aiperf", "guidellm"],
        default="vllm",
        help="Benchmarking tool to use: 'vllm' for vLLM `vllm bench serve` (default), "
        "'genai' for genai-perf (Triton SDK), 'aiperf' for AIPerf (https://github.com/ai-dynamo/aiperf), "
        "'guidellm' for GuideLLM (https://github.com/vllm-project/guidellm). ",
    )
    parser.add_argument(
        "--goodput",
        type=str,
        default=None,
        metavar="SLO",
        help=(
            "AIPerf --goodput SLO string applied to the LLM benchmark sweep "
            "(--workflow benchmarks --tools aiperf): space-separated KEY:VALUE "
            "pairs where KEY is a metric tag and VALUE is in the metric's "
            "display unit. Reports the fraction of requests meeting every "
            "threshold. Valid tags include time_to_first_token (ms), "
            "request_latency (ms), inter_token_latency (ms), "
            "output_token_throughput_per_user (tokens/s). Only used by the "
            "'aiperf' tool; ignored by vllm/genai/guidellm. Example: "
            "'time_to_first_token:4000 output_token_throughput_per_user:45'."
        ),
    )
    parser.add_argument(
        "--no-auth",
        action="store_true",
        help="Disable vLLM API key authorization in the server (skips JWT_SECRET requirement)",
    )
    parser.add_argument(
        "--concurrency-sweeps",
        action="store_true",
        help="Expand benchmark sweep concurrencies to powers-of-2 up to model max.",
    )
    parser.add_argument(
        "--print-docker-cmd",
        action="store_true",
        help="Print simplified Docker run command and exit (does not start server)",
    )
    parser.add_argument(
        "--host-volume",
        nargs="?",
        const=str(Path(__file__).resolve().parent / "persistent_volume"),
        default=None,
        help="Host directory for persistent cache/log/tensor storage. "
        "If the flag is given without a path, defaults to persistent_volume/ in the repo root. "
        "For --docker-server, omitting it uses a Docker named volume. "
        "For --local-server, omitting it still uses the repo persistent_volume/ path. "
        "With --host-hf-cache the weights are read from that cache, not downloaded here.",
    )
    parser.add_argument(
        "--host-hf-cache",
        nargs="?",
        const=str(get_default_hf_home_path()),
        default=None,
        help="Host HuggingFace cache directory to reuse for model weights. "
        "If the flag is given without a path, defaults to HOST_HF_HOME, then HF_HOME, then ~/.cache/huggingface. "
        "The container gets the cache read-only. Host setup downloads into it when it lacks "
        "the weights, and at every start for a spec with a pinned revision. "
        "Can be combined with --host-volume, which then holds the tensor cache/logs only. "
        "For --local-server, tensor cache/logs still use the host volume path.",
    )
    parser.add_argument(
        "--host-weights-dir",
        type=str,
        default=None,
        help="Host directory containing pre-downloaded model weights. "
        "For --local-server, tensor cache/logs still use the host volume path.",
    )
    parser.add_argument(
        "--quetzal-package-root",
        type=str,
        default=None,
        help=(
            "Host path to the selected immutable Quetzal package directory. "
            "Required with --impl quetzal for Docker and local servers; Docker "
            "mounts it read-only at the model spec's QUETZAL_PACKAGE_ROOT."
        ),
    )
    parser.add_argument(
        "--kernel-cache-dir",
        type=str,
        default=None,
        help="Host directory bind-mounted read-write as the container's tt-metal "
        "kernel cache (TT_METAL_CACHE), so the kernels compiled in this run can "
        "be baked into an image. Created if missing. Requires --docker-server. "
        "Models served by the cpp server set their own TT_METAL_CACHE, so the "
        "folder stays empty for them.",
    )
    parser.add_argument(
        "--custom-weights",
        type=str,
        default=None,
        help="Label giving custom weights their own identity, derived from the "
        "base --model spec. Gets its own volume/cache subtree. With "
        "--host-weights-dir the bytes come from local disk; without it the label "
        "is the HuggingFace repo to download. Requires --model.",
    )
    parser.add_argument(
        "--image-user",
        type=str,
        default="1000",
        help="UID to pass to docker run --user (default: 1000). "
        "Set to match the UID the image was built with. "
        "Default release images use UID 1000. "
        "Override only when using a custom image built with a different UID.",
    )
    # SPEC_TESTS workflow arguments (server tests filtering)
    spec_tests_group = parser.add_argument_group(
        "SPEC_TESTS workflow",
        "Arguments for --workflow spec_tests (server tests with marker-based filtering)",
    )
    spec_tests_group.add_argument(
        "--markers",
        type=str,
        nargs="+",
        help="Filter tests by markers (e.g., load smoke fast)",
        default=None,
    )
    spec_tests_group.add_argument(
        "--match-all-markers",
        action="store_true",
        help="Require ALL markers to match (default: ANY marker matches)",
    )
    spec_tests_group.add_argument(
        "--exclude-markers",
        type=str,
        nargs="+",
        help="Exclude tests with these markers (e.g., slow heavy)",
        default=None,
    )
    spec_tests_group.add_argument(
        "--model-category",
        type=str,
        nargs="+",
        help="Filter by model category (CNN, EMBEDDING)",
        default=None,
    )
    spec_tests_group.add_argument(
        "--suite-category",
        type=str,
        help="Load suites for a specific category (e.g., cnn, embedding)",
        default=None,
    )
    spec_tests_group.add_argument(
        "--test-name",
        type=str,
        help="Filter by specific test class name (e.g., CnnLoadTest)",
        default=None,
    )
    spec_tests_group.add_argument(
        "--skip-prerequisites",
        action="store_true",
        help="Skip prerequisite tests (DeviceLivenessTest)",
    )
    spec_tests_group.add_argument(
        "--list-tests",
        action="store_true",
        help="List matching tests without running them (dry-run)",
    )

    # Serving-bench shell benchmark suites
    serving_bench_group = parser.add_argument_group(
        "serving_bench workflow",
        "Arguments for --workflow serving_bench (shell benchmark suites against a "
        "running server, routed to the workflow engine)",
    )
    serving_bench_group.add_argument(
        "--serving-bench-suites",
        type=str,
        default=None,
        help="Comma-separated serving-bench suites to run (default: all suites under "
        "test_module/serving_bench, e.g. agentic_bench, "
        "benchmark). Suite knobs (DURATION, TARGET_CONCURRENCY, ...) are read from "
        "the environment; --limit-samples-mode selects a knob preset.",
    )

    # Prefill/decode smoke suite
    prefill_decode_group = parser.add_argument_group(
        "prefill_decode workflow",
        "Arguments for --workflow prefill_decode (brings up the disaggregated mock "
        "stack and runs the smoke suite)",
    )
    prefill_decode_group.add_argument(
        "--served-model",
        type=str,
        default=None,
        help="HF repo id the prefill_decode mock stack should serve, e.g. "
        "moonshotai/Kimi-K2.6. Must have a tokenizer dir under "
        "tt-media-server/cpp_server/tokenizers/. Overrides the model derived from "
        "--model; lets you serve a model with no catalog entry. Defaults to the "
        "--model's HF repo, then run_stack.sh's built-in default.",
    )

    agentic_group = parser.add_argument_group(
        "Agentic evals",
        "Arguments for --workflow agentic (accuracy evals: tau3 / terminal-bench / "
        "swe-bench), routed to the workflow engine",
    )
    agentic_group.add_argument(
        "--agentic-benchmark",
        type=str,
        default=None,
        help="Comma-separated agentic benchmark(s) to run under --workflow agentic, "
        "or by the agentic child of --workflow release. "
        "Aliases: tau3 (tau3_bench_*), tb2.0 (terminal_bench_2), tb2.1 "
        "(terminal_bench_2_1), automationbench (automation_bench), swebench "
        "(swe_bench_*). Raw task names are also "
        "accepted. When unset (or 'all'), runs every EVALS_AGENTIC task configured "
        "for the model.",
    )

    agentic_traces_group = parser.add_argument_group(
        "Agentic-traces benchmark",
        "Arguments for --workflow agentic_traces, and --workflow release "
        "--agentic-traces (routed to the workflow engine)",
    )
    agentic_traces_group.add_argument(
        "--agentic-traces",
        action="store_true",
        help="Add the agentic trace replay to --workflow release, as a child alongside "
        "evals/benchmarks/spec_tests, so its Blocks land in the same release report. "
        "Opt-in because a full-mode run adds roughly an hour of profiling per "
        "configured run on top of the rest of the release. Requires --workflow release; "
        "use --workflow agentic_traces to run it on its own.",
    )
    agentic_traces_group.add_argument(
        "--agentic-traces-mode",
        type=str,
        choices=["full", "ci"],
        default="full",
        help="Duration profile for the agentic-traces runs (default: full). 'full' is "
        "the reference run used for reportable numbers; 'ci' is the shortest run the "
        "InferenceX scenario permits (900s of profiling). Per-mode durations come from "
        "the model's entry in reference_config/agentic_traces/.",
    )
    agentic_traces_group.add_argument(
        "--agentic-traces-sources",
        type=str,
        default=None,
        help="Comma-separated trace sources to run (inferencex_agentx, swarmone). When "
        "unset, runs every configured source except opt-in ones. swarmone is opt-in: "
        "it replays SwarmOne swo-bench scenarios and needs a SwarmOne license "
        "(SWO_LICENSE_KEY or ~/.swarmone/license.key), so name it explicitly to run it.",
    )
    agentic_traces_group.add_argument(
        "--agentic-traces-duration",
        type=int,
        default=None,
        metavar="SECONDS",
        help="Override the mode's profiling duration. The InferenceX scenario rejects "
        "anything below 900s.",
    )
    agentic_traces_group.add_argument(
        "--agentic-traces-git-ref",
        type=str,
        default=None,
        metavar="REF",
        help="Override the InferenceX revision cloned into the AGENTIC_TRACES venv. "
        "Defaults to the ref pinned for the ModelSpec; results are only comparable "
        "across runs on the same ref.",
    )
    agentic_traces_group.add_argument(
        "--agentic-traces-metrics-url",
        type=str,
        action="append",
        default=None,
        metavar="URL",
        help="Extra Prometheus /metrics endpoint holding the prefix-cache counters, "
        "for a deployment whose load target does not expose them (e.g. the "
        "cpp_server worker(s) behind a Dynamo frontend). AIPerf scrapes the load "
        "target regardless. Accepts a URL, host:port, or host:port/metrics; "
        "repeatable.",
    )

    prefix_cache_group = parser.add_argument_group(
        "Prefix-cache benchmark",
        "Arguments for --workflow benchmarks --prefix-cache (routed to the workflow engine)",
    )
    prefix_cache_group.add_argument(
        "--prefix-cache",
        action="store_true",
        help="Switch --workflow benchmarks to the AIPerf prefix-caching scenario sweep. "
        "Routes the run through the workflow engine. Requires --workflow benchmarks.",
    )
    prefix_cache_group.add_argument(
        "--prefix-cache-preset",
        type=str,
        choices=["ci", "full", "highcache_50k"],
        default="full",
        help="Preset for --prefix-cache (default: full). 'ci' is a short regression sweep; "
        "'highcache_50k' simulates the customer trillion-scale shape (50K shared/cacheable "
        "prefix + 5K new ISL + 500 OSL at concurrency 32, ~90.9%% steady-state hit-rate) "
        "with a matched zero-prefix baseline for TTFT-uplift comparison.",
    )
    prefix_cache_group.add_argument(
        "--prefix-cache-scenarios",
        type=str,
        default=None,
        help="Comma-separated subset of prefix-cache scenarios (shared_system, prefix_pool, "
        "multi_turn, baseline, mooncake_trace). When unset, runs every scenario from the preset.",
    )
    prefix_cache_group.add_argument(
        "--prefix-cache-arrival",
        type=str,
        choices=["constant", "poisson", "gamma"],
        default=None,
        help="Override the arrival pattern for every prefix-cache run.",
    )
    prefix_cache_group.add_argument(
        "--prefix-cache-request-rate",
        type=float,
        default=None,
        help="Override the target request rate (req/s) for every prefix-cache run.",
    )
    prefix_cache_group.add_argument(
        "--prefix-cache-scenarios-json",
        type=str,
        default=None,
        help="Path to a custom prefix-cache scenarios JSON file.",
    )
    prefix_cache_group.add_argument(
        "--prefix-cache-trace",
        type=str,
        default=None,
        help="Path to a mooncake-format JSONL trace file for mooncake_trace scenarios.",
    )
    prefix_cache_group.add_argument(
        "--prefix-cache-goodput",
        type=str,
        default=None,
        metavar="SLO",
        help="AIPerf --goodput SLO string: space-separated KEY:VALUE pairs (metric tag : "
        "value in display unit). Reports requests/sec meeting every threshold. Tags include "
        "time_to_first_token (ms), request_latency (ms), inter_token_latency (ms), "
        "output_token_throughput_per_user (tokens/s). Overrides the preset/scenario goodput. "
        "Example: 'time_to_first_token:4000 output_token_throughput_per_user:45'.",
    )
    prefix_cache_group.add_argument(
        "--prefix-cache-metrics-url",
        type=str,
        action="append",
        default=None,
        metavar="URL",
        help="Worker /metrics endpoint with the tt_prefix_cache_* counters, forwarded to "
        "AIPerf as --server-metrics (load stays on the frontend). Accepts a full URL, "
        "host:port, or host:port/metrics. Repeatable for multi-worker deployments. "
        "Without it the scrape hits the prefix-unaware frontend and hit-rate is null.",
    )
    prefix_cache_group.add_argument(
        "--jwt-secret",
        type=str,
        default=None,
        help="JWT secret for prefix-cache / spec-decode runs that hit an inference server "
        "behind JWT auth. Reads $JWT_SECRET when omitted.",
    )

    # Speculative-decoding benchmark
    spec_decode_group = parser.add_argument_group(
        "Speculative-decoding benchmark",
        "Arguments for --workflow benchmarks --spec-decode (routed to the workflow engine)",
    )
    spec_decode_group.add_argument(
        "--spec-decode",
        action="store_true",
        help="Switch --workflow benchmarks to the AIPerf speculative-decoding sweep over "
        "SPEED-Bench. Scrapes the vLLM vllm:spec_decode_* counters per run for acceptance "
        "rate / mean accepted length. The server's speculative_config is out of scope and "
        "must be set by whoever launched it. Routes the run through the workflow engine. "
        "Requires --workflow benchmarks.",
    )
    spec_decode_group.add_argument(
        "--spec-decode-preset",
        type=str,
        choices=["ci", "full", "throughput"],
        default="full",
        help="Preset for --spec-decode (default: full). 'ci' is a short regression sweep; "
        "'throughput' skips the qualitative categories and runs only the throughput grid. "
        "SPEC_DECODE_ISLS / SPEC_DECODE_CONCURRENCIES (comma-separated env vars) replace "
        "the preset's throughput ISLs / concurrencies.",
    )
    spec_decode_group.add_argument(
        "--spec-decode-warmup-requests",
        type=int,
        default=None,
        help="Short chat-completion warmup requests sent before the spec-decode sweep "
        "(default: 4; 0 disables).",
    )
    spec_decode_group.add_argument(
        "--spec-decode-metrics-url",
        type=str,
        action="append",
        default=None,
        metavar="URL",
        help="Worker /metrics endpoint with the vllm:spec_decode_* counters, scraped "
        "directly by the spec-decode driver before/after each AIPerf run (load stays "
        "on the frontend). Accepts a full URL, host:port, or host:port/metrics. "
        "Repeatable for multi-worker deployments; before/after deltas are summed "
        "across endpoints. Without it the scrape hits --service-port, which in a "
        "Dynamo deployment is the spec-decode-unaware frontend and yields 0/null "
        "acceptance metrics.",
    )

    args = parser.parse_args()

    if args.tt_device and args.device and args.tt_device != args.device:
        parser.error(
            "--tt-device and --device were both provided with different values. "
            "Use only one of them."
        )
    args.device = args.tt_device or args.device

    # Before any model/device defaulting below: the document supplies both, and
    # an off-catalog model would fail infer_default_device().
    args.requirements_doc = None
    if args.requirements_json:
        apply_requirements(args, parser)

    if args.server_url and (args.docker_server or args.local_server):
        parser.error(
            "--server-url cannot be used together with --docker-server or --local-server. "
            "Use --server-url alone to target an already-running inference server."
        )
    if args.server_url:
        from utils.url_helpers import normalize_server_url

        try:
            args.server_url = normalize_server_url(args.server_url)
        except ValueError as e:
            parser.error(str(e))
    if args.service_port is None:
        # Precedence: explicit --service-port > SERVICE_PORT env > 443 for an
        # https --server-url without a port > 8000.
        from utils.url_helpers import default_service_port

        args.service_port = os.getenv("SERVICE_PORT") or default_service_port(
            args.server_url
        )
    if args.custom_weights is not None:
        if not args.custom_weights.strip():
            parser.error("--custom-weights cannot be empty.")
        if args.model is None:
            parser.error(
                "--custom-weights requires a base --model to inherit its spec "
                "(impl, device configs, engine, docker image) from."
            )
        if args.runtime_model_spec_json:
            parser.error(
                "--custom-weights cannot be combined with --runtime-model-spec-json; "
                "the runtime spec JSON is used as-is and already fixes the model identity."
            )
    if args.kernel_cache_dir:
        if not args.docker_server:
            parser.error("--kernel-cache-dir requires --docker-server.")
        args.kernel_cache_dir = str(Path(args.kernel_cache_dir).expanduser().resolve())
        if "," in args.kernel_cache_dir:
            parser.error(
                f"--kernel-cache-dir resolves to {args.kernel_cache_dir}, which "
                "contains a comma; docker --mount separates its fields with commas."
            )
    args.engine = (
        InferenceEngine.from_string(args.engine).value if args.engine else None
    )
    # --model and --device are optional only for prefill_decode (the mock stack
    # serves --served-model, not the catalog model). Inject a placeholder spec
    # so the rest of run.py resolves normally.
    if args.model is None:
        if args.workflow != "prefill_decode":
            parser.error(
                "the following arguments are required: --model "
                "(optional only for --workflow prefill_decode)."
            )
        if not args.served_model:
            parser.error(
                "--workflow prefill_decode without --model requires --served-model "
                "(the HF repo the mock stack should serve); --model alone is only a "
                "placeholder spec."
            )
        placeholder = _placeholder_llm(args.device)
        if placeholder is None:
            parser.error(
                "could not auto-pick a placeholder --model for "
                f"--device {args.device!r}; pass --model explicitly."
            )
        args.model, args.device = placeholder
    if not args.device:
        args.device = infer_default_device(args.model, args.engine)
    args.tt_device = args.device

    if args.vllm_dir:
        logger.warning(
            "--vllm-dir (or the vllm_dir env var) is deprecated and ignored: vLLM is "
            "installed into the tt-metal venv as an ordinary package and the TT platform "
            "is provided by vllm-tt-plugin, so no vLLM source tree is used."
        )

    # indirectly set additional flags for CI-mode
    if args.ci_mode:
        # An explicit --limit-samples-mode (e.g. ci-long) wins; --ci-mode only
        # supplies the ci-nightly default. (The old membership test checked the
        # Namespace's attribute names, so it never matched and always overrode.)
        if not args.limit_samples_mode:
            args.limit_samples_mode = "ci-nightly"
        if not args.skip_system_sw_validation:
            args.skip_system_sw_validation = True

    if args.eval_samples and args.limit_samples_mode:
        parser.error("--eval-samples and --limit-samples-mode are mutually exclusive.")
    if args.eval_tasks and args.eval_samples:
        parser.error("--eval-tasks and --eval-samples are mutually exclusive.")
    if args.eval_shard is not None:
        try:
            parse_eval_shard(args.eval_shard)
        except ValueError as exc:
            parser.error(str(exc))
        if args.eval_samples:
            parser.error("--eval-shard and --eval-samples are mutually exclusive.")
        if args.limit_samples_mode:
            parser.error(
                "--eval-shard and --limit-samples-mode are mutually exclusive."
            )
    if args.eval_tasks is not None and not all(
        name.strip() for name in args.eval_tasks.split(",")
    ):
        parser.error("--eval-tasks must be a comma-separated list of task names.")

    if args.prefix_cache and args.workflow not in ("benchmarks", "release"):
        parser.error(
            "--prefix-cache currently requires --workflow benchmarks or release "
            f"(got --workflow {args.workflow})."
        )

    if args.spec_decode and args.workflow not in ("benchmarks", "release"):
        parser.error(
            "--spec-decode currently requires --workflow benchmarks or release "
            f"(got --workflow {args.workflow})."
        )

    if args.serving_bench_suites and args.workflow != "serving_bench":
        parser.error(
            "--serving-bench-suites requires --workflow serving_bench "
            f"(got --workflow {args.workflow})."
        )

    if args.served_model and args.workflow != "prefill_decode":
        parser.error(
            "--served-model requires --workflow prefill_decode "
            f"(got --workflow {args.workflow})."
        )

    if args.agentic_benchmark and args.workflow not in ("agentic", "release"):
        parser.error(
            "--agentic-benchmark selects which agentic eval(s) to run and requires "
            f"--workflow agentic or --workflow release (got --workflow {args.workflow})."
        )

    if args.repeat_evals is not None and args.repeat_evals < 1:
        parser.error(
            f"--repeat-evals must be a positive integer (got {args.repeat_evals})."
        )

    if args.repeat_evals and args.repeat_evals > 1 and args.workflow != "evals":
        parser.error(
            "--repeat-evals applies to --workflow evals "
            f"(got --workflow {args.workflow})."
        )

    if args.agentic_traces and args.workflow != "release":
        parser.error(
            "--agentic-traces adds the trace replay to a release run and requires "
            "--workflow release; run it on its own with --workflow agentic_traces "
            f"(got --workflow {args.workflow})."
        )

    runs_agentic_traces = args.workflow == "agentic_traces" or args.agentic_traces
    agentic_traces_overrides = (
        args.agentic_traces_sources,
        args.agentic_traces_duration,
        args.agentic_traces_git_ref,
        args.agentic_traces_metrics_url,
    )
    if any(f is not None for f in agentic_traces_overrides) and not runs_agentic_traces:
        parser.error(
            "--agentic-traces-* flags require --workflow agentic_traces or "
            "--workflow release --agentic-traces "
            f"(got --workflow {args.workflow})."
        )

    if args.agentic_traces_duration is not None:
        from reference_config.agentic_traces.agentic_traces_config import (
            AGENTIC_TRACES_MIN_PROFILE_SECONDS,
        )

        if args.agentic_traces_duration < AGENTIC_TRACES_MIN_PROFILE_SECONDS:
            parser.error(
                "--agentic-traces-duration must be at least "
                f"{AGENTIC_TRACES_MIN_PROFILE_SECONDS}s (the InferenceX "
                f"scenario's floor), got {args.agentic_traces_duration}s."
            )

    # Dev specs don't pin a docker image (they're built/published out of band),
    # so dev-mode has no image to run in a container — require an explicit one.
    if args.dev_mode and args.docker_server and not args.override_docker_image:
        parser.error(
            "--dev-mode with --docker-server requires --override-docker-image: "
            "dev specs do not pin a docker image. Pass the prebuilt image to run "
            "the dev spec in, e.g. --override-docker-image "
            "ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:<tag>"
        )

    return args


def handle_secrets(runtime_config):
    # JWT_SECRET is only required for --workflow server --docker-server
    workflow_type = WorkflowType.from_string(runtime_config.workflow)
    jwt_secret_required = (
        workflow_type == WorkflowType.SERVER and runtime_config.docker_server
    )
    # if interactive, user can enter secrets manually or it should not be a production deployment
    jwt_secret_required = jwt_secret_required and not runtime_config.interactive
    # --no-auth disables authorization, so JWT_SECRET is not required
    jwt_secret_required = jwt_secret_required and not runtime_config.no_auth
    # HF_TOKEN is optional for client-side scripts workflows. These run
    # against an inference server (local, docker, or external via
    # --server-url) and don't need to load HF weights/tokenizers themselves.
    # AGENTIC_TRACES is deliberately absent despite being client-side: its
    # SemiAnalysis Weka trace datasets are gated on the Hub, so the client
    # itself needs a token to fetch them.
    client_side_workflows = {
        WorkflowType.BENCHMARKS,
        WorkflowType.EVALS,
        WorkflowType.STRESS_TESTS,
        WorkflowType.SPEC_TESTS,
        WorkflowType.SERVING_BENCH,
        WorkflowType.PREFILL_DECODE,
        WorkflowType.AGENTIC,
    }
    # These workflows expect an HF_TOKEN, but it is deliberately NOT in
    # required_env_vars: public (non-gated) models download anonymously, and
    # setup_host.check_hf_access is the single authority on HF access — it
    # fails fast with an actionable error when a gated repo is requested with
    # no token. Requiring it here would either prompt (hanging headless
    # callers such as TT-Studio's uvicorn worker, whose stdin isatty() but has
    # no controlling terminal to answer on) or hard-fail public-model deploys.
    hf_token_expected = (
        workflow_type not in client_side_workflows or runtime_config.docker_server
    )
    hf_token_expected = hf_token_expected and not runtime_config.interactive

    required_env_vars = []
    if jwt_secret_required:
        required_env_vars.append("JWT_SECRET")

    if (
        workflow_type == WorkflowType.SERVER
        and runtime_config.engine in ("media", "forge")
        and not runtime_config.no_auth
        and not runtime_config.interactive
        and not os.getenv("API_KEY")
    ):
        logger.warning(
            "API_KEY is not set. Using a default key for media/forge server auth. "
            "Set API_KEY in .env or as an environment variable."
        )

    # load secrets from env file or prompt user to enter them once
    if not load_dotenv():
        env_vars = {}
        for key in required_env_vars:
            _val = os.getenv(key)
            if not _val:
                if not can_prompt_interactively():
                    # A prompt here would block forever (or die with
                    # EOFError) — fail with an actionable message instead.
                    raise RuntimeError(
                        f"Required environment variable {key} is not set and "
                        "there is no controlling terminal to prompt for it. "
                        f"Set {key} in .env or the environment."
                    )
                _val = getpass.getpass(f"Enter your {key}: ").strip()
            env_vars[key] = _val
        missing = [k for k, v in env_vars.items() if not v]
        assert not missing, f"Empty value for required secret(s): {', '.join(missing)}"
        # HF_TOKEN is optional, but an available one must still be saved: the
        # container gets secrets only through --env-file .env and does not
        # inherit HF_TOKEN from this process's environment.
        if os.getenv("HF_TOKEN"):
            env_vars["HF_TOKEN"] = os.getenv("HF_TOKEN")
        write_dotenv(env_vars)
        # read back secrets to current process env vars
        check = load_dotenv()
        assert check, "load_dotenv() failed after write_dotenv(env_vars)."
    else:
        logger.info("Using secrets from .env file.")
        for key in required_env_vars:
            assert os.getenv(key), (
                f"Required environment variable {key} is not set in .env file."
            )

    if hf_token_expected and not os.getenv("HF_TOKEN"):
        logger.warning(
            "HF_TOKEN is not set — proceeding without a token. Public models "
            "download anonymously; gated models require HF_TOKEN in .env or "
            "the environment."
        )


def get_current_commit_sha() -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return (
        subprocess.check_output(["git", "-C", script_dir, "rev-parse", "HEAD"])
        .decode()
        .strip()
    )


def format_cli_args_summary(runtime_config):
    """Format CLI arguments and runtime info in a clean, readable format."""
    lines = [
        "",
        "=" * 60,
        "tt-inference-server run.py CLI args summary",
        "=" * 60,
        "",
        "Model Options:",
        f"  model:                      {runtime_config.model}"
        + (
            "  (placeholder spec; stack serves --served-model)"
            if runtime_config.served_model
            else ""
        ),
        f"  served_model:               {runtime_config.served_model}"
        if runtime_config.served_model
        else None,
        f"  device:                     {runtime_config.device}",
        f"  impl:                       {runtime_config.impl}",
        f"  engine:                     {runtime_config.engine}",
        f"  workflow:                   {runtime_config.workflow}",
        f"  tools:                      {runtime_config.tools}",
        "",
        "Optional args:",
        f"  dev_mode:                   {runtime_config.dev_mode}",
        f"  no_source_mounts:           {runtime_config.no_source_mounts}"
        if runtime_config.no_source_mounts
        else None,
        f"  docker_server:              {runtime_config.docker_server}",
        f"  local_server:               {runtime_config.local_server}",
        f"  no_auth:                    {runtime_config.no_auth}",
        f"  tt_metal_python_venv_dir:   {runtime_config.tt_metal_python_venv_dir}",
        f"  tt_metal_home:              {runtime_config.tt_metal_home}",
        f"  service_port:               {runtime_config.service_port}",
        f"  bind_host:                  {runtime_config.bind_host}",
        f"  docker_override_image:      {runtime_config.override_docker_image}",
        f"  docker_interactive:         {runtime_config.interactive}",
        f"  device_id:                  {runtime_config.device_id}",
        f"  disable_trace_capture:      {runtime_config.disable_trace_capture}",
        f"  override_tt_config:         {runtime_config.override_tt_config}",
        f"  vllm_override_args:         {runtime_config.vllm_override_args}",
        f"  workflow_args:              {runtime_config.workflow_args}",
        f"  limit_samples_mode:         {runtime_config.limit_samples_mode}",
        f"  eval_samples:               {runtime_config.eval_samples}",
        f"  eval_tasks:                 {runtime_config.eval_tasks}",
        f"  eval_shard:                 {runtime_config.eval_shard}",
        f"  skip_system_sw_validation:  {runtime_config.skip_system_sw_validation}",
        "",
        "Host Storage Options:",
        f"  host_volume:                {runtime_config.host_volume}",
        f"  host_hf_cache:              {runtime_config.host_hf_cache}",
        f"  host_weights_dir:           {runtime_config.host_weights_dir}",
        f"  quetzal_package_root:       {runtime_config.quetzal_package_root}",
        f"  kernel_cache_dir:           {runtime_config.kernel_cache_dir}"
        if runtime_config.kernel_cache_dir
        else None,
        f"  custom_weights:             {runtime_config.custom_weights}"
        if runtime_config.custom_weights
        else None,
        f"  image_user:                 {runtime_config.image_user}",
        "",
    ]

    lines.append("=" * 60)

    return "\n".join(line for line in lines if line is not None)


def populate_model_spec_cli_args(model_spec, runtime_config):
    """Backfill model_spec.cli_args from RuntimeConfig for compatibility.

    TODO: Remove when tt-media-server no longer depends on model_spec.cli_args. #1767
    """
    if not hasattr(model_spec, "cli_args") or model_spec.cli_args is None:
        return

    cli_args = runtime_config.to_dict()
    # Legacy callers still look up tt_device from cli_args.
    cli_args["tt_device"] = runtime_config.device

    model_spec.cli_args.clear()
    model_spec.cli_args.update(cli_args)


def resolve_runtime(args):
    """Atomically build RuntimeConfig and resolve ModelSpec.

    Returns ``(runtime_config, model_spec)`` with impl/engine fully resolved.
    """
    # Spec-source precedence:
    #   1. --runtime-model-spec-json wins outright (taken as-is, no overrides applied).
    #   2. Otherwise resolve from MODEL_SPECS. MODEL_SPECS is loaded from
    #      workflows/model_specs/<env>/ where env is set by the top-of-file
    #      argv pre-scan: --dev-mode → MODEL_SPECS_ENV=dev, else prod.
    if args.runtime_model_spec_json:
        logger.warning(
            f"No validation is done, loading runtime model spec from JSON: "
            f"{args.runtime_model_spec_json}"
        )
        model_spec = ModelSpec.from_json(args.runtime_model_spec_json)
        runtime_config = RuntimeConfig.from_args(
            args,
            impl=model_spec.impl.impl_name,
            engine=model_spec.inference_engine,
        )
        if model_spec.hf_model_repo:
            args.model = model_spec.hf_model_repo
    else:
        try:
            model_spec, resolved_impl, resolved_engine = get_runtime_model_spec(
                model=args.model,
                device=args.device,
                engine=args.engine,
                impl=args.impl,
            )
        except ValueError:
            # A requirements document may name a model the catalog has no entry
            # for: wrap the registered provider with the requirements-backed one
            # (which synthesizes a spec from the document's context length +
            # concurrency) and register it for the rest of this process.
            # Catalog models still resolve above, so non-requirements runs keep
            # failing loudly.
            if args.requirements_doc is None:
                raise
            from workflow_module.model_catalog import (
                get_model_spec_provider,
                register_model_spec_provider,
            )
            from workflows.requirements_target_pack import (
                RequirementsModelSpecProvider,
            )

            provider = RequirementsModelSpecProvider(
                get_model_spec_provider(), args.requirements_doc
            )
            register_model_spec_provider(provider)
            model_spec = provider.resolve(args.model, args.device)
            resolved_impl = model_spec.impl.impl_name
            resolved_engine = model_spec.inference_engine
        # Canonicalize bare --model to the HF identity so RuntimeConfig /
        # run_command / report metadata all carry the same spelling.
        if model_spec.hf_model_repo:
            args.model = model_spec.hf_model_repo
        if args.custom_weights:
            # With --host-weights-dir, point vLLM's --model at the container
            # mount so weights load offline (the label is not a real HF repo).
            # Must match setup_host's readonly weights mount path.
            local_model_path = None
            if args.host_weights_dir:
                from workflows.setup_host import SetupConfig

                local_model_path = str(
                    SetupConfig.containter_user_home
                    / "readonly_weights_mount"
                    / Path(args.host_weights_dir).name
                )
            model_spec = derive_custom_weights_spec(
                model_spec, args.custom_weights, local_model_path=local_model_path
            )
        runtime_config = RuntimeConfig.from_args(
            args, impl=resolved_impl, engine=resolved_engine
        )
        model_spec.apply_overrides(runtime_config)

    populate_model_spec_cli_args(model_spec, runtime_config)
    runtime_config.runtime_model_spec = model_spec.get_serialized_dict()

    return runtime_config, model_spec


def should_mount_runtime_model_spec(model_spec, runtime_config):
    """Whether Docker must consume the exact spec resolved by this invocation."""
    return bool(
        runtime_config.dev_mode
        or runtime_config.custom_weights
        or runtime_config.runtime_model_spec_json
        or model_spec.impl.impl_id == "quetzal"
    )


def handle_maintenance_args(args):
    if args.reset_venvs:
        venvs_dir = Path(os.path.dirname(os.path.abspath(__file__))) / ".workflow_venvs"
        if venvs_dir.exists():
            logger.info(f"Removing {venvs_dir}...")
            shutil.rmtree(venvs_dir)
            logger.info(f"Successfully removed {venvs_dir}")
        else:
            logger.info(f"{venvs_dir} does not exist. NOP.")


def main():
    # step 00: handle maintenance args
    args = parse_arguments()
    if args.requirements_doc is not None:
        # Overlay the document before anything resolves a spec or looks up
        # validation content; the dispatched child processes register it again
        # from --requirements-json, which is forwarded in their argv.
        register_requirements_providers(args.requirements_doc)
    handle_maintenance_args(args)
    # Export repo-root model_spec.json from pristine MODEL_SPECS
    repo_root = Path(__file__).resolve().parent
    export_model_specs_json(MODEL_SPECS, repo_root / "model_spec.json")

    # step 0: bootstrap uv
    bootstrap_uv()

    # step 1: build runtime config and resolve model spec atomically
    runtime_config, model_spec = resolve_runtime(args)
    model_id = model_spec.model_id

    # step 2: handle secrets
    handle_secrets(runtime_config)
    tt_inference_server_sha = get_current_commit_sha()

    # step 3: setup logging and finalize run_id
    run_start = datetime.now()
    run_timestamp = run_start.strftime("%Y-%m-%d_%H-%M-%S")
    run_id = get_run_id(
        timestamp=run_timestamp,
        model_id=model_id,
        workflow=runtime_config.workflow,
    )
    runtime_config.run_id = run_id

    log_path = get_default_workflow_root_log_dir()
    run_logs_path = log_path / "run_logs"
    runtime_model_spec_dir = log_path / "runtime_model_specs"
    ensure_readwriteable_dir(run_logs_path)
    ensure_readwriteable_dir(runtime_model_spec_dir)
    run_log_path = run_logs_path / f"run_{run_id}.log"

    setup_run_logger(logger=logger, run_id=run_id, run_log_path=run_log_path)

    wf_logger = logging.getLogger("workflow_module")
    wf_logger.handlers = logger.handlers
    wf_logger.setLevel(logger.level)
    wf_logger.propagate = False

    # Log CLI arguments and runtime info
    version = Path("VERSION").read_text().strip()
    logger.info(f"TT-Inference version: {version}")
    logger.info(f"TT-Inference SHA: {tt_inference_server_sha[:12]}")
    logger.info(format_cli_args_summary(runtime_config))

    # Write runtime model spec + runtime config for subprocess scripts
    json_fpath = runtime_config.to_json(
        model_spec, run_timestamp, model_id, runtime_model_spec_dir
    )
    logger.info(f"Runtime model spec saved to: {json_fpath}")

    # validate setup after run logger has been initialized
    validate_setup(model_spec, runtime_config, json_fpath)

    setup_config = None
    if runtime_config.docker_server or runtime_config.local_server:
        if runtime_config.docker_server:
            logger.info("Running inference server in Docker container ...")
        else:
            logger.info("Resolving local-server host storage ...")
        # Validation above admits the immutable Quetzal package and all of its
        # auxiliary roots.  Such a package supplies the runtime device weights,
        # so host setup must not apply Hugging Face weight-download sizing to it.
        package_mount = resolve_quetzal_package_mount(model_spec, runtime_config)
        setup_config = setup_host(
            model_spec=model_spec,
            jwt_secret=os.getenv("JWT_SECRET"),
            hf_token=os.getenv("HF_TOKEN"),
            automatic_setup=os.getenv("AUTOMATIC_HOST_SETUP"),
            host_volume=runtime_config.host_volume,
            host_hf_cache=runtime_config.host_hf_cache,
            host_weights_dir=runtime_config.host_weights_dir,
            image_user=(
                runtime_config.image_user if runtime_config.docker_server else None
            ),
            local_server=runtime_config.local_server,
            package_provides_weights=package_mount is not None,
            interactive=runtime_config.interactive,
        )

    # step 4: optionally run inference server. Server bring-up runs as a
    # ServerCommand through the WorkflowRunner — the same runner that drives
    # workflows — so one runner owns "bring up the server, then run workflows"
    # (see docs/unified_runner_architecture.md).
    from workflow_module import (
        ServerCommand,
        ServerLaunchSpec,
        ServerMode,
        WorkflowRunner,
    )

    server_launch = None
    if runtime_config.docker_server:
        docker_json_fpath = None
        # A Quetzal launch must bind the exact host-resolved spec. The selected
        # implementation can be absent from the image's baked catalog, and the
        # immutable package identity belongs to this invocation.
        if should_mount_runtime_model_spec(model_spec, runtime_config):
            docker_json_fpath = json_fpath
        if runtime_config.print_docker_cmd:
            if is_multihost_deployment(runtime_config):
                # Print multi-host docker commands
                expected_hosts = get_expected_num_hosts(runtime_config)
                multihost_config = setup_multihost_config(
                    model_spec, expected_hosts, dry_run=True
                )
                hosts = run_multihost_validation_subprocess(
                    multihost_config,
                    model_spec=model_spec,
                    json_fpath=json_fpath,
                    dry_run=True,
                )
                orchestrator = MultiHostOrchestrator(
                    hosts=hosts,
                    mpi_interface=multihost_config.mpi_interface,
                    shared_storage_root=multihost_config.shared_storage_root,
                    config_pkl_dir=multihost_config.config_pkl_dir,
                    docker_image=model_spec.docker_image,
                    runtime_config=runtime_config,
                    model_spec=model_spec,
                    setup_config=setup_config,
                    tt_smi_path=multihost_config.tt_smi_path,
                    runtime_spec_json_path=docker_json_fpath,
                )
                orchestrator.prepare()

                print("\n=== Multi-Host Deployment Commands ===\n")
                for rank, host in enumerate(hosts):
                    worker_cmd, _ = orchestrator.generate_worker_docker_command(
                        host, rank
                    )
                    print(f"Worker {rank} on {host}:")
                    print(f"ssh {host} {format_docker_command(worker_cmd)}\n")

                controller_cmd, _ = orchestrator.generate_controller_docker_command()
                print("Controller (run on rank-0 host):")
                print(f"{format_docker_command(controller_cmd)}\n")
            else:
                docker_command, _ = generate_docker_run_command(
                    model_spec, runtime_config, setup_config, docker_json_fpath
                )
                print(
                    f"Docker run command:\n\n{format_docker_command(docker_command)}\n"
                )
            return 0
        server_launch = ServerLaunchSpec(
            mode=ServerMode.DOCKER,
            model_spec=model_spec,
            runtime_config=runtime_config,
            setup_config=setup_config,
            json_fpath=docker_json_fpath,
        )
    elif runtime_config.local_server:
        logger.info("Running inference server on localhost ...")
        server_launch = ServerLaunchSpec(
            mode=ServerMode.LOCAL,
            model_spec=model_spec,
            runtime_config=runtime_config,
            setup_config=setup_config,
            json_fpath=json_fpath,
        )

    commands = []
    if server_launch is not None:
        commands.append(ServerCommand(server_launch))

    if WorkflowType.from_string(runtime_config.workflow) != WorkflowType.SERVER:
        if not can_dispatch_to_engine(model_spec, runtime_config):
            raise ValueError(
                f"No workflow driver for --workflow {runtime_config.workflow} on "
                f"{model_spec.model_name} ({model_spec.model_type.name}); all "
                "supported workflows route to the workflow engine."
            )
        logger.info(
            "Model %s (model_type=%s) routes through the workflow engine.",
            model_spec.model_name,
            model_spec.model_type.name,
        )
        commands.extend(build_engine_commands(model_spec, runtime_config, json_fpath))

    if not commands:
        # --workflow server without --docker-server/--local-server: host setup
        # only, nothing for the runner to execute.
        logger.info(
            "No server bring-up and no workflow commands for --workflow %s; "
            "nothing to run.",
            runtime_config.workflow,
        )
        main_return_code = 0
    else:
        runner = WorkflowRunner(commands)
        main_return_code = runner.run()
        if runtime_config.docker_server:
            # tt-metal writes a tt-triage report into the cache_root volume when
            # it detects a device hang; copy it under workflow_logs/ so CI's
            # existing artifact upload picks it up. Runs on success too -- the
            # report is simply absent when nothing hung.
            collect_tt_triage_logs(
                setup_config=setup_config,
                model_spec=model_spec,
                dest_dir=log_path / "tt_triage",
                since_ts=run_start.timestamp(),
            )
    if main_return_code == 0:
        logger.info("Completed run.py.")
    else:
        logger.error(
            "run.py failed (rc=%d). See logs above for details.", main_return_code
        )

    logger.info(
        "The output of the workflows is not checked and any errors will be "
        "in the logs above and in the saved log file."
    )
    logger.info(
        "If you encounter any issues please share the log file in a GitHub "
        "issue and server log if available."
    )
    logger.info(f"This log file is saved on local machine at: {run_log_path}")
    return main_return_code


if __name__ == "__main__":
    sys.exit(main())
