# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import base64
import json
import logging
import math
import os
from dataclasses import dataclass, field, is_dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Union

from reference_config.evals.eval_utils import (
    score_multilevel_keys_mean,
    score_task_keys_mean,
    score_task_single_key,
)
from workflows.model_spec import MODEL_SPECS
from workflows.utils import map_configs_by_attr
from workflows.workflow_types import EvalLimitMode, WorkflowVenvType

logger = logging.getLogger(__name__)


def _harbor_env_type() -> str:
    """Harbor environment for agentic evals; defaults to ``docker``.

    Trials run as local containers unless the caller opts into a cluster with
    ``HARBOR_ENV_TYPE=kubernetes`` (plus the ``HARBOR_K8S_*`` vars consumed by
    :func:`_harbor_env_kwargs`). The default stays ``docker`` so a laptop or a
    bare-metal runner with no cluster credentials keeps working; CI sets the
    variable in the job environment.
    """
    return os.getenv("HARBOR_ENV_TYPE", "docker")


def _harbor_env_kwargs() -> Dict[str, Any]:
    """Cluster knobs forwarded as Harbor ``environment.kwargs`` (opt-in).

    Empty unless ``HARBOR_ENV_TYPE=kubernetes`` — so the docker path emits no
    kwargs.
    """
    if _harbor_env_type() != "kubernetes":
        return {}
    if os.getenv("HARBOR_K8S_KUBECONFIG"):
        raise ValueError(
            "HARBOR_K8S_KUBECONFIG is not a Harbor setting and would be "
            "silently ignored. Export KUBECONFIG with the same path instead."
        )
    kwargs: Dict[str, Any] = {
        "namespace": os.getenv("HARBOR_K8S_NAMESPACE", "default"),
        "image_mode": os.getenv("HARBOR_K8S_IMAGE_MODE", "auto"),
    }
    passthrough = {
        "HARBOR_K8S_CONTEXT": "context",
        "HARBOR_K8S_IMAGE_REGISTRY": "image_registry",
        "HARBOR_K8S_IMAGE_PULL_SECRET": "image_pull_secret",
        "HARBOR_K8S_SERVICE_ACCOUNT": "service_account",
        # Select the image build backend. BuildKit can be reached through a
        # local Unix socket mounted into the runner pod, so both knobs belong
        # in Harbor's environment kwargs rather than its container env.
        "HARBOR_K8S_IMAGE_BUILDER": "image_builder",
        "HARBOR_K8S_BUILDKIT_ADDRESS": "buildkit_address",
        "HARBOR_K8S_PREBUILT_IMAGE_MIRROR_FAILURE_POLICY": (
            "prebuilt_image_mirror_failure_policy"
        ),
        # Opt-in compose execution strategy. "pods" runs each compose
        # service as a container of one ordinary pod (no privileged DinD),
        # but requires HARBOR_K8S_IMAGE_REGISTRY the cluster can pull from.
        "HARBOR_K8S_COMPOSE_STRATEGY": "compose_strategy",
    }
    for env_var, kwarg in passthrough.items():
        value = os.getenv(env_var)
        if value:
            kwargs[kwarg] = value
    boolean_passthrough = {
        # Skip the `docker manifest inspect` probe when the registry has no
        # credentials or is unreachable from the Harbor host.
        "HARBOR_K8S_SKIP_IMAGE_CHECK": "skip_image_check",
        # Allow manifest probes against an HTTP or untrusted-TLS registry.
        "HARBOR_K8S_REGISTRY_INSECURE": "registry_insecure",
    }
    for env_var, kwarg in boolean_passthrough.items():
        value = os.getenv(env_var)
        if value is None:
            continue
        normalized = value.strip().lower()
        if normalized not in {"true", "false"}:
            raise ValueError(f"{env_var} must be 'true' or 'false'")
        kwargs[kwarg] = normalized == "true"
    memory_limit_multiplier = os.getenv("HARBOR_K8S_MEMORY_LIMIT_MULTIPLIER")
    if memory_limit_multiplier:
        # Memory limit = task memory_mb x this; the request stays at memory_mb,
        # so pods pack the same and a short spike above the budget is not
        # OOM-killed. Harbor applies it only under the ``auto`` memory policy.
        try:
            multiplier = float(memory_limit_multiplier)
        except ValueError:
            multiplier = 0.0
        if multiplier < 1:
            raise ValueError("HARBOR_K8S_MEMORY_LIMIT_MULTIPLIER must be a number >= 1")
        kwargs["memory_limit_multiplier"] = multiplier
    prebuilt_image_mirrors = os.getenv("HARBOR_K8S_PREBUILT_IMAGE_MIRRORS")
    if prebuilt_image_mirrors:
        parsed_mirrors = json.loads(prebuilt_image_mirrors)
        if not isinstance(parsed_mirrors, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in parsed_mirrors.items()
        ):
            raise ValueError(
                "HARBOR_K8S_PREBUILT_IMAGE_MIRRORS must be a JSON string map"
            )
        kwargs["prebuilt_image_mirrors"] = parsed_mirrors
    node_selector = os.getenv("HARBOR_K8S_NODE_SELECTOR")
    if node_selector:
        # JSON object, e.g. '{"tt-pool": "shield"}'
        kwargs["node_selector"] = json.loads(node_selector)
    pod_labels = os.getenv("HARBOR_K8S_POD_LABELS")
    if pod_labels:
        # JSON object, e.g. '{"ci-run-id": "123456789"}'
        parsed_labels = json.loads(pod_labels)
        if not isinstance(parsed_labels, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in parsed_labels.items()
        ):
            raise ValueError("HARBOR_K8S_POD_LABELS must be a JSON string map")
        kwargs["pod_labels"] = parsed_labels
    return kwargs


def _harbor_timeout_sec() -> Optional[float]:
    """Wall-clock ceiling for the ``harbor run`` subprocess (#4759), from env."""
    value = os.getenv("HARBOR_TIMEOUT_SEC")
    return float(value) if value else None


def _harbor_enforce_agent_deadline() -> bool:
    """Whether Harbor enforces heuristic wave and stall deadlines."""
    value = os.getenv("HARBOR_ENFORCE_AGENT_DEADLINE")
    if value is None:
        return False
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        "HARBOR_ENFORCE_AGENT_DEADLINE must be a boolean "
        "(true/false, 1/0, yes/no, on/off)"
    )


@dataclass(frozen=True)
class ModeReferenceScore:
    """Reference score measured on a specific EvalLimitMode's fixed subset.

    When a run uses --limit-samples-mode / --ci-mode, the acceptance check
    compares the subset score against the matching subset reference instead of
    the full-dataset gpu_reference_score (apples-to-apples). ``score`` is in the
    same unit as the task score (typically percent).

    The acceptance check for a subset reference is sample-count-aware (see
    ``accept_eval_score``): PASS when
    ``round(score/100 * n) >= floor(n * ref/100 * (1 - tolerance))``. The
    integer floor gives small subsets the right leniency automatically (a 5-item
    subset moves in 20% steps), so no separate absolute-margin knob is needed.
    """

    score: float
    ref: str = ""
    # Falls back to EvalTaskScore.tolerance when None.
    tolerance: Optional[float] = None
    # Minimum number of correct samples, regardless of the scored sample count.
    # Agentic runs grade on the trials that produced a score, so an errored trial
    # shrinks n and the integer floor can reach 0; this keeps "at least k solved".
    min_correct: int = 0


@dataclass(frozen=True)
class EvalTaskScore:
    published_score: float
    published_score_ref: str
    score_func: Callable
    gpu_reference_score: float = None
    gpu_reference_score_ref: str = None
    score_func_kwargs: Dict[str, str] = field(default_factory=dict)
    tolerance: float = 0.05
    # Per-limit-mode references measured on that mode's fixed subset. Used by
    # the release report's accuracy check when the run sets --limit-samples-mode
    # (or --ci-mode). The full-set gpu_reference_score remains the baseline for
    # unrestricted --workflow evals runs.
    mode_reference_scores: Dict["EvalLimitMode", "ModeReferenceScore"] = field(
        default_factory=dict
    )


def resolve_eval_reference(score_obj, limit_mode):
    """Select the reference the accuracy check should compare against.

    When a run uses a limit mode (--limit-samples-mode / --ci-mode) and the
    task defines a matching entry in ``mode_reference_scores``, return that
    subset-specific reference (apples-to-apples with the subset score).
    Otherwise return the full-dataset ``gpu_reference_score`` baseline.

    Shared by the v1 release report (workflows/run_reports.py) and the v2
    engine scorers (run_workflows.py) so both paths agree.

    Returns a dict: reference_score, reference_ref, tolerance,
    is_subset_reference (bool: True when the returned reference is a
    limit-mode subset reference rather than the full-dataset baseline).
    """
    mode_ref = None
    if limit_mode is not None:
        mode_ref = (getattr(score_obj, "mode_reference_scores", None) or {}).get(
            limit_mode
        )

    full_ref_label = getattr(score_obj, "gpu_reference_score_ref", None)

    if mode_ref is not None:
        label = mode_ref.ref or full_ref_label or ""
        suffix = f"[{limit_mode.name} subset]"
        return {
            "reference_score": mode_ref.score,
            "reference_ref": f"{label} {suffix}".strip(),
            "tolerance": mode_ref.tolerance
            if mode_ref.tolerance is not None
            else score_obj.tolerance,
            "is_subset_reference": True,
            "min_correct": mode_ref.min_correct,
        }

    return {
        "reference_score": score_obj.gpu_reference_score,
        "reference_ref": full_ref_label,
        "tolerance": score_obj.tolerance,
        "is_subset_reference": False,
    }


def accept_eval_score(ref, score, n_total=None):
    """Decide PASS/FAIL for an observed percent ``score`` against ``ref``.

    ``ref`` is a dict from ``resolve_eval_reference``. Returns True (PASS),
    False (FAIL), or None when no reference is defined (caller renders N/A).

    For a subset (mode) reference with a known sample count ``n_total`` the
    check is sample-count-aware:

        n_correct_obs = round(score/100 * n_total)
        threshold     = max(floor(n_total * reference/100 * (1 - tolerance)),
                            min_correct)
        PASS iff n_correct_obs >= threshold

    The integer floor lets tiny subsets tolerate one flipped item without a
    hand-tuned absolute margin. When ``n_total`` is unknown, or for the
    full-dataset reference path, it falls back to the percent ratio check
    (score / reference >= 1 - tolerance), preserving prior behavior.
    """
    reference = ref["reference_score"]
    tolerance = ref["tolerance"]
    if not reference:
        return None
    assert reference > 0, "Reference score is not > 0"
    if ref.get("is_subset_reference") and n_total:
        ref_rate = reference / 100.0
        threshold = max(
            math.floor(n_total * ref_rate * (1.0 - tolerance)),
            ref.get("min_correct", 0),
        )
        observed = round(score / 100.0 * n_total)
        return observed >= threshold
    return (score / reference) >= (1.0 - tolerance)


@dataclass(frozen=True)
class HarborEvalConfig:
    """One agentic eval run through the Harbor CLI (``harbor run``).

    Backs every agentic benchmark we run -- terminal-bench, tau3-bench, and
    SWE-bench -- because Harbor's dataset/agent/environment triple is the only
    thing that differs between them. ``dataset`` is whatever ``harbor run -d``
    accepts: an ``org/name`` package (``terminal-bench/terminal-bench-2-1``) or
    a bare registry name (``swebench-verified``).
    """

    dataset: str
    agent: str
    model: Optional[str] = None
    # Provider prefix of the model name Harbor gets (``<provider>/<model>``).
    # "openai" selects LiteLLM's OpenAI provider, which the host-side agents
    # use. An agent that resolves the prefix itself can need another name:
    # opencode always calls the Responses API for a provider named "openai",
    # so it uses a custom provider declared in its opencode_config.
    model_provider: str = "openai"
    # Harbor Hub ref for an ``org/name`` package dataset (tag, rev, or
    # ``sha256:`` content digest). None resolves ``@latest`` at run time, so
    # the task set can change under a run; pin released benchmarks.
    dataset_ref: Optional[str] = None
    n_concurrent_trials: int = 1
    n_attempts: int = 1
    n_tasks: Optional[int] = None
    task_names: List[str] = field(default_factory=list)
    exclude_task_names: List[str] = field(default_factory=list)
    agent_kwargs: Dict[str, Any] = field(default_factory=dict)
    environment_type: str = field(default_factory=_harbor_env_type)
    # Replace every task's task.toml budget. Leave unset unless the published
    # score states its own setting: leaderboards reject resource overrides.
    override_cpus: Optional[int] = None
    override_memory_mb: Optional[int] = None
    # Harbor's ``auto`` is a hard limit on Docker but only a request on
    # Kubernetes, where a trial can burst to the whole node. CPU uses ``limit``
    # on both (Kubernetes then sets the request to the limit); going over only
    # throttles. Memory stays on ``auto`` (None): a hard limit on Docker, and on
    # Kubernetes a request whose ceiling is HARBOR_K8S_MEMORY_LIMIT_MULTIPLIER.
    cpu_enforcement_policy: Optional[str] = "limit"
    memory_enforcement_policy: Optional[str] = None
    timeout_multiplier: Optional[float] = None
    agent_timeout_sec: Optional[float] = None
    agent_setup_timeout_multiplier: Optional[float] = None
    quiet: bool = False
    yes: bool = True
    task_names_map: Dict[EvalLimitMode, List[str]] = field(default_factory=dict)
    agent_import_path: Optional[str] = None
    agent_env: Dict[str, str] = field(default_factory=dict)
    environment_env: Dict[str, str] = field(default_factory=dict)
    verifier_env: Dict[str, str] = field(default_factory=dict)
    environment_kwargs: Dict[str, Any] = field(default_factory=_harbor_env_kwargs)
    harbor_timeout_sec: Optional[float] = field(default_factory=_harbor_timeout_sec)
    # Per-request LLM read timeout for the mini-swe-agent backend, injected into
    # the generated mini config as ``model.model_kwargs.timeout``. Brings a
    # SWE-bench run through Harbor to parity with the standalone harness, whose
    # litellm path otherwise defaults to an infinite read timeout. ``None`` opts
    # out. Ignored by every non-mini agent (they carry their own timeout knob).
    llm_timeout_sec: Optional[int] = 10 * 60
    # Allowance for Harbor's additive non-agent phases (env build ~600s, agent
    # setup ~360s, verifier ~60s), added to the agent budget for each wave.
    per_task_overhead_sec: int = 20 * 60
    # Grace before the first wave (dataset resolve + image pulls).
    startup_grace_sec: int = 10 * 60
    # Kill if no trial makes progress for ``B + stall_grace_sec``.
    stall_grace_sec: int = 5 * 60
    # Progress watchdog log cadence.
    progress_log_interval_sec: int = 60
    # When False, heuristic wave/stall deadlines are log-only. An explicit
    # HARBOR_TIMEOUT_SEC remains an enforced wall-clock backstop.
    enforce_agent_deadline: bool = field(default_factory=_harbor_enforce_agent_deadline)
    # Allow the agent to reach the inference endpoint when the task blocks
    # agent egress (``[agent] network_mode = "no-network"``, e.g. DeepSWE):
    # the endpoint's host joins Harbor's run-specific agent allowlist.
    allow_agent_endpoint: bool = False
    # SWE-bench Pro (docker environment): cut each task repository to its base
    # commit before the agent starts; the verifier rebuilds the gold test files
    # from the task's test_patch (llm_module/agentic/swe_bench_pro_history_cut.sh).
    swe_bench_pro_history_cut: bool = False
    # Block the agent's network during the agent phase only (Harbor's own
    # ``[agent] network_mode = "no-network"``, set in a local copy of the pinned
    # tasks: llm_module/agentic/agent_no_network.py). Needs dataset_ref, exact
    # task_names and allow_agent_endpoint.
    agent_no_network: bool = False
    # Remove an answer a task image ships in its git repository (the planted
    # problem is an uncommitted edit, HEAD and history hold the fix, e.g.
    # Terminal-Bench 2.1 fix-code-vulnerability): run a local copy of the
    # pinned tasks in which each task of GIT_ANSWER_TASKS replaces its
    # repository with a one-commit history of the shipped tree before the agent
    # starts and runs its agent phase offline, since the fix is also upstream
    # (llm_module/agentic/task_git_reset.py). Needs dataset_ref, exact task_names,
    # allow_agent_endpoint and the docker environment (refused on others before
    # any trial).
    task_git_reset: bool = False
    # Images ``docker pull``-ed (with retries) before ``harbor run`` when the
    # environment is docker and the image is not already local, e.g. the base
    # image every trial's environment build starts FROM: concurrent trials
    # otherwise each pull it inside their build, and on a slow registry link
    # every build fails together.
    prepull_images: List[str] = field(default_factory=list)
    # Score from each trial's verifier reward over every trial the job ran,
    # counting a trial with no reward as 0, instead of Harbor's summary. Harbor
    # drops a trial from its score when it records an error type it treats as
    # infrastructure (rate limit, network, authentication), and it picks that
    # type by searching the agent's whole output: opencode prints the full
    # conversation, so a security task that mentions rate limiting gets
    # labelled ApiRateLimitError and dropped although it finished and was
    # graded. Leave False for benchmarks whose references used Harbor's score.
    score_all_trials: bool = False
    # Before the run, check that every requested task name is in the dataset at
    # dataset_ref, and fail the eval naming the missing ones (Harbor matches
    # names case-sensitively and drops a name that matches nothing while the
    # others run: llm_module/agentic/dataset_task_names.py). Score from each
    # trial's verifier reward over the requested trials (task_names, capped by
    # n_tasks, times n_attempts): a task that did not run, crashed or has no
    # reward counts as not solved. Needs dataset_ref and exact task_names.
    score_requested_tasks: bool = False
    # Score from each trial's verifier reward (as score_all_trials), but count a
    # rewarded trial only when the automatic solve audit finds none of: git
    # remote access, a download from a code forge or package index, the gh
    # client, an install of the task's own package (all only when the agent had
    # network), a read of history past the base commit (only for SWE-bench Pro
    # without swe_bench_pro_history_cut, whose images hold the fix commit). The
    # report lists each disqualified trial with
    # its reason (llm_module/agentic/solve_audit.py). For gates that count
    # audited solves, so a verifier reward alone never passes them.
    audit_solves: bool = False


TerminalBenchEvalConfig = HarborEvalConfig

# AutomationBench's six scored domains (100 public tasks each). The
# ``simple`` domain (200 one- or two-step tasks) is a tool-use sanity
# baseline that is not part of the official pass rate.
AUTOMATION_BENCH_DOMAINS = [
    "sales",
    "marketing",
    "operations",
    "support",
    "finance",
    "hr",
]


@dataclass(frozen=True)
class AutomationBenchEvalConfig:
    """One zapier/AutomationBench run through its ``auto-bench`` CLI.

    Not a Harbor job: AutomationBench simulates its 47 SaaS tools in-process
    and grades by assertions on the final world state, so it needs no sandbox
    and no judge, only the model endpoint. The field names Harbor tooling
    reads off any agentic config (``agent``, ``agent_kwargs``,
    ``n_concurrent_trials``, ``n_tasks``, ``task_names``...) keep their
    meaning here; ``n_concurrent_trials`` is auto-bench's ``--max-concurrent``.
    """

    agent: str = "auto-bench"
    domains: List[str] = field(default_factory=lambda: list(AUTOMATION_BENCH_DOMAINS))
    # ``api`` is the toolset official scores use; ``zapier`` and
    # ``limited_zapier`` are experimental.
    toolset: str = "api"
    max_steps: int = 50
    n_concurrent_trials: int = 32
    n_attempts: int = 1
    # ``--num-examples`` (first N tasks of the combined domain dataset).
    n_tasks: Optional[int] = None
    task_names: List[str] = field(default_factory=list)
    exclude_task_names: List[str] = field(default_factory=list)
    task_names_map: Dict[EvalLimitMode, List[str]] = field(default_factory=dict)
    # ``reasoning_effort`` -> ``--reasoning-effort``; ``extra_body`` is merged
    # into every chat completion request (``--extra-body``), which is where
    # sampling parameters go.
    agent_kwargs: Dict[str, Any] = field(default_factory=dict)
    # Wall-clock ceiling for the whole auto-bench process. None = no limit.
    timeout_sec: Optional[float] = None


MINI_SWE_AGENT_VERSION = "2.2.8"

# Docker's ``cpus`` limit is a quota, so Node still reports every host core and
# vitest/jest start ~63 workers in a 2-CPU, 8 GB container: vitest times out
# and jest gets OOM-killed. Report the 2 cores a cpuset would give, so both
# pick 1 worker. jest has no worker-count env var, hence the NODE_OPTIONS
# preload; the VITEST_* vars also cover vitest runs that replace NODE_OPTIONS.
# vitest <4 reads the THREADS/FORKS pairs (min defaults to the core count, so
# both bounds are needed); vitest 4 reads MAX_WORKERS.
_DEEPSWE_NODE_CPU_PRELOAD = (
    'import os from "node:os";'
    'import {syncBuiltinESMExports} from "node:module";'
    "os.availableParallelism=()=>2;"
    "syncBuiltinESMExports();"
)
DEEPSWE_TEST_WORKER_ENV = {
    "NODE_OPTIONS": "--import=data:text/javascript;base64,"
    + base64.b64encode(_DEEPSWE_NODE_CPU_PRELOAD.encode()).decode(),
    "VITEST_MAX_THREADS": "1",
    "VITEST_MIN_THREADS": "1",
    "VITEST_MAX_FORKS": "1",
    "VITEST_MIN_FORKS": "1",
    "VITEST_MAX_WORKERS": "1",
}


@dataclass(frozen=True)
class EvalTask:
    task_name: str
    score: EvalTaskScore = None
    workflow_venv_type: WorkflowVenvType = WorkflowVenvType.EVALS_COMMON
    eval_class: str = "local-completions"
    tokenizer_backend: str = "huggingface"
    # Note: batch_size is set to 1 because max_concurrent is set to 32
    # this means that 32 requests are sent concurrently by lm-eval / lmms-eval
    # for clarity, the client side eval scripts cannot control the batch size
    # so setting just multiplys the max_concurrent which is misleading
    batch_size: int = 1
    max_concurrent: int = 32
    num_fewshot: int = 0
    seed: int = 42
    use_chat_api: bool = False
    apply_chat_template: bool = True
    # lm-eval --fewshot_as_multiturn. None keeps the harness default (the
    # pinned harness turns it on whenever --apply_chat_template is set); set
    # False/True only where a model's chat template needs the other layout.
    fewshot_as_multiturn: Optional[bool] = None
    # Why this task needs a (new) GPU reference from
    # scripts/gpu_reference_colab/ --sweep, e.g. the published number measures a
    # different checkpoint or setting. The sweep selects every task that sets it
    # (even one with a gpu_reference_score) plus every ungated task; recording
    # the reference clears it. Data only: never read when grading.
    gpu_reference_requested: Optional[str] = None
    log_samples: bool = True
    # Opt-in: preserve the model's separate reasoning_content trace in the
    # per-sample logs (requires the chat API + a server that returns reasoning
    # as a distinct field). Off by default so reasoning never bloats logs or
    # reaches scoring; the eval launcher gates lm-eval via
    # LM_EVAL_PRESERVE_REASONING when this is True.
    capture_reasoning: bool = False
    # Per-request body fields merged into every request this task sends, e.g.
    # {"chat_template_kwargs": {"enable_thinking": False}}. A per-eval override
    # of the serving entry's server-wide defaults (vLLM applies a request-level
    # chat_template_kwargs over --default-chat-template-kwargs), so one server
    # can run thinking-on and thinking-off evals back to back. lm-eval tasks go
    # through llm_module/lm_eval_request_overrides.py; Harbor tasks get it as
    # the agent's extra_body (see llm_module/request_overrides.py); lmms-eval
    # tasks on the openai_compatible client get it through the same wrapper
    # (--harness lmms-eval, merged into the openai SDK's extra_body).
    request_body: Dict[str, Any] = field(default_factory=dict)
    # Send each doc as the multi-turn conversation its text carries (a JSON
    # message list behind lm_eval_request_overrides.CHAT_MESSAGES_SENTINEL)
    # instead of one user message, e.g. MRCR. Needs use_chat_api=True; runs
    # through the same lm-eval request-overrides wrapper as request_body.
    expand_chat_messages: bool = False
    # lmms-eval openai_compatible tasks only: the HTTP timeout of each request,
    # in seconds, with the openai SDK's own retries off. Unset, lmms-eval keeps
    # the SDK defaults (600 s, two silent retries), so a long non-streamed
    # reply is generated three times and then scored as an empty answer; its
    # "timeout" model arg is only the sleep between its own retries. Runs
    # through the request-overrides wrapper (--request-timeout).
    request_timeout: Optional[float] = None
    # Convenience for the common case. None (default) leaves the model in the
    # serving entry's default thinking mode; True/False force it for this task
    # only, as chat_template_kwargs[thinking_kwarg]. Needs use_chat_api=True on
    # lm-eval tasks (the server must render the template for the switch to
    # exist). Score references must match the mode they were measured in.
    thinking: Optional[bool] = None
    # The chat-template switch the model's template reads ("enable_thinking"
    # for Gemma 4 / Qwen3 / GLM; some templates use "thinking").
    thinking_kwarg: str = "enable_thinking"
    # Execution policy only; does not reduce samples, context, or output tokens.
    wall_clock_timeout_seconds: Optional[int] = None
    # Per-mode wall-clock bounds, keyed like limit_samples_map. A run in a
    # listed mode uses that bound; any other run, including an unrestricted
    # full run, falls back to wall_clock_timeout_seconds. Lets a task bound its
    # capped CI subset without also cutting off the full dataset.
    wall_clock_timeout_seconds_map: Dict[EvalLimitMode, int] = field(
        default_factory=dict
    )
    max_attempts: Optional[int] = None
    gen_kwargs: Dict[str, str] = field(default_factory=lambda: {"stream": "False"})
    # Keep the harness RNG seed (--seed) while allowing model-owned samplers to
    # opt out of receiving it as an OpenAI request sampling parameter.
    propagate_seed_to_gen_kwargs: bool = True
    model_kwargs: Dict[str, str] = field(default_factory=lambda: {})
    # Note: include_path is specified relative to the respective venv
    include_path: str = None
    # Optional: kwargs passed to task custom_dataset loaders (e.g., RULER sequence length configs)
    custom_dataset_kwargs: Dict[str, Union[str, List[int]]] = None
    # Skip task when device.max_context < this. Avoids hours of HTTP 400
    # retry-burn on long-context evals (longbench, RULER) at small ctx.
    min_context_required: Optional[int] = None
    # Optional: limit the number of samples passed to lm_eval (--limit)
    # Limit the number of examples per task.
    # If <1, limit is a percentage of the total number of examples.
    limit_samples_map: Dict[EvalLimitMode, Union[float, int]] = field(
        default_factory=lambda: {
            # this defines smoke test limit to 1% for all models unless overridden
            EvalLimitMode.SMOKE_TEST: 0.01,
        }
    )
    # Let this task's scorer execute model-generated code on the eval host.
    # Off by default: the host is the CI runner, not containerized.
    allow_code_execution: bool = False
    agentic_eval_config: Optional[
        Union[HarborEvalConfig, AutomationBenchEvalConfig]
    ] = None
    # Acceptance severity for this eval ("must"/"should"). "must" failures block
    # acceptance; "should" failures are informational. Set by requirements-driven
    # runs from the document's per-eval priority; catalog tasks default to must.
    priority: str = "must"
    # Media the task sends beyond text, e.g. ["audio"]; None keeps the venv's
    # default (lmms-eval EVALS_VISION tasks send images). The eval runner skips
    # a task on a serving profile whose ``supported_modalities`` lack one.
    modalities: Optional[List[str]] = None
    # Per-device overrides, keyed by device name (e.g. "GALAXY",
    # "SUPER_CLUSTER"; matched case-insensitively). EvalTask fields follow a
    # three-tier device-variance model:
    #   1. semantic identity (device-INVARIANT, rejected here): task_name,
    #      workflow_venv_type, eval_class, num_fewshot, seed, include_path;
    #   2. transport/execution (device-variant): max_concurrent, batch_size,
    #      use_chat_api, apply_chat_template, gen_kwargs, model_kwargs, ...;
    #   3. measured baselines (device-variant): score.
    # Only tier-2/3 fields may appear in an override block. A dict given for a
    # dataclass-valued field (e.g. agentic_eval_config) replaces only the keys
    # it names: {"agentic_eval_config": {"n_concurrent_trials": 9}}.
    device_overrides: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # Fixed doc_id subset for lm-eval ``--samples`` (tier-2). Used when
    # --eval-samples does not name the task; limit modes then take the first N
    # of this list instead of passing ``--limit`` (lm-eval rejects both).
    doc_ids: Optional[List[int]] = None

    def __post_init__(self):
        for name in ("wall_clock_timeout_seconds", "max_attempts"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer")
        for mode, value in self.wall_clock_timeout_seconds_map.items():
            if not isinstance(mode, EvalLimitMode):
                raise ValueError(
                    "wall_clock_timeout_seconds_map keys must be EvalLimitMode"
                )
            if type(value) is not int or value <= 0:
                raise ValueError(
                    "wall_clock_timeout_seconds_map values must be positive integers"
                )
        if (
            self.max_attempts is not None
            and self.workflow_venv_type != WorkflowVenvType.EVALS_COMMON
        ):
            raise ValueError("max_attempts currently requires EVALS_COMMON")
        self.validate_data()
        self._infer_data()

    def _infer_data(self):
        # Must stay idempotent: resolve_task_for_device() rebuilds the task via
        # dataclasses.replace, which re-runs __post_init__ on already-inferred
        # field values. Every inference here must be a fixed point.
        if self.use_chat_api and self.eval_class == "local-completions":
            object.__setattr__(self, "eval_class", "local-chat-completions")
        elif not self.use_chat_api and self.eval_class == "local-chat-completions":
            # Symmetric reverse: a device override can flip use_chat_api off on
            # a task whose eval_class was already inferred to the chat variant.
            object.__setattr__(self, "eval_class", "local-completions")

        if self.workflow_venv_type == WorkflowVenvType.EVALS_META:
            # max_concurrent is not supported in lm-eval==0.4.3
            # Guard on max_concurrent: after the first inference it is None, so
            # re-inference must not copy None into batch_size.
            if self.max_concurrent is not None:
                object.__setattr__(self, "batch_size", self.max_concurrent)
                object.__setattr__(self, "max_concurrent", None)
            # lm-eval 0.4.4's API models default add_bos_token=False. Llama is trained with a
            # leading BOS and regresses badly without it (meta_ifeval strict-format failures,
            # ~3pt drop crossing the 0.95 gate). Force BOS on for all meta tasks.
            mk = dict(self.model_kwargs or {})
            mk.setdefault("add_bos_token", "True")
            object.__setattr__(self, "model_kwargs", mk)

    def validate_data(self):
        tier1_fields = {
            "task_name",
            "workflow_venv_type",
            "eval_class",
            "modalities",
            "num_fewshot",
            "seed",
            "include_path",
            "device_overrides",
        }
        if self.doc_ids is not None and (
            not isinstance(self.doc_ids, (list, tuple))
            or not self.doc_ids
            or not all(
                isinstance(i, int) and not isinstance(i, bool) and i >= 0
                for i in self.doc_ids
            )
        ):
            raise ValueError(
                f"EvalTask {self.task_name!r}: doc_ids must be a non-empty list of "
                "non-negative integers"
            )
        if self.doc_ids is not None and len(set(self.doc_ids)) != len(self.doc_ids):
            raise ValueError(
                f"EvalTask {self.task_name!r}: doc_ids contains duplicate ids; "
                "lm-eval runs each document once, so the list must be unique"
            )
        for device_key, overrides in self.device_overrides.items():
            if not isinstance(overrides, dict):
                raise ValueError(
                    f"EvalTask {self.task_name!r}: device_overrides[{device_key!r}] "
                    "must be a dict of field overrides"
                )
            unknown = set(overrides) - set(self.__dataclass_fields__)
            if unknown:
                raise ValueError(
                    f"EvalTask {self.task_name!r}: device_overrides[{device_key!r}] "
                    f"names unknown EvalTask fields: {sorted(unknown)}"
                )
            tier1 = set(overrides) & tier1_fields
            if tier1:
                raise ValueError(
                    f"EvalTask {self.task_name!r}: device_overrides[{device_key!r}] "
                    f"cannot override tier-1 (device-invariant) fields: {sorted(tier1)}"
                )


def resolve_task_for_device(task: "EvalTask", device) -> "EvalTask":
    """Apply ``task``'s per-device overrides for ``device`` (identity if none).

    ``device`` may be a device enum member (uses ``.name``) or a plain string;
    matching is case-insensitive. Only tier-2 (transport/execution) and tier-3
    (measured baseline) fields are overridable — see ``EvalTask`` validation.
    """
    if not device or not getattr(task, "device_overrides", None):
        return task
    device_name = getattr(device, "name", device)
    overrides = {
        k: v
        for key, v in task.device_overrides.items()
        if key.upper() == str(device_name).upper()
        for k, v in v.items()
    }
    if not overrides:
        return task
    for k, v in overrides.items():
        current = getattr(task, k)
        if isinstance(v, dict) and is_dataclass(current):
            overrides[k] = replace(current, **v)
    resolved = replace(task, **overrides)
    logger.info(
        "Applied %d device override(s) for task=%s device=%s: %s",
        len(overrides),
        task.task_name,
        device_name,
        sorted(overrides),
    )
    return resolved


@dataclass(frozen=True)
class EvalConfig:
    hf_model_repo: str
    tasks: List[EvalTask]


# Note: meta evals defined in: https://github.com/meta-llama/llama-cookbook/blob/main/end-to-end-use-cases/benchmarks/llm_eval_harness/meta_eval/eval_config.yaml
# Note: meta_math_hard for Llama 3.1 models has a bug: see https://github.com/tenstorrent/tt-inference-server/issues/155
# Note: reasoning models (QwQ-32B, DeepSeek-R1-Distill-Llama-70B) need evals allowing more tokens generated


# Terminal-Bench 2.0 wave the Gemma 4 presets run: a seed-42 sample of 24 of the 89 tasks,
# one wave of 24 concurrent trials under the runners' Docker address pools.
GEMMA4_TERMINAL_BENCH_2_WAVE = [
    "terminal-bench/build-cython-ext",
    "terminal-bench/build-pmars",
    "terminal-bench/code-from-image",
    "terminal-bench/configure-git-webserver",
    "terminal-bench/constraints-scheduling",
    "terminal-bench/custom-memory-heap-crash",
    "terminal-bench/feal-linear-cryptanalysis",
    "terminal-bench/financial-document-processor",
    "terminal-bench/fix-code-vulnerability",
    "terminal-bench/fix-git",
    "terminal-bench/gcode-to-text",
    "terminal-bench/headless-terminal",
    "terminal-bench/nginx-request-logging",
    "terminal-bench/openssl-selfsigned-cert",
    "terminal-bench/path-tracing",
    "terminal-bench/pypi-server",
    "terminal-bench/query-optimize",
    "terminal-bench/sam-cell-seg",
    "terminal-bench/sparql-university",
    "terminal-bench/sqlite-db-truncate",
    "terminal-bench/torch-pipeline-parallelism",
    "terminal-bench/train-fasttext",
    "terminal-bench/video-processing",
    "terminal-bench/vulnerable-secret",
]

# LiveCodeBench "v6" window (contest_date >= 2025-02-01) as doc_ids of the
# lm-eval livecodebench task (six code_generation_lite release files
# concatenated, 1055 problems; indices are stable because releases append).
# 131 problems; the Gemma 4 model card's LiveCodeBench v6 column uses this window.
LIVECODEBENCH_V6_DOC_IDS = [
    *range(904, 965),
    *range(971, 992),
    *range(1003, 1037),
    *range(1040, 1055),
]

# Terminal-Bench 2.0 as published on the Harbor Hub (terminal-bench/terminal-bench-2
# rev 1, 2026-03-20, 89 tasks). Pinned so the task set and images cannot move
# under a release run; bump deliberately when a new revision is published.
TERMINAL_BENCH_2_DATASET_REF = (
    "sha256:c6fc2e2382c1dbae99b2d5ecd2f4f4a60c3c01e0d84642d69b4afd92e99d078b"
)

# Terminal-Bench 4.1 (Hub dataset terminal-bench/terminal-bench), copied from
# yalrawwash/ergo-release-evals, where Ergo also runs it; keep one copy when
# both branches land.
TERMINAL_BENCH_4_1_DATASET_REF = "4.1.0"
# Terminal-Bench 4.1's 66 tasks, sorted (Hub manifest at TERMINAL_BENCH_4_1_DATASET_REF).
TERMINAL_BENCH_4_1_TASKS = (
    "terminal-bench/atrx-vep-crispr",
    "terminal-bench/batched-eval-parity",
    "terminal-bench/biped-contact-dynamics",
    "terminal-bench/bun-sourcemap-leak",
    "terminal-bench/cad-model",
    "terminal-bench/cargo-flight-dispatch",
    "terminal-bench/coq-block-bound",
    "terminal-bench/ctr-optimization",
    "terminal-bench/cumulative-layout-shift",
    "terminal-bench/data-anonymization",
    "terminal-bench/distributed-dedup",
    "terminal-bench/embedding-drift-monitor",
    "terminal-bench/fin-saccr-rwa",
    "terminal-bench/foodstuff-beta-activity",
    "terminal-bench/formal-crypto",
    "terminal-bench/fp8-rmsnorm-gemm",
    "terminal-bench/freecad-impeller",
    "terminal-bench/freecad-platform-drawing",
    "terminal-bench/freecad-spring-clip",
    "terminal-bench/freight-dispatch-shift",
    "terminal-bench/glycan-ms2-elucidation",
    "terminal-bench/gsea-proteomics",
    "terminal-bench/heat-pump-warranty",
    "terminal-bench/hof-topology-interpenetration",
    "terminal-bench/html-js-filter",
    "terminal-bench/interleaved-vigenere",
    "terminal-bench/intrastat-meldung",
    "terminal-bench/jax-speedrun-gpu",
    "terminal-bench/ks-solver-cpp",
    "terminal-bench/kv-live-surgery",
    "terminal-bench/lake-temp-glm",
    "terminal-bench/layout-config-recreation",
    "terminal-bench/layout-config-recreation2",
    "terminal-bench/legacy-utility-triage",
    "terminal-bench/live-database-cutover",
    "terminal-bench/math-eval-grader",
    "terminal-bench/medical-claims-processing",
    "terminal-bench/mp-checkpoint-consolidation",
    "terminal-bench/music-harmony",
    "terminal-bench/mvcc-lsm-compaction",
    "terminal-bench/nextjs-performance",
    "terminal-bench/ontology-kg-querying",
    "terminal-bench/payments-pipeline-fix",
    "terminal-bench/photonic-waveguide-routing",
    "terminal-bench/pretrain-shard-corruption",
    "terminal-bench/production-planning",
    "terminal-bench/protein-autointerp-disulfide",
    "terminal-bench/react-lead-form",
    "terminal-bench/retro-console-soc",
    "terminal-bench/risk-scorer-replay",
    "terminal-bench/roy-polymorph-cn",
    "terminal-bench/rs-archive-clone",
    "terminal-bench/satb-audio-transcription",
    "terminal-bench/session-window-debug",
    "terminal-bench/sglang-qwen-burst",
    "terminal-bench/shadow-relay",
    "terminal-bench/sound-change-cascade",
    "terminal-bench/takens-embedding-lean",
    "terminal-bench/telecom-entity-resolution",
    "terminal-bench/uefi-bootkit",
    "terminal-bench/vba-userform-port",
    "terminal-bench/vf2-speedup-networkx",
    "terminal-bench/vllm-deepseek-streaming",
    "terminal-bench/vpp-loss-divergence",
    "terminal-bench/wal-recovery-ordering",
    "terminal-bench/wdm-design",
)

# Custom lm-eval task definitions for IFM/K2-Horizon-7B model-card evals that the
# pinned lm-eval fork does not ship. Absolute, so it resolves independently of the
# venv that include_path is normally joined with.
_K2_HORIZON_LM_EVAL_TASKS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "lm_eval_tasks", "k2_horizon"
)

# aime25 graded as OpenAI's gpt_oss.evals grades it (last \boxed{}, else last integer), the harness of the
# gpt-oss GPU reference scores; the pinned lm-eval's aime25 counts only a \boxed{} answer.
_GPT_OSS_LM_EVAL_TASKS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "lm_eval_tasks", "gpt_oss"
)

# ChartQA Pro for lmms-eval, vendored from lmms-eval v0.7.4: the pinned v0.4.1
# (requirements/evals-vision.txt) does not ship it. Absolute, like the above.
_CHARTQAPRO_LMMS_EVAL_TASKS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "lmms_eval_tasks", "chartqapro"
)

# Custom lm-eval tasks for model-card evals the pinned fork does not ship (AIME
# 2026, generative MMMLU, BBEH, MRCR, Codeforces Elo). Absolute, like
# _K2_HORIZON_LM_EVAL_TASKS.
_CARD_EVALS_LM_EVAL_TASKS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "lm_eval_tasks", "card_evals"
)

# lmms-eval tasks of the TT plugin package (llm_module/lmms_plugins): MMMU-Pro and
# MATH-Vision in a fixed shuffled order, HLE and OmniDocBench v1.5. lmms-eval v0.4.1
# builds its task index before it adds the LMMS_EVAL_PLUGINS task directories, so
# the plugin's tasks only resolve through --include_path. Absolute, like
# _K2_HORIZON_LM_EVAL_TASKS.
_TT_LMMS_PLUGIN_TASKS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "llm_module",
    "lmms_plugins",
    "tt_lmms_plugins",
    "tasks",
)

# Gemma 4 sampling (model card / HF README) for the gemma-4-31B-it chat tasks; top_k
# stays at 20 (not the card's 64) so it fits the QB2 device sampler's 1..32 range.
_GEMMA4_SAMPLING_GEN_KWARGS = {
    "stream": "false",
    "until": [],
    "do_sample": "true",
    "temperature": 1.0,
    "top_k": 20,
    "top_p": 0.95,
}


def _gemma4_31b_lmms_task(
    task_name: str,
    published_score: float,
    published_score_ref: str,
    result_key: str,
    unit: str,
    enable_thinking: bool,
    gen_kwargs: Dict[str, str],
    ci_limit: int,
    search_rounds: int = 0,
    gpu_reference_score: Optional[float] = None,
    gpu_reference_score_ref: Optional[str] = None,
) -> EvalTask:
    """A Gemma 4 card eval with image input, run through lmms-eval on the TT
    client (llm_module/lmms_plugins), from the plugin's task directory.
    A server that serves text only rejects every request that carries an
    image, so those documents score as empty answers. ``unit`` "percent" for a
    0-1 metric, anything else for one already in points. ``search_rounds`` > 0
    gives the client its Wikipedia search tool (tt_lmms_plugins.search) and
    must match the task YAML's own search_rounds, which the prompt states."""
    model_kwargs = {
        # One attempt: a rejected image request fails at once instead of
        # sleeping between retries.
        "max_retries": 1,
        "request_timeout": 3600,
        "enable_thinking": "true" if enable_thinking else "false",
    }
    if search_rounds:
        model_kwargs["search_rounds"] = str(search_rounds)
    return EvalTask(
        task_name=task_name,
        eval_class="openai_compatible_tt",
        priority="should",
        workflow_venv_type=WorkflowVenvType.EVALS_VISION,
        include_path=_TT_LMMS_PLUGIN_TASKS,
        apply_chat_template=False,
        use_chat_api=True,
        # One request at a time on the single-user gemma4_31b_qb2 server (the
        # device's max_concurrency clamps both anyway).
        batch_size=1,
        max_concurrent=1,
        score=EvalTaskScore(
            published_score=published_score,
            published_score_ref=published_score_ref,
            gpu_reference_score=gpu_reference_score,
            gpu_reference_score_ref=gpu_reference_score_ref,
            score_func=score_task_single_key,
            score_func_kwargs={"result_keys": [result_key], "unit": unit},
        ),
        model_kwargs=model_kwargs,
        gen_kwargs=gen_kwargs,
        limit_samples_map={
            EvalLimitMode.CI_NIGHTLY: ci_limit,
            EvalLimitMode.CI_LONG: ci_limit,
            EvalLimitMode.SMOKE_TEST: 2,
        },
    )


# lm-eval task definitions for Kimi-K3.1 (see lm_eval_tasks/kimi_k31): its math tasks
# with graders that accept a boxed equation. Absolute, like the K2-Horizon path.
_KIMI_K31_LM_EVAL_TASKS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "lm_eval_tasks", "kimi_k31"
)


def _kimi_k31_model_kwargs(timeout: int = 7200) -> dict:
    """lm-eval model arguments of every Kimi-K3.1 task: the 1048576-token context and the
    per-request client timeout in seconds."""
    return {
        "max_length": 1048576,
        "timeout": timeout,
    }


def _kimi_k31_gen_kwargs(max_gen_toks: int, stream: str = "false") -> dict:
    """Request settings of every Kimi-K3.1 lm-eval task. The prompt and max_gen_toks
    together must fit the 1048576-token context."""
    return {
        "max_gen_toks": max_gen_toks,
        # Dynamo rejects an empty stop list with 400; this is K3/K3.1's EOS string.
        "until": ["[EOS]"],
        "do_sample": "true",
        # Moonshot reports single-step benchmarks at temperature 1.0 / top_p 0.95.
        "temperature": 1.0,
        "top_p": 0.95,
        "stream": stream,
    }


def _kimi_k31_tau3_task(
    task_name: str,
    task_glob: str,
    n_tasks: int,
    task_names_map: Optional[dict] = None,
) -> "EvalTask":
    """A tau3-bench domain for Kimi-K3.1: the domains share the agent, sampling and
    harness timeouts and differ in the tasks they select."""
    return EvalTask(
        task_name=task_name,
        workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
        score=EvalTaskScore(
            published_score=None,
            published_score_ref=None,
            gpu_reference_score=None,
            gpu_reference_score_ref=None,
            score_func=score_task_single_key,
            score_func_kwargs={
                "result_keys": ["accuracy"],
                "unit": "percent",
            },
            tolerance=0.10,
        ),
        agentic_eval_config=TerminalBenchEvalConfig(
            dataset="sierra-research/tau3-bench",
            agent="tau3_llm_agent",
            agent_import_path="adapters.tau3-bench.tau3_llm_agent:Tau3LLMAgent",
            task_names=[task_glob],
            # A single served instance is shared by the agent,
            # the simulated user, and the Natural Language verifier.
            n_concurrent_trials=15,
            n_attempts=1,
            n_tasks=n_tasks,
            override_cpus=4,
            override_memory_mb=8 * 1024,
            agent_timeout_sec=3600,
            agent_kwargs={
                "tau2_trial_index": 0,
                "temperature": 1.0,
                # The adapter's build_llm_args() sets only temperature,
                # so top_p has to be pinned here to reach the agent.
                #
                # Must stay a JSON *string*: agent_kwargs are written
                # verbatim into the harbor config file, and the adapter
                # shlex.quotes this value onto the container command
                # line, which fails with TypeError on a dict.
                "llm_args_json": '{"top_p": 1.0}',
                "max_steps": 200,
                # Default is 120s; a single reasoning user-sim turn under
                # load can exceed that and trip an MCP request timeout.
                "tool_timeout_sec": 900,
                # MCP session.initialize exceeds the 120s default when
                # many sandboxes start at once.
                "read_timeout_sec": 900,
            },
            # NOTE: values injected here are passed to the Harbor
            # container verbatim. Unlike the task.toml env, the
            # "${VAR:-default}" template syntax is NOT resolved on this
            # path, so use literal values -- a templated model name
            # reaches litellm unexpanded and fails with "LLM Provider
            # NOT provided". OPENAI_BASE_URL / OPENAI_API_KEY are
            # injected into environment.env by build_harbor_config after
            # runtime authentication configures the endpoint.
            environment_env={
                "TAU2_USER_MODEL": "openai/moonshotai/Kimi-K3.1-Pro",
            },
            verifier_env={
                "TAU2_NL_ASSERTIONS_MODEL": "openai/moonshotai/Kimi-K3.1-Pro",
            },
            # Kimi K3.1 expects its reasoning sent back with the history (the Harbor
            # patch in reference_config/evals/patches adds this switch).
            agent_env={"TAU3_AGENT_PRESERVE_REASONING": "1"},
            task_names_map=task_names_map or {},
        ),
        limit_samples_map={
            EvalLimitMode.SMOKE_TEST: 3,
        },
    )


# Per-request client timeout for QwQ-32B r1_* tasks (lm-eval local-completions
# `timeout`, an aiohttp ClientTimeout total per request; harness default 1800 s).
# The r1 task YAMLs generate up to max_gen_toks=32768 and the GPU reference
# (issue #141) let every request finish, so the timeout must cover a full-length
# generation, never cut it. Derivation from Shield run 38323771398 (P300X2,
# num_concurrent=32, KV pool 152,000 tokens = 3.71 full-length requests, so
# requests queue and are preempted under load): per-request decode rate from the
# KV-usage slope, p10 6.2 tok/s, p50 8.4 tok/s. 32768 / 6.2 = 5285 s, doubled for
# time spent waiting in the scheduler queue (up to 16 of 32 in-flight requests
# observed waiting) = 10570 s, rounded up to 3 h. At 3600 s (aime24/math500) the
# run logged 10 timeouts recovered by retry; at the 1800 s default (gpqa) 22/198
# requests exhausted retries as __INFERENCE_ERROR__.
QWQ_R1_REQUEST_TIMEOUT_S = 3 * 60 * 60

# QB2 agentic-models agentic evals (tt-model-bringup ports served from tenstorrent/agentic-models).
# A five-task Terminal-Bench 2.1 and a five-instance SWE-bench Verified subset, each gated at
# 1 of 5 in CI. The constructors below hold everything these tasks share; each model's call
# states only what is its own (sampling, token budgets, task subset). Used by the QB2-only
# repos' shared configs below and by the per-profile EVAL_CONFIG_VARIANTS at the end of
# this file. A model whose bring-up set its own gates runs the bring-up's task lists instead:
# ``min_solved`` on the Terminal-Bench helper, ``_qb2_deepswe_task`` for DeepSWE v1.1.
_QB2_TERMINAL_BENCH_2_1_SUBSET = (
    "terminal-bench/openssl-selfsigned-cert",
    "terminal-bench/sqlite-db-truncate",
    "terminal-bench/fix-git",
    "terminal-bench/nginx-request-logging",
    "terminal-bench/overfull-hbox",
)
# Nemotron-3.5-Lightning's own five Terminal-Bench 2.1 tasks: the set its bring-up ran
# locally (2/5 in both rounds, fix-git and crack-7z-hash solved each time).
_QB2_NEMOTRON_TERMINAL_BENCH_2_1_SUBSET = (
    "terminal-bench/fix-git",
    "terminal-bench/crack-7z-hash",
    "terminal-bench/overfull-hbox",
    "terminal-bench/db-wal-recovery",
    "terminal-bench/regex-log",
)
# The K2-Horizon-7B CI subset (tasks it usually finishes in about an hour).
_K2_HORIZON_TERMINAL_BENCH_2_1_CI_SUBSET = (
    "terminal-bench/fix-git",
    "terminal-bench/break-filter-js-from-html",
    "terminal-bench/crack-7z-hash",
    "terminal-bench/nginx-request-logging",
    "terminal-bench/overfull-hbox",
)
_QB2_SWE_BENCH_VERIFIED_SUBSET = (
    "django__django-11099",
    "astropy__astropy-14995",
    "pytest-dev__pytest-7432",
    "scikit-learn__scikit-learn-14141",
    "pydata__xarray-4629",
)
# Muse-Glimmer-1.5-30B's bring-up eval lists (tt-metal bring-up efc10e7e52f,
# models/autoports/meta_models_muse_glimmer_1_5_30b/evals/tasks.json): drawn with seed 20261225,
# stratified, before any model run. Two drawn tasks whose reference solution failed on the
# bring-up host were replaced from its reserve list before any run: Terminal-Bench
# mcmc-sampling-stan -> fix-code-vulnerability, DeepSWE eicrud-keyset-pagination-cursor ->
# arktype-json-schema-refs-dependencies. Its gates (run_spec.json): >= 3 of 10 and >= 11 of 20.
_MUSE_GLIMMER15_TERMINAL_BENCH_2_1_TASKS = (
    "terminal-bench/pytorch-model-recovery",
    "terminal-bench/vulnerable-secret",
    "terminal-bench/fix-code-vulnerability",
    "terminal-bench/raman-fitting",
    "terminal-bench/fix-git",
    "terminal-bench/reshard-c4-data",
    "terminal-bench/mteb-retrieve",
    "terminal-bench/polyglot-c-py",
    "terminal-bench/sam-cell-seg",
    "terminal-bench/model-extraction-relu-logits",
)
_MUSE_GLIMMER15_DEEPSWE_TASKS = (
    "textual-richlog-follow-state",
    "scc-bounded-memory-spilling",
    "kysely-window-grouping-helpers",
    "mnamer-daemon-watch-lifecycle",
    "dasel-html-document-format",
    "arktype-json-schema-refs-dependencies",
    "psd-tools-blend-range-api",
    "ts-pattern-match-each",
    "textual-kitty-key-phases",
    "pebble-durability-wait-apis",
    "kea-atomic-signal-selectors",
    "python-statemachine-state-data-scoping",
    "koota-composite-trait-aspects",
    "tengo-callable-instance-isolation",
    "igel-persist-feature-schema",
    "wazero-multi-module-snapshots",
    "kgateway-consistent-hash-policy",
    "query-persist-restored-query-state",
    "wasmi-trap-coredumps",
    "testem-per-launcher-reports",
)
_TERMINAL_BENCH_2_1_N_TASKS = 89
_THINKING_ON = {"enable_thinking": True}

# tencent/Hy4.1-flash's bring-up eval lists (tt-metal branch vkovacevic/hy4-1-flash-qb2-20261228,
# models/autoports/tencent_hy4_1_flash/evals/tasklists.json): drawn with seed 20261225 before any
# model run (SWE-bench Pro V1: languages by largest remainder, repositories by systematic sampling;
# Terminal-Bench 2.1: difficulty by largest remainder, categories by systematic sampling), no task
# dropped. Its gates (run_spec.json): >= 3 of 10 solved on each.
_HY41_FLASH_SWE_BENCH_PRO_TASKS = (
    "scale-ai/instance_flipt-io__flipt-a0cbc0cb65ae601270bdbe3f5313e2dfd49c80e4",
    "scale-ai/instance_future-architect__vuls-1832b4ee3a20177ad313d806983127cb6e53f5cf",
    "scale-ai/instance_gravitational__teleport-3587cca7840f636489449113969a5066025dd5bf",
    "scale-ai/instance_navidrome__navidrome-09ae41a2da66264c60ef307882362d2e2d8d8b89",
    "scale-ai/instance_element-hq__element-web-d06cf09bf0b3d4a0fbe6bd32e4115caea2083168-vnan",
    "scale-ai/instance_protonmail__webclients-1917e37f5d9941a3459ce4b0177e201e2d94a622",
    "scale-ai/instance_ansible__ansible-949c503f2ef4b2c5d668af0492a5c0db1ab86140-v0f01c69f1e2528b935359cfe578530722bca2c59",
    "scale-ai/instance_ansible__ansible-f8ef34672b961a95ec7282643679492862c688ec-vba6da65a0f3baefda7a058ebbd0a8dcafb8512f5",
    "scale-ai/instance_internetarchive__openlibrary-2fe532a33635aab7a9bfea5d977f6a72b280a30c-v0f5aece3601a5b4419f7ccec1dbda2071be28ee4",
    "scale-ai/instance_qutebrowser__qutebrowser-ed19d7f58b2664bb310c7cb6b52c5b9a06ea60b2-v059c6fdc75567943479b23ebca7c07b5e9a7f34c",
)
_HY41_FLASH_TERMINAL_BENCH_2_1_TASKS = (
    "terminal-bench/overfull-hbox",
    "terminal-bench/llm-inference-batching-scheduler",
    "terminal-bench/make-mips-interpreter",
    "terminal-bench/torch-tensor-parallelism",
    "terminal-bench/multi-source-data-merger",
    "terminal-bench/custom-memory-heap-crash",
    "terminal-bench/caffe-cifar-10",
    "terminal-bench/modernize-scientific-stack",
    "terminal-bench/crack-7z-hash",
    "terminal-bench/build-pmars",
)
# scale-ai/swe-bench-pro on the Harbor Hub (the 731 V1 tasks), revision 2: the content digest
# whose task hashes equal the tencent/Hy4.1-flash bring-up's local copies of its tasks.
SWE_BENCH_PRO_DATASET_REF = (
    "sha256:88411d32ff27e53a4c1a7e29f0c2aeba180c8e5d60f221cab5ed56325f33549d"
)

# Agent environment of every SWE-bench Pro run. LiteLLM (mini-swe-agent's client, 1.115.1)
# downloads its model cost map from GitHub at the first call unless told to use the copy it
# ships: on the musl (Alpine) task images that download segfaults (exit 139, e.g.
# protonmail/webclients), and with the agent's network blocked it retries and times out.
SWE_BENCH_PRO_AGENT_ENV = {"LITELLM_LOCAL_MODEL_COST_MAP": "True"}


@dataclass(frozen=True)
class _QB2Sampling:
    """Request sampling of a QB2 agentic task; None leaves a field out of the request."""

    temperature: float
    top_p: float
    top_k: Optional[int] = None
    presence_penalty: Optional[float] = None
    chat_template_kwargs: Optional[Dict[str, Any]] = None

    def openai_kwargs(self) -> Dict[str, Any]:
        """top_p / presence_penalty, and top_k / chat_template_kwargs as extra_body."""
        kwargs: Dict[str, Any] = {"top_p": self.top_p}
        if self.presence_penalty is not None:
            kwargs["presence_penalty"] = self.presence_penalty
        extra_body: Dict[str, Any] = {}
        if self.top_k is not None:
            extra_body["top_k"] = self.top_k
        if self.chat_template_kwargs is not None:
            extra_body["chat_template_kwargs"] = dict(self.chat_template_kwargs)
        if extra_body:
            kwargs["extra_body"] = extra_body
        return kwargs


# Qwen3.6 model-card sampling (temperature 1.0, top_p 0.95, top_k 20), thinking on per request.
_QWEN36_CARD_SAMPLING = _QB2Sampling(
    temperature=1.0, top_p=0.95, top_k=20, chat_template_kwargs=_THINKING_ON
)
# Ornith model-card coding sampling (temperature 0.6, top_p 0.95, top_k 20, presence 0),
# thinking on per request (the servers default it off).
_ORNITH_CODING_SAMPLING = _QB2Sampling(
    temperature=0.6,
    top_p=0.95,
    top_k=20,
    presence_penalty=0.0,
    chat_template_kwargs=_THINKING_ON,
)

# Nanbeige4.3-33B bring-up agentic sampling (temperature 1.0, top_p 0.95, top_k unset,
# presence 0); thinking stays at the server default (on).
_NANBEIGE_AGENTIC_SAMPLING = _QB2Sampling(
    temperature=1.0, top_p=0.95, presence_penalty=0.0
)
# gemma-4-12B-it model-card sampling (temperature 1.0, top_p 0.95, top_k 64), thinking on per
# request; top_k 64 is inside the gemma4-12b-p150 device sampler (top-64).
_GEMMA4_CARD_SAMPLING = _QB2Sampling(
    temperature=1.0, top_p=0.95, top_k=64, chat_template_kwargs=_THINKING_ON
)


@dataclass(frozen=True)
class _ReasoningEffortSampling(_QB2Sampling):
    """_QB2Sampling plus a request-level ``reasoning_effort``, sent in extra_body.

    For Mistral-tokenizer servers, which refuse any request that carries
    ``chat_template_kwargs`` (HTTP 400, "chat_template is not supported for
    Mistral tokenizers"). vLLM turns a request ``reasoning_effort`` other than
    "none" into enable_thinking itself.
    """

    reasoning_effort: Optional[str] = None

    def openai_kwargs(self) -> Dict[str, Any]:
        kwargs = super().openai_kwargs()
        if self.reasoning_effort is not None:
            extra_body = dict(kwargs.get("extra_body") or {})
            extra_body["reasoning_effort"] = self.reasoning_effort
            kwargs["extra_body"] = extra_body
        return kwargs


# NemoChonk-Nano-95B-A7B-Preview bring-up agentic sampling: card temperature 1.0 and top_p 1.0 (min_p 0.005 is the
# server default) with explicit Max reasoning, sent as the request's reasoning_effort in extra_body as the bring-up's
# SWE-bench harness did (eval/swe.py). No chat_template_kwargs: the server runs the Mistral tokenizer, which answers
# 400 to any request that carries them (release run 51008042448 lost every agentic trial to that). The server's own
# default is a direct answer (enable_thinking false, effort low); a request effort of max turns thinking on.
_NEMOCHONK_AGENTIC_SAMPLING = _ReasoningEffortSampling(
    temperature=1.0,
    top_p=1.0,
    reasoning_effort="max",
)

# Muse-Glimmer-1.5-30B model-card sampling (temperature 1.0, top_p 0.95, top_k 64); the served chat template
# defaults to the card's reasoning effort xhigh, so no effort or chat_template_kwargs are sent.
_MUSE_GLIMMER15_CARD_SAMPLING = _QB2Sampling(temperature=1.0, top_p=0.95, top_k=64)


def _qb2_solved_score(*, n_tasks: int, min_solved: int) -> EvalTaskScore:
    """No published score (a subset is not comparable to a full-set one); CI needs >= min_solved of n_tasks.

    The match is the gate in percent, so floor(n_tasks * score%) = min_solved; min_correct keeps
    the absolute count when an errored trial shrinks n (errors count as not solved).
    """
    return EvalTaskScore(
        published_score=None,
        published_score_ref=None,
        mode_reference_scores={
            EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                score=100.0 * min_solved / n_tasks,
                ref=f"CI gate: at least {min_solved} of {n_tasks} tasks solved",
                tolerance=0.0,
                min_correct=min_solved,
            ),
        },
        score_func=score_task_single_key,
        score_func_kwargs={"result_keys": ["accuracy"], "unit": "percent"},
    )


def _qb2_one_of_five_score() -> EvalTaskScore:
    """No published score (a subset is not comparable to a full-set one); CI needs >= 1 of 5."""
    # floor(5 * 20%) = 1.
    return _qb2_solved_score(n_tasks=5, min_solved=1)


def _qb2_terminal_bench_2_1_task(
    *,
    sampling: _QB2Sampling,
    max_input_tokens: int,
    max_output_tokens: int,
    task_subset=_QB2_TERMINAL_BENCH_2_1_SUBSET,
    subset_in_every_mode: bool = True,
    interleaved_thinking: bool = False,
    agent_timeout_sec: int = 2 * 60 * 60,
    llm_timeout_sec: int = 60 * 60,
    n_concurrent_trials: int = 5,
    smoke_test_limit: int = 2,
    min_solved: Optional[int] = None,
    max_turns: Optional[int] = None,
    audit_solves: bool = False,
) -> EvalTask:
    """Terminal-Bench 2.1 with terminus-2 (JSON-in-text actions), one attempt per task.

    ``task_subset`` runs in ci-nightly. With ``subset_in_every_mode`` it is also the whole
    run in every other mode; otherwise a run without a limit mode takes all 89 tasks.
    The default 2 h per task is the IFM/K2-Horizon-7B setting: five tasks at five
    concurrent trials run as one wave, so the slowest task sets the wall time.
    ``max_output_tokens`` is both the agent's output budget and the request max_tokens.
    ``min_solved`` sets the ci-nightly gate to that many solved of the subset (a bring-up's
    own gate); None keeps the shared 1 of 5. ``max_turns`` caps terminus-2's turns; None
    leaves it uncapped. ``audit_solves`` counts only solves that pass the automatic solve
    audit (``HarborEvalConfig.audit_solves``), for a gate on audited solves.
    """
    agent_kwargs: Dict[str, Any] = {
        "parser_name": "json",
        "temperature": sampling.temperature,
    }
    if max_turns is not None:
        agent_kwargs["max_turns"] = max_turns
    if interleaved_thinking:
        agent_kwargs["interleaved_thinking"] = True
    agent_kwargs["model_info"] = {
        "max_input_tokens": max_input_tokens,
        "max_output_tokens": max_output_tokens,
    }
    agent_kwargs["llm_kwargs"] = {
        **sampling.openai_kwargs(),
        "max_tokens": max_output_tokens,
        "timeout": llm_timeout_sec,
    }
    subset = list(task_subset)
    limit_samples_map: Dict[EvalLimitMode, Union[float, int]] = {
        EvalLimitMode.SMOKE_TEST: smoke_test_limit
    }
    if subset_in_every_mode:
        limit_samples_map[EvalLimitMode.CI_NIGHTLY] = len(subset)
    return EvalTask(
        task_name="terminal_bench_2_1",
        workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
        score=_qb2_one_of_five_score()
        if min_solved is None
        else _qb2_solved_score(n_tasks=len(subset), min_solved=min_solved),
        agentic_eval_config=TerminalBenchEvalConfig(
            dataset="terminal-bench/terminal-bench-2-1",
            agent="terminus-2",
            n_concurrent_trials=n_concurrent_trials,
            n_attempts=1,
            n_tasks=len(subset)
            if subset_in_every_mode
            else _TERMINAL_BENCH_2_1_N_TASKS,
            task_names=list(subset) if subset_in_every_mode else [],
            agent_timeout_sec=agent_timeout_sec,
            agent_kwargs=agent_kwargs,
            task_names_map={EvalLimitMode.CI_NIGHTLY: list(subset)},
            audit_solves=audit_solves,
        ),
        limit_samples_map=limit_samples_map,
    )


# Muse-Glimmer-1.5's Terminal-Bench 2.1 (settings in its EvalConfig entry), pinned at the dataset version its full
# runs used (agentic-models 52428113870, tt-shield 52556895244: all 10 task digests equal), and with
# fix-code-vulnerability's answer removed from its image's git (task_git_reset: HEAD and history hold the fix) and
# out of the agent's reach upstream (task_git_reset also runs that task's agent offline: agentic-models 52720296626
# cloned bottle and read the fix; allow_agent_endpoint lets the agent reach the server).
_MUSE_GLIMMER15_TERMINAL_BENCH_2_1_REF = (
    "sha256:7d7bdc1cbedad549fc1140404bd4dc45e5fd0ea7c4186773687d177ad3a0699a"
)
_muse_glimmer15_tb = _qb2_terminal_bench_2_1_task(
    sampling=_MUSE_GLIMMER15_CARD_SAMPLING,
    max_input_tokens=960 * 1024,
    max_output_tokens=64 * 1024,
    task_subset=_MUSE_GLIMMER15_TERMINAL_BENCH_2_1_TASKS,
    interleaved_thinking=True,
    llm_timeout_sec=3 * 60 * 60,
    n_concurrent_trials=4,
    min_solved=3,
    max_turns=250,
)
_MUSE_GLIMMER15_TERMINAL_BENCH_2_1_TASK = replace(
    _muse_glimmer15_tb,
    agentic_eval_config=replace(
        _muse_glimmer15_tb.agentic_eval_config,
        dataset_ref=_MUSE_GLIMMER15_TERMINAL_BENCH_2_1_REF,
        task_git_reset=True,
        allow_agent_endpoint=True,
    ),
)


def _qb2_swe_bench_pro_task(
    *,
    sampling: _QB2Sampling,
    task_subset,
    min_solved: int,
    max_tokens: int = 32 * 1024,
    agent_version: str = MINI_SWE_AGENT_VERSION,
    agent_config: Optional[Dict[str, Any]] = None,
    agent_timeout_sec: Optional[int] = None,
    timeout_multiplier: Optional[float] = None,
    agent_setup_timeout_multiplier: Optional[float] = None,
    llm_timeout_sec: int = 60 * 60,
    n_concurrent_trials: int = 4,
    smoke_test_limit: int = 1,
    history_cut: bool = True,
    agent_no_network: bool = True,
    agent_env: Optional[Dict[str, str]] = None,
    audit_solves: bool = False,
) -> EvalTask:
    """SWE-bench Pro V1 (Harbor ``scale-ai/swe-bench-pro`` at SWE_BENCH_PRO_DATASET_REF) with
    mini-swe-agent, one attempt per task, the subset in every mode.

    Task names are exact ``scale-ai/instance_<...>`` names. Harbor's in-task verifier grades
    each trial. ``min_solved`` of the subset is the ci-nightly gate (``_qb2_solved_score``).
    ``agent_config`` is merged into mini-swe-agent's config (``agent`` section; the ``model``
    section carries the sampling). ``agent_timeout_sec`` None keeps each task's own limit
    (times ``timeout_multiplier``).

    Two leak protections, on by default (turn one off only to reproduce an old, leaky score):

    - ``history_cut``: the original task images hold the upstream repository's full history,
      including each task's fix commit. Before the agent starts, every commit, ref, tag,
      reflog and object past the task's base commit is removed; the verifier rebuilds the
      gold test files from the task's ``test_patch`` (llm_module/agentic/swe_bench_pro_*.sh).
    - ``agent_no_network``: the agent phase runs with Harbor's own
      ``[agent] network_mode = "no-network"`` (set in a local copy of the pinned tasks,
      llm_module/agentic/agent_no_network.py) and only the inference server allowed, so
      the fix cannot be fetched from GitHub either. Agent setup and the verifier keep the
      task's network.

    Always on: every name in ``task_subset`` must be in the pinned dataset (else the eval
    fails before any trial, naming the missing ones; Hub names are lower case and Harbor
    matches case-sensitively), and the score is solved / requested, a task that did not
    run or crashed counting as not solved. ``agent_env`` adds to the agent's environment;
    ``LITELLM_LOCAL_MODEL_COST_MAP=True`` is set by default: LiteLLM otherwise downloads
    its model cost map at the first call, which segfaults (exit 139) on the musl (Alpine)
    task images and only times out when the agent's network is blocked.

    ``audit_solves`` counts only solves that pass the automatic solve audit
    (``HarborEvalConfig.audit_solves``), for a gate on audited solves.
    """
    subset = list(task_subset)
    config: Dict[str, Any] = dict(agent_config or {})
    model = dict(config.pop("model", {}))
    model["model_kwargs"] = {
        **model.get("model_kwargs", {}),
        "temperature": sampling.temperature,
        **sampling.openai_kwargs(),
    }
    config["model"] = model
    return EvalTask(
        task_name="swe_bench_pro",
        workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
        score=_qb2_solved_score(n_tasks=len(subset), min_solved=min_solved),
        agentic_eval_config=HarborEvalConfig(
            dataset="scale-ai/swe-bench-pro",
            dataset_ref=SWE_BENCH_PRO_DATASET_REF,
            agent="mini-swe-agent",
            n_concurrent_trials=n_concurrent_trials,
            n_attempts=1,
            n_tasks=len(subset),
            task_names=list(subset),
            agent_timeout_sec=agent_timeout_sec,
            timeout_multiplier=timeout_multiplier,
            agent_setup_timeout_multiplier=agent_setup_timeout_multiplier,
            llm_timeout_sec=llm_timeout_sec,
            agent_kwargs={
                "version": agent_version,
                "max_tokens": max_tokens,
                "config": config,
            },
            task_names_map={EvalLimitMode.CI_NIGHTLY: list(subset)},
            agent_env={**SWE_BENCH_PRO_AGENT_ENV, **(agent_env or {})},
            swe_bench_pro_history_cut=history_cut,
            agent_no_network=agent_no_network,
            allow_agent_endpoint=agent_no_network,
            score_requested_tasks=True,
            audit_solves=audit_solves,
        ),
        limit_samples_map={
            EvalLimitMode.SMOKE_TEST: smoke_test_limit,
            EvalLimitMode.CI_NIGHTLY: len(subset),
        },
    )


def _qb2_swe_bench_verified_task(
    *,
    sampling: _QB2Sampling,
    max_tokens: int = 32 * 1024,
    task_subset=_QB2_SWE_BENCH_VERIFIED_SUBSET,
    agent_version: str = MINI_SWE_AGENT_VERSION,
    agent_timeout_sec: int = 3 * 60 * 60,
    llm_timeout_sec: int = 60 * 60,
    n_concurrent_trials: int = 5,
    smoke_test_limit: int = 2,
) -> EvalTask:
    """SWE-bench Verified with mini-swe-agent, one attempt per instance, the subset in every mode."""
    subset = list(task_subset)
    return EvalTask(
        task_name="swe_bench_verified",
        workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
        score=_qb2_one_of_five_score(),
        agentic_eval_config=HarborEvalConfig(
            dataset="swebench-verified",
            agent="mini-swe-agent",
            n_concurrent_trials=n_concurrent_trials,
            n_attempts=1,
            n_tasks=len(subset),
            task_names=list(subset),
            agent_timeout_sec=agent_timeout_sec,
            llm_timeout_sec=llm_timeout_sec,
            agent_kwargs={
                "version": agent_version,
                "max_tokens": max_tokens,
                "config": {
                    "model": {
                        "model_kwargs": {
                            "temperature": sampling.temperature,
                            **sampling.openai_kwargs(),
                        }
                    }
                },
            },
            task_names_map={EvalLimitMode.CI_NIGHTLY: list(subset)},
        ),
        limit_samples_map={
            EvalLimitMode.SMOKE_TEST: smoke_test_limit,
            EvalLimitMode.CI_NIGHTLY: len(subset),
        },
    )


def _qb2_deepswe_task(
    *,
    sampling: _QB2Sampling,
    task_subset,
    min_solved: int,
    max_tokens: int = 64 * 1024,
    agent_version: str = "2.4.6",
    llm_timeout_sec: int = 3 * 60 * 60,
    n_concurrent_trials: int = 6,
    smoke_test_limit: int = 1,
) -> EvalTask:
    """DeepSWE v1.1 with mini-swe-agent, one attempt per task, the subset in every mode.

    The checkout is datacurve-ai/deep-swe at DEEPSWE_COMMIT (llm_module/agentic/deepswe.py).
    Each task keeps its own limits (3 h for the agent, no network but the server); no step
    limit, so the wall time is the only limit. ``min_solved`` of the subset is the ci-nightly
    gate. ``max_tokens`` is the per-call output cap; ``llm_timeout_sec`` the per-call timeout.
    """
    subset = list(task_subset)
    return EvalTask(
        task_name="deepswe",
        workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
        score=_qb2_solved_score(n_tasks=len(subset), min_solved=min_solved),
        agentic_eval_config=HarborEvalConfig(
            # Checked out from datacurve-ai/deep-swe at v1.1; not a registry dataset.
            dataset="datacurve/deep-swe",
            agent="mini-swe-agent",
            # Tasks block agent egress; let the agent reach the server.
            allow_agent_endpoint=True,
            # Agent-side test runs and the grader both run jest/vitest.
            environment_env=dict(DEEPSWE_TEST_WORKER_ENV),
            verifier_env=dict(DEEPSWE_TEST_WORKER_ENV),
            n_concurrent_trials=n_concurrent_trials,
            n_attempts=1,
            n_tasks=len(subset),
            task_names=list(subset),
            # None keeps each task's own 3 h agent timeout.
            agent_timeout_sec=None,
            llm_timeout_sec=llm_timeout_sec,
            agent_kwargs={
                "version": agent_version,
                "max_tokens": max_tokens,
                "config": {
                    "agent": {"step_limit": 0},
                    "model": {
                        "model_kwargs": {
                            "temperature": sampling.temperature,
                            **sampling.openai_kwargs(),
                            "timeout": llm_timeout_sec,
                        }
                    },
                },
            },
            task_names_map={EvalLimitMode.CI_NIGHTLY: list(subset)},
        ),
        limit_samples_map={
            EvalLimitMode.SMOKE_TEST: smoke_test_limit,
            EvalLimitMode.CI_NIGHTLY: len(subset),
        },
    )


# Hy4.1-flash model-card sampling (temperature 0.9, top_p 1.0); reasoning_effort is not sent, so
# the chat template's default ("high", thinking on) applies, as in the bring-up's evals.
_HY41_FLASH_CARD_SAMPLING = _QB2Sampling(temperature=0.9, top_p=1.0)
_hy41_flash_tb = _qb2_terminal_bench_2_1_task(
    sampling=_HY41_FLASH_CARD_SAMPLING,
    max_input_tokens=131072,
    max_output_tokens=32 * 1024,
    task_subset=_HY41_FLASH_TERMINAL_BENCH_2_1_TASKS,
    llm_timeout_sec=6 * 60 * 60,
    n_concurrent_trials=4,
    min_solved=3,
    audit_solves=True,
)
# The bring-up's limits: each task's own agent limit x 3 (no flat 2 h), terminus-2 summarizing when
# fewer than 32768 + 2000 tokens are free. Harbor's one multiplier also scales the verifier and the
# environment build by 3 (the bring-up: verifier x 2).
_HY41_FLASH_TERMINAL_BENCH_2_1_TASK = replace(
    _hy41_flash_tb,
    agentic_eval_config=replace(
        _hy41_flash_tb.agentic_eval_config,
        agent_timeout_sec=None,
        timeout_multiplier=3.0,
        agent_kwargs={
            **_hy41_flash_tb.agentic_eval_config.agent_kwargs,
            "proactive_summarization_threshold": 32 * 1024 + 2000,
        },
    ),
)


_eval_config_list = [
    # Fixed Granite release cohorts; published scores are context, not GPU controls.
    EvalConfig(
        hf_model_repo="ibm-granite/granite-4.2-30b",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=10,
                use_chat_api=True,
                num_fewshot=0,
                seed=42,
                score=EvalTaskScore(
                    published_score=66.41,
                    published_score_ref="https://huggingface.co/ibm-granite/granite-4.2-30b/blob/9e668ce1c538387ef24d3644e9b0606647762636/README.md",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    tolerance=0.0,
                    mode_reference_scores={
                        mode: ModeReferenceScore(
                            score=60.0,
                            ref="User-approved published full-set acceptance target rounded down for 10-case CI; not measured subset GPU control",
                            tolerance=0.0,
                        )
                        for mode in (EvalLimitMode.CI_NIGHTLY, EvalLimitMode.SMOKE_TEST)
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs={"max_length": 131072, "timeout": 7200},
                gen_kwargs={
                    "max_gen_toks": 32768,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "do_sample": True,
                    "stream": False,
                    "until": [],
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 10,
                    EvalLimitMode.SMOKE_TEST: 10,
                },
                thinking=True,
                request_body={"chat_template_kwargs": {"low_effort": False}},
                capture_reasoning=True,
            ),
            EvalTask(
                task_name="swe_bench_verified",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=57.0,
                    published_score_ref="https://huggingface.co/ibm-granite/granite-4.2-30b/blob/9e668ce1c538387ef24d3644e9b0606647762636/README.md",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    tolerance=0.0,
                    mode_reference_scores={
                        mode: ModeReferenceScore(
                            score=40.0,
                            ref="User-approved first-five SWE CI gate: 2/5 (40%); published 57% is full-set context, not a matched GPU reference",
                            tolerance=0.0,
                        )
                        for mode in (EvalLimitMode.CI_NIGHTLY, EvalLimitMode.SMOKE_TEST)
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={"result_keys": ["accuracy"], "unit": "percent"},
                ),
                agentic_eval_config=HarborEvalConfig(
                    dataset="swebench-verified",
                    agent="mini-swe-agent",
                    n_concurrent_trials=5,
                    n_attempts=1,
                    agent_timeout_sec=6 * 60 * 60,
                    llm_timeout_sec=60 * 60,
                    agent_kwargs={
                        "version": MINI_SWE_AGENT_VERSION,
                        "config": {
                            "environment": {
                                "env": {
                                    "PATH": "/opt/miniconda3/envs/testbed/bin:/root/.local/bin:/opt/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
                                }
                            },
                            "model": {
                                "model_kwargs": {"temperature": 1.0, "top_p": 0.95}
                            },
                        },
                    },
                    task_names_map={
                        mode: [
                            "django__django-11299",
                            "astropy__astropy-14096",
                            "matplotlib__matplotlib-25332",
                            "sympy__sympy-13551",
                            "scikit-learn__scikit-learn-14629",
                        ]
                        for mode in (EvalLimitMode.CI_NIGHTLY, EvalLimitMode.SMOKE_TEST)
                    },
                    agent_env={
                        "UV_OVERRIDE": "https://raw.githubusercontent.com/tenstorrent/tt-metal/1c3f8659de467ae39fcea6368b59a528d5690c36/models/demos/gemma4_26b_a4b_qb2/tests/harbor_dependency_overrides.txt"
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 5,
                    EvalLimitMode.SMOKE_TEST: 5,
                },
                thinking=True,
                request_body={"chat_template_kwargs": {"low_effort": False}},
            ),
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="microsoft/phi-1",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (20.68); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=15.34,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/microsoft/phi-1/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (0.98).
                score=EvalTaskScore(
                    published_score=1.02,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/microsoft/phi-1/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: 2048-token max context; 5-shot CoT prompts plus the generation budget
            # do not fit. (Open LLM Leaderboard v2 leaderboard_mmlu_pro loglikelihood acc for reference: 11.62, not comparable to generative mmlu_pro.)
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="tiiuae/Falcon3-1B-Base",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (24.28); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=17.74,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/tiiuae/Falcon3-1B-Base/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (3.32).
                score=EvalTaskScore(
                    published_score=2.79,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/tiiuae/Falcon3-1B-Base/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable. The matching leaderboard_mmlu_pro task needs
            # prompt log-likelihoods from the server, which no TTIS config exercises today.
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="tiiuae/Falcon3-3B-Base",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (27.65); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=20.89,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/tiiuae/Falcon3-3B-Base/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (11.78).
                score=EvalTaskScore(
                    published_score=10.48,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/tiiuae/Falcon3-3B-Base/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable. The matching leaderboard_mmlu_pro task needs
            # prompt log-likelihoods from the server, which no TTIS config exercises today.
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="tiiuae/Falcon3-7B-Base",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (34.16); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=27.91,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/tiiuae/Falcon3-7B-Base/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (19.41).
                score=EvalTaskScore(
                    published_score=17.65,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/tiiuae/Falcon3-7B-Base/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable. The matching leaderboard_mmlu_pro task needs
            # prompt log-likelihoods from the server, which no TTIS config exercises today.
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-Coder-7B",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current tokenizer_config.json),
                # fewshot_as_multiturn=true and system_instruction=null. The pinned harness defaults fewshot_as_multiturn
                # to true under --apply_chat_template, and the template's own default system prompt ('You are Qwen,
                # created by Alibaba Cloud. You are a helpful assistant.') is injected in both runs.
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (34.46); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=27.91,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-Coder-7B/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=27.73,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6143292304",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current tokenizer_config.json),
                # fewshot_as_multiturn=true and system_instruction=null. The pinned harness defaults fewshot_as_multiturn
                # to true under --apply_chat_template, and the template's own default system prompt ('You are Qwen,
                # created by Alibaba Cloud. You are a helpful assistant.') is injected in both runs.
                num_fewshot=4,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (19.18).
                score=EvalTaskScore(
                    published_score=16.7,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-Coder-7B/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=16.84,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6143292304",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable. The matching leaderboard_mmlu_pro task needs
            # prompt log-likelihoods from the server, which no TTIS config exercises today.
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="TinyLlama/TinyLlama_v1.1",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (20.01); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=14.23,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/TinyLlama/TinyLlama_v1.1/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (1.21).
                score=EvalTaskScore(
                    published_score=1.11,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/TinyLlama/TinyLlama_v1.1/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: 2048-token max context; 5-shot CoT prompts plus the generation budget
            # do not fit. (Open LLM Leaderboard v2 leaderboard_mmlu_pro loglikelihood acc for reference: 10.49, not comparable to generative mmlu_pro.)
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="stabilityai/stablelm-2-1_6b",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (11.57); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=8.87,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/stabilityai/stablelm-2-1_6b/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (0.76).
                score=EvalTaskScore(
                    published_score=0.75,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/stabilityai/stablelm-2-1_6b/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable. The matching leaderboard_mmlu_pro task needs
            # prompt log-likelihoods from the server, which no TTIS config exercises today.
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="microsoft/phi-1_5",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (20.33); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=13.68,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/microsoft/phi-1_5/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (1.81).
                score=EvalTaskScore(
                    published_score=1.69,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/microsoft/phi-1_5/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: 2048-token max context; 5-shot CoT prompts plus the generation budget
            # do not fit. (Open LLM Leaderboard v2 leaderboard_mmlu_pro loglikelihood acc for reference: 16.91, not comparable to generative mmlu_pro.)
        ],
    ),
    EvalConfig(
        hf_model_repo="zai-org/GLM-5.2",
        tasks=[
            # Generate-then-answer LongBench v2 (chat API). Stock longbench2 is
            # multiple_choice/loglikelihood and cannot run on chat-only servers.
            EvalTask(
                task_name="longbench2_generate",
                max_concurrent=80,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                # min_context_required=131000,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=58.82,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4641#issuecomment-5032779273",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_length": 512000,
                    "timeout": 7200,
                },
                gen_kwargs={
                    "max_gen_toks": 96 * 1024,
                    # https://huggingface.co/zai-org/GLM-5.2/blob/main/tokenizer.json
                    # https://huggingface.co/zai-org/GLM-5.2/blob/main/config.json
                    "until": ["<|endoftext|>"],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "stream": "true",
                },
                # Select samples by input sequence length (ISL). ISL is measured
                # by tokenizing each sample's context with `pretrained`; only
                # samples with minimum_isl <= ISL <= maximum_isl are kept.
                # Keep maximum_isl below max_model_len (512000) minus max_gen_toks
                # so no selected prompt overflows the server context.
                # Forwarded to the lm-eval fork loader via --metadata.
                custom_dataset_kwargs={
                    "minimum_isl": 256 * 1024,  # 256K
                    "maximum_isl": 400 * 1000,  # 400K (< 512000 server limit on GPU)
                    "pretrained": "zai-org/GLM-5.2-FP8",
                    "tokenizer_num_proc": 32,  # pre-process up to 32 samples in parallel
                },
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="gpqa_diamond_cot_zeroshot",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=80,
                # The remote Tenstorrent console only exposes /v1/chat/completions
                # (text /v1/completions returns 404), so use the chat API.
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=91.2,
                    published_score_ref="https://huggingface.co/zai-org/GLM-5.2",
                    gpu_reference_score=88.4,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4641#issuecomment-5042840653",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,flexible-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_length": 200 * 1024,
                    # Per-request HTTP timeout (lm-eval default 1800s). Long
                    # reasoning generations on the shared console can exceed
                    # 30min under load, so allow up to 2h before giving up.
                    "timeout": 7200,
                },
                gen_kwargs={
                    "max_gen_toks": 200 * 1024,
                    # https://huggingface.co/zai-org/GLM-5.2/blob/main/tokenizer.json
                    # https://huggingface.co/zai-org/GLM-5.2/blob/main/config.json
                    "until": ["<|endoftext|>"],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "stream": "true",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.999,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="terminal_bench_2_1",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=81.0,
                    published_score_ref="https://huggingface.co/zai-org/GLM-5.2",
                    gpu_reference_score=77.5,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4324#issuecomment-4815788892",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2-1",
                    agent="terminus-2",
                    n_concurrent_trials=80,
                    n_attempts=1,
                    n_tasks=89,
                    agent_timeout_sec=2 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 512 * 1024,
                            "max_output_tokens": 64 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 64 * 1024,
                            "timeout": 60 * 60,
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/break-filter-js-from-html",
                            "terminal-bench/cobol-modernization",
                            "terminal-bench/compile-compcert",
                            "terminal-bench/feal-differential-cryptanalysis",
                            "terminal-bench/qemu-startup",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
            EvalTask(
                task_name="tau3_bench_banking",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=26.8,
                    published_score_ref="https://artificialanalysis.ai/evaluations/tau3-banking?models=glm-5-2",
                    gpu_reference_score=35.1,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4641#issuecomment-5032779273",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                    tolerance=0.10,
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="sierra-research/tau3-bench",
                    agent="tau3_llm_agent",
                    agent_import_path="adapters.tau3-bench.tau3_llm_agent:Tau3LLMAgent",
                    task_names=["sierra-research/tau3-bench__tau3-banking_knowledge-*"],
                    # A single served instance is shared by the agent,
                    # the simulated user, and the Natural Language verifier.
                    n_concurrent_trials=40,
                    n_attempts=1,
                    n_tasks=97,
                    override_cpus=4,
                    override_memory_mb=8 * 1024,
                    agent_timeout_sec=3600,
                    agent_kwargs={
                        "tau2_trial_index": 0,
                        "temperature": 1.0,
                        "max_steps": 200,
                        # Default is 120s; a single reasoning user-sim turn under
                        # load can exceed that and trip an MCP request timeout.
                        "tool_timeout_sec": 900,
                        "read_timeout_sec": 120,
                    },
                    # NOTE: values injected here are passed to the Harbor
                    # container verbatim. Unlike the task.toml env, the
                    # "${VAR:-default}" template syntax is NOT resolved on this
                    # path, so use literal values -- a templated model name
                    # reaches litellm unexpanded and fails with "LLM Provider
                    # NOT provided". OPENAI_BASE_URL / OPENAI_API_KEY are
                    # injected into environment.env by build_harbor_config after
                    # runtime authentication configures the endpoint.
                    environment_env={
                        "TAU2_USER_MODEL": "openai/zai-org/GLM-5.2-FP8",
                    },
                    verifier_env={
                        "TAU2_NL_ASSERTIONS_MODEL": "openai/zai-org/GLM-5.2-FP8",
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-031",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-032",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-052",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-002",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 3,
                },
            ),
            EvalTask(
                task_name="swe_bench_verified",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=74.0,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4641#issuecomment-5032779273",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=HarborEvalConfig(
                    dataset="swebench-verified",
                    agent="mini-swe-agent",
                    n_concurrent_trials=80,
                    n_attempts=1,
                    n_tasks=None,
                    # task.toml ships a 3000s agent budget sized on GPU runs;
                    # TT decode is slower, so raise it rather than have trials
                    # truncate into a silent zero.
                    agent_timeout_sec=2 * 60 * 60,
                    agent_kwargs={
                        "version": MINI_SWE_AGENT_VERSION,
                        "max_tokens": 64 * 1024,
                        "config": {
                            "model": {
                                "model_kwargs": {
                                    "temperature": 1.0,
                                    "top_p": 0.95,
                                }
                            }
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "django__django-12143",
                            "pytest-dev__pytest-5262",
                            "django__django-14672",
                            "sympy__sympy-13551",
                            "sphinx-doc__sphinx-9281",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="zai-org/GLM-5.3",
        tasks=[
            # Generate-then-answer LongBench v2 (chat API). Stock longbench2 is
            # multiple_choice/loglikelihood and cannot run on chat-only servers.
            EvalTask(
                task_name="longbench2_generate",
                max_concurrent=80,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=64.71,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5051#issuecomment-5480874649",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_length": 512000,
                    "timeout": 7200,
                },
                gen_kwargs={
                    "max_gen_toks": 112 * 1000,
                    # Same tokenizer/eos as GLM-5.2 (shared base).
                    # https://huggingface.co/zai-org/GLM-5.3
                    "until": ["<|endoftext|>"],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "stream": "true",
                },
                # Select samples by input sequence length (ISL). ISL is measured
                # by tokenizing each sample's context with `pretrained`; only
                # samples with minimum_isl <= ISL <= maximum_isl are kept.
                # Keep maximum_isl below max_model_len (512000) minus max_gen_toks
                # so no selected prompt overflows the server context.
                # Forwarded to the lm-eval fork loader via --metadata.
                custom_dataset_kwargs={
                    "minimum_isl": 256 * 1024,  # 256K
                    "maximum_isl": 400 * 1000,  # 400K (< 512000 server limit on GPU)
                    "pretrained": "zai-org/GLM-5.3",
                    "tokenizer_num_proc": 32,  # pre-process up to 32 samples in parallel
                },
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="gpqa_diamond_cot_zeroshot",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=80,
                # The remote Tenstorrent console only exposes /v1/chat/completions
                # (text /v1/completions returns 404), so use the chat API.
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=91.7,
                    published_score_ref="https://artificialanalysis.ai/evaluations/gpqa-diamond?models=glm-5-3",
                    gpu_reference_score=90.4,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5051#issuecomment-5480874649",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,flexible-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_length": 400 * 1024,
                    # Per-request HTTP timeout (lm-eval default 1800s). Long
                    # reasoning generations on the shared console can exceed
                    # 30min under load, so allow up to 2h before giving up.
                    "timeout": 7200,
                },
                gen_kwargs={
                    "max_gen_toks": 400 * 1024,
                    # https://huggingface.co/zai-org/GLM-5.3
                    "until": ["<|endoftext|>"],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "stream": "true",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.999,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="terminal_bench_2_1",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    # Artificial Analysis runs Terminal-Bench with Terminus 2,
                    # which is the harness configured below. Z.ai's own 88.2
                    # is measured with Claude Code and is not comparable.
                    published_score=83.9,
                    published_score_ref="https://artificialanalysis.ai/evaluations/terminalbench-v2-1?models=glm-5-3",
                    gpu_reference_score=86.52,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5051#issuecomment-5480874649",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2-1",
                    agent="terminus-2",
                    n_concurrent_trials=80,
                    n_attempts=1,
                    n_tasks=89,
                    agent_timeout_sec=2 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 512 * 1024,
                            "max_output_tokens": 64 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 64 * 1024,
                            "timeout": 60 * 60,
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/break-filter-js-from-html",
                            "terminal-bench/cobol-modernization",
                            "terminal-bench/compile-compcert",
                            "terminal-bench/feal-differential-cryptanalysis",
                            "terminal-bench/qemu-startup",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
            EvalTask(
                task_name="tau3_bench_banking",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=50.3,
                    published_score_ref="https://artificialanalysis.ai/evaluations/tau3-banking?models=glm-5-3",
                    gpu_reference_score=35.05,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5051#issuecomment-5480874649",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                    tolerance=0.10,
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="sierra-research/tau3-bench",
                    agent="tau3_llm_agent",
                    agent_import_path="adapters.tau3-bench.tau3_llm_agent:Tau3LLMAgent",
                    task_names=["sierra-research/tau3-bench__tau3-banking_knowledge-*"],
                    # A single served instance is shared by the agent,
                    # the simulated user, and the Natural Language verifier.
                    n_concurrent_trials=40,
                    n_attempts=1,
                    n_tasks=97,
                    override_cpus=4,
                    override_memory_mb=8 * 1024,
                    agent_timeout_sec=3600,
                    agent_kwargs={
                        "tau2_trial_index": 0,
                        "temperature": 1.0,
                        "max_steps": 200,
                        # Default is 120s; a single reasoning user-sim turn under
                        # load can exceed that and trip an MCP request timeout.
                        "tool_timeout_sec": 900,
                        "read_timeout_sec": 120,
                    },
                    # NOTE: values injected here are passed to the Harbor
                    # container verbatim. Unlike the task.toml env, the
                    # "${VAR:-default}" template syntax is NOT resolved on this
                    # path, so use literal values -- a templated model name
                    # reaches litellm unexpanded and fails with "LLM Provider
                    # NOT provided". OPENAI_BASE_URL / OPENAI_API_KEY are
                    # injected into environment.env by build_harbor_config after
                    # runtime authentication configures the endpoint.
                    environment_env={
                        "TAU2_USER_MODEL": "openai/zai-org/GLM-5.3",
                    },
                    verifier_env={
                        "TAU2_NL_ASSERTIONS_MODEL": "openai/zai-org/GLM-5.3",
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-031",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-032",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-052",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-002",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 3,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="moonshotai/Kimi-K2.6",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=64,
                # The remote Tenstorrent console only exposes /v1/chat/completions
                # (text /v1/completions returns 404), so use the chat API.
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=90.5,
                    published_score_ref="https://huggingface.co/moonshotai/Kimi-K2.6",
                    gpu_reference_score=90.91,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/3752#issuecomment-4574524682",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_length": 256 * 1024,
                    # Per-request HTTP timeout (lm-eval default 1800s). Long
                    # reasoning generations on the shared console can exceed
                    # 30min under load, so allow up to 2h before giving up.
                    "timeout": 7200,
                },
                gen_kwargs={
                    "max_gen_toks": 256 * 1024,
                    "until": ["[EOS]"],
                    "do_sample": "true",
                    "temperature": 1.0,
                    # "top_k": 20,
                    "top_p": 1.0,
                    "stream": "true",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="terminal_bench_2",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=66.7,
                    published_score_ref="https://huggingface.co/moonshotai/Kimi-K2.6",
                    gpu_reference_score=61.9,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/3752#issuecomment-4586446467",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2",
                    agent="terminus-2",
                    n_concurrent_trials=16,
                    n_attempts=1,
                    n_tasks=89,
                    agent_timeout_sec=2 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        # "interleaved_thinking": True,  # Feeds reasoning content back into the message history
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 256 * 1024,
                            "max_output_tokens": 64 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 1.0,
                            "max_tokens": 64 * 1024,
                            "timeout": 60 * 60,
                        },
                        # "llm_call_kwargs": {
                        #     "extra_body": {
                        #         "chat_template_kwargs": {
                        #             "thinking": True,
                        #             "preserve_thinking": True,
                        #         }
                        #     },
                        # },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/break-filter-js-from-html",
                            "terminal-bench/cobol-modernization",
                            "terminal-bench/compile-compcert",
                            "terminal-bench/feal-differential-cryptanalysis",
                            "terminal-bench/qemu-startup",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
            EvalTask(
                task_name="swe_bench_verified",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=80.2,
                    published_score_ref="https://huggingface.co/moonshotai/Kimi-K2.6",
                    gpu_reference_score=66.2,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/3752#issuecomment-4574524682",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=HarborEvalConfig(
                    dataset="swebench-verified",
                    agent="mini-swe-agent",
                    n_concurrent_trials=16,
                    n_attempts=1,
                    n_tasks=None,
                    agent_timeout_sec=2 * 60 * 60,
                    agent_kwargs={
                        "version": MINI_SWE_AGENT_VERSION,
                        "max_tokens": 64 * 1024,
                        "config": {
                            "model": {
                                "model_kwargs": {
                                    "temperature": 1.0,
                                    "top_p": 1.0,
                                    # "extra_body": {"top_k": 20},
                                }
                            },
                            # mini's step/observation trimming knobs live here
                            # too, e.g. agent.last_n_observations: 15.
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "django__django-12143",
                            "pytest-dev__pytest-5262",
                            "django__django-14672",
                            "sympy__sympy-13551",
                            "sphinx-doc__sphinx-9281",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="moonshotai/Kimi-K2.7-Code",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=64,
                # This vLLM server only exposes /v1/chat/completions; the legacy
                # text /v1/completions endpoint returns 404. use_chat_api switches
                # lm-eval's eval_class from "local-completions" to
                # "local-chat-completions" so requests go to the right route.
                use_chat_api=True,
                capture_reasoning=True,
                score=EvalTaskScore(
                    published_score=89.6,
                    published_score_ref="https://artificialanalysis.ai/evaluations/gpqa-diamond?models=kimi-k2-7-code",
                    gpu_reference_score=89.8,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4271#issuecomment-4841263402",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_length": 256 * 1000,
                    # Per-request HTTP timeout (lm-eval default 1800s). Long
                    # reasoning generations on the shared console can exceed
                    # 30min under load, so allow up to 2h before giving up.
                    "timeout": 7200,
                },
                gen_kwargs={
                    "max_gen_toks": 256 * 1000,
                    "until": ["[EOS]"],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "stream": "true",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="terminal_bench_2_1",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=67.4,
                    published_score_ref="https://artificialanalysis.ai/evaluations/terminalbench-v2-1?models=kimi-k2-7-code",
                    gpu_reference_score=65.2,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4271#issuecomment-4854374547",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2-1",
                    agent="terminus-2",
                    n_concurrent_trials=64,
                    n_attempts=1,
                    n_tasks=89,
                    agent_timeout_sec=2 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 256 * 1000,
                            "max_output_tokens": 64 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 64 * 1024,
                            "timeout": 60 * 60,
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/break-filter-js-from-html",
                            "terminal-bench/cobol-modernization",
                            "terminal-bench/compile-compcert",
                            "terminal-bench/feal-differential-cryptanalysis",
                            "terminal-bench/qemu-startup",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
            EvalTask(
                task_name="tau3_bench_banking",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=18.1,
                    published_score_ref="https://artificialanalysis.ai/evaluations/tau3-banking?models=kimi-k2-7-code",
                    gpu_reference_score=15.4,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4271#issuecomment-5302604603",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                    tolerance=0.10,
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="sierra-research/tau3-bench",
                    agent="tau3_llm_agent",
                    agent_import_path="adapters.tau3-bench.tau3_llm_agent:Tau3LLMAgent",
                    task_names=["sierra-research/tau3-bench__tau3-banking_knowledge-*"],
                    # A single served instance is shared by the agent,
                    # the simulated user, and the Natural Language verifier.
                    n_concurrent_trials=32,
                    n_attempts=1,
                    n_tasks=97,
                    override_cpus=4,
                    override_memory_mb=8 * 1024,
                    agent_timeout_sec=3600,
                    agent_kwargs={
                        "tau2_trial_index": 0,
                        "temperature": 1.0,
                        # The adapter's build_llm_args() sets only temperature,
                        # so without this the agent samples at top_p=1.0 while
                        # every other Kimi task clamps to 0.95. The untruncated
                        # tail emits malformed tool-call arguments (~2% of calls
                        # measured against the served endpoint) and one bad
                        # parse aborts the whole trial.
                        #
                        # Must stay a JSON *string*: agent_kwargs are written
                        # verbatim into the harbor config file, and the adapter
                        # shlex.quotes this value onto the container command
                        # line, which fails with TypeError on a dict.
                        "llm_args_json": '{"top_p": 0.95}',
                        "max_steps": 200,
                        # Default is 120s; a single reasoning user-sim turn under
                        # load can exceed that and trip an MCP request timeout.
                        "tool_timeout_sec": 900,
                        "read_timeout_sec": 120,
                    },
                    # NOTE: values injected here are passed to the Harbor
                    # container verbatim. Unlike the task.toml env, the
                    # "${VAR:-default}" template syntax is NOT resolved on this
                    # path, so use literal values -- a templated model name
                    # reaches litellm unexpanded and fails with "LLM Provider
                    # NOT provided". OPENAI_BASE_URL / OPENAI_API_KEY are
                    # injected into environment.env by build_harbor_config after
                    # runtime authentication configures the endpoint.
                    environment_env={
                        "TAU2_USER_MODEL": "openai/moonshotai/Kimi-K2.7-Code",
                    },
                    verifier_env={
                        "TAU2_NL_ASSERTIONS_MODEL": "openai/moonshotai/Kimi-K2.7-Code",
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-001",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-022",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-050",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-075",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-100",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 3,
                },
            ),
            EvalTask(
                task_name="swe_bench_verified",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=76.2,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4271#issuecomment-5998550273",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=HarborEvalConfig(
                    dataset="swebench-verified",
                    agent="mini-swe-agent",
                    n_concurrent_trials=64,
                    n_attempts=1,
                    n_tasks=None,
                    agent_timeout_sec=2 * 60 * 60,
                    agent_kwargs={
                        "version": MINI_SWE_AGENT_VERSION,
                        "max_tokens": 64 * 1024,
                        "config": {
                            "model": {
                                "model_kwargs": {
                                    "temperature": 1.0,
                                    "top_p": 0.95,
                                }
                            }
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "django__django-12143",
                            "pytest-dev__pytest-5262",
                            "django__django-14672",
                            "sympy__sympy-13551",
                            "sphinx-doc__sphinx-9281",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="moonshotai/Kimi-K3",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=93,
                # This vLLM server only exposes /v1/chat/completions; the legacy
                # text /v1/completions endpoint returns 404.
                use_chat_api=True,
                # K3 has always-on thinking, so the answer arrives in a separate
                # reasoning_content field that would otherwise be dropped.
                capture_reasoning=True,
                score=EvalTaskScore(
                    published_score=93.5,
                    published_score_ref="https://artificialanalysis.ai/evaluations/gpqa-diamond?models=kimi-k3",
                    gpu_reference_score=91.92,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4971#issuecomment-5395831460",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_length": 256 * 1024,
                    # Per-request HTTP timeout (lm-eval default 1800s). Long
                    # reasoning generations on the shared console can exceed
                    # 30min under load, so allow up to 2h before giving up.
                    "timeout": 7200,
                },
                gen_kwargs={
                    "max_gen_toks": 256 * 1024,
                    # https://huggingface.co/moonshotai/Kimi-K3/blob/main/tokenizer_config.json
                    "until": ["[EOS]"],
                    "do_sample": "true",
                    # Moonshot reports single-step benchmarks (GPQA Diamond,
                    # HLE, vision without tools) at temperature 1.0 / top_p 0.95.
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "stream": "true",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="terminal_bench_2_1",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    # Artificial Analysis runs Terminal-Bench with Terminus 2,
                    # which is the harness configured below. Moonshot's own
                    # 88.3 is measured with the Kimi Code harness and is not
                    # comparable to this run.
                    published_score=85.0,
                    published_score_ref="https://artificialanalysis.ai/evaluations/terminalbench-v2-1?models=kimi-k3",
                    gpu_reference_score=85.39,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4971#issuecomment-5411123386",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2-1",
                    agent="terminus-2",
                    n_concurrent_trials=93,
                    n_attempts=1,
                    n_tasks=89,
                    agent_timeout_sec=2 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 1024 * 1024,
                            "max_output_tokens": 256 * 1024,
                        },
                        "llm_kwargs": {
                            # Moonshot evaluates agentic tasks at top_p 1.0.
                            "top_p": 1.0,
                            "max_tokens": 256 * 1024,
                            "timeout": 60 * 60,
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/break-filter-js-from-html",
                            "terminal-bench/cobol-modernization",
                            "terminal-bench/compile-compcert",
                            "terminal-bench/feal-differential-cryptanalysis",
                            "terminal-bench/qemu-startup",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
            EvalTask(
                task_name="tau3_bench_banking",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=33.4,
                    published_score_ref="https://huggingface.co/moonshotai/Kimi-K3",
                    gpu_reference_score=27.84,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4971#issuecomment-5422026498",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                    tolerance=0.10,
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="sierra-research/tau3-bench",
                    agent="tau3_llm_agent",
                    agent_import_path="adapters.tau3-bench.tau3_llm_agent:Tau3LLMAgent",
                    task_names=["sierra-research/tau3-bench__tau3-banking_knowledge-*"],
                    # A single served instance is shared by the agent,
                    # the simulated user, and the Natural Language verifier.
                    n_concurrent_trials=46,  # 93/2 = 46.5 we round down to 46
                    n_attempts=1,
                    n_tasks=97,
                    override_cpus=4,
                    override_memory_mb=8 * 1024,
                    agent_timeout_sec=3600,
                    agent_kwargs={
                        "tau2_trial_index": 0,
                        "temperature": 1.0,
                        # The adapter's build_llm_args() sets only temperature,
                        # so top_p has to be pinned here to reach the agent.
                        #
                        # Must stay a JSON *string*: agent_kwargs are written
                        # verbatim into the harbor config file, and the adapter
                        # shlex.quotes this value onto the container command
                        # line, which fails with TypeError on a dict.
                        "llm_args_json": '{"top_p": 1.0}',
                        "max_steps": 200,
                        # Default is 120s; a single reasoning user-sim turn under
                        # load can exceed that and trip an MCP request timeout.
                        "tool_timeout_sec": 900,
                        "read_timeout_sec": 120,
                    },
                    # NOTE: values injected here are passed to the Harbor
                    # container verbatim. Unlike the task.toml env, the
                    # "${VAR:-default}" template syntax is NOT resolved on this
                    # path, so use literal values -- a templated model name
                    # reaches litellm unexpanded and fails with "LLM Provider
                    # NOT provided". OPENAI_BASE_URL / OPENAI_API_KEY are
                    # injected into environment.env by build_harbor_config after
                    # runtime authentication configures the endpoint.
                    environment_env={
                        "TAU2_USER_MODEL": "openai/moonshotai/Kimi-K3",
                    },
                    verifier_env={
                        "TAU2_NL_ASSERTIONS_MODEL": "openai/moonshotai/Kimi-K3",
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-001",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-022",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-050",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-075",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-100",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 3,
                },
            ),
            # Generate-then-answer LongBench v2 (chat API). Stock longbench2 is
            # multiple_choice/loglikelihood and cannot run on chat-only servers.
            # This is the long-context sweep for K3's 1M window: samples are
            # selected from 256K ISL up to the top of the context budget.
            EvalTask(
                task_name="longbench2_generate",
                max_concurrent=93,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                min_context_required=1048576,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=71.88,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4971#issuecomment-5395831460",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_length": 1048576,
                    "timeout": 7200,
                },
                gen_kwargs={
                    "max_gen_toks": 96 * 1024,
                    # https://huggingface.co/moonshotai/Kimi-K3/blob/main/tokenizer_config.json
                    "until": ["[EOS]"],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "stream": "true",
                },
                # Select samples by input sequence length (ISL). ISL is measured
                # by tokenizing each sample's context with `pretrained`; only
                # samples with minimum_isl <= ISL <= maximum_isl are kept.
                # ISL is measured on the raw context alone, so the ceiling also
                # has to absorb the chat template, question and instruction
                # wrapper on top of max_gen_toks (98304) before hitting the
                # 1048576 window.
                # Forwarded to the lm-eval fork loader via --metadata.
                custom_dataset_kwargs={
                    "minimum_isl": 256 * 1024,  # 256K
                    "maximum_isl": 900 * 1000,  # 900K (< 1048576 - 96K gen)
                    "pretrained": "moonshotai/Kimi-K3",
                    "tokenizer_num_proc": 32,  # pre-process up to 32 samples in parallel
                },
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Kimi-K3.1 (checkpoint Kimi-K3.1-Pro), served under its HF repo name by the
    # tt-d-gen Dynamo frontend. The tasks shared with Kimi-K3 keep its chat API,
    # reasoning capture, sampling and [EOS] stop (K3.1 keeps K3's tokenizer).
    # GPU references: 8xB300 vLLM, 1M context (#5714); only TB 4.1 and
    # DeepSWE have published scores.
    #
    # terminal_bench_2_1 carries the single-ring endpoint's
    # 25 users; the other tasks carry the 15 users of the disaggregated
    # (prefill -> decode) endpoint, whose prompt ceiling is 1018880 tokens.
    # TT_EVAL_CLIENT_CONCURRENCY and AGENTIC_MAX_CONCURRENT_TRIALS set the
    # concurrency of a given run.
    EvalConfig(
        hf_model_repo="moonshotai/Kimi-K3.1-Pro",
        tasks=[
            EvalTask(
                task_name="terminal_bench_2_1",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=87.5,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5714#issuecomment-7617947763",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2-1",
                    agent="terminus-2",
                    n_concurrent_trials=25,
                    n_attempts=1,
                    n_tasks=89,
                    agent_timeout_sec=2 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 1024 * 1024,
                            "max_output_tokens": 256 * 1024,
                        },
                        "llm_kwargs": {
                            # Moonshot evaluates agentic tasks at top_p 1.0.
                            "top_p": 1.0,
                            "max_tokens": 256 * 1024,
                            "timeout": 60 * 60,
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/break-filter-js-from-html",
                            "terminal-bench/cobol-modernization",
                            "terminal-bench/compile-compcert",
                            "terminal-bench/feal-differential-cryptanalysis",
                            "terminal-bench/qemu-startup",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
            # TB 4.1, DeepSWE and ChartQA Pro use the K3.1 model card's sampling
            # (temperature 1.0, top_p 0.95) and its default reasoning effort, max.
            # mini-swe-agent sends each assistant message back whole, so the
            # reasoning_content K3.1 needs in the history goes with it.
            EvalTask(
                # Same harness as Mistral Large 4's TB 4.1 (mini-swe-agent, 500 steps).
                # Artificial Analysis also runs the 66 tasks with mini-swe-agent
                # (pass@1, mean of 3 repeats per task).
                task_name="terminal_bench_4_1",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=68.2,
                    published_score_ref="https://artificialanalysis.ai/evaluations/terminalbench-4-1",
                    gpu_reference_score=65.08,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5714#issuecomment-7617939319",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench",
                    dataset_ref=TERMINAL_BENCH_4_1_DATASET_REF,
                    agent="mini-swe-agent",
                    n_concurrent_trials=15,
                    n_attempts=1,
                    n_tasks=len(TERMINAL_BENCH_4_1_TASKS),
                    task_names=list(TERMINAL_BENCH_4_1_TASKS),
                    agent_kwargs={
                        "version": MINI_SWE_AGENT_VERSION,
                        "max_tokens": 128 * 1024,
                        "config": {
                            "agent": {"step_limit": 500},
                            "model": {
                                "model_kwargs": {
                                    "temperature": 1.0,
                                    "top_p": 0.95,
                                }
                            },
                        },
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
            EvalTask(
                task_name="deepswe",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    # Model card, DeepSWE v1.1, run in Claude Code (this task runs
                    # mini-swe-agent, as the DeepSWE leaderboard does).
                    published_score=75.5,
                    published_score_ref="https://huggingface.co/moonshotai/Kimi-K3.1-Pro",
                    gpu_reference_score=79.82,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5714#issuecomment-7617944112",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=HarborEvalConfig(
                    # Checked out from datacurve-ai/deep-swe (see
                    # llm_module/agentic/deepswe.py); not a registry dataset.
                    dataset="datacurve/deep-swe",
                    agent="mini-swe-agent",
                    allow_agent_endpoint=True,
                    environment_env=dict(DEEPSWE_TEST_WORKER_ENV),
                    verifier_env=dict(DEEPSWE_TEST_WORKER_ENV),
                    n_concurrent_trials=15,
                    n_attempts=1,
                    n_tasks=None,
                    # None keeps each task's own 3h agent timeout.
                    agent_timeout_sec=None,
                    agent_kwargs={
                        "version": "2.3.0",
                        "max_tokens": 128 * 1024,
                        "config": {
                            "model": {
                                "model_kwargs": {
                                    "temperature": 1.0,
                                    "top_p": 0.95,
                                }
                            }
                        },
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 20,
                    EvalLimitMode.SMOKE_TEST: 1,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="chartqapro",
                include_path=_CHARTQAPRO_LMMS_EVAL_TASKS,
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                # One batch for the whole run (see the Qwen3.8-27B entry); lmms-eval
                # keeps up to 32 requests in flight whatever max_concurrent says.
                # On a device the eval command clamps the batch to its
                # max_concurrency (25 on SUPER_CLUSTER), the only bound there.
                batch_size=2048,
                max_concurrent=15,
                score=EvalTaskScore(
                    # Not on the K3.1 model card.
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=70.73,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5714#issuecomment-7617933038",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["relaxed_overall,none"],
                        "unit": "percent",
                    },
                ),
                # One attempt per question; lmms-eval's "timeout" model arg is
                # only the sleep between its retries, so the real HTTP timeout
                # (SDK default 600 s) is set here.
                model_kwargs={
                    "max_retries": 1,
                },
                request_timeout=3600,
                gen_kwargs={
                    "stream": "False",
                    "max_new_tokens": "4096",
                    "temperature": "1.0",
                },
                # Mistral Large 4 left replies without an answer at 32K.
                request_body={
                    "max_tokens": 256 * 1024,
                    "temperature": 1.0,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            _kimi_k31_tau3_task(
                "tau3_bench_banking",
                "sierra-research/tau3-bench__tau3-banking_knowledge-*",
                n_tasks=97,
                task_names_map={
                    EvalLimitMode.CI_NIGHTLY: [
                        "sierra-research/tau3-bench__tau3-banking_knowledge-task-001",
                        "sierra-research/tau3-bench__tau3-banking_knowledge-task-022",
                        "sierra-research/tau3-bench__tau3-banking_knowledge-task-050",
                        "sierra-research/tau3-bench__tau3-banking_knowledge-task-075",
                        "sierra-research/tau3-bench__tau3-banking_knowledge-task-100",
                    ],
                },
            ),
            _kimi_k31_tau3_task(
                "tau3_bench_airline",
                "sierra-research/tau3-bench__tau3-airline-*",
                n_tasks=50,
            ),
            # Short-prompt generation evals.
            EvalTask(
                # aime25 from lm_eval_tasks/kimi_k31: the fork's task with a grader that
                # also accepts a boxed equation ("\\boxed{21+49=70}" for 70).
                task_name="aime25",
                include_path=_KIMI_K31_LM_EVAL_TASKS,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=15,
                use_chat_api=True,
                capture_reasoning=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs=_kimi_k31_model_kwargs(),
                gen_kwargs=_kimi_k31_gen_kwargs(1000000),
                limit_samples_map={EvalLimitMode.SMOKE_TEST: 0.1},
            ),
            EvalTask(
                # r1_aime24 from lm_eval_tasks/kimi_k31: the fork's task with a grader that
                # also accepts a boxed equation.
                task_name="r1_aime24",
                include_path=_KIMI_K31_LM_EVAL_TASKS,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=15,
                use_chat_api=True,
                capture_reasoning=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs=_kimi_k31_model_kwargs(),
                gen_kwargs=_kimi_k31_gen_kwargs(1000000),
                limit_samples_map={EvalLimitMode.SMOKE_TEST: 0.1},
            ),
            EvalTask(
                task_name="ifeval",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=15,
                use_chat_api=True,
                capture_reasoning=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                            "inst_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs=_kimi_k31_model_kwargs(),
                gen_kwargs=_kimi_k31_gen_kwargs(1000000),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.5,
                    EvalLimitMode.SMOKE_TEST: 0.05,
                },
            ),
            EvalTask(
                # GPQA-Diamond, zero-shot CoT, the fork's task as GLM-5.3 runs it: the
                # score is the last "(X)" in the answer (flexible-extract).
                task_name="gpqa_diamond_cot_zeroshot",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=15,
                use_chat_api=True,
                capture_reasoning=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,flexible-extract"],
                        "unit": "percent",
                    },
                ),
                model_kwargs=_kimi_k31_model_kwargs(),
                gen_kwargs=_kimi_k31_gen_kwargs(1000000),
                limit_samples_map={EvalLimitMode.SMOKE_TEST: 0.01},
            ),
            EvalTask(
                # r1_math500 from lm_eval_tasks/kimi_k31: the fork's task with a grader that
                # also accepts a boxed equation.
                task_name="r1_math500",
                include_path=_KIMI_K31_LM_EVAL_TASKS,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=15,
                use_chat_api=True,
                capture_reasoning=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs=_kimi_k31_model_kwargs(),
                gen_kwargs=_kimi_k31_gen_kwargs(1000000),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.02,
                },
            ),
            EvalTask(
                task_name="mmlu_pro",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=15,
                use_chat_api=True,
                capture_reasoning=True,
                num_fewshot=5,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,custom-extract"],
                        "unit": "percent",
                    },
                ),
                model_kwargs=_kimi_k31_model_kwargs(),
                gen_kwargs=_kimi_k31_gen_kwargs(1000000),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # Long-context evals.
            EvalTask(
                task_name="ruler",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=15,
                use_chat_api=True,
                capture_reasoning=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "4096,none",
                            "8192,none",
                            "16384,none",
                            "32768,none",
                            "65536,none",
                            "131072,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs=_kimi_k31_model_kwargs(),
                gen_kwargs=_kimi_k31_gen_kwargs(900000),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: None,
                    EvalLimitMode.SMOKE_TEST: None,
                },
                custom_dataset_kwargs={
                    "max_seq_lengths": [4096, 8192, 16384, 32768, 65536, 131072],
                    "pretrained": "moonshotai/Kimi-K3.1-Pro",
                    "num_samples_per_length": 50,
                    "limit_factor": 0.1,
                },
            ),
            EvalTask(
                task_name="longbench_single_e",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                min_context_required=16384,
                max_concurrent=15,
                use_chat_api=True,
                capture_reasoning=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["score,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs=_kimi_k31_model_kwargs(),
                gen_kwargs=_kimi_k31_gen_kwargs(900000),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.05,
                },
            ),
            EvalTask(
                task_name="longbench_multi_e",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                min_context_required=16384,
                max_concurrent=15,
                use_chat_api=True,
                capture_reasoning=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["score,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs=_kimi_k31_model_kwargs(),
                gen_kwargs=_kimi_k31_gen_kwargs(900000),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.05,
                },
            ),
            EvalTask(
                task_name="longbench_summarization_e",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                min_context_required=16384,
                max_concurrent=15,
                use_chat_api=True,
                capture_reasoning=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["score,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs=_kimi_k31_model_kwargs(),
                gen_kwargs=_kimi_k31_gen_kwargs(900000),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.05,
                },
            ),
            EvalTask(
                task_name="longbench_fewshot_e",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                min_context_required=16384,
                max_concurrent=15,
                use_chat_api=True,
                capture_reasoning=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["score,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs=_kimi_k31_model_kwargs(),
                gen_kwargs=_kimi_k31_gen_kwargs(900000),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.05,
                },
            ),
            EvalTask(
                task_name="longbench_code_e",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                min_context_required=16384,
                max_concurrent=15,
                use_chat_api=True,
                capture_reasoning=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["score,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs=_kimi_k31_model_kwargs(),
                gen_kwargs=_kimi_k31_gen_kwargs(900000),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.05,
                },
            ),
            EvalTask(
                task_name="longbench_synthetic_e",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                min_context_required=16384,
                max_concurrent=15,
                use_chat_api=True,
                capture_reasoning=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["score,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs=_kimi_k31_model_kwargs(),
                gen_kwargs=_kimi_k31_gen_kwargs(900000),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.05,
                },
            ),
            # Generate-then-answer LongBench v2 (chat API). Stock longbench2 is
            # multiple_choice/loglikelihood and cannot run on chat-only servers.
            # This is the long-context sweep for K3.1's 1M window: samples are
            # selected from 256K ISL up to the top of the context budget.
            EvalTask(
                task_name="longbench2_generate",
                max_concurrent=15,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                min_context_required=1048576,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs=_kimi_k31_model_kwargs(),
                # max_gen_toks: 1048576 minus the longest prompt (~900K) and its template
                gen_kwargs=_kimi_k31_gen_kwargs(140000, stream="true"),
                # Select samples by input sequence length (ISL). ISL is measured
                # by tokenizing each sample's context with `pretrained`; only
                # samples with minimum_isl <= ISL <= maximum_isl are kept.
                # ISL is measured on the raw context alone, so the ceiling also
                # has to absorb the chat template, question and instruction
                # wrapper on top of max_gen_toks (140000) before hitting the
                # 1048576 window.
                # Forwarded to the lm-eval fork loader via --metadata.
                custom_dataset_kwargs={
                    "minimum_isl": 256 * 1024,  # 256K
                    "maximum_isl": 900 * 1000,  # 900K
                    "pretrained": "moonshotai/Kimi-K3.1-Pro",
                    "tokenizer_num_proc": 32,  # pre-process up to 32 samples in parallel
                },
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                # HMMT February 2026 (MathArena), avg@4: 33 problems x 4 samples.
                # The seed is not sent to the server, so the 4 samples differ.
                # From lm_eval_tasks/kimi_k31: the K2-Horizon task with a grader that
                # also accepts a boxed equation.
                task_name="k2_hmmt_feb_2026_avg4",
                include_path=_KIMI_K31_LM_EVAL_TASKS,
                max_concurrent=15,
                propagate_seed_to_gen_kwargs=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                model_kwargs=_kimi_k31_model_kwargs(timeout=14400),
                # max_gen_toks: prompts are under 1K tokens
                gen_kwargs=_kimi_k31_gen_kwargs(1000000),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 33,
                    EvalLimitMode.SMOKE_TEST: 2,
                },
            ),
            EvalTask(
                # OpenAI GraphWalks, prompts up to 126,996 tokens. Scored by
                # lm-eval's F1 over answer nodes.
                task_name="graphwalks_128k",
                max_concurrent=15,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={"result_keys": ["f1,none"], "unit": "percent"},
                ),
                model_kwargs=_kimi_k31_model_kwargs(timeout=14400),
                gen_kwargs=_kimi_k31_gen_kwargs(900000),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                # OpenAI GraphWalks 256K-1M, prompts up to 1,014,023 tokens (under
                # the 1018880 prompt ceiling); max_gen_toks is what the 1048576
                # context leaves after the longest prompt and its template.
                task_name="graphwalks_1M",
                max_concurrent=15,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={"result_keys": ["f1,none"], "unit": "percent"},
                ),
                model_kwargs=_kimi_k31_model_kwargs(timeout=14400),
                gen_kwargs=_kimi_k31_gen_kwargs(34000),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.25,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="MiniMaxAI/MiniMax-M2.7",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=64,
                # The remote Tenstorrent console only exposes /v1/chat/completions
                # (text /v1/completions returns 404), so use the chat API.
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=87.4,
                    published_score_ref="https://artificialanalysis.ai/models?models=minimax-m2-7",
                    gpu_reference_score=85.35,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4324#issuecomment-4809200160",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_length": 200 * 1024,
                    # Per-request HTTP timeout (lm-eval default 1800s). Long
                    # reasoning generations on the shared console can exceed
                    # 30min under load, so allow up to 2h before giving up.
                    "timeout": 7200,
                },
                gen_kwargs={
                    "max_gen_toks": 200 * 1024,
                    "until": ["[e~["],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "stream": "true",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.999,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="terminal_bench_2_1",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=51.1,
                    published_score_ref="https://huggingface.co/MiniMaxAI/MiniMax-M3",
                    gpu_reference_score=52.8,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4324#issuecomment-4815788892",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2-1",
                    agent="terminus-2",
                    n_concurrent_trials=8,
                    n_attempts=1,
                    n_tasks=89,
                    agent_timeout_sec=2 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 200 * 1024,
                            "max_output_tokens": 64 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 64 * 1024,
                            "timeout": 60 * 60,
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/break-filter-js-from-html",
                            "terminal-bench/cobol-modernization",
                            "terminal-bench/compile-compcert",
                            "terminal-bench/feal-differential-cryptanalysis",
                            "terminal-bench/qemu-startup",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
            EvalTask(
                task_name="tau3_bench_banking",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=8.9,
                    published_score_ref="https://artificialanalysis.ai/models?models=minimax-m2-7",
                    gpu_reference_score=11.3,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4324#issuecomment-4815788892",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                    tolerance=0.10,
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="sierra-research/tau3-bench",
                    agent="tau3_llm_agent",
                    agent_import_path="adapters.tau3-bench.tau3_llm_agent:Tau3LLMAgent",
                    task_names=["sierra-research/tau3-bench__tau3-banking_knowledge-*"],
                    # A single served instance is shared by the agent,
                    # the simulated user, and the Natural Language verifier.
                    n_concurrent_trials=4,
                    n_attempts=1,
                    n_tasks=97,
                    override_cpus=4,
                    override_memory_mb=8 * 1024,
                    agent_timeout_sec=3600,
                    agent_kwargs={
                        "tau2_trial_index": 0,
                        "temperature": 1.0,
                        "max_steps": 200,
                        # Default is 120s; a single reasoning user-sim turn under
                        # load can exceed that and trip an MCP request timeout.
                        "tool_timeout_sec": 900,
                        "read_timeout_sec": 120,
                    },
                    # NOTE: values injected here are passed to the Harbor
                    # container verbatim. Unlike the task.toml env, the
                    # "${VAR:-default}" template syntax is NOT resolved on this
                    # path, so use literal values -- a templated model name
                    # reaches litellm unexpanded and fails with "LLM Provider
                    # NOT provided". OPENAI_BASE_URL / OPENAI_API_KEY are
                    # injected into environment.env by build_harbor_config after
                    # runtime authentication configures the endpoint.
                    environment_env={
                        "TAU2_USER_MODEL": "openai/MiniMaxAI/MiniMax-M2.7",
                    },
                    verifier_env={
                        "TAU2_NL_ASSERTIONS_MODEL": "openai/MiniMaxAI/MiniMax-M2.7",
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-031",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-032",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-052",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-002",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 3,
                },
            ),
            EvalTask(
                task_name="swe_bench_verified",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=79.9,
                    published_score_ref="https://huggingface.co/MiniMaxAI/MiniMax-M3",
                    gpu_reference_score=62.4,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4324#issuecomment-4830558090",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=HarborEvalConfig(
                    dataset="swebench-verified",
                    agent="mini-swe-agent",
                    n_concurrent_trials=8,
                    n_attempts=1,
                    n_tasks=None,
                    agent_timeout_sec=2 * 60 * 60,
                    agent_kwargs={
                        "version": MINI_SWE_AGENT_VERSION,
                        "max_tokens": 64 * 1024,
                        "config": {
                            "model": {
                                "model_kwargs": {
                                    "temperature": 1.0,
                                    "top_p": 0.95,
                                }
                            }
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "django__django-12143",
                            "pytest-dev__pytest-5262",
                            "django__django-14672",
                            "sympy__sympy-13551",
                            "sphinx-doc__sphinx-9281",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="MiniMaxAI/MiniMax-M3",
        tasks=[
            # NOTE: we had issues with outputs parsing on GPU with M3!!
            EvalTask(
                task_name="r1_gpqa_diamond",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=62,
                # The remote Tenstorrent console only exposes /v1/chat/completions
                # (text /v1/completions returns 404), so use the chat API.
                use_chat_api=True,
                capture_reasoning=True,
                score=EvalTaskScore(
                    published_score=92.9,
                    published_score_ref="https://artificialanalysis.ai/models?models=minimax-m3",
                    gpu_reference_score=93.9,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4376#issuecomment-4901015676",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_length": 200 * 1024,
                    # Per-request HTTP timeout (lm-eval default 1800s). Long
                    # reasoning generations on the shared console can exceed
                    # 30min under load, so allow up to 2h before giving up.
                    "timeout": 7200,
                },
                gen_kwargs={
                    "max_gen_toks": 200 * 1024,
                    # https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/special_tokens_map.json
                    "until": "[e~[",
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "stream": "true",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="longbench2_generate",
                max_concurrent=62,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=61.9,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4376#issuecomment-5991635102",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_length": 1024 * 1024,
                    "timeout": 7200,
                },
                gen_kwargs={
                    "max_gen_toks": 64 * 1024,
                    # https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/special_tokens_map.json
                    "until": ["[e~["],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "stream": "true",
                },
                custom_dataset_kwargs={
                    "minimum_isl": 256 * 1024,  # 256K
                    "maximum_isl": 900 * 1000,  # 900K (+64K gen + template < 1M)
                    "pretrained": "MiniMaxAI/MiniMax-M3",
                    "tokenizer_num_proc": 32,
                },
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="terminal_bench_2_1",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=66.0,
                    published_score_ref="https://huggingface.co/MiniMaxAI/MiniMax-M3",
                    gpu_reference_score=61.8,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4376#issuecomment-4901015676",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2-1",
                    agent="terminus-2",
                    n_concurrent_trials=8,
                    n_attempts=1,
                    n_tasks=89,
                    agent_timeout_sec=2 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 500 * 1024,
                            "max_output_tokens": 64 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 64 * 1024,
                            "timeout": 60 * 60,
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/break-filter-js-from-html",
                            "terminal-bench/cobol-modernization",
                            "terminal-bench/compile-compcert",
                            "terminal-bench/feal-differential-cryptanalysis",
                            "terminal-bench/qemu-startup",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
            EvalTask(
                task_name="tau3_bench_banking",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=13,
                    published_score_ref="https://artificialanalysis.ai/models?models=minimax-m3",
                    gpu_reference_score=16.5,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4376#issuecomment-4922484555",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                    tolerance=0.10,
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="sierra-research/tau3-bench",
                    agent="tau3_llm_agent",
                    agent_import_path="adapters.tau3-bench.tau3_llm_agent:Tau3LLMAgent",
                    task_names=["sierra-research/tau3-bench__tau3-banking_knowledge-*"],
                    # A single served instance is shared by the agent,
                    # the simulated user, and the Natural Language verifier.
                    n_concurrent_trials=4,
                    n_attempts=1,
                    n_tasks=97,
                    override_cpus=4,
                    override_memory_mb=8 * 1024,
                    agent_timeout_sec=3600,
                    agent_kwargs={
                        "tau2_trial_index": 0,
                        "temperature": 1.0,
                        # The adapter's build_llm_args() sets only temperature,
                        # so without this the agent samples at the server
                        # default top_p=1.0. MiniMax recommends temperature 1.0
                        # / top_p 0.95, as every other M3 task sends.
                        # Must stay a JSON *string* (see the Kimi tau3 entry).
                        "llm_args_json": '{"top_p": 0.95}',
                        "max_steps": 200,
                        # Default is 120s; a single reasoning user-sim turn under
                        # load can exceed that and trip an MCP request timeout.
                        "tool_timeout_sec": 900,
                        "read_timeout_sec": 120,
                    },
                    environment_env={
                        "TAU2_USER_MODEL": "openai/MiniMaxAI/MiniMax-M3",
                    },
                    verifier_env={
                        "TAU2_NL_ASSERTIONS_MODEL": "openai/MiniMaxAI/MiniMax-M3",
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-031",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-032",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-052",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-002",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 3,
                },
            ),
            EvalTask(
                task_name="swe_bench_verified",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=80.5,
                    published_score_ref="https://huggingface.co/MiniMaxAI/MiniMax-M3",
                    gpu_reference_score=77.2,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4376#issuecomment-5991635102",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=HarborEvalConfig(
                    dataset="swebench-verified",
                    agent="mini-swe-agent",
                    n_concurrent_trials=8,
                    n_attempts=1,
                    n_tasks=None,
                    agent_timeout_sec=2 * 60 * 60,
                    agent_kwargs={
                        "version": MINI_SWE_AGENT_VERSION,
                        "max_tokens": 64 * 1024,
                        "config": {
                            "model": {
                                "model_kwargs": {
                                    "temperature": 1.0,
                                    "top_p": 0.95,
                                }
                            }
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "django__django-12143",
                            "pytest-dev__pytest-5262",
                            "django__django-14672",
                            "sympy__sympy-13551",
                            "sphinx-doc__sphinx-9281",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
        ],
    ),
    # MiMo-V2.6-Flash-MOPD: the RL checkpoint plus a short MOPD stage that
    # curbs repeated tool calls in agent loops. Xiaomi publishes benchmark
    # scores only for the RL checkpoint, so published scores cite that card.
    # Card recommends temperature 1.0 / top_p 0.95; thinking is on by default
    # (the chat template only disables it on enable_thinking=false).
    # GPU references: tenstorrent/tt-inference-server#5416. Concurrency 16 (8
    # for tau3) and one attempt per task.
    EvalConfig(
        hf_model_repo="XiaomiMiMo/MiMo-V2.6-Flash-MOPD",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=16,
                use_chat_api=True,
                # Thinking is on, so the answer can arrive in reasoning_content.
                capture_reasoning=True,
                score=EvalTaskScore(
                    # Neither model card nor the technical report reports GPQA
                    # Diamond; the GPU reference is the only anchor.
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=85.35,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5416#issuecomment-6211836375",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_length": 1024 * 1024,
                    # A request may stream max_gen_toks (400K): ~1.5 h at the
                    # Blackhole Galaxy's 13.5 ms/token sampled decode, ~3.3 h
                    # at 30 ms/token. At 7200 s three CI streams were cut short
                    # and lm_eval failed the task.
                    "timeout": 4 * 60 * 60,
                },
                gen_kwargs={
                    "max_gen_toks": 400 * 1024,
                    # https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/blob/main/chat_template.jinja
                    "until": ["<|im_end|>"],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "stream": "true",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # Generate-then-answer LongBench v2 (chat API). Stock longbench2 is
            # multiple_choice/loglikelihood and cannot run on chat-only servers.
            # Long-context sweep for MiMo's 1M window (max_position_embeddings).
            EvalTask(
                task_name="longbench2_generate",
                max_concurrent=16,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=66.15,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5416#issuecomment-6211836375",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_length": 1048576,
                    # A request's time includes its queue on the server: a
                    # Blackhole Galaxy lane holds ~1.27M tokens of KV, so of 16
                    # concurrent 256K-900K prompts each lane prefills a few in
                    # turn (~45 min for a 900K prompt) before decoding up to 64K
                    # tokens. At 7200 s three CI requests were cut short.
                    "timeout": 4 * 60 * 60,
                },
                gen_kwargs={
                    "max_gen_toks": 64 * 1024,
                    # https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/blob/main/chat_template.jinja
                    "until": ["<|im_end|>"],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "stream": "true",
                },
                # ISL is measured on the raw context alone, so the ceiling also
                # has to absorb the chat template, question and instruction
                # wrapper on top of max_gen_toks (65536) before hitting the
                # 1048576 window.
                custom_dataset_kwargs={
                    "minimum_isl": 256 * 1024,  # 256K
                    "maximum_isl": 900 * 1000,  # 900K (< 1048576 - 64K gen)
                    "pretrained": "XiaomiMiMo/MiMo-V2.6-Flash-MOPD",
                    "tokenizer_num_proc": 32,
                },
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="terminal_bench_2_1",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=87.6,
                    published_score_ref="https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL",
                    gpu_reference_score=84.64,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5416#issuecomment-6266196347",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2-1",
                    agent="terminus-2",
                    n_concurrent_trials=16,
                    n_attempts=1,
                    n_tasks=89,
                    agent_timeout_sec=2 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 896 * 1024,
                            "max_output_tokens": 128 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 128 * 1024,
                            "timeout": 60 * 60,
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/break-filter-js-from-html",
                            "terminal-bench/cobol-modernization",
                            "terminal-bench/compile-compcert",
                            "terminal-bench/feal-differential-cryptanalysis",
                            "terminal-bench/qemu-startup",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
            EvalTask(
                task_name="tau3_bench_banking",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    # Not on either model card; the GPU reference is the only
                    # anchor until a published score is confirmed.
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=48.11,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5416#issuecomment-6266198959",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                    tolerance=0.10,
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="sierra-research/tau3-bench",
                    agent="tau3_llm_agent",
                    agent_import_path="adapters.tau3-bench.tau3_llm_agent:Tau3LLMAgent",
                    task_names=["sierra-research/tau3-bench__tau3-banking_knowledge-*"],
                    # A single served instance is shared by the agent,
                    # the simulated user, and the Natural Language verifier.
                    n_concurrent_trials=8,
                    n_attempts=1,
                    n_tasks=97,
                    override_cpus=4,
                    override_memory_mb=8 * 1024,
                    agent_timeout_sec=3600,
                    agent_kwargs={
                        "tau2_trial_index": 0,
                        "temperature": 1.0,
                        # The adapter's build_llm_args() sets only temperature.
                        # Must stay a JSON *string*: the adapter shlex.quotes it
                        # onto the container command line.
                        "llm_args_json": '{"top_p": 0.95}',
                        "max_steps": 200,
                        # Default is 120s; a single reasoning user-sim turn under
                        # load can exceed that and trip an MCP request timeout.
                        "tool_timeout_sec": 900,
                        "read_timeout_sec": 120,
                    },
                    environment_env={
                        "TAU2_USER_MODEL": "openai/XiaomiMiMo/MiMo-V2.6-Flash-MOPD",
                    },
                    # Every trial's environment builds FROM it; on the Galaxy
                    # runner the four CI trials' concurrent pulls all failed.
                    prepull_images=["python:3.12-slim"],
                    verifier_env={
                        "TAU2_NL_ASSERTIONS_MODEL": "openai/XiaomiMiMo/MiMo-V2.6-Flash-MOPD",
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-031",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-032",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-052",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-002",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 3,
                },
            ),
            EvalTask(
                task_name="deepswe",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=67.9,
                    published_score_ref="https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL",
                    # MOPD weights, 3 attempts per task, with the DeepSWE harness env fixes.
                    gpu_reference_score=65.49,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5416#issuecomment-6317472058",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=HarborEvalConfig(
                    # Checked out from datacurve-ai/deep-swe at v1.1 (see
                    # llm_module/agentic/deepswe.py); not a registry dataset.
                    dataset="datacurve/deep-swe",
                    # The DeepSWE leaderboard runs every model with mini-swe-agent.
                    agent="mini-swe-agent",
                    # Tasks block agent egress; let the agent reach the server.
                    allow_agent_endpoint=True,
                    # Agent-side test runs and the grader both run jest/vitest.
                    environment_env=dict(DEEPSWE_TEST_WORKER_ENV),
                    verifier_env=dict(DEEPSWE_TEST_WORKER_ENV),
                    n_concurrent_trials=16,
                    n_attempts=1,
                    n_tasks=None,
                    # None keeps each task's own 3h agent timeout.
                    agent_timeout_sec=None,
                    agent_kwargs={
                        # The leaderboard's published job (2026-06-06) ran an
                        # unpinned mini-swe-agent, i.e. 2.3.0 at that date.
                        "version": "2.3.0",
                        "max_tokens": 128 * 1024,
                        "config": {
                            "model": {
                                "model_kwargs": {
                                    "temperature": 1.0,
                                    "top_p": 0.95,
                                }
                            }
                        },
                    },
                    task_names_map={
                        # One task per language family: Go, Python,
                        # TypeScript, Rust.
                        EvalLimitMode.CI_NIGHTLY: [
                            "abs-module-cache-flags",
                            "httpx-streaming-json-iteration",
                            "ts-pattern-match-each",
                            "wasmi-trap-coredumps",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 1,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen3.6-27B",
        tasks=[
            EvalTask(
                task_name="terminal_bench_2",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=59.3,
                    published_score_ref="https://huggingface.co/Qwen/Qwen3.6-27B",
                    gpu_reference_score=53.9,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/3359#issuecomment-4450842511",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2",
                    agent="terminus-2",
                    n_concurrent_trials=5,
                    n_attempts=1,
                    n_tasks=89,
                    # The model card runs Terminal-Bench 2.0 with 32 CPUs / 48 GB RAM.
                    # QB2 runners have 16 CPUs and Docker refuses a container asking for more.
                    override_cpus=16,
                    override_memory_mb=48 * 1024,
                    agent_timeout_sec=3 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 256 * 1024,
                            "max_output_tokens": 80 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 80 * 1024,
                            "timeout": 60 * 60,
                            "extra_body": {
                                "top_k": 20,
                            },
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/break-filter-js-from-html",
                            "terminal-bench/cobol-modernization",
                            "terminal-bench/compile-compcert",
                            "terminal-bench/feal-differential-cryptanalysis",
                            "terminal-bench/qemu-startup",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
            # TODO: swe_bench_verified disabled due to timeouts from model limitations,
            # re-enable once prefix cache or equivalent is enabled.
            # timeout: https://github.com/tenstorrent/tt-shield/actions/runs/29363864010/job/87190489361#step:11:5880
            # ticket to re-enable: https://github.com/tenstorrent/tt-inference-server/issues/4675
            # EvalTask(
            #     task_name="swe_bench_verified",
            #     workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
            #     score=EvalTaskScore(
            #         published_score=77.2,
            #         published_score_ref="https://huggingface.co/Qwen/Qwen3.6-27B",
            #         gpu_reference_score=62.0,
            #         gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/3359#issuecomment-4427941401",
            #         score_func=score_task_single_key,
            #         score_func_kwargs={
            #             "result_keys": ["accuracy"],
            #             "unit": "percent",
            #         },
            #     ),
            #     agentic_eval_config=HarborEvalConfig(
            #         dataset="swebench-verified",
            #         agent="mini-swe-agent",
            #         n_concurrent_trials=5,
            #         n_attempts=1,
            #         n_tasks=None,
            #         agent_timeout_sec=2 * 60 * 60,
            #         agent_kwargs={
            #             "version": MINI_SWE_AGENT_VERSION,
            #             # max output tokens is not specifed in Qwen docs btw
            #             "max_tokens": 32 * 1024,
            #             "config": {
            #                 "model": {
            #                     "model_kwargs": {
            #                         "temperature": 1.0,
            #                         "top_p": 0.95,
            #                         "extra_body": {"top_k": 20},
            #                     }
            #                 }
            #             },
            #         },
            #         task_names_map={
            #             EvalLimitMode.CI_NIGHTLY: [
            #                 "django__django-11299",
            #                 "astropy__astropy-14096",
            #                 "matplotlib__matplotlib-25332",
            #                 "sympy__sympy-13551",
            #                 "scikit-learn__scikit-learn-14629",
            #             ],
            #         },
            #     ),
            #     limit_samples_map={
            #         EvalLimitMode.SMOKE_TEST: 5,
            #     },
            # ),
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2; task family and harness as Qwen/Qwen3.6-27B. Published score from
    # this checkpoint's model card (revision 995ad96e), Coding Agent table, Terminal-Bench 2.0 column Qwen3.6-35BA3B;
    # the card's footnote states the same harness (Harbor/Terminus-2, 3 h timeout, temp 1.0, top_p 0.95, top_k 20,
    # max_tokens 80K, 256K ctx). GPU reference TBD. swe_bench_verified (card: 73.4) stays disabled as on Qwen3.6-27B
    # (https://github.com/tenstorrent/tt-inference-server/issues/4675).
    EvalConfig(
        hf_model_repo="Qwen/Qwen3.6-35B-A3B",
        tasks=[
            EvalTask(
                task_name="terminal_bench_2",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=51.5,
                    published_score_ref="https://huggingface.co/Qwen/Qwen3.6-35B-A3B (Coding Agent table, Terminal-Bench 2.0)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2",
                    agent="terminus-2",
                    n_concurrent_trials=5,
                    n_attempts=1,
                    n_tasks=89,
                    # The model card runs Terminal-Bench 2.0 with 32 CPUs / 48 GB RAM.
                    # QB2 runners have 16 CPUs and Docker refuses a container asking for more.
                    override_cpus=16,
                    override_memory_mb=48 * 1024,
                    agent_timeout_sec=3 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 256 * 1024,
                            "max_output_tokens": 80 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 80 * 1024,
                            "timeout": 60 * 60,
                            "extra_body": {
                                "top_k": 20,
                            },
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/break-filter-js-from-html",
                            "terminal-bench/cobol-modernization",
                            "terminal-bench/compile-compcert",
                            "terminal-bench/feal-differential-cryptanalysis",
                            "terminal-bench/qemu-startup",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="arcee-ai/AFM-4.5B",
        tasks=[
            EvalTask(
                task_name="ifeval",
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                            "inst_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="google/gemma-3-4b-it",
        tasks=[
            EvalTask(
                task_name="ifeval",
                score=EvalTaskScore(
                    published_score=90.2,
                    published_score_ref="https://storage.googleapis.com/deepmind-media/gemma/Gemma3Report.pdf",
                    gpu_reference_score=79.5,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/521#issuecomment-3249524785",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                            "inst_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.5,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="mbpp_instruct",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=46.0,
                    published_score_ref="https://storage.googleapis.com/deepmind-media/gemma/Gemma3Report.pdf",
                    gpu_reference_score=58.4,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/521#issuecomment-3533832922",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "pass_at_1,extract_code",
                        ],
                        "unit": "percent",
                    },
                ),
                apply_chat_template=True,
                gen_kwargs={
                    "max_gen_toks": "256",
                    "do_sample": "false",
                    "stream": "false",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.5,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="chartqa",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=63.6,
                    published_score_ref="https://storage.googleapis.com/deepmind-media/gemma/Gemma3Report.pdf",
                    gpu_reference_score=40.0,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/521#issuecomment-3249524785",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "relaxed_overall,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="ruler",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=61.4,  # 61.4% on 32k tokens
                    published_score_ref="https://arxiv.org/html/2503.19786v1",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "4096,none",
                            "8192,none",
                            "16384,none",
                            "32768,none",
                            "65536,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    # "max_length": 131072,  # Support long context as recommended for RULER
                    "max_length": 65536,  # Support long context as recommended for RULER
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 256,  # Reasonable limit for RULER responses
                    "do_sample": "false",  # Deterministic for evaluation
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: None,
                    EvalLimitMode.SMOKE_TEST: None,  # No global limit - we apply per-length limiting
                },
                custom_dataset_kwargs={
                    # "max_seq_lengths": [4096, 8192, 16384, 32768, 65536, 131072],
                    "max_seq_lengths": [4096, 8192, 16384, 32768, 65536],
                    "pretrained": "google/gemma-3-4b-it",  # Provide model name for RULER tokenizer
                    "num_samples_per_length": 50,  # Number of samples per sequence length per sub-task in full evaluation mode
                    "limit_factor": 0.1,  # Smoke/CI test multiplier: reduces to 5 samples per sequence length
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="google/gemma-3-27b-it",
        tasks=[
            EvalTask(
                task_name="ifeval",
                score=EvalTaskScore(
                    published_score=90.4,
                    published_score_ref="https://storage.googleapis.com/deepmind-media/gemma/Gemma3Report.pdf",
                    gpu_reference_score=83.3,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/607#issuecomment-3250668712",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                            "inst_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.5,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="mbpp_instruct",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=65.6,
                    published_score_ref="https://storage.googleapis.com/deepmind-media/gemma/Gemma3Report.pdf",
                    gpu_reference_score=69.2,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/607#issuecomment-3524037012",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "pass_at_1,extract_code",
                        ],
                        "unit": "percent",
                    },
                ),
                apply_chat_template=True,
                gen_kwargs={
                    "max_gen_toks": "256",
                    "do_sample": "false",
                    "stream": "false",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.5,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="chartqa",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=76.3,
                    published_score_ref="https://storage.googleapis.com/deepmind-media/gemma/Gemma3Report.pdf",
                    gpu_reference_score=47.6,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/607#issuecomment-3250668712",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "relaxed_overall,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="ruler",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=91.1,  # 91.1% on 32k tokens
                    published_score_ref="https://arxiv.org/html/2503.19786v1",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "4096,none",
                            "8192,none",
                            "16384,none",
                            "32768,none",
                            "65536,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    # "max_length": 131072,  # Support long context as recommended for RULER
                    "max_length": 65536,  # Support long context as recommended for RULER
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 256,  # Reasonable limit for RULER responses
                    "do_sample": "false",  # Deterministic for evaluation
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: None,
                    EvalLimitMode.SMOKE_TEST: None,  # No global limit - we apply per-length limiting
                },
                custom_dataset_kwargs={
                    # "max_seq_lengths": [4096, 8192, 16384, 32768, 65536, 131072],
                    "max_seq_lengths": [4096, 8192, 16384, 32768, 65536],
                    "pretrained": "google/gemma-3-27b-it",  # Provide model name for RULER tokenizer
                    "num_samples_per_length": 50,  # Number of samples per sequence length per sub-task in full evaluation mode
                    "limit_factor": 0.1,  # Smoke/CI test multiplier: reduces to 5 samples per sequence length
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-VL-32B-Instruct",
        tasks=[
            EvalTask(
                eval_class="openai_compatible",
                task_name="chartqa",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=88.5,
                    published_score_ref="https://arxiv.org/pdf/2511.21631",
                    gpu_reference_score=77.12,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/235#issuecomment-2902002942",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "relaxed_overall,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="docvqa_val",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=96.9,
                    published_score_ref="https://arxiv.org/pdf/2511.21631",
                    gpu_reference_score=81.4,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/235#issuecomment-2902002942",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "anls,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.001,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="mmmu_val",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=76.0,
                    published_score_ref="https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct#model-performance",
                    gpu_reference_score=59.56,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/235#issuecomment-2902002942",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "mmmu_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 32,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                    "max_new_tokens": "512",
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-VL-3B-Instruct",
        tasks=[
            EvalTask(
                eval_class="openai_compatible",
                task_name="chartqa",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=84.0,
                    published_score_ref="https://arxiv.org/pdf/2502.13923",
                    gpu_reference_score=83.6,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/392#issuecomment-3422979962",
                    # lmms-eval's --limit takes the first N docs and ChartQA's test split lists its 1250
                    # human-authored items before the 1250 augmented ones, so the ci-nightly 20% subset is
                    # human-split only; compare it with the GPU run's relaxed_human_split, not the overall score.
                    # Validated on the full 2500-sample set on Wormhole (2026-10-13): relaxed_overall 83.0 vs 83.6 on
                    # the H100, human split 71.76 vs 72.56, augmented split 94.24 vs 94.64.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=72.56,
                            ref="relaxed_human_split of the same H100 run, https://github.com/tenstorrent/tt-inference-server/issues/392#issuecomment-3422979962",
                            tolerance=0.05,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "relaxed_overall,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 32,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="docvqa_val",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=93.9,
                    published_score_ref="https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct#image-benchmark",
                    gpu_reference_score=92.5,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/392#issuecomment-3429715261",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "anls,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 32,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.001,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="mmmu_val",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=53.1,
                    published_score_ref="https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct#image-benchmark",
                    gpu_reference_score=46.4,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/392#issuecomment-3422979962",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "mmmu_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 32,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                    "max_new_tokens": "512",
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-VL-7B-Instruct",
        tasks=[
            EvalTask(
                eval_class="openai_compatible",
                task_name="chartqa",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=87.3,
                    published_score_ref="https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct#image-benchmark",
                    gpu_reference_score=84.0,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/391#issuecomment-3423157480",
                    # lmms-eval's --limit takes the first N docs and ChartQA's test split lists its 1250
                    # human-authored items before the 1250 augmented ones, so the ci-nightly 20% subset is
                    # human-split only; compare it with the GPU run's relaxed_human_split, not the overall score.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=73.84,
                            ref="relaxed_human_split of the same H100 run, https://github.com/tenstorrent/tt-inference-server/issues/391#issuecomment-3423157480",
                            tolerance=0.05,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "relaxed_overall,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 32,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="docvqa_val",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=95.7,
                    published_score_ref="https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct#image-benchmark",
                    gpu_reference_score=94.97,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/391#issuecomment-3429870349",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "anls,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 32,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="mmmu_val",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=58.6,
                    published_score_ref="https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct#image-benchmark",
                    gpu_reference_score=50.78,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/391#issuecomment-3423157480",
                    # T3K release runs land at 48.2-48.9 (434-440 of 900), and the
                    # 0.05 floor is 48.24 (435/900): one question of margin, so a
                    # single flipped answer blocks the release (tt-shield run
                    # 40366385918 failed at 48.22). 0.10 puts the floor at 45.7,
                    # about 3 binomial SEs (1.67 pts at n=900) under the reference,
                    # still far above the 25-30% chance level of MMMU.
                    tolerance=0.10,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "mmmu_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 32,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                    "max_new_tokens": "512",
                },
            ),
        ],
    ),
    # olmOCR: fine-tune of Qwen2.5-VL-7B for document OCR
    # olmOCR-bench overall score: 82.3 (https://huggingface.co/allenai/olmOCR-2-7B-1025)
    # GPU reference scores from lmms-eval v0.4.0 with qwen2_5_vl model on CUDA (bfloat16).
    EvalConfig(
        hf_model_repo="allenai/olmOCR-2-7B-1025",
        tasks=[
            EvalTask(
                eval_class="openai_compatible",
                task_name="chartqa",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=83.0,
                    published_score_ref="gpu reference: lmms-eval v0.4.0 qwen2_5_vl bfloat16",
                    gpu_reference_score=83.0,
                    gpu_reference_score_ref="gpu reference: lmms-eval v0.4.0 qwen2_5_vl bfloat16",
                    # The ci-nightly 20% subset of ChartQA is human-split only (see the Qwen2.5-VL-7B entry);
                    # the base model's H100 relaxed_human_split stands in as the subset reference.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=73.84,
                            ref="relaxed_human_split of the Qwen2.5-VL-7B H100 run, https://github.com/tenstorrent/tt-inference-server/issues/391#issuecomment-3423157480",
                            tolerance=0.05,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["relaxed_overall,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 32,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|im_end|>",
                },
                gen_kwargs={
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="docvqa_val",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=93.9,
                    published_score_ref="gpu reference: lmms-eval v0.4.0 qwen2_5_vl bfloat16",
                    gpu_reference_score=93.9,
                    gpu_reference_score_ref="gpu reference: lmms-eval v0.4.0 qwen2_5_vl bfloat16",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["anls,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 32,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|im_end|>",
                },
                gen_kwargs={
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="textvqa_val",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=82.05,
                    published_score_ref="gpu reference: lmms-eval v0.4.0 qwen2_5_vl bfloat16",
                    gpu_reference_score=82.05,
                    gpu_reference_score_ref="gpu reference: lmms-eval v0.4.0 qwen2_5_vl bfloat16",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 32,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|im_end|>",
                },
                gen_kwargs={
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="infovqa_val",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=78.64,
                    published_score_ref="gpu reference: lmms-eval v0.4.0 qwen2_5_vl bfloat16",
                    gpu_reference_score=78.64,
                    gpu_reference_score_ref="gpu reference: lmms-eval v0.4.0 qwen2_5_vl bfloat16",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["anls,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 32,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|im_end|>",
                },
                gen_kwargs={
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-VL-32B-Instruct",
        tasks=[
            EvalTask(
                eval_class="openai_compatible",
                task_name="chartqa",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=83.29,
                    published_score_ref="https://arxiv.org/html/2509.07966v1",
                    gpu_reference_score=66.04,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/839#issuecomment-3423691284",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "relaxed_overall,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 32,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="docvqa_val",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=94.8,
                    published_score_ref="https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct#image-benchmark",
                    gpu_reference_score=92.71,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/839#issuecomment-3451730277",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "anls,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 32,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.001,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="mmmu_val",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=70,
                    published_score_ref="https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct#image-benchmark",
                    gpu_reference_score=58.22,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/839#issuecomment-3423691284",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "mmmu_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 32,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                    "max_new_tokens": "512",
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-VL-72B-Instruct",
        tasks=[
            EvalTask(
                eval_class="openai_compatible",
                task_name="chartqa",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=89.6,
                    published_score_ref="https://huggingface.co/Qwen/Qwen2.5-VL-72B-Instruct#image-benchmark",
                    gpu_reference_score=77.12,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/235#issuecomment-2902002942",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "relaxed_overall,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 32,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="docvqa_val",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=96.4,
                    published_score_ref="https://huggingface.co/Qwen/Qwen2.5-VL-72B-Instruct#image-benchmark",
                    gpu_reference_score=81.4,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/235#issuecomment-2902002942",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "anls,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 32,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.001,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="mmmu_val",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=70.2,
                    published_score_ref="https://huggingface.co/Qwen/Qwen2.5-VL-72B-Instruct#image-benchmark",
                    gpu_reference_score=59.56,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/235#issuecomment-2902002942",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "mmmu_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 32,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                    "max_new_tokens": "512",
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-8B",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=62.0,
                    published_score_ref="https://arxiv.org/pdf/2505.09388",
                    gpu_reference_score=64.14,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/384#issuecomment-3129960933",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    # Whole-request budget (the pinned harness has no idle timer). Measured
                    # Quetzal Qwen3-8B on P300X2: TPOT 46-51 ms at concurrency 32 (Shield
                    # benchmarks run 37159656412), so a full 32768-token answer needs ~1660 s;
                    # without this the default cut 101/198 prompts (run 37073280081).
                    "timeout": "3600",
                },
                # gen_kwargs chosen according to https://huggingface.co/Qwen/Qwen3-8B#best-practices
                # max_gen_toks restored 12288 -> 32768: fits the P150 max_model_len
                # 40960 (was 16384 when clamped); the clamp truncated reasoning.
                gen_kwargs={
                    "stream": "true",
                    "max_gen_toks": 32768,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 0.6,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="mmlu_pro",
                gpu_reference_requested="published 56.73 is the Qwen3-8B-Base checkpoint's MMLU-Pro, not this chat model's",
                num_fewshot=5,
                score=EvalTaskScore(
                    published_score=56.73,
                    published_score_ref="https://arxiv.org/pdf/2505.09388",
                    gpu_reference_score=66.07,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/384#issuecomment-3176953494",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    "timeout": "3600",
                },
                # gen_kwargs chosen according to https://huggingface.co/Qwen/Qwen3-8B#best-practices
                # max_gen_toks restored 12288 -> 32768: fits the P150 max_model_len
                # 40960 (was 16384 when clamped). Tracked in #4000.
                gen_kwargs={
                    "stream": "true",
                    "max_gen_toks": 32768,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 0.6,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; tasks copied from Qwen/Qwen3-8B; targets TBD until a GPU reference is measured.
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-14B",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=64.0,
                    published_score_ref="https://arxiv.org/abs/2505.09388 (Qwen3 Technical Report, Table 15: Qwen3-14B (Thinking), GPQA-Diamond)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                # max_length clamped 65536 -> 40960 (Qwen3-14B max context).
                model_kwargs={
                    "max_length": 40960,
                    # Whole-request budget (the pinned harness has no idle timer). Measured
                    # Quetzal Qwen3-8B on P300X2: TPOT 46-51 ms at concurrency 32 (Shield
                    # benchmarks run 37159656412), so a full 32768-token answer needs ~1660 s;
                    # without this the default cut 101/198 prompts (run 37073280081).
                    "timeout": "3600",
                },
                # gen_kwargs as on Qwen3-8B (https://huggingface.co/Qwen/Qwen3-14B#best-practices).
                gen_kwargs={
                    "stream": "true",
                    "max_gen_toks": 32768,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 0.6,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                # NA: the Qwen3 Technical Report's MMLU-Pro (5-shot, CoT) is measured on the separate Qwen3-14B-Base
                # checkpoint without a chat template; this row serves the post-trained checkpoint with its chat template
                # applied, and the post-trained tables do not report MMLU-Pro. Different model and prompts, so no
                # comparable published number.
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=74.47,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6181816096",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                # max_length clamped 65536 -> 40960 (Qwen3-14B max context).
                model_kwargs={
                    "max_length": 40960,
                    "timeout": "3600",
                },
                # gen_kwargs as on Qwen3-8B (https://huggingface.co/Qwen/Qwen3-14B#best-practices).
                gen_kwargs={
                    "stream": "true",
                    "max_gen_toks": 32768,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 0.6,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-4B",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=55.9,
                    published_score_ref="https://arxiv.org/abs/2505.09388 (Qwen3 Technical Report, Table 17: Qwen3-4B (Thinking), GPQA-Diamond)",
                    gpu_reference_score=58.08,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6143292304",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    # Whole-request budget (the pinned harness has no idle timer). Measured
                    # Quetzal Qwen3-8B on P300X2: TPOT 46-51 ms at concurrency 32 (Shield
                    # benchmarks run 37159656412), so a full 32768-token answer needs ~1660 s;
                    # without this the default cut 101/198 prompts (run 37073280081).
                    "timeout": "3600",
                },
                # max_gen_toks restored 12288 -> 32768 (see Qwen3-8B gpqa above).
                gen_kwargs={
                    "stream": "true",
                    "max_gen_toks": 32768,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 0.6,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                # NA: the Qwen3 Technical Report's MMLU-Pro (5-shot, CoT) is measured on the separate Qwen3-4B-Base
                # checkpoint without a chat template; this row serves the post-trained checkpoint with its chat template
                # applied, and the post-trained tables do not report MMLU-Pro. Different model and prompts, so no
                # comparable published number.
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=66.64,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6143292304",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    "timeout": "3600",
                },
                # max_gen_toks restored 12288 -> 32768 (see Qwen3-8B above). #4000.
                gen_kwargs={
                    "stream": "true",
                    "max_gen_toks": 32768,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 0.6,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; tasks copied from Qwen/Qwen3-4B; targets TBD until a GPU reference is measured.
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-1.7B",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=40.1,
                    published_score_ref="https://arxiv.org/abs/2505.09388 (Qwen3 Technical Report, Table 19: Qwen3-1.7B (Thinking), GPQA-Diamond)",
                    gpu_reference_score=41.92,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6143292304",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 40960,
                    # Whole-request budget (the pinned harness has no idle timer). Measured
                    # Quetzal Qwen3-8B on P300X2: TPOT 46-51 ms at concurrency 32 (Shield
                    # benchmarks run 37159656412), so a full 32768-token answer needs ~1660 s;
                    # without this the default cut 101/198 prompts (run 37073280081).
                    "timeout": "3600",
                },
                gen_kwargs={
                    "stream": "true",
                    "max_gen_toks": 32768,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 0.6,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                # NA: the Qwen3 Technical Report's MMLU-Pro (5-shot, CoT) is measured on the separate Qwen3-1.7B-Base
                # checkpoint without a chat template; this row serves the post-trained checkpoint with its chat template
                # applied, and the post-trained tables do not report MMLU-Pro. Different model and prompts, so no
                # comparable published number.
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=53.72,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6143292304",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 40960,
                    "timeout": "3600",
                },
                gen_kwargs={
                    "stream": "true",
                    "max_gen_toks": 32768,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 0.6,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; tasks copied from Qwen/Qwen3-4B; targets TBD until a GPU reference is measured.
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-0.6B",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=27.9,
                    published_score_ref="https://arxiv.org/abs/2505.09388 (Qwen3 Technical Report, Table 19: Qwen3-0.6B (Thinking), GPQA-Diamond)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 40960,
                    # Whole-request budget (the pinned harness has no idle timer). Measured
                    # Quetzal Qwen3-8B on P300X2: TPOT 46-51 ms at concurrency 32 (Shield
                    # benchmarks run 37159656412), so a full 32768-token answer needs ~1660 s;
                    # without this the default cut 101/198 prompts (run 37073280081).
                    "timeout": "3600",
                },
                gen_kwargs={
                    "stream": "true",
                    "max_gen_toks": 32768,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 0.6,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                # NA: the Qwen3 Technical Report's MMLU-Pro (5-shot, CoT) is measured on the separate Qwen3-0.6B-Base
                # checkpoint without a chat template; this row serves the post-trained checkpoint with its chat template
                # applied, and the post-trained tables do not report MMLU-Pro. Different model and prompts, so no
                # comparable published number.
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 40960,
                    "timeout": "3600",
                },
                gen_kwargs={
                    "stream": "true",
                    "max_gen_toks": 32768,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 0.6,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-32B",
        tasks=[
            EvalTask(
                task_name="r1_aime24",
                score=EvalTaskScore(
                    published_score=81.40,
                    published_score_ref="https://qwenlm.github.io/blog/qwen3/",
                    gpu_reference_score=80.00,  # Estimate - needs to be validated
                    gpu_reference_score_ref=None,
                    # CI subset (--ci-mode -> ci-nightly limit 0.5 = 15 of 30
                    # docs). The full set scores 76.67% and PASSES against the
                    # 80.00 full-set reference (0.958 >= 0.95); the subset
                    # scores 73.33% and fails it, because these 15 docs are
                    # harder than average. A 15-doc subset also only moves in
                    # 6.67-point steps, so the 76% threshold falls between
                    # 11/15 (73.3%) and 12/15 (80%) -- no achievable score sits
                    # on it. Compare against the subset measurement instead.
                    # The eval is seeded (gen_kwargs seed=42) and repeat runs
                    # returned exactly 73.33%, so this is a stable property of
                    # the subset, not noise.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=73.33,
                            ref=(
                                "ci-nightly r1_aime24 (15 of 30 docs), "
                                "TT Galaxy Qwen3-32B, 2026-08-17"
                            ),
                            tolerance=0.05,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    "timeout": "3600",
                },
                # gen_kwargs chosen according to https://huggingface.co/Qwen/Qwen3-32B#best-practices
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 32768,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 0.6,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.5,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="r1_math500",
                score=EvalTaskScore(
                    published_score=96.1,
                    published_score_ref="https://artificialanalysis.ai/models/comparisons/qwen3-32b-instruct-reasoning-vs-qwen3-4b-instruct",
                    gpu_reference_score=96.10,  # Estimate - needs to be validated
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    "timeout": "3600",
                },
                # gen_kwargs chosen according to https://huggingface.co/Qwen/Qwen3-32B#best-practices
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 32768,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 0.6,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=66.80,
                    published_score_ref="https://artificialanalysis.ai/models/comparisons/qwen3-32b-instruct-reasoning-vs-qwen3-4b-instruct",
                    gpu_reference_score=66.80,  # Estimate - needs to be validated
                    gpu_reference_score_ref=None,
                    # Widened from the 0.05 default because this check is not
                    # apples-to-apples: a ~40-question stochastic subset score is
                    # being graded against a FULL-DATASET published number.
                    #
                    # 1. Subset vs full dataset. CI_NIGHTLY takes 0.2 of GPQA
                    #    Diamond (198 questions), so the measured score comes from
                    #    ~40 items while gpu_reference_score is the published score
                    #    over all 198 -- and that reference is an unvalidated copy
                    #    of published_score ("Estimate - needs to be validated",
                    #    ref "TBD"), never measured on this harness at all.
                    # 2. At n=40 each question is worth 2.5 points, so the score can
                    #    only land on multiples of 2.5 and one question decides a
                    #    PASS. The 2026-08-25 Galaxy run scored 62.5% (25/40) and
                    #    failed at ratio 0.9356; 26/40 = 65.0% would have passed at
                    #    0.973. One question, nothing else, blocked the release.
                    # 3. Decoding is stochastic (do_sample/temperature 0.6/top_p
                    #    0.95 below, per Qwen's published best practices), so runs
                    #    are not reproducible even on identical hardware and weights.
                    #
                    # Sizing: binomial standard error at n=40, p~0.65 is
                    # sqrt(.65*.35/40) = 7.5 points, i.e. 0.113 of the 66.8 ref.
                    # 0.15 puts the floor 1.34 SE below the reference, at 56.8%,
                    # which needs 23/40. Read in questions rather than percent,
                    # since at n=40 each one is worth 2.5 points:
                    #   0.20 -> floor 53.4% -> 22/40 (3 questions of margin)
                    #   0.15 -> floor 56.8% -> 23/40 (2 questions of margin)
                    #   0.10 -> floor 60.1% -> 25/40 (0 questions of margin)
                    # 0.10 was rejected: it fails 24/40 = 60.0% by 0.12 points, so
                    # the run that motivated this (25/40) would pass with no margin
                    # at all and a single unlucky question re-blocks the release --
                    # roughly one run in five at this SE, which is the problem this
                    # is meant to remove.
                    #
                    # The floor still sits at 56.8%, well over double the 25% chance
                    # level of 4-way multiple choice, so a genuinely broken model
                    # (which lands near chance) fails loudly. This buys tolerance
                    # for sampling noise, not for regressions.
                    #
                    # PROPER FIX: measure a CI_NIGHTLY ModeReferenceScore on this
                    # subset and harness, exactly as r1_aime24 above does, then put
                    # tolerance back to 0.05. A subset reference is compared with a
                    # sample-count-aware check (see ModeReferenceScore) instead of a
                    # raw ratio, which is the mechanism that makes small subsets
                    # gradeable. aime24 does this and scores ratio 1.0000; gpqa is
                    # the only Qwen3-32B task still graded against a full-set guess.
                    tolerance=0.15,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                max_concurrent=16,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                },
                # gen_kwargs chosen according to https://huggingface.co/Qwen/Qwen3-32B#best-practices
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 32768,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 0.6,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="mistralai/Mistral-7B-Instruct-v0.3",
        tasks=[
            EvalTask(
                task_name="ifeval",
                score=EvalTaskScore(
                    published_score=54.65,
                    published_score_ref="https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard#/?search=mistralai%2FMistral-7B-Instruct-v0.3&official=true",
                    gpu_reference_score=48.24,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/248#issuecomment-2922880818",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                            "inst_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                # mmlu_pro's few-shot examples put the worked answer inside the user turn, so the harness's default
                # multiturn layout (on under --apply_chat_template) sends system + six consecutive user messages,
                # which Mistral's chat template rejects ("conversation roles must alternate"). Single-turn renders
                # all five examples into one user message. Set before the #5353 GPU reference was measured.
                fewshot_as_multiturn=False,
                score=EvalTaskScore(
                    published_score=23.06,
                    published_score_ref="https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard#/?search=mistralai%2FMistral-7B-Instruct-v0.3&official=true",
                    # Re-measured single-turn on the pinned harness (vLLM 0.13.0 bf16, A100, 12,032 samples). The
                    # previous 29.12 (#248) predates the harness auto-enabling multiturn few-shot, under which this
                    # task now errors on Mistral's template (see fewshot_as_multiturn above).
                    gpu_reference_score=32.83,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6072510890",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; tasks copied from mistralai/Mistral-7B-Instruct-v0.3; targets TBD until a GPU reference is measured.
    EvalConfig(
        hf_model_repo="ALLaM-AI/ALLaM-7B-Instruct-preview",
        tasks=[
            EvalTask(
                task_name="ifeval",
                apply_chat_template=False,
                # The card's IFEval (prompt strict) 38.08 is results.ifeval.prompt_level_strict_acc,none in the model
                # repo's evaluations/en/Allam-7b-instruct-preview/ifeval_0_shot.json: lm-eval 'ifeval' (version 4.0, as
                # pinned here), 0-shot, run with chat_template=null and system_instruction=null. Score the same
                # untemplated prompt.
                score=EvalTaskScore(
                    published_score=38.08,
                    published_score_ref="https://huggingface.co/humain-ai/ALLaM-7B-Instruct-preview/blob/main/evaluations/en/Allam-7b-instruct-preview/ifeval_0_shot.json (results.ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                            "inst_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="mmlu_pro",
                # ALLaM's chat template enforces strict user/assistant alternation and rejects
                # lm-eval's few-shot chat rendering ("Conversation roles must alternate",
                # Shield run 37310746376); score the plain few-shot prompt instead.
                apply_chat_template=False,
                num_fewshot=5,
                # The card's MMLU Pro 5 Shot 30.4 is results.mmlu_pro.exact_match,custom-extract in the model repo's
                # evaluations/en/Allam-7b-instruct-preview/mmlu_pro_5_shot.json: lm-eval generative mmlu_pro (CoT, regex
                # letter extraction), 5-shot, chat_template=null, matching this task. Harness drift: that run used
                # mmlu_pro group version 2.0 (stop 'Q:', 256 generated tokens); the pinned 3.0 stops at 'Question:' and
                # allows 2048.
                score=EvalTaskScore(
                    published_score=30.4,
                    published_score_ref="https://huggingface.co/humain-ai/ALLaM-7B-Instruct-preview/blob/main/evaluations/en/Allam-7b-instruct-preview/mmlu_pro_5_shot.json (results.mmlu_pro.exact_match,custom-extract)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="mistralai/Mistral-Small-3.1-24B-Instruct-2503",
        tasks=[
            EvalTask(
                task_name="gpqa_diamond_cot_zeroshot",
                num_fewshot=0,
                use_chat_api=True,
                max_concurrent=8,
                gen_kwargs={
                    "max_gen_toks": "1024",
                    "do_sample": "false",
                    "stream": "false",
                },
                score=EvalTaskScore(
                    published_score=45.96,
                    published_score_ref="https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503#instruction-evals",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,flexible-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="humaneval_instruct",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                allow_code_execution=True,
                score=EvalTaskScore(
                    published_score=88.41,
                    published_score_ref="https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "pass@1,create_test",
                        ],
                        "unit": "percent",
                    },
                ),
                # lm-eval's humaneval_instruct ends the chat with an assistant
                # gen_prefix ("```python\n<prompt>") to be continued. vLLM's
                # mistral tokenizer (tokenizer_mode auto -> mistral) refuses
                # add_generation_prompt=True after a final assistant message, so
                # every request was a 400 and pass@1 graded 0 (Shield run
                # 38216483981: 164/164 __INFERENCE_ERROR__, 0.089 s/task). Ask
                # the server to continue the final message instead, which is
                # what the prefix means.
                request_body={
                    "add_generation_prompt": False,
                    "continue_final_message": True,
                },
                apply_chat_template=True,
                max_concurrent=8,
                gen_kwargs={
                    "max_gen_toks": "512",
                    "do_sample": "false",
                    "stream": "false",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.5,
                    EvalLimitMode.SMOKE_TEST: 0.05,
                },
            ),
        ],
    ),
    # =========================================================================
    # Mistral-Small-4 - GPQA-Diamond for the Blaze d-gen P/D deployment on
    # exabox (tt-orchestration charts/ttop-pmix-disaggregated-dgen/values/
    # values.mistral-small-4.yaml), resolved through the SUPER_CLUSTER spec in
    # workflows/model_specs/dev/llm.yaml and run against the dynamo frontend
    # with --server-url.
    #
    # The task below is copied verbatim from the GPU reference eval config of
    # #4909 (d8b35d72 on tt-rfp-m0, never merged into main); its aime25 and
    # terminal_bench_2_1 tasks are left out. The GPU reference (77.27) was
    # measured with reasoning_effort=high, temperature=0.7, top_p=0.95.
    #   - Reasoning is opt-in PER REQUEST via reasoning_effort; ONLY "none" and
    #     "high" are accepted (any other value raises in the chat template).
    #   - The task allows 64K output tokens and max_length 262144, so it needs
    #     the 256K decode context; the P/D values serve 8192 tokens per request
    #     today. For a shorter-context run, add a SUPER_CLUSTER entry in
    #     device_overrides (gen_kwargs / model_kwargs / score) rather than
    #     editing the task, so the GPU reference stays attached to its settings.
    # =========================================================================
    EvalConfig(
        hf_model_repo="mistralai/Mistral-Small-4-119B-2603",
        tasks=[
            EvalTask(
                # R1-style zero-shot reasoning GPQA Diamond (same task DeepSeek
                # used): the model reasons then emits a final answer; the task's
                # extractor scores exact_match,none.
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=71.2,
                    published_score_ref="https://huggingface.co/mistralai/Mistral-Small-4-119B-2603",
                    # Full 198-sample r1_gpqa_diamond, single run, GPU
                    # bring-your-own vLLM (Mistral-Small-4-119B-2603,
                    # --max-model-len 262144) with reasoning_effort=high,
                    # temperature=0.7, top_p=0.95. 153/198 = 77.27% (exceeds
                    # the published 71.2).
                    gpu_reference_score=77.27,
                    gpu_reference_score_ref="run.py --workflow evals r1_gpqa_diamond full (153/198), GPU Mistral-Small-4-119B-2603 bring-your-own vLLM w/ reasoning_effort=high, 2026-08-10",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                # Chat endpoint so reasoning_effort reaches the server (which
                # applies the mistral chat template + reasoning parser).
                use_chat_api=True,
                model_kwargs={
                    "max_length": 262144,
                },
                # reasoning_effort=high enables Mistral's reasoning mode.
                # Magistral-style sampling: temperature=0.7, top_p=0.95.
                # stream=false is REQUIRED: lm-eval's local-chat-completions
                # streaming parser raises KeyError 'message' on every response.
                gen_kwargs={
                    "stream": "false",
                    "reasoning_effort": "high",
                    "max_gen_toks": 64 * 1024,
                    # Never empty: the Dynamo frontend rejects `stop: []` with 400
                    # "Stop sequences array cannot be empty" (vLLM accepted it).
                    # Same value as the GLM-5.3 d-gen config; generation still
                    # ends at the model's EOS.
                    "until": ["<|endoftext|>"],
                    "do_sample": "true",
                    "temperature": 0.7,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # =========================================================================
    # MiMo-V2.6-Flash-RL - GPQA-Diamond for the Blaze d-gen P/D deployment on
    # exabox (tt-orchestration charts/ttop-pmix-disaggregated-dgen/values/
    # values.mimo-v2.6-flash-rl.yaml, agentic-models main 7e407152), resolved
    # through the SUPER_CLUSTER spec in workflows/model_specs/dev/llm.yaml and
    # run against the dynamo frontend with --server-url. Same task settings as
    # the Mistral-Small-4 d-gen config above, with MiMo's own sampling.
    #   - Thinking is on by default: MiMo's chat template only skips it when a
    #     request sets enable_thinking=false, and the dgen-worker's qwen3
    #     reasoning parser moves the <think> block out of the final message.
    #   - Sampling is the model card's recommendation (temperature=1.0,
    #     top_p=0.95, also in generation_config.json).
    #   - No reference score: the MiMo-V2.6 model card publishes no
    #     GPQA-Diamond result and there is no GPU reference run yet, so the
    #     score is informational.
    #   - The deployment serves one request at a time, so a full 198-question
    #     run is sequential.
    # =========================================================================
    EvalConfig(
        hf_model_repo="XiaomiMiMo/MiMo-V2.6-Flash-RL",
        tasks=[
            EvalTask(
                # R1-style zero-shot reasoning GPQA Diamond: the model reasons
                # then emits a final answer; the task's extractor scores
                # exact_match,none.
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref="MiMo-V2.6 model card (Evaluation Results) lists no GPQA-Diamond score",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="no GPU reference run yet",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                # Chat endpoint so the server applies MiMo's chat template and
                # reasoning parser.
                use_chat_api=True,
                model_kwargs={
                    "max_length": 1044480,
                },
                # stream=false is REQUIRED: lm-eval's local-chat-completions
                # streaming parser raises KeyError 'message' on every response.
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 64 * 1024,
                    # Never empty: the Dynamo frontend rejects `stop: []` with 400
                    # "Stop sequences array cannot be empty". MiMo's end-of-turn
                    # token; generation still ends at the model's EOS.
                    "until": ["<|im_end|>"],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/QwQ-32B",
        tasks=[
            EvalTask(
                task_name="r1_aime24",
                score=EvalTaskScore(
                    published_score=80.00,
                    published_score_ref="https://qwenlm.github.io/blog/qwq-32b/",
                    gpu_reference_score=80.00,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/141",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    "timeout": str(QWQ_R1_REQUEST_TIMEOUT_S),
                },
                gen_kwargs={
                    "stream": "false",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.5,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="r1_math500",
                score=EvalTaskScore(
                    published_score=96.05,
                    published_score_ref="https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard#/?search=QwQ-32B&official=true",
                    gpu_reference_score=96.00,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/141",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    "timeout": str(QWQ_R1_REQUEST_TIMEOUT_S),
                },
                gen_kwargs={
                    "stream": "false",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=67.17,
                    published_score_ref="https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard#/?search=QwQ-32B&official=true",
                    gpu_reference_score=63.63,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/141",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    "timeout": str(QWQ_R1_REQUEST_TIMEOUT_S),
                },
                gen_kwargs={
                    "stream": "false",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
        tasks=[
            EvalTask(
                task_name="r1_aime24",
                score=EvalTaskScore(
                    published_score=70.00,
                    published_score_ref="https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
                    gpu_reference_score=70.00,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/112",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                },
                gen_kwargs={"stream": "false", "max_gen_toks": "32768"},
                seed=42,
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=65.20,
                    published_score_ref="https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
                    gpu_reference_score=55.05,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/112",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                },
                gen_kwargs={"stream": "false", "max_gen_toks": "32768"},
                seed=42,
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="deepseek-ai/DeepSeek-R1-0528",
        tasks=[
            EvalTask(
                task_name="r1_aime24",
                score=EvalTaskScore(
                    published_score=91.40,
                    published_score_ref="https://huggingface.co/deepseek-ai/DeepSeek-R1-0528#deepseek-r1-0528-1",
                    gpu_reference_score=83.33,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/357#issuecomment-3048350923",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 32768,
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 28 * 1024,  # Allow up to 4K prompt tokens
                },
                seed=42,
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=81.00,
                    published_score_ref="https://huggingface.co/deepseek-ai/DeepSeek-R1-0528#deepseek-r1-0528-1",
                    gpu_reference_score=81.31,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/357#issuecomment-3048350923",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 32768,
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 28 * 1024,  # Allow up to 4K prompt tokens
                },
                seed=42,
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-72B-Instruct",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                score=EvalTaskScore(
                    published_score=84.1,
                    published_score_ref="https://arxiv.org/abs/2412.15115",
                    gpu_reference_score=82.99,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/143#issuecomment-2770711161",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="gpqa_diamond_generative_n_shot",
                num_fewshot=5,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=42.93,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/143#issuecomment-2770711161",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,flexible-extract",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=34.79,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/143#issuecomment-2770711161",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-7B-Instruct",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                score=EvalTaskScore(
                    published_score=71.2,
                    published_score_ref="https://arxiv.org/abs/2412.15115",
                    gpu_reference_score=69.13,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/125#issuecomment-2762236580",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=46.58,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6111782935",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="gpqa_diamond_generative_n_shot",
                num_fewshot=5,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=33.8,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/125#issuecomment-2762236580",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,flexible-extract",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=57.30,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6111782935",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; tasks copied from Qwen/Qwen2.5-7B-Instruct; targets TBD until a GPU reference is measured.
    # Quetzal (impl=quetzal) row on P300X2; tasks copied from Qwen/Qwen2.5-7B-Instruct; targets TBD until a GPU reference is measured.
    # All tasks NA: no Open LLM Leaderboard v2 entry exists for this checkpoint, and neither the model card nor the
    # DeepSeekMath paper (arXiv 2402.03300) reports IFEval, MATH Lvl 5, GPQA-Diamond or MMLU-Pro.
    EvalConfig(
        hf_model_repo="deepseek-ai/deepseek-math-7b-instruct",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="gpqa_diamond_generative_n_shot",
                num_fewshot=5,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,flexible-extract",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-14B-Instruct-1M",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                score=EvalTaskScore(
                    published_score=84.3,
                    published_score_ref="https://arxiv.org/abs/2501.15383 (Qwen2.5-1M Technical Report, Table 6: short-context benchmarks, IFEval strict prompt-level accuracy)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot, chat template applied. published_score is the unweighted mean
                # of the 7 subtask exact_match values in the cited JSON, matching score_multilevel_keys_mean; the
                # leaderboard's displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (53.02).
                score=EvalTaskScore(
                    published_score=50.72,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-14B-Instruct-1M/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="gpqa_diamond_generative_n_shot",
                num_fewshot=5,
                # NA: the report's GPQA (39.9) does not state the subset or prompt setting, and the leaderboard's
                # GPQA is 0-shot loglikelihood multiple-choice; neither matches 5-shot generative GPQA-Diamond.
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=35.86,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6149563613",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,flexible-extract",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                # The report does not state the MMLU-Pro prompt setting; TTIS mmlu_pro is 5-shot generative CoT.
                # (Open LLM Leaderboard v2 leaderboard_mmlu_pro loglikelihood acc for reference: 48.50.)
                score=EvalTaskScore(
                    published_score=63.3,
                    published_score_ref="https://arxiv.org/abs/2501.15383 (Qwen2.5-1M Technical Report, Table 6: Qwen2.5-14B-1M, MMLU-Pro)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-7B-Instruct-1M",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                score=EvalTaskScore(
                    published_score=73.0,
                    published_score_ref="https://arxiv.org/abs/2501.15383 (Qwen2.5-1M Technical Report, Table 6: short-context benchmarks, IFEval strict prompt-level accuracy)",
                    gpu_reference_score=72.64,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6112289522",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=38.75,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6112289522",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="gpqa_diamond_generative_n_shot",
                num_fewshot=5,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=30.81,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6112289522",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,flexible-extract",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=55.46,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6112289522",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="meta-llama/Llama-3.3-70B-Instruct",
        tasks=[
            EvalTask(
                task_name="meta_ifeval",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                apply_chat_template=False,
                score=EvalTaskScore(
                    gpu_reference_score=91.35,
                    gpu_reference_score_ref="https://docs.google.com/spreadsheets/d/1kFIUj9Bp5WJ0lW3QPwQRRWDyLRieedKrFZqfxWBfeNw/edit?gid=0#gid=0&range=J86",
                    published_score=92.1,
                    published_score_ref="https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct#instruction-tuned-models",
                    score_func=score_task_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                            "inst_level_strict_acc,none",
                            "prompt_level_loose_acc,none",
                            "inst_level_loose_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="meta_gpqa_cot",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                apply_chat_template=False,
                score=EvalTaskScore(
                    gpu_reference_score=60.04,
                    gpu_reference_score_ref="https://docs.google.com/spreadsheets/d/1kFIUj9Bp5WJ0lW3QPwQRRWDyLRieedKrFZqfxWBfeNw/edit?gid=0#gid=0&range=J87",
                    published_score=50.5,
                    published_score_ref="https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct#instruction-tuned-models",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,strict-match",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="meta-llama/Llama-3.2-11B-Vision-Instruct",
        tasks=[
            EvalTask(
                eval_class="openai_compatible",
                task_name="chartqa",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                max_concurrent=16,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=83.4,
                    published_score_ref="https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct#instruction-tuned-models",
                    gpu_reference_score=81.4,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/131#issuecomment-2769531835",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "relaxed_overall,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 16,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="docvqa_val",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                max_concurrent=16,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=88.4,
                    published_score_ref="https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct#instruction-tuned-models",
                    gpu_reference_score=81.4,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/131#issuecomment-2769531835",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "anls,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 16,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="mmmu_val",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                max_concurrent=16,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=50.7,
                    published_score_ref="https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct#instruction-tuned-models",
                    gpu_reference_score=43.11,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/131#issuecomment-2769531835",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "mmmu_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 16,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                    "max_new_tokens": "512",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="meta-llama/Llama-3.2-90B-Vision-Instruct",
        tasks=[
            EvalTask(
                eval_class="openai_compatible",
                task_name="chartqa",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                max_concurrent=16,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=85.5,
                    published_score_ref="https://huggingface.co/meta-llama/Llama-3.2-90B-Vision-Instruct#instruction-tuned-models",
                    gpu_reference_score=33.68,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/379#issuecomment-3071570950",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "relaxed_overall,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 16,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="docvqa_val",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                max_concurrent=16,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=90.1,
                    published_score_ref="https://huggingface.co/meta-llama/Llama-3.2-90B-Vision-Instruct#instruction-tuned-models",
                    gpu_reference_score=79.7,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/379#issuecomment-3071570950",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "anls,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 16,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                eval_class="openai_compatible",
                task_name="mmmu_val",
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                max_concurrent=16,
                apply_chat_template=False,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=60.3,
                    published_score_ref="https://huggingface.co/meta-llama/Llama-3.2-90B-Vision-Instruct#instruction-tuned-models",
                    gpu_reference_score=48.1,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/379#issuecomment-3071570950",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "mmmu_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "num_concurrent": 16,
                    "max_retries": 1,
                    "tokenized_requests": "False",
                    "add_bos_token": "True",
                    "timeout": "9999",
                    "eos_string": "<|end_of_text|>",
                },
                gen_kwargs={
                    "stop": "<|eot_id|>",
                    "stream": "False",
                    "max_new_tokens": "512",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; tasks mirror Qwen/Qwen2.5-7B-Instruct; GPU references TBD.
    EvalConfig(
        hf_model_repo="arcee-ai/Arcee-Spark",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                score=EvalTaskScore(
                    # The model card's 56.21 is the leaderboard's displayed IFEval, the MEAN of prompt- and
                    # instruction-level strict acc; this task scores prompt-level only.
                    published_score=51.39,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/arcee-ai/Arcee-Spark/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=50.83,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6112289522",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=26.56,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6112289522",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="gpqa_diamond_generative_n_shot",
                num_fewshot=5,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=25.25,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6112289522",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,flexible-extract",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro (the model card's 31.36 is the leaderboard's normalized MMLU-PRO, (38.22 - 10) /
            # 0.9, of the results JSON's leaderboard_mmlu_pro acc,none = 38.22), which the pinned harness scores as
            # 5-shot log-likelihood multiple choice (acc). TTIS mmlu_pro generates a 5-shot chain of thought and
            # extracts a letter (exact_match,custom-extract), so the two measure different behaviour and are not
            # comparable. The matching leaderboard_mmlu_pro task needs prompt log-likelihoods from the server, which
            # no TTIS config exercises today.
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2. Published score: Cogito 3B (Standard, non-thinking) MMLU-Pro
    # from the model card's benchmark table; GPU reference TBD.
    EvalConfig(
        hf_model_repo="deepcogito/cogito-v1-preview-llama-3B",
        tasks=[
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                score=EvalTaskScore(
                    published_score=38.87,
                    published_score_ref="https://huggingface.co/deepcogito/cogito-v1-preview-llama-3B/blob/main/images/3b_benchmarks.png (Cogito 3B Standard)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                gen_kwargs={
                    "stream": "true",
                    "max_gen_toks": 2048,
                    "until": [],
                    "do_sample": "false",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Base (pretrained) checkpoints served by quetzal on P300X2. Tasks use the text completions endpoint
    # (use_chat_api=False). apply_chat_template follows the cited Open LLM Leaderboard v2 run: False where its
    # results JSON records chat_template=null, True where it records the tokenizer's template (Qwen2.5-Coder-7B,
    # Qwen2.5-Math-7B).
    # Open LLM Leaderboard v2 (OLL) numbers come from the per-model results JSON (2025-02-13 re-scoring,
    # which is what the leaderboard currently displays), run with the same lm-eval leaderboard_* tasks and n-shot.
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="meta-llama/Llama-3.2-1B",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (14.78); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=11.09,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/meta-llama/Llama-3.2-1B/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=10.91,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issue-5769968012",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (1.21).
                score=EvalTaskScore(
                    published_score=1.16,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/meta-llama/Llama-3.2-1B/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=0.93,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issue-5769968012",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                apply_chat_template=False,
                # The only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2 leaderboard_mmlu_pro (5-shot
                # log-likelihood multiple choice, acc), which is not comparable to this 5-shot generative CoT task
                # (exact_match,custom-extract), so published_score stays None. The bar is a GPU run of this exact task
                # (scripts/gpu_reference_colab/, bf16 vLLM 0.13.0 on an A100, full 12,032 samples; issue #5353).
                # Settings are the ones the Quetzal Shield run used.
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=11.03,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issue-5769968012",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="meta-llama/Llama-3.2-3B",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (13.37); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=9.24,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/meta-llama/Llama-3.2-3B/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (1.89).
                score=EvalTaskScore(
                    published_score=1.87,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/meta-llama/Llama-3.2-3B/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable. The matching leaderboard_mmlu_pro task needs
            # prompt log-likelihoods from the server, which no TTIS config exercises today.
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON + model card (MMLU-Pro); GPU reference TBD.
    EvalConfig(
        hf_model_repo="meta-llama/Llama-3.1-8B",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (12.46); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=8.13,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/meta-llama/Llama-3.1-8B/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (6.57).
                score=EvalTaskScore(
                    published_score=5.76,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/meta-llama/Llama-3.1-8B/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                apply_chat_template=False,
                # Source metric is macro_avg/acc_char over subjects; lm-eval mmlu_pro exact_match,custom-extract is a
                # micro average over questions. Same 5-shot CoT setting.
                score=EvalTaskScore(
                    published_score=37.1,
                    published_score_ref="https://huggingface.co/meta-llama/Llama-3.1-8B (Benchmark scores > Base pretrained models: MMLU-Pro (CoT), 5-shot, macro_avg/acc_char)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="tiiuae/Falcon3-10B-Base",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (36.48); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=30.87,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/tiiuae/Falcon3-10B-Base/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (24.92).
                score=EvalTaskScore(
                    published_score=22.95,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/tiiuae/Falcon3-10B-Base/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the model card's MMLU-PRO (5-shot) 42.5 comes from tiiuae's internal
            # lm-evaluation-harness pipeline (raw scores) without stating the scoring method, and it tracks the Open
            # LLM Leaderboard v2 log-likelihood leaderboard_mmlu_pro acc for this checkpoint (42.40), not a generative
            # score. TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter
            # (exact_match,custom-extract), so no comparable published number is established.
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="Qwen/Qwen1.5-0.5B",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (17.06); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=11.09,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen1.5-0.5B/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (1.74).
                score=EvalTaskScore(
                    published_score=1.53,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen1.5-0.5B/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable. The matching leaderboard_mmlu_pro task needs
            # prompt log-likelihoods from the server, which no TTIS config exercises today.
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="EleutherAI/pythia-160m",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (18.16); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=12.57,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/EleutherAI/pythia-160m/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (0.91).
                score=EvalTaskScore(
                    published_score=0.92,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/EleutherAI/pythia-160m/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: 2048-token max context; 5-shot CoT prompts plus the generation budget
            # do not fit. (Open LLM Leaderboard v2 leaderboard_mmlu_pro loglikelihood acc for reference: 11.20, not comparable to generative mmlu_pro.)
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="EleutherAI/pythia-410m",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (21.95); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=16.45,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/EleutherAI/pythia-410m/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (0.98).
                score=EvalTaskScore(
                    published_score=0.95,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/EleutherAI/pythia-410m/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: 2048-token max context; 5-shot CoT prompts plus the generation budget
            # do not fit. (Open LLM Leaderboard v2 leaderboard_mmlu_pro loglikelihood acc for reference: 11.28, not comparable to generative mmlu_pro.)
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="EleutherAI/pythia-1b",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (22.08); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=16.82,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/EleutherAI/pythia-1b/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (0.91).
                score=EvalTaskScore(
                    published_score=0.72,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/EleutherAI/pythia-1b/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: 2048-token max context; 5-shot CoT prompts plus the generation budget
            # do not fit. (Open LLM Leaderboard v2 leaderboard_mmlu_pro loglikelihood acc for reference: 11.36, not comparable to generative mmlu_pro.)
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="huggyllama/llama-7b",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (25.01); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=18.48,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/huggyllama/llama-7b/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (0.83).
                score=EvalTaskScore(
                    published_score=0.78,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/huggyllama/llama-7b/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: 2048-token max context; 5-shot CoT prompts plus the generation budget
            # do not fit. (Open LLM Leaderboard v2 leaderboard_mmlu_pro loglikelihood acc for reference: 13.13, not comparable to generative mmlu_pro.)
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-Math-7B",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current tokenizer_config.json),
                # fewshot_as_multiturn=true and system_instruction=null. The pinned harness defaults fewshot_as_multiturn
                # to true under --apply_chat_template, and the template's own default system prompt ('Please reason step
                # by step, and put your final answer within \boxed{}.') is injected in both runs.
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (24.60); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=19.22,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-Math-7B/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current tokenizer_config.json),
                # fewshot_as_multiturn=true and system_instruction=null. The pinned harness defaults fewshot_as_multiturn
                # to true under --apply_chat_template, and the template's own default system prompt ('Please reason step
                # by step, and put your final answer within \boxed{}.') is injected in both runs.
                num_fewshot=4,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (30.51).
                score=EvalTaskScore(
                    published_score=27.67,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-Math-7B/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable. The matching leaderboard_mmlu_pro task needs
            # prompt log-likelihoods from the server, which no TTIS config exercises today.
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="Qwen/Qwen2-7B",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (31.49); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=25.32,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2-7B/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (20.39).
                score=EvalTaskScore(
                    published_score=18.19,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2-7B/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the model card's performance table (MMLU-Pro, 5-shot, 40.0) states only the shot
            # count, not whether MMLU-Pro was scored by log-likelihood or by generating a chain of thought (contrast
            # the Qwen3 report, which marks its base-model MMLU-Pro '5-shot, CoT'). TTIS mmlu_pro is generative CoT
            # (exact_match,custom-extract); the Open LLM Leaderboard v2 number for this checkpoint is log-likelihood
            # leaderboard_mmlu_pro acc (41.83). No comparable published number is established.
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; published scores from Open LLM Leaderboard v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-7B",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (33.74); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=28.28,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-7B/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=28.84,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6109341330",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (25.08).
                score=EvalTaskScore(
                    published_score=22.65,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-7B/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=20.92,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6109341330",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the Qwen2.5 Technical Report, Table 4 (MMLU-pro 45.0; 5-shot per Sec. 5.1) states only
            # the shot count, not whether MMLU-Pro was scored by log-likelihood or by generating a chain of thought
            # (contrast the Qwen3 report, which marks its base-model MMLU-Pro '5-shot, CoT'). TTIS mmlu_pro is
            # generative CoT (exact_match,custom-extract); the Open LLM Leaderboard v2 number for this checkpoint is
            # log-likelihood leaderboard_mmlu_pro acc (43.65). No comparable published number is established.
        ],
    ),
    EvalConfig(
        hf_model_repo="meta-llama/Llama-3.2-3B-Instruct",
        tasks=[
            EvalTask(
                task_name="meta_gpqa",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=32.8,
                    published_score_ref="https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct#instruction-tuned-models",
                    gpu_reference_score=32.59,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/139#issuecomment-2761649617",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,strict-match",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="meta_math",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=48.0,
                    published_score_ref="https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct#instruction-tuned-models",
                    gpu_reference_score=40.70,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/139#issuecomment-2761649617",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="livecodebench",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=13.93,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/311#issuecomment-2991859987",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="meta-llama/Llama-3.2-1B-Instruct",
        tasks=[
            EvalTask(
                task_name="meta_gpqa",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=27.2,
                    published_score_ref="https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct#instruction-tuned-models",
                    gpu_reference_score=27.01,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/139#issuecomment-2761649617",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,strict-match",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            # NOTE: blocked by https://github.com/tenstorrent/tt-inference-server/issues/163
            # EvalTask(
            #     task_name="meta_math",
            #     workflow_venv_type=WorkflowVenvType.EVALS_META,
            #     include_path="work_dir",
            #     max_concurrent=None,
            #     apply_chat_template=False,
            #     score=EvalTaskScore(
            #         published_score=30.6,
            #         published_score_ref="https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct#instruction-tuned-models",
            #         score_func=score_task_single_key,
            #         score_func_kwargs={
            #             "result_keys": [
            #                 "exact_match,none",
            #             ],
            #             "unit": "percent",
            #         },
            #     ),
            # ),
            EvalTask(
                task_name="longbench_code_e",
                min_context_required=16384,
                apply_chat_template=False,
                gen_kwargs={
                    "stream": "False",
                    "temperature": 0,
                    "max_gen_toks": 512,
                },
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=31.33,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6180129891",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["score,none"],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="longbench_fewshot_e",
                min_context_required=16384,
                apply_chat_template=False,
                gen_kwargs={
                    "stream": "False",
                    "temperature": 0,
                    "max_gen_toks": 512,
                },
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=57.69,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6180129891",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["score,none"],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="longbench_multi_e",
                min_context_required=16384,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=18.58,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/1925#issuecomment-3813050051",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["score,none"],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="longbench_single_e",
                min_context_required=16384,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=18.75,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/1925#issuecomment-3813050051",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["score,none"],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="longbench_summarization_e",
                min_context_required=16384,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=22.65,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/1925#issuecomment-3813050051",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["score,none"],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="longbench_synthetic_e",
                min_context_required=16384,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=3.62,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6180129891",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["score,none"],
                        "unit": "percent",
                    },
                ),
            ),
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; tasks copied from meta-llama/Llama-3.2-1B-Instruct; targets TBD until a GPU reference is measured.
    # Quetzal (impl=quetzal) row on P300X2; tasks copied from meta-llama/Llama-3.2-1B-Instruct; targets TBD until a GPU reference is measured.
    EvalConfig(
        hf_model_repo="Qwen/Qwen1.5-0.5B-Chat",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (18.07); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=13.12,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen1.5-0.5B-Chat/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=13.12,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issue-5769968012",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (0.68).
                score=EvalTaskScore(
                    published_score=0.58,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen1.5-0.5B-Chat/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=1.02,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issue-5769968012",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                # The only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2 leaderboard_mmlu_pro (5-shot
                # log-likelihood multiple choice, acc), which is not comparable to this 5-shot generative CoT task
                # (exact_match,custom-extract), so published_score stays None. The bar is a GPU run of this exact task
                # (scripts/gpu_reference_colab/, bf16 vLLM 0.13.0 on an A100, full 12,032 samples; issue #5353).
                # Settings are the ones the Quetzal Shield run used.
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=11.04,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issue-5769968012",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,  # OLL v2 ran this checkpoint without its chat template
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (5.96); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=3.88,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/TinyLlama/TinyLlama-1.1B-Chat-v1.0/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,  # OLL v2 ran this checkpoint without its chat template
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (1.51).
                score=EvalTaskScore(
                    published_score=1.51,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/TinyLlama/TinyLlama-1.1B-Chat-v1.0/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: 2048-token max context; 5-shot CoT prompts plus the generation budget
            # do not fit. (Open LLM Leaderboard v2 leaderboard_mmlu_pro loglikelihood acc for reference: 11.01, not comparable to generative mmlu_pro.)
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; tasks copied from meta-llama/Llama-3.2-1B-Instruct; targets TBD until a GPU reference is measured.
    EvalConfig(
        hf_model_repo="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (53.68); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=48.24,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/HuggingFaceTB/SmolLM2-1.7B-Instruct/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (5.82).
                score=EvalTaskScore(
                    published_score=4.86,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/HuggingFaceTB/SmolLM2-1.7B-Instruct/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable. The matching leaderboard_mmlu_pro task needs
            # prompt log-likelihoods from the server, which no TTIS config exercises today.
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2; tasks copied from tiiuae/Falcon3-7B-Instruct; GPU reference TBD.
    EvalConfig(
        hf_model_repo="tiiuae/Falcon3-1B-Instruct",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                # Same task as the cited Open LLM Leaderboard v2 run (leaderboard_ifeval, 0-shot, chat template applied as
                # its results JSON records). The scored key is prompt_level_strict_acc (score_task_single_key reads
                # result_keys[0]). TTIS 'ifeval' would not match: in the pinned harness it is version 4.0 with more
                # lenient markdown-highlight and JSON-fence checkers than leaderboard_ifeval (3.0). The model card's
                # IFEval figures average prompt- and instruction-level accuracy, so they are not comparable to this key.
                score=EvalTaskScore(
                    published_score=50.46,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/tiiuae/Falcon3-1B-Instruct/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                            "inst_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="gpqa_diamond_generative_n_shot",
                num_fewshot=5,
                # No published 5-shot generative GPQA-Diamond score: the model card reports GPQA (0-shot) on the main set
                # and the leaderboard's GPQA is 0-shot loglikelihood multiple-choice. NA until a GPU reference is measured.
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=25.25,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6149563613",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,flexible-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2; tasks copied from tiiuae/Falcon3-7B-Instruct; GPU reference TBD.
    EvalConfig(
        hf_model_repo="tiiuae/Falcon3-3B-Instruct",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                # Same task as the cited Open LLM Leaderboard v2 run (leaderboard_ifeval, 0-shot, chat template applied as
                # its results JSON records). The scored key is prompt_level_strict_acc (score_task_single_key reads
                # result_keys[0]). TTIS 'ifeval' would not match: in the pinned harness it is version 4.0 with more
                # lenient markdown-highlight and JSON-fence checkers than leaderboard_ifeval (3.0). The model card's
                # IFEval figures average prompt- and instruction-level accuracy, so they are not comparable to this key.
                score=EvalTaskScore(
                    published_score=65.43,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/tiiuae/Falcon3-3B-Instruct/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                            "inst_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="gpqa_diamond_generative_n_shot",
                num_fewshot=5,
                # No published 5-shot generative GPQA-Diamond score: the model card reports GPQA (0-shot) on the main set
                # and the leaderboard's GPQA is 0-shot loglikelihood multiple-choice. NA until a GPU reference is measured.
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=26.77,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6149563613",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,flexible-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2; tasks copied from tiiuae/Falcon3-7B-Instruct; GPU reference TBD.
    EvalConfig(
        hf_model_repo="tiiuae/Falcon3-10B-Instruct",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                # Same task as the cited Open LLM Leaderboard v2 run (leaderboard_ifeval, 0-shot, chat template applied as
                # its results JSON records). The scored key is prompt_level_strict_acc (score_task_single_key reads
                # result_keys[0]). TTIS 'ifeval' would not match: in the pinned harness it is version 4.0 with more
                # lenient markdown-highlight and JSON-fence checkers than leaderboard_ifeval (3.0). The model card's
                # IFEval figures average prompt- and instruction-level accuracy, so they are not comparable to this key.
                score=EvalTaskScore(
                    published_score=74.68,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/tiiuae/Falcon3-10B-Instruct/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                            "inst_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="gpqa_diamond_generative_n_shot",
                num_fewshot=5,
                # No published 5-shot generative GPQA-Diamond score: the model card reports GPQA (0-shot) on the main set
                # and the leaderboard's GPQA is 0-shot loglikelihood multiple-choice. NA until a GPU reference is measured.
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=38.38,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6149563613",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,flexible-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2; tasks copied from deepseek-ai/DeepSeek-R1-Distill-Llama-70B; GPU reference TBD.
    EvalConfig(
        hf_model_repo="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        tasks=[
            EvalTask(
                task_name="r1_aime24",
                score=EvalTaskScore(
                    published_score=50.4,
                    published_score_ref="https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B (Distilled Model Evaluation table, AIME 2024 pass@1)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    # Whole-request budget for 32768-token answers, as the Qwen3
                    # configs set it (reference_config/evals/eval_config.py:3611,
                    # Qwen/Qwen3-8B r1_gpqa_diamond); the harness default 1800 s
                    # is too short at concurrency 32.
                    "timeout": "3600",
                },
                gen_kwargs={"stream": "false", "max_gen_toks": "32768"},
                seed=42,
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=49.0,
                    published_score_ref="https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B (Distilled Model Evaluation table, GPQA Diamond pass@1)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    # Whole-request budget for 32768-token answers, as the Qwen3
                    # configs set it (reference_config/evals/eval_config.py:3611,
                    # Qwen/Qwen3-8B r1_gpqa_diamond); the harness default 1800 s
                    # is too short at concurrency 32.
                    "timeout": "3600",
                },
                gen_kwargs={"stream": "false", "max_gen_toks": "32768"},
                seed=42,
            ),
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (exabox wave16); tasks as deepseek-ai/DeepSeek-R1-Distill-Llama-8B,
    # scores from this checkpoint's Distilled Model Evaluation table; GPU reference TBD.
    EvalConfig(
        hf_model_repo="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        tasks=[
            EvalTask(
                task_name="r1_aime24",
                score=EvalTaskScore(
                    published_score=72.6,
                    published_score_ref="https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B (Distilled Model Evaluation table, AIME 2024 pass@1)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    # Whole-request budget for 32768-token answers, as the Qwen3
                    # configs set it (reference_config/evals/eval_config.py:3611,
                    # Qwen/Qwen3-8B r1_gpqa_diamond); the harness default 1800 s
                    # is too short at concurrency 32.
                    "timeout": "3600",
                },
                gen_kwargs={"stream": "false", "max_gen_toks": "32768"},
                seed=42,
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=62.1,
                    published_score_ref="https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B (Distilled Model Evaluation table, GPQA Diamond pass@1)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    # Whole-request budget for 32768-token answers, as the Qwen3
                    # configs set it (reference_config/evals/eval_config.py:3611,
                    # Qwen/Qwen3-8B r1_gpqa_diamond); the harness default 1800 s
                    # is too short at concurrency 32.
                    "timeout": "3600",
                },
                gen_kwargs={"stream": "false", "max_gen_toks": "32768"},
                seed=42,
            ),
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (wave18); published scores from this checkpoint's Open LLM Leaderboard v2
    # results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="NousResearch/Hermes-3-Llama-3.2-3B",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # It records fewshot_as_multiturn=true, which the pinned harness defaults to under --apply_chat_template.
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (38.25); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=31.05,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/NousResearch/Hermes-3-Llama-3.2-3B/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # It records fewshot_as_multiturn=true, which the pinned harness defaults to under --apply_chat_template.
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (3.93).
                score=EvalTaskScore(
                    published_score=3.8,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/NousResearch/Hermes-3-Llama-3.2-3B/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable.
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (wave18); published scores from this checkpoint's Open LLM Leaderboard v2
    # results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="01-ai/Yi-1.5-6B-Chat",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                gpu_reference_requested="Shield run 37890816505 failed math_hard against OLL; verify this OLL reference like-for-like too",
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # It records fewshot_as_multiturn=true, which the pinned harness defaults to under --apply_chat_template.
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (51.45); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=45.47,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/01-ai/Yi-1.5-6B-Chat/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                gpu_reference_requested="Shield run 37890816505 failed at 0.85 of the OLL reference; verify like-for-like",
                num_fewshot=4,
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # It records fewshot_as_multiturn=true, which the pinned harness defaults to under --apply_chat_template.
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (16.24).
                score=EvalTaskScore(
                    published_score=14.43,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/01-ai/Yi-1.5-6B-Chat/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable.
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (wave18); published scores from this checkpoint's Open LLM Leaderboard v2
    # results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="Qwen/Qwen2-7B-Instruct",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # Its JSON predates the fewshot_as_multiturn field (transformers 4.41.2 run); the leaderboard v2 harness ran
                # every chat-template model with --fewshot_as_multiturn, as for 01-ai/Yi-1.5-9B-Chat.
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (56.79); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=52.31,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2-7B-Instruct/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # Its JSON predates the fewshot_as_multiturn field (transformers 4.41.2 run); the leaderboard v2 harness ran
                # every chat-template model with --fewshot_as_multiturn, as for 01-ai/Yi-1.5-9B-Chat.
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (27.64).
                score=EvalTaskScore(
                    published_score=24.77,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2-7B-Instruct/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable.
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (wave18); published scores from this checkpoint's Open LLM Leaderboard v2
    # results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-Math-7B-Instruct",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # It records fewshot_as_multiturn=true, which the pinned harness defaults to under --apply_chat_template.
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (26.36); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=20.7,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-Math-7B-Instruct/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # It records fewshot_as_multiturn=true, which the pinned harness defaults to under --apply_chat_template.
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (58.08).
                score=EvalTaskScore(
                    published_score=56.13,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-Math-7B-Instruct/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable.
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (wave18); published scores from this checkpoint's Open LLM Leaderboard v2
    # results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="allenai/Llama-3.1-Tulu-3-8B",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # It records fewshot_as_multiturn=true, which the pinned harness defaults to under --apply_chat_template.
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (82.55); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=79.48,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/allenai/Llama-3.1-Tulu-3-8B/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # It records fewshot_as_multiturn=true, which the pinned harness defaults to under --apply_chat_template.
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (21.15).
                score=EvalTaskScore(
                    published_score=18.84,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/allenai/Llama-3.1-Tulu-3-8B/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable.
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (wave18); published scores from this checkpoint's Open LLM Leaderboard v2
    # results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="arcee-ai/Llama-3.1-SuperNova-Lite",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # It records fewshot_as_multiturn=true, which the pinned harness defaults to under --apply_chat_template.
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (80.17); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=76.89,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/arcee-ai/Llama-3.1-SuperNova-Lite/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # It records fewshot_as_multiturn=true, which the pinned harness defaults to under --apply_chat_template.
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (18.28).
                score=EvalTaskScore(
                    published_score=16.46,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/arcee-ai/Llama-3.1-SuperNova-Lite/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable.
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (wave18); published scores from this checkpoint's Open LLM Leaderboard v2
    # results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="01-ai/Yi-1.5-9B",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # OLL v2 ran this checkpoint without a chat template (results JSON chat_template is null); so does TTIS.
                # The safetensors at the evaluated revision are identical to HF main.
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (29.36); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=23.11,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/01-ai/Yi-1.5-9B/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # OLL v2 ran this checkpoint without a chat template (results JSON chat_template is null); so does TTIS.
                # The safetensors at the evaluated revision are identical to HF main.
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (11.4).
                score=EvalTaskScore(
                    published_score=10.27,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/01-ai/Yi-1.5-9B/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable.
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (wave18); published scores from this checkpoint's Open LLM Leaderboard v2
    # results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="mistralai/Mistral-Nemo-Instruct-2407",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # It records fewshot_as_multiturn=true, which the pinned harness defaults to under --apply_chat_template.
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (63.8); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=58.78,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/mistralai/Mistral-Nemo-Instruct-2407/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # It records fewshot_as_multiturn=true, which the pinned harness defaults to under --apply_chat_template.
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (12.69).
                score=EvalTaskScore(
                    published_score=11.29,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/mistralai/Mistral-Nemo-Instruct-2407/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable.
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (wave18); published scores from this checkpoint's Open LLM Leaderboard v2
    # results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-Coder-14B",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # It records fewshot_as_multiturn=true, which the pinned harness defaults to under --apply_chat_template.
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (34.73); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=27.73,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-Coder-14B/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # It records fewshot_as_multiturn=true, which the pinned harness defaults to under --apply_chat_template.
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (22.51).
                score=EvalTaskScore(
                    published_score=20.43,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-Coder-14B/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable.
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (wave18); published scores from this checkpoint's Open LLM Leaderboard v2
    # results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-Coder-14B-Instruct",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # It records fewshot_as_multiturn=true, which the pinned harness defaults to under --apply_chat_template.
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (69.08); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=65.25,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-Coder-14B-Instruct/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # It records fewshot_as_multiturn=true, which the pinned harness defaults to under --apply_chat_template.
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (32.48).
                score=EvalTaskScore(
                    published_score=30.51,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-Coder-14B-Instruct/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable.
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (wave18); published scores from this checkpoint's Open LLM Leaderboard v2
    # results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-32B",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # OLL v2 ran this checkpoint without a chat template (results JSON chat_template is null); so does TTIS.
                # The safetensors at the evaluated revision are identical to HF main.
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (40.77); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=35.49,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-32B/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # OLL v2 ran this checkpoint without a chat template (results JSON chat_template is null); so does TTIS.
                # The safetensors at the evaluated revision are identical to HF main.
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (35.65).
                score=EvalTaskScore(
                    published_score=33.25,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-32B/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable.
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (wave18); published scores from this checkpoint's Open LLM Leaderboard v2
    # results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-Coder-32B",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # OLL v2 ran this checkpoint without a chat template (results JSON chat_template is null); so does TTIS.
                # The safetensors at the evaluated revision are identical to HF main.
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (43.63); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=39.19,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-Coder-32B/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # OLL v2 ran this checkpoint without a chat template (results JSON chat_template is null); so does TTIS.
                # The safetensors at the evaluated revision are identical to HF main.
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (30.89).
                score=EvalTaskScore(
                    published_score=28.12,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-Coder-32B/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable.
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (wave18); published scores from this checkpoint's Open LLM Leaderboard v2
    # results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="01-ai/Yi-1.5-34B-Chat",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # Its JSON predates the fewshot_as_multiturn field (transformers 4.41.2 run); the leaderboard v2 harness ran
                # every chat-template model with --fewshot_as_multiturn, as for 01-ai/Yi-1.5-9B-Chat.
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (60.67); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=55.27,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/01-ai/Yi-1.5-34B-Chat/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                # Chat template applied, as the cited Open LLM Leaderboard v2 run did: its results JSON records this
                # checkpoint's tokenizer chat template (identical to the current HF main tokenizer chat template; the
                # safetensors at the evaluated revision are also identical to main) and system_instruction=null.
                # Its JSON predates the fewshot_as_multiturn field (transformers 4.41.2 run); the leaderboard v2 harness ran
                # every chat-template model with --fewshot_as_multiturn, as for 01-ai/Yi-1.5-9B-Chat.
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (27.72).
                score=EvalTaskScore(
                    published_score=24.74,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/01-ai/Yi-1.5-34B-Chat/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable.
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (wave18); tasks as deepseek-ai/DeepSeek-R1-Distill-Llama-8B, scores from
    # this checkpoint's Distilled Model Evaluation table (the same table and columns the Llama-8B and Qwen-32B rows cite);
    # GPU reference TBD.
    EvalConfig(
        hf_model_repo="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        tasks=[
            EvalTask(
                task_name="r1_aime24",
                score=EvalTaskScore(
                    published_score=55.5,
                    published_score_ref="https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B (Distilled Model Evaluation table, AIME 2024 pass@1)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    # Whole-request budget for 32768-token answers, as the Qwen3
                    # configs set it (reference_config/evals/eval_config.py:3611,
                    # Qwen/Qwen3-8B r1_gpqa_diamond); the harness default 1800 s
                    # is too short at concurrency 32.
                    "timeout": "3600",
                },
                gen_kwargs={"stream": "false", "max_gen_toks": "32768"},
                seed=42,
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=49.1,
                    published_score_ref="https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B (Distilled Model Evaluation table, GPQA Diamond pass@1)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    # Whole-request budget for 32768-token answers, as the Qwen3
                    # configs set it (reference_config/evals/eval_config.py:3611,
                    # Qwen/Qwen3-8B r1_gpqa_diamond); the harness default 1800 s
                    # is too short at concurrency 32.
                    "timeout": "3600",
                },
                gen_kwargs={"stream": "false", "max_gen_toks": "32768"},
                seed=42,
            ),
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (wave18); tasks as deepseek-ai/DeepSeek-R1-Distill-Llama-8B, scores from
    # this checkpoint's Distilled Model Evaluation table (the same table and columns the Llama-8B and Qwen-32B rows cite);
    # GPU reference TBD.
    EvalConfig(
        hf_model_repo="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        tasks=[
            EvalTask(
                task_name="r1_aime24",
                score=EvalTaskScore(
                    published_score=69.7,
                    published_score_ref="https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-14B (Distilled Model Evaluation table, AIME 2024 pass@1)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    # Whole-request budget for 32768-token answers, as the Qwen3
                    # configs set it (reference_config/evals/eval_config.py:3611,
                    # Qwen/Qwen3-8B r1_gpqa_diamond); the harness default 1800 s
                    # is too short at concurrency 32.
                    "timeout": "3600",
                },
                gen_kwargs={"stream": "false", "max_gen_toks": "32768"},
                seed=42,
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=59.1,
                    published_score_ref="https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-14B (Distilled Model Evaluation table, GPQA Diamond pass@1)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    # Whole-request budget for 32768-token answers, as the Qwen3
                    # configs set it (reference_config/evals/eval_config.py:3611,
                    # Qwen/Qwen3-8B r1_gpqa_diamond); the harness default 1800 s
                    # is too short at concurrency 32.
                    "timeout": "3600",
                },
                gen_kwargs={"stream": "false", "max_gen_toks": "32768"},
                seed=42,
            ),
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (wave18); tasks as deepseek-ai/deepseek-coder-1.3b-instruct, scores from the
    # same DeepSeek-Coder paper table (Table 3: 500-problem MBPP few-shot and HumanEval Python 0-shot); GPU reference TBD.
    EvalConfig(
        hf_model_repo="deepseek-ai/deepseek-coder-6.7b-instruct",
        tasks=[
            EvalTask(
                task_name="mbpp_instruct",
                allow_code_execution=True,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=65.4,
                    published_score_ref="https://arxiv.org/abs/2401.14196 (DeepSeek-Coder paper, Table 3: Multilingual HumanEval and MBPP, DeepSeek-Coder-Instruct 6.7B, MBPP)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "pass_at_1,extract_code",
                        ],
                        "unit": "percent",
                    },
                ),
                apply_chat_template=True,
                batch_size=16,
                gen_kwargs={
                    "max_gen_toks": "256",
                    "do_sample": "false",
                    "stream": "false",
                },
            ),
            EvalTask(
                task_name="humaneval_instruct",
                allow_code_execution=True,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=78.6,
                    published_score_ref="https://arxiv.org/abs/2401.14196 (DeepSeek-Coder paper, Table 3: Multilingual HumanEval and MBPP, DeepSeek-Coder-Instruct 6.7B, HumanEval Python)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "pass@1,create_test",
                        ],
                        "unit": "percent",
                    },
                ),
                apply_chat_template=True,
                batch_size=16,
                gen_kwargs={
                    "max_gen_toks": "256",
                    "do_sample": "false",
                    "stream": "false",
                },
            ),
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (wave18); task as Qwen/Qwen3-4B (thinking mode). Published score: the
    # model card's Performance table, Qwen3-4B-Thinking-2507 column, GPQA 65.8 -- the same table's Qwen3-4B Thinking column
    # reads 55.9, the Qwen3 Technical Report value the Qwen/Qwen3-4B r1_gpqa_diamond task cites. GPU reference TBD.
    # mmlu_pro omitted: the card does not state its MMLU-Pro prompt setting (shots, CoT, template), so its 74.0 is not
    # comparable to TTIS 5-shot generative mmlu_pro; it needs a GPU reference (Colab list) before it can grade, and an
    # ungraded 12k-prompt thinking-mode task would only consume the Shield eval window.
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-4B-Thinking-2507",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=65.8,
                    published_score_ref="https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507 (Performance table, Qwen3-4B-Thinking-2507 column: Knowledge > GPQA)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    "timeout": "3600",
                },
                # Thinking model: sampling per the model card's Best Practices (Temperature=0.6, TopP=0.95, TopK=20,
                # 32,768-token output), the Qwen3-4B thinking-mode settings.
                gen_kwargs={
                    "stream": "true",
                    "max_gen_toks": 32768,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 0.6,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2: meta-models/Muse-Glimmer-30B (text decoder; business-priority list).
    # No like-for-like reference exists: the card's scores (GPQA-Diamond 83.5, AIME 2026 94.7, IFBench 77.0) are
    # Artificial Analysis runs at "High Reasoning", not the TTIS lm-eval task variants, so every task is ungated
    # (published and GPU reference None) for the Colab GPU-reference sweep to fill (issue #5353). leaderboard_ifeval
    # is left out: its pinned task caps generation at 1280 tokens, which truncates this reasoning model's thinking.
    EvalConfig(
        hf_model_repo="meta-models/Muse-Glimmer-30B",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=82.83,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6108470321",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 131072,
                    "timeout": "3600",
                },
                # Card "Best performance" sampling (temperature 1.0, top_p 0.95, top_k 64; also generation_config.json)
                # at the chat template's default "Reasoning strength: high".
                gen_kwargs={
                    "stream": "true",
                    "max_gen_toks": 32768,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_k": 64,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # r1_aime24 (GPU reference 90.00, #5353 issuecomment-6108470321) is not run in CI: its CI_NIGHTLY
            # subset is 6 problems at a 32K budget, so one problem moves the score 17 points (release run
            # 39584812502: 3/6, one truncated at 32K).
            # Added with the muse_glimmer_30b_qb2 (TP4 autoport) row: the CI agentic subsets gate on a 1-of-5 floor.
            EvalTask(
                # Terminal-Bench 2.1 with terminus-2: the model card reports 51.7.
                # CI runs 5 tasks from the oracle-checked K2-Horizon-7B QB2 list: the two
                # this model solved in release run 38773036733 (fix-git,
                # nginx-request-logging) and three it attempted to completion there.
                task_name="terminal_bench_2_1",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    # Card 51.7 on the full set; this 5-task CI subset is not comparable, so it is not cited.
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                    # CI gate: at least 1 of the 5 tasks solved (subset check
                    # round(acc/100*5) >= floor(5 * 0.20 * (1 - 0)) = 1). A sanity floor
                    # that the agent loop works end to end, not a quality reference.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=20.0,
                            ref="CI floor: at least 1 of 5 tasks solved",
                            tolerance=0.0,
                            min_correct=1,
                        ),
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2-1",
                    agent="terminus-2",
                    # 5 tasks at 5 concurrent = one wave of <= 3 h plus setup.
                    n_concurrent_trials=5,
                    n_attempts=1,
                    n_tasks=89,
                    agent_timeout_sec=3 * 60 * 60,
                    # Model-card sampling (temperature 1.0, top_p 0.95); top_k is
                    # left to the server default (device sampler). 96K input plus
                    # 32K output fits the 131072 context.
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 96 * 1024,
                            "max_output_tokens": 32 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 32 * 1024,
                            "timeout": 60 * 60,
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/fix-git",
                            "terminal-bench/nginx-request-logging",
                            "terminal-bench/overfull-hbox",
                            "terminal-bench/cobol-modernization",
                            "terminal-bench/compile-compcert",
                        ],
                    },
                ),
                limit_samples_map={EvalLimitMode.SMOKE_TEST: 5},
            ),
            EvalTask(
                # SWE-bench Verified with mini-swe-agent: the model card reports 76.0.
                # CI runs the 5-instance list shared with the Qwen3.x / Gemma 4 rows.
                task_name="swe_bench_verified",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    # Card 76.0 on the full set; this 5-task CI subset is not comparable, so it is not cited.
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                    # CI gate: at least 1 of the 5 tasks solved (subset check
                    # round(acc/100*5) >= floor(5 * 0.20 * (1 - 0)) = 1). A sanity floor
                    # that the agent loop works end to end, not a quality reference.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=20.0,
                            ref="CI floor: at least 1 of 5 tasks solved",
                            tolerance=0.0,
                            min_correct=1,
                        ),
                    },
                ),
                agentic_eval_config=HarborEvalConfig(
                    dataset="swebench-verified",
                    agent="mini-swe-agent",
                    # 5 instances at 5 concurrent = one wave of <= 3 h.
                    n_concurrent_trials=5,
                    n_attempts=1,
                    n_tasks=None,
                    agent_timeout_sec=3 * 60 * 60,
                    llm_timeout_sec=60 * 60,
                    agent_kwargs={
                        "version": MINI_SWE_AGENT_VERSION,
                        "max_tokens": 32 * 1024,
                        "config": {
                            "model": {
                                "model_kwargs": {
                                    "temperature": 1.0,
                                    "top_p": 0.95,
                                }
                            }
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "django__django-11299",
                            "astropy__astropy-14096",
                            "matplotlib__matplotlib-25332",
                            "sympy__sympy-13551",
                            "scikit-learn__scikit-learn-14629",
                        ],
                    },
                ),
                limit_samples_map={EvalLimitMode.SMOKE_TEST: 5},
            ),
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2. meta_ifeval / meta_gpqa_cot (the Llama-3.1-8B-Instruct tasks) need
    # "<hf_model_repo>-evals", which Meta did not publish for Llama 3, so the scored tasks are the Open LLM Leaderboard v2
    # ones, cited to this checkpoint's OLL v2 results JSON; GPU reference TBD.
    EvalConfig(
        hf_model_repo="meta-llama/Meta-Llama-3-8B-Instruct",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (47.82); the TTIS key is prompt-level only.
                # OLL v2 ran this checkpoint without its chat template (results JSON chat_template is null).
                score=EvalTaskScore(
                    published_score=40.85,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/meta-llama/Meta-Llama-3-8B-Instruct/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (9.14).
                # OLL v2 ran this checkpoint without its chat template (results JSON chat_template is null).
                score=EvalTaskScore(
                    published_score=8.13,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/meta-llama/Meta-Llama-3-8B-Instruct/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable. The matching leaderboard_mmlu_pro task needs
            # prompt log-likelihoods from the server, which no TTIS config exercises today.
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2; task copied from deepcogito/cogito-v1-preview-llama-3B. Published score:
    # Cogito 8B (Standard, non-thinking) MMLU-Pro from the model card's benchmark table; GPU reference TBD.
    EvalConfig(
        hf_model_repo="deepcogito/cogito-v1-preview-llama-8B",
        tasks=[
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                score=EvalTaskScore(
                    published_score=57.77,
                    published_score_ref="https://huggingface.co/deepcogito/cogito-v1-preview-llama-8B/blob/main/images/8b_benchmarks.png (Cogito 8B Standard)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                gen_kwargs={
                    "stream": "true",
                    "max_gen_toks": 2048,
                    "until": [],
                    "do_sample": "false",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2; tasks copied from Qwen/Qwen3-4B; GPU reference TBD.
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-4B-Instruct-2507",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=62.0,
                    published_score_ref="https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507 (Performance table, Qwen3-4B-Instruct-2507 column: Knowledge > GPQA)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    "timeout": "3600",
                },
                # Non-thinking model: sampling per the model card's Best Practices (Temperature=0.7, TopP=0.8, TopK=20,
                # 16,384-token output), not the Qwen3-4B thinking-mode settings.
                gen_kwargs={
                    "stream": "true",
                    "max_gen_toks": 16384,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 0.7,
                    "top_k": 20,
                    "top_p": 0.8,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                # The card does not state the MMLU-Pro prompt setting; TTIS mmlu_pro is 5-shot generative CoT.
                score=EvalTaskScore(
                    published_score=69.6,
                    published_score_ref="https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507 (Performance table, Qwen3-4B-Instruct-2507 column: Knowledge > MMLU-Pro)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    "timeout": "3600",
                },
                # Non-thinking model: sampling per the model card's Best Practices (Temperature=0.7, TopP=0.8, TopK=20,
                # 16,384-token output), not the Qwen3-4B thinking-mode settings.
                gen_kwargs={
                    "stream": "true",
                    "max_gen_toks": 16384,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 0.7,
                    "top_k": 20,
                    "top_p": 0.8,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2; no TTIS sibling, so the tasks follow the other non-Meta chat rows
    # (Open LLM Leaderboard v2 tasks, chat template applied as the leaderboard ran it); GPU reference TBD.
    EvalConfig(
        hf_model_repo="upstage/SOLAR-10.7B-Instruct-v1.0",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (47.37); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=40.3,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/upstage/SOLAR-10.7B-Instruct-v1.0/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=43.44,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issue-5769968012",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (5.66).
                score=EvalTaskScore(
                    published_score=5.22,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/upstage/SOLAR-10.7B-Instruct-v1.0/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=3.99,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issue-5769968012",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                # The only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2 leaderboard_mmlu_pro (5-shot
                # log-likelihood multiple choice, acc), which is not comparable to this 5-shot generative CoT task
                # (exact_match,custom-extract), so published_score stays None. The bar is a GPU run of this exact task
                # (scripts/gpu_reference_colab/, bf16 vLLM 0.13.0 on an A100, full 12,032 samples; issue #5353).
                # Settings are the ones the Quetzal Shield run used.
                # Context: max_position_embeddings is 4096, so long 5-shot CoT prompts are left-truncated; the GPU spec
                # uses the same 4096 window as the P300X2 row, so truncation matches.
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=13.54,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issue-5769968012",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal candidate deferred from the wave18 list (no like-for-like published reference); base checkpoint;
    # tasks and apply_chat_template=False copied from meta-llama/Llama-3.2-1B (base).
    # No published reference: gpu_reference_score is a full-sample GPU run of these exact tasks
    # (scripts/gpu_reference_colab/, A100-SXM4-40GB, vLLM 0.13.0 bf16; issue #5353).
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-4B-Base",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=37.71,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6073581024",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=22.69,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6073581024",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=51.08,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6073581024",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (2026-10-16); base checkpoint (Qwen3_5ForConditionalGeneration, text
    # path); tasks and apply_chat_template=False copied from Qwen/Qwen3-4B-Base (the base profile). The model card
    # publishes no scores: every gpu_reference_score is a full-sample GPU run of these exact tasks at this revision /
    # max_context / concurrency (scripts/gpu_reference_colab/, issue #5353), TBD.
    EvalConfig(
        hf_model_repo="Qwen/Qwen3.5-9B-Base",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=43.81,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6217691331",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=25.82,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6217691331",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=58.09,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6217691331",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal candidate deferred from the wave18 list (no like-for-like published reference); base checkpoint;
    # tasks and apply_chat_template=False copied from meta-llama/Llama-3.2-1B (base).
    # No published reference: gpu_reference_score is a full-sample GPU run of these exact tasks
    # (scripts/gpu_reference_colab/, A100-SXM4-40GB, vLLM 0.13.0 bf16; issue #5353).
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-8B-Base",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=34.94,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6073581024",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=26.19,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6073581024",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=56.13,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6073581024",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal candidate deferred from the wave18 list (no like-for-like published reference); base checkpoint;
    # tasks and apply_chat_template=False copied from meta-llama/Llama-3.2-1B (base).
    # No published reference: gpu_reference_score is a full-sample GPU run of these exact tasks
    # (scripts/gpu_reference_colab/, A100-SXM4-40GB, vLLM 0.13.0 bf16; issue #5353). vLLM served it at
    # max_model_len 22960 on the A100; no request exceeded 4033 tokens (#5353).
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-14B-Base",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=41.4,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6073581024",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=26.72,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6073581024",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=61.59,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6073581024",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal candidate deferred from the wave18 list (no like-for-like published reference); chat checkpoint
    # without a TTIS sibling; tasks copied from the non-Meta chat rows (upstage/SOLAR-10.7B-Instruct-v1.0,
    # chat template applied).
    # No published reference: gpu_reference_score is a full-sample GPU run of these exact tasks
    # (scripts/gpu_reference_colab/, A100-SXM4-40GB, vLLM 0.13.0 bf16; issue #5353). vLLM served it at
    # max_model_len 48896 on the A100; no request exceeded 3894 tokens (#5353).
    EvalConfig(
        hf_model_repo="NousResearch/Hermes-3-Llama-3.1-8B",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=57.67,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6073581024",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=8.8,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6073581024",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=41.12,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6073581024",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal candidate deferred from the wave18 list (no like-for-like published reference); task copied from
    # deepcogito/cogito-v1-preview-llama-8B.
    # Every task grades NA (published_score=None, gpu_reference_score=None) until a GPU reference from
    # scripts/gpu_reference_colab/ is reviewed and filled in (issue #5353).
    EvalConfig(
        hf_model_repo="deepcogito/cogito-v1-preview-qwen-14B",
        tasks=[
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                gen_kwargs={
                    "stream": "true",
                    "max_gen_toks": 2048,
                    "until": [],
                    "do_sample": "false",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal candidate deferred from the wave18 list (no like-for-like published reference); task copied from
    # deepcogito/cogito-v1-preview-llama-8B.
    # Every task grades NA (published_score=None, gpu_reference_score=None) until a GPU reference from
    # scripts/gpu_reference_colab/ is reviewed and filled in (issue #5353).
    EvalConfig(
        hf_model_repo="deepcogito/cogito-v1-preview-qwen-32B",
        tasks=[
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                gen_kwargs={
                    "stream": "true",
                    "max_gen_toks": 2048,
                    "until": [],
                    "do_sample": "false",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Quetzal candidate deferred from the wave18 list (no like-for-like published reference); reasoning
    # checkpoint; tasks copied from deepseek-ai/DeepSeek-R1-Distill-Llama-8B.
    # No published reference: gpu_reference_score is a full-sample GPU run of these exact tasks
    # (scripts/gpu_reference_colab/, A100-SXM4-40GB, vLLM 0.13.0 bf16; issue #5353). vLLM served it at
    # max_model_len 57408 on the A100; no request exceeded 32942 tokens (#5353).
    EvalConfig(
        hf_model_repo="nvidia/Llama-3.1-Nemotron-Nano-8B-v1",
        tasks=[
            EvalTask(
                task_name="r1_aime24",
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=53.33,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6073581024",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    "timeout": "3600",
                },
                gen_kwargs={"stream": "false", "max_gen_toks": "32768"},
                seed=42,
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=51.52,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6073581024",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    "timeout": "3600",
                },
                gen_kwargs={"stream": "false", "max_gen_toks": "32768"},
                seed=42,
            ),
        ],
    ),
    # Quetzal candidate deferred from the wave18 list (no like-for-like published reference); reasoning
    # checkpoint; tasks copied from deepseek-ai/DeepSeek-R1-Distill-Llama-8B.
    # No published reference: gpu_reference_score is a full-sample GPU run of these exact tasks
    # (scripts/gpu_reference_colab/, A100-SXM4-40GB, vLLM 0.13.0 bf16; issue #5353).
    EvalConfig(
        hf_model_repo="open-thoughts/OpenThinker-7B",
        tasks=[
            EvalTask(
                task_name="r1_aime24",
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=33.33,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6073581024",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    "timeout": "3600",
                },
                gen_kwargs={"stream": "false", "max_gen_toks": "32768"},
                seed=42,
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=44.44,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6073581024",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                model_kwargs={
                    "max_length": 65536,
                    "timeout": "3600",
                },
                gen_kwargs={"stream": "false", "max_gen_toks": "32768"},
                seed=42,
            ),
        ],
    ),
    # Quetzal candidate deferred from the wave18 list (no like-for-like published reference); tasks copied
    # from mistralai/Mistral-Small-3.1-24B-Instruct-2503.
    # Every task grades NA (published_score=None, gpu_reference_score=None) until a GPU reference from
    # scripts/gpu_reference_colab/ is reviewed and filled in (issue #5353).
    EvalConfig(
        hf_model_repo="mistralai/Mistral-Small-24B-Instruct-2501",
        tasks=[
            EvalTask(
                task_name="gpqa_diamond_cot_zeroshot",
                num_fewshot=0,
                use_chat_api=True,
                max_concurrent=8,
                gen_kwargs={
                    "max_gen_toks": "1024",
                    "do_sample": "false",
                    "stream": "false",
                },
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,flexible-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="humaneval_instruct",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                allow_code_execution=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "pass@1,create_test",
                        ],
                        "unit": "percent",
                    },
                ),
                apply_chat_template=True,
                max_concurrent=8,
                gen_kwargs={
                    "max_gen_toks": "512",
                    "do_sample": "false",
                    "stream": "false",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.5,
                    EvalLimitMode.SMOKE_TEST: 0.05,
                },
            ),
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2 (wave18); published scores from this checkpoint's Open LLM Leaderboard v2
    # results JSON; GPU reference TBD.
    # Quetzal (impl=quetzal) candidate on P300X2; no TTIS sibling, so the tasks follow the other non-Meta chat rows
    # (Open LLM Leaderboard v2 tasks, chat template applied as the leaderboard ran it); GPU reference TBD.
    EvalConfig(
        hf_model_repo="01-ai/Yi-1.5-9B-Chat",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                # Open LLM Leaderboard v2 prompt_level_strict_acc (0-shot). The leaderboard's displayed "IFEval Raw" is the
                # mean of prompt- and instruction-level strict acc (60.46); the TTIS key is prompt-level only.
                score=EvalTaskScore(
                    published_score=55.08,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/01-ai/Yi-1.5-9B-Chat/results_2025-02-13T18-27-04.338360.json (results.leaderboard_ifeval.prompt_level_strict_acc,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (22.58).
                score=EvalTaskScore(
                    published_score=19.85,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/01-ai/Yi-1.5-9B-Chat/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # mmlu_pro omitted: the only published MMLU-Pro for this checkpoint is Open LLM Leaderboard v2
            # leaderboard_mmlu_pro, which the pinned harness scores as 5-shot log-likelihood multiple choice (acc).
            # TTIS mmlu_pro generates a 5-shot chain of thought and extracts a letter (exact_match,custom-extract), so
            # the two measure different behaviour and are not comparable. The matching leaderboard_mmlu_pro task needs
            # prompt log-likelihoods from the server, which no TTIS config exercises today.
        ],
    ),
    # Quetzal (impl=quetzal) candidate on P300X2; tasks copied from Qwen/Qwen2.5-7B-Instruct; GPU reference TBD.
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-32B-Instruct",
        tasks=[
            EvalTask(
                task_name="leaderboard_ifeval",
                score=EvalTaskScore(
                    published_score=79.5,
                    published_score_ref="https://arxiv.org/abs/2412.15115 (Qwen2.5 Technical Report, Table 7: Qwen2.5-32B-Instruct, IFEval)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="leaderboard_math_hard",
                num_fewshot=4,
                # Open LLM Leaderboard v2 MATH Lvl 5, 4-shot. published_score is the unweighted mean of the 7 subtask
                # exact_match values in the cited JSON, matching score_multilevel_keys_mean; the leaderboard's
                # displayed "MATH Lvl 5 Raw" is the sample-weighted group exact_match (62.54).
                score=EvalTaskScore(
                    published_score=60.92,
                    published_score_ref="https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-32B-Instruct/results_2025-02-13T18-27-04.338360.json (mean of results.leaderboard_math_*_hard.exact_match,none)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_multilevel_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            ("leaderboard_math_algebra_hard", "exact_match,none"),
                            (
                                "leaderboard_math_counting_and_prob_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_geometry_hard", "exact_match,none"),
                            (
                                "leaderboard_math_intermediate_algebra_hard",
                                "exact_match,none",
                            ),
                            ("leaderboard_math_num_theory_hard", "exact_match,none"),
                            ("leaderboard_math_prealgebra_hard", "exact_match,none"),
                            ("leaderboard_math_precalculus_hard", "exact_match,none"),
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="gpqa_diamond_generative_n_shot",
                num_fewshot=5,
                # NA: the technical report's GPQA (49.5) does not state the subset or prompt setting, and the leaderboard's
                # GPQA is 0-shot loglikelihood multiple-choice; neither matches 5-shot generative GPQA-Diamond.
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,flexible-extract",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="mmlu_pro",
                num_fewshot=5,
                # The report does not state the MMLU-Pro prompt setting; TTIS mmlu_pro is 5-shot generative CoT.
                # (Open LLM Leaderboard v2 leaderboard_mmlu_pro loglikelihood acc for reference: 56.67.)
                score=EvalTaskScore(
                    published_score=69.0,
                    published_score_ref="https://arxiv.org/abs/2412.15115 (Qwen2.5 Technical Report, Table 7: Qwen2.5-32B-Instruct, MMLU-Pro)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,custom-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="meta-llama/Llama-3.1-70B-Instruct",
        tasks=[
            EvalTask(
                task_name="meta_ifeval",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=87.5,
                    published_score_ref="https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct#instruction-tuned-models",
                    score_func=score_task_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                            "inst_level_strict_acc,none",
                            "prompt_level_loose_acc,none",
                            "inst_level_loose_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="meta_gpqa_cot",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=46.7,
                    published_score_ref="https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct#instruction-tuned-models",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,strict-match",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="meta-llama/Llama-3.1-8B-Instruct",
        tasks=[
            EvalTask(
                task_name="meta_ifeval",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=80.4,
                    published_score_ref="https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct#instruction-tuned-models",
                    gpu_reference_score=81.38,
                    score_func=score_task_keys_mean,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                            "inst_level_strict_acc,none",
                            "prompt_level_loose_acc,none",
                            "inst_level_loose_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="meta_gpqa_cot",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=30.4,
                    published_score_ref="https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct#instruction-tuned-models",
                    gpu_reference_score=28.34,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,strict-match",
                        ],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="longbench_code_e",
                min_context_required=16384,
                apply_chat_template=False,
                gen_kwargs={"stream": "False", "temperature": 0, "max_gen_toks": 512},
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=48.12,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/1948#issuecomment-3821456040",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["score,none"],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="longbench_fewshot_e",
                min_context_required=16384,
                apply_chat_template=False,
                gen_kwargs={"stream": "False", "temperature": 0, "max_gen_toks": 512},
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=63.34,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/1948#issuecomment-3821456040",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["score,none"],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="longbench_multi_e",
                min_context_required=16384,
                apply_chat_template=False,
                gen_kwargs={"stream": "False", "temperature": 0, "max_gen_toks": 512},
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=20.84,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/1948#issuecomment-3821456040",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["score,none"],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="longbench_single_e",
                min_context_required=16384,
                apply_chat_template=False,
                gen_kwargs={"stream": "False", "temperature": 0, "max_gen_toks": 512},
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=22.22,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/1948#issuecomment-3821456040",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["score,none"],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="longbench_summarization_e",
                min_context_required=16384,
                apply_chat_template=False,
                gen_kwargs={"stream": "False", "temperature": 0, "max_gen_toks": 512},
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=26.09,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/1948#issuecomment-3821456040",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["score,none"],
                        "unit": "percent",
                    },
                ),
            ),
            EvalTask(
                task_name="longbench_synthetic_e",
                min_context_required=16384,
                apply_chat_template=False,
                gen_kwargs={"stream": "False", "temperature": 0, "max_gen_toks": 512},
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=14.86,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/1948#issuecomment-3821456040",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["score,none"],
                        "unit": "percent",
                    },
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="stabilityai/stable-diffusion-xl-base-1.0",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=14.0,
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="stabilityai/stable-diffusion-3.5-large",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=14.0,
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="stabilityai/stable-diffusion-xl-base-1.0-img-2-img",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=14.0,
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=14.0,
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen-Image-Edit-2511",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=14.0,
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="black-forest-labs/FLUX.2-klein-4B",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=14.0,
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="black-forest-labs/flux-3-image-klein",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=14.0,
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="ideogram-ai/ideogram-4",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=14.0,
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="black-forest-labs/FLUX.1-dev",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=14.0,
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="black-forest-labs/FLUX.1-schnell",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=14.0,
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Motif-Technologies/Motif-Image-6B-Preview",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=14.0,
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Tongyi-MAI/Z-Image-Turbo",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=14.0,
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="openai/whisper-large-v3",
        tasks=[
            EvalTask(
                task_name="librispeech_test_other",
                eval_class="whisper_tt",
                batch_size=1,
                max_concurrent=1,
                apply_chat_template=False,
                workflow_venv_type=WorkflowVenvType.EVALS_AUDIO,
                score=EvalTaskScore(
                    published_score=(100 - 3.91),
                    published_score_ref="https://huggingface.co/spaces/hf-audio/open_asr_leaderboard",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "wer,none",
                        ],
                        "unit": "WER",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.20,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            )
        ],
    ),
    EvalConfig(
        hf_model_repo="distil-whisper/distil-large-v3",
        tasks=[
            EvalTask(
                task_name="librispeech_test_other",
                eval_class="whisper_tt",
                batch_size=1,
                max_concurrent=1,
                apply_chat_template=False,
                workflow_venv_type=WorkflowVenvType.EVALS_AUDIO,
                score=EvalTaskScore(
                    published_score=(100 - 5.19),
                    gpu_reference_score=(100 - 5.1208),
                    published_score_ref="https://huggingface.co/spaces/hf-audio/open_asr_leaderboard",
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/194#issuecomment-2791159501",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "wer,none",
                        ],
                        "unit": "WER",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.50,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            )
        ],
    ),
    # VIDEO models (Mochi, Wan2.2 T2V/I2V) are served by the v2 engine (routed
    # via workflows/workflow_dispatch.can_dispatch_to_engine); the actual eval runs in v2's
    # test_module, and ModelType.VIDEO is not in EVAL_TASK_TYPES (evals/run_evals.py),
    # so the v1 lm-eval path never dispatches this "load_video" task and the
    # workflow_venv_type below is never provisioned for video. These entries must
    # still exist: workflows/validate_setup.py asserts every EVALS/RELEASE model
    # is registered in EVAL_CONFIGS *before* v2 routing, so removing them breaks
    # `run.py --workflow evals/release` for video at the validation gate.
    EvalConfig(
        hf_model_repo="genmo/mochi-1-preview",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=72.0,
                    published_score_ref="https://arxiv.org/abs/1801.04381",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    # Wan2.2 has no published score for this CLIP eval (the 72.0 these entries
    # carried cited MobileNetV2, arXiv 1801.04381). Placeholders until the GPU
    # reference dataset lands: fill gpu_reference_score / _ref from it, and the
    # clip_valid_range in model_accuracy_reference.json that actually gates.
    EvalConfig(
        hf_model_repo="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Wan-AI/Wan2.2-T2V-A14B-Diffusers-Multihost4",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    # I2V is graded by VBench against the GPU references, not by this score
    # (test_module/eval_tests/video_eval_tests._i2v_eval_block).
    EvalConfig(
        hf_model_repo="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Wan-AI/Wan2.2-I2V-A14B-Diffusers-Multihost4",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    # LTX-2.3 distilled and MiniMax-H3 have no GPU reference clips yet, so their
    # eval generates its clips, keeps them with the run and reports CLIP
    # ungraded (no clip_valid_range in model_accuracy_reference.json). run.py
    # needs an entry here to start a release run at all.
    EvalConfig(
        hf_model_repo="Lightricks/LTX-2.3-distilled",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    # The Wan2.2 I2V fine-tunes have no GPU reference clips: VBench scores their
    # eval clips ungraded.
    EvalConfig(
        hf_model_repo="Wan-AI/Wan2.2-I2V-AniSora-V3.2",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Wan-AI/Wan2.2-I2V-Distill-LightX2V",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Wan-AI/Wan2.2-I2V-Lightning",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Wan-AI/Wan2.2-I2V-LoRA",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="MiniMaxAI/MiniMax-H3-FL2VA",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="MiniMaxAI/MiniMax-H3-Ref2VA",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="MiniMaxAI/MiniMax-H3-FL2VA-LightX2V",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="MiniMaxAI/MiniMax-H3-FL2VA-LightX2V-Multihost4",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="MiniMaxAI/MiniMax-H3-Ref2VA-LightX2V",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="MiniMaxAI/MiniMax-H3-FL2VA-HyperFlow",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="MiniMaxAI/MiniMax-H3-T2VA-FastH3",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="MiniMaxAI/MiniMax-H3-Ref2VA-HyperFlow",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="MiniMaxAI/MiniMax-H3-Ref2VA-FastH3-Omni",
        tasks=[
            EvalTask(
                task_name="load_video",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-Coder-32B-Instruct",
        tasks=[
            EvalTask(
                task_name="mbpp_instruct",
                gpu_reference_requested="published 90.2 is EvalPlus MBPP (378 problems, 0-shot), not TTIS mbpp_instruct",
                allow_code_execution=True,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=90.2,
                    published_score_ref="https://qwen.ai/blog?id=60a9025af59d5f27f1d4f0cc149725393e5f9130&from=research.research-list",
                    gpu_reference_score=68.8,
                    gpu_reference_score_ref="A100 GPU benchmark results",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "pass_at_1,extract_code",
                        ],
                        "unit": "percent",
                    },
                ),
                apply_chat_template=True,
                batch_size=16,
                gen_kwargs={
                    "max_gen_toks": "256",
                    "do_sample": "false",
                    "stream": "false",
                },
            ),
            EvalTask(
                task_name="humaneval_instruct",
                allow_code_execution=True,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=92.7,
                    published_score_ref="https://qwen.ai/blog?id=60a9025af59d5f27f1d4f0cc149725393e5f9130&from=research.research-list",
                    gpu_reference_score=92.68,
                    gpu_reference_score_ref="A100 GPU benchmark results",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "pass@1,create_test",
                        ],
                        "unit": "percent",
                    },
                ),
                apply_chat_template=True,
                batch_size=16,
                gen_kwargs={
                    "max_gen_toks": "256",
                    "do_sample": "false",
                    "stream": "false",
                },
            ),
            # EvalTask(
            #     task_name="livecodebench",
            #     workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
            #     score=EvalTaskScore(
            #         published_score=31.4,
            #         published_score_ref="https://qwen.ai/blog?id=60a9025af59d5f27f1d4f0cc149725393e5f9130&from=research.research-list",
            #         gpu_reference_score=42.46,
            #         gpu_reference_score_ref="A100 GPU benchmark results",
            #         score_func=score_task_single_key,
            #         score_func_kwargs={
            #             "result_keys": [
            #                 "acc",
            #             ],
            #             "unit": "percent",
            #         },
            #     ),
            #     apply_chat_template=True,
            #     model_kwargs={
            #         "timeout": "9999",
            #     },
            #     batch_size=16,
            # ),
        ],
    ),
    # Quetzal (impl=quetzal) row on P300X2; tasks copied from Qwen/Qwen2.5-Coder-32B-Instruct; targets TBD until a GPU reference is measured.
    # Quetzal (impl=quetzal) row on P300X2; tasks copied from Qwen/Qwen2.5-Coder-32B-Instruct; targets TBD until a GPU reference is measured.
    EvalConfig(
        hf_model_repo="deepseek-ai/deepseek-coder-1.3b-instruct",
        tasks=[
            EvalTask(
                task_name="mbpp_instruct",
                allow_code_execution=True,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=49.4,
                    published_score_ref="https://arxiv.org/abs/2401.14196 (DeepSeek-Coder paper, Table 3: Multilingual HumanEval and MBPP, DeepSeek-Coder-Instruct 1.3B, MBPP)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "pass_at_1,extract_code",
                        ],
                        "unit": "percent",
                    },
                ),
                apply_chat_template=True,
                batch_size=16,
                gen_kwargs={
                    "max_gen_toks": "256",
                    "do_sample": "false",
                    "stream": "false",
                },
            ),
            EvalTask(
                task_name="humaneval_instruct",
                allow_code_execution=True,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=65.2,
                    published_score_ref="https://arxiv.org/abs/2401.14196 (DeepSeek-Coder paper, Table 3: Multilingual HumanEval and MBPP, DeepSeek-Coder-Instruct 1.3B, HumanEval Python)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "pass@1,create_test",
                        ],
                        "unit": "percent",
                    },
                ),
                apply_chat_template=True,
                batch_size=16,
                gen_kwargs={
                    "max_gen_toks": "256",
                    "do_sample": "false",
                    "stream": "false",
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen2.5-Coder-7B-Instruct",
        tasks=[
            EvalTask(
                task_name="mbpp_instruct",
                allow_code_execution=True,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                # NA: the Qwen2.5-Coder Technical Report's Table 16 MBPP (83.5) is EvalPlus MBPP: the 378-problem
                # sanitized subset, prompted 0-shot. TTIS mbpp_instruct runs the full 500-problem MBPP test split 3-shot,
                # a different problem set and prompt (the same tables put DS-Coder-1.3B-Instruct at 65.3 on EvalPlus MBPP
                # versus 49.4 on the 500-problem MBPP in the DeepSeek-Coder paper). No comparable published number.
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=72.60,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6143292304",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "pass_at_1,extract_code",
                        ],
                        "unit": "percent",
                    },
                ),
                apply_chat_template=True,
                batch_size=16,
                gen_kwargs={
                    "max_gen_toks": "256",
                    "do_sample": "false",
                    "stream": "false",
                },
            ),
            EvalTask(
                task_name="humaneval_instruct",
                allow_code_execution=True,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=88.4,
                    published_score_ref="https://arxiv.org/abs/2409.12186 (Qwen2.5-Coder Technical Report, Table 16)",
                    gpu_reference_score=82.93,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5353#issuecomment-6143292304",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "pass@1,create_test",
                        ],
                        "unit": "percent",
                    },
                ),
                apply_chat_template=True,
                batch_size=16,
                gen_kwargs={
                    "max_gen_toks": "256",
                    "do_sample": "false",
                    "stream": "false",
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="BAAI/bge-large-en-v1.5",
        tasks=[
            EvalTask(
                task_name="embedding",
                workflow_venv_type=WorkflowVenvType.EVALS_META,  # Using META as a placeholder
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=85.2,
                    published_score_ref="https://huggingface.co/BAAI/bge-large-en-v1.5",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="BAAI/bge-m3",
        tasks=[
            EvalTask(
                task_name="embedding",
                workflow_venv_type=WorkflowVenvType.EVALS_EMBEDDING,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score="",
                    published_score_ref="",
                    gpu_reference_score=0.7873,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/2892",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-Embedding-8B",
        tasks=[
            EvalTask(
                task_name="embedding",
                workflow_venv_type=WorkflowVenvType.EVALS_EMBEDDING,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=70.58,
                    published_score_ref="https://huggingface.co/Qwen/Qwen3-Embedding-8B",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-Embedding-4B",
        tasks=[
            EvalTask(
                task_name="embedding",
                workflow_venv_type=WorkflowVenvType.EVALS_EMBEDDING,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=85.2,
                    published_score_ref="https://huggingface.co/Qwen/Qwen3-Embedding-4B",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-Embedding-0.6B",
        tasks=[
            EvalTask(
                task_name="embedding",
                workflow_venv_type=WorkflowVenvType.EVALS_EMBEDDING,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=64.33,
                    published_score_ref="https://huggingface.co/Qwen/Qwen3-Embedding-0.6B",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="resnet-50",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=76.1,
                    published_score_ref="https://pytorch.org/vision/stable/models.html#torchvision.models.resnet50",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="vovnet",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=76.9,
                    published_score_ref="https://arxiv.org/abs/1904.09730",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="mobilenetv2",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=72.0,
                    published_score_ref="https://arxiv.org/abs/1801.04381",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="segformer",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref="https://arxiv.org/abs/2105.15203",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="unet",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref="https://arxiv.org/abs/1505.04597",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="vit",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref="https://arxiv.org/abs/2010.11929",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="efficientnet",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=84.3,
                    published_score_ref="https://arxiv.org/abs/1905.11946",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="yolox_nano",
        tasks=[
            EvalTask(
                task_name="load_image",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=25.8,
                    published_score_ref="https://arxiv.org/abs/2107.08430",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="propritery/tts-2",
        tasks=[
            EvalTask(
                # Same prompt sent many times, every response transcribed by Whisper
                # (test_module/eval_tests/tts_correctness_test.py). Score is the % of
                # responses that pass; any failure is a FAIL.
                task_name="tts_correctness",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                # tts_api also routes the benchmark to the chunk-aware load sweep.
                model_kwargs={
                    "tts_api": "tt_tts",
                    "refs": 5,
                    "requests": 100,
                    "concurrency": 100,
                    "max_wer": 0.05,
                },
                score=EvalTaskScore(
                    published_score=100.0,
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="microsoft/speecht5_tts",
        tasks=[
            EvalTask(
                task_name="tts_generation",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=14.0,
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
            ),
        ],
    ),
    # Calibrated on N150, 1.7B, seed 0: SECS 0.962, margin +0.128, UTMOS 4.505 / 4.145 / 4.420 (Base / CustomVoice / VoiceDesign).
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        tasks=[
            EvalTask(
                task_name="tts_speaker_similarity",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=96.2,  # 100 * mean SECS
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
                model_kwargs={
                    "tts_api": "qwen3_cpp",
                    "qwen3_release": "base",
                    "clone_mode": "voice_only",
                    "language": "English",
                    "min_reference_seconds": 3,
                    "max_reference_seconds": 12,
                    "secs_baseline": "cross_speaker",
                    "secs_floor": 0.90,
                    "margin_threshold": 0.06,
                },
            ),
            EvalTask(
                task_name="tts_naturalness",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=87.6,  # (mean UTMOS - 1) / 4 * 100
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
                model_kwargs={
                    "tts_api": "qwen3_cpp",
                    "qwen3_release": "base",
                    "clone_mode": "voice_only",
                    "language": "English",
                    "min_reference_seconds": 3,
                    "max_reference_seconds": 12,
                    "utmos_threshold": 4.2,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        tasks=[
            EvalTask(
                task_name="tts_naturalness",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=78.6,  # (mean UTMOS - 1) / 4 * 100
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
                model_kwargs={
                    "tts_api": "qwen3_cpp",
                    "qwen3_release": "custom_voice",
                    "speaker": "ryan",
                    "language": "English",
                    # Same texts as the Base battery.
                    "min_reference_seconds": 3,
                    "max_reference_seconds": 12,
                    "utmos_threshold": 3.85,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        tasks=[
            EvalTask(
                task_name="tts_naturalness",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=85.5,  # (mean UTMOS - 1) / 4 * 100
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
                model_kwargs={
                    "tts_api": "qwen3_cpp",
                    "qwen3_release": "voice_design",
                    "description": "A calm adult male voice, speaking clearly at a moderate pace.",
                    "language": "English",
                    # Same texts as the Base battery.
                    "min_reference_seconds": 3,
                    "max_reference_seconds": 12,
                    "utmos_threshold": 4.1,
                },
            ),
        ],
    ),
    # Calibrated on N150, 0.6B, seed 0: SECS 0.954, margin +0.138, UTMOS 4.511 / 4.197 (Base / CustomVoice).
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        tasks=[
            EvalTask(
                task_name="tts_speaker_similarity",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=95.4,  # 100 * mean SECS
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
                model_kwargs={
                    "tts_api": "qwen3_cpp",
                    "qwen3_release": "base",
                    "clone_mode": "voice_only",
                    "language": "English",
                    "min_reference_seconds": 3,
                    "max_reference_seconds": 12,
                    "secs_baseline": "cross_speaker",
                    "secs_floor": 0.88,
                    "margin_threshold": 0.07,
                },
            ),
            EvalTask(
                task_name="tts_naturalness",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=87.8,  # (mean UTMOS - 1) / 4 * 100
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
                model_kwargs={
                    "tts_api": "qwen3_cpp",
                    "qwen3_release": "base",
                    "clone_mode": "voice_only",
                    "language": "English",
                    "min_reference_seconds": 3,
                    "max_reference_seconds": 12,
                    "utmos_threshold": 4.2,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        tasks=[
            EvalTask(
                task_name="tts_naturalness",
                workflow_venv_type=WorkflowVenvType.EVALS_META,
                include_path="work_dir",
                max_concurrent=None,
                apply_chat_template=False,
                score=EvalTaskScore(
                    published_score=79.9,  # (mean UTMOS - 1) / 4 * 100
                    published_score_ref="",
                    score_func=lambda results: 0.0,
                ),
                model_kwargs={
                    "tts_api": "qwen3_cpp",
                    "qwen3_release": "custom_voice",
                    "speaker": "ryan",
                    "language": "English",
                    # Same texts as the Base battery.
                    "min_reference_seconds": 3,
                    "max_reference_seconds": 12,
                    "utmos_threshold": 3.9,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="openai/gpt-oss-20b",
        tasks=[
            EvalTask(
                # lm-eval's aime25 prompt and settings, graded like the GPU reference (OpenAI's gpt_oss.evals):
                # a correct integer written outside \boxed{} counts, as it did for the reference.
                task_name="aime25_openai",
                include_path=_GPT_OSS_LM_EVAL_TASKS,
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 0.05,  # 30 samples * 0.05 ~= 1 sample
                    EvalLimitMode.CI_NIGHTLY: 0.2,  # 30 samples * 0.2 = 6 samples
                },
                score=EvalTaskScore(
                    published_score=91.7,  # AIME 2025 score (without tools)
                    published_score_ref="https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf",
                    gpu_reference_score=88.8,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/1323#issuecomment-3842033753",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                use_chat_api=True,
                max_concurrent=16,
                model_kwargs={
                    "timeout": "7200",
                },
                gen_kwargs={
                    "reasoning_effort": "high",
                    "do_sample": "true",
                    "temperature": 1.0,
                    "max_gen_toks": 64 * 1024,
                },
                # QuietBox 2 runs aime25 the way the GPU reference was measured (OpenAI's
                # gpt_oss.evals harness: max_tokens 131072, no stop strings). At 64K tokens
                # 8 of 30 answers ran out of budget mid-reasoning, and the task's stop
                # string "Question:" cut one inside its reasoning. max_gen_toks is clamped
                # to max_context minus the prompt reserve; "stop": [] replaces the task's
                # until list in every request.
                device_overrides={
                    "P300X2": {
                        "gen_kwargs": {
                            "reasoning_effort": "high",
                            "do_sample": "true",
                            "temperature": 1.0,
                            "max_gen_toks": 128 * 1024,
                        },
                        "request_body": {"stop": []},
                    },
                },
            ),
            EvalTask(
                task_name="gpqa_diamond_cot_zeroshot",
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 0.006,  # 198 samples * 0.006 ~= 1 sample
                    EvalLimitMode.CI_NIGHTLY: 0.035,  # 198 samples * 0.035 ~= 6 samples
                },
                score=EvalTaskScore(
                    published_score=71.5,  # GPQA Diamond score (without tools)
                    published_score_ref="https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf",
                    gpu_reference_score=72.8,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/1323#issuecomment-3848121656",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,flexible-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                use_chat_api=True,
                max_concurrent=16,
                model_kwargs={
                    "timeout": "7200",
                },
                gen_kwargs={
                    "reasoning_effort": "high",
                    "do_sample": "true",
                    "temperature": 1.0,
                    "max_gen_toks": 64 * 1024,
                },
                # QuietBox 2 runs gpqa the way the GPU reference was measured (OpenAI's gpt_oss.evals harness:
                # max_tokens 131072, no stop strings), as aime25 above. At 64K tokens 33 of 198 answers ran out of
                # budget mid-reasoning (2026-10-29).
                device_overrides={
                    "P300X2": {
                        "gen_kwargs": {
                            "reasoning_effort": "high",
                            "do_sample": "true",
                            "temperature": 1.0,
                            "max_gen_toks": 128 * 1024,
                        },
                        "request_body": {"stop": []},
                    },
                },
            ),
            EvalTask(
                task_name="mmlu_generative",  # base MMLU task in lm-eval-harness uses loglikelihood evaluation
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 0.000063,  # 15,908 samples * 0.00006286 ~= 1 sample per sub-task
                    EvalLimitMode.CI_NIGHTLY: 0.15,  # 15% of 15,902 samples ~= 42 samples per sub-task
                },
                score=EvalTaskScore(
                    published_score=80.4,  # MMLU score "low" reasoning level (without tools)
                    published_score_ref="https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf",
                    gpu_reference_score=80.4,  # TODO: MEASURE THIS https://github.com/tenstorrent/tt-inference-server/issues/1323
                    gpu_reference_score_ref="DUMMY VALUE",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,get_response",
                        ],
                        "unit": "percent",
                    },
                ),
                use_chat_api=True,
                max_concurrent=128,
                model_kwargs={
                    "timeout": "7200",
                },
                gen_kwargs={
                    "reasoning_effort": "low",
                    "do_sample": "true",
                    "temperature": 1.0,
                    "max_gen_toks": 64 * 1024,
                    "until": ["</s>"],
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="openai/gpt-oss-120b",
        tasks=[
            EvalTask(
                task_name="aime25",
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 0.05,  # 30 samples * 0.05 ~= 1 sample
                    EvalLimitMode.CI_NIGHTLY: 0.50,  # 30 samples * 0.5 = 15 samples
                },
                score=EvalTaskScore(
                    published_score=92.5,  # AIME 2025 score (without tools)
                    published_score_ref="https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf",
                    gpu_reference_score=90.4,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/1322#issuecomment-3801635211",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                use_chat_api=True,
                capture_reasoning=True,
                # 4, not 32: the wall-clock budget below was measured at 4 clients (Shield run 37996687040,
                # TTIS ref e5325c11, lm_eval num_concurrent=4). With a 131072-token KV pool about one
                # 123k-token generation fits resident, so 32 deep-reasoning clients mostly preempt.
                max_concurrent=4,
                model_kwargs={
                    # Whole-request budget, NOT an idle timer. The pinned harness builds
                    # its session as ClientTimeout(total=self.timeout)
                    # (lm_eval/models/api_models.py:808 -- the only ClientTimeout in the
                    # package; there is no sock_read/sock_connect knob), so this bounds
                    # the entire request including reading the full streamed body.
                    # "stream": "true" does NOT make it reset per chunk.
                    #
                    # So this field cannot be repurposed for stall detection: any value
                    # short enough to notice a dead server also truncates a healthy long
                    # generation. That job belongs to wall_clock_timeout_seconds below,
                    # which bounds the TASK rather than the request.
                    #
                    # Keep the request budget at the task budget so the task deadline is
                    # always the binding failure mode. Shield run 38056762498 measured
                    # one healthy streamed AIME request reaching the old 14400s total
                    # timeout; lm-eval kept its partial output, reported one failed
                    # prompt, and still scored the task PASS. That is not a clean full
                    # eval. With this value a healthy long request can finish; a real
                    # hang is killed by wall_clock_timeout_seconds below and the whole
                    # task reports incomplete instead of scoring partial text.
                    "timeout": "36000",
                },
                gen_kwargs={
                    # lm-eval-harness' SSE consumer only parses
                    # /v1/completions chunks, not /v1/chat/completions; keep
                    # stream=false to avoid empty resps + KeyError: 'message'.
                    "stream": "true",
                    "reasoning_effort": "high",
                    "do_sample": "true",
                    "temperature": 1.0,
                    # Must stay strictly below max_context (131072); equal
                    # values leave zero headroom, the Harmony path schedules
                    # a 1-token prefill, and every response comes back empty.
                    "max_gen_toks": 120 * 1024,
                },
                # The actual bound, and the only one here that can detect a hung run
                # without truncating a generation: it bounds the TASK, not the request.
                # On deadline the owned POSIX process group is killed and the task
                # reports rc=124 as incomplete -- never scored as a pass -- so the run
                # continues to the next task and still produces a report, instead of
                # reaching on-dispatch.yml's 1080-minute cap and being cancelled with no
                # verdict and no artifacts (35299987641, 35656042558, 36374616815).
                # Sized from Shield run 37996687040 (QB2, limited): 14/15 samples in 10136 s, the 15th ~75k
                # tokens deep at 19 tok/s, so 15 ~= 12,700 s and the full 30 ~= 25,400 s; x1.4 margin.
                wall_clock_timeout_seconds=36000,
            ),
            EvalTask(
                task_name="gpqa_diamond_cot_zeroshot",
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 0.006,  # 198 samples * 0.006 ~= 1 sample
                    EvalLimitMode.CI_NIGHTLY: 0.035,  # 198 samples * 0.035 ~= 6 samples
                },
                score=EvalTaskScore(
                    published_score=80.1,  # GPQA Diamond score (without tools)
                    published_score_ref="https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf",
                    gpu_reference_score=79.7,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/1322#issuecomment-3801635211",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,flexible-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                use_chat_api=True,
                capture_reasoning=True,
                # 4, not 32: the wall-clock budget below was measured at 4 clients (Shield run 37996687040,
                # TTIS ref e5325c11, lm_eval num_concurrent=4). With a 131072-token KV pool about one
                # 123k-token generation fits resident, so 32 deep-reasoning clients mostly preempt.
                max_concurrent=4,
                model_kwargs={
                    # Whole-request budget, NOT an idle timer. The pinned harness builds
                    # its session as ClientTimeout(total=self.timeout)
                    # (lm_eval/models/api_models.py:808 -- the only ClientTimeout in the
                    # package; there is no sock_read/sock_connect knob), so this bounds
                    # the entire request including reading the full streamed body.
                    # "stream": "true" does NOT make it reset per chunk.
                    #
                    # So this field cannot be repurposed for stall detection: any value
                    # short enough to notice a dead server also truncates a healthy long
                    # generation. That job belongs to wall_clock_timeout_seconds below,
                    # which bounds the TASK rather than the request.
                    #
                    # Match the task budget for the same reason as AIME above: the task
                    # deadline must report a hang as incomplete before lm-eval can score
                    # a timeout's partial streamed output.
                    "timeout": "42000",
                },
                gen_kwargs={
                    "stream": "true",
                    "reasoning_effort": "high",
                    "do_sample": "true",
                    "temperature": 1.0,
                    "max_gen_toks": 120 * 1024,
                },
                # The actual bound, and the only one here that can detect a hung run
                # without truncating a generation: it bounds the TASK, not the request.
                # On deadline the owned POSIX process group is killed and the task
                # reports rc=124 as incomplete -- never scored as a pass -- so the run
                # continues to the next task and still produces a report, instead of
                # reaching on-dispatch.yml's 1080-minute cap and being cancelled with no
                # verdict and no artifacts (35299987641, 35656042558, 36374616815).
                # Slower of two measured QB2 rates: 7 samples / 498 s (run 37996687040) and 48/198 in
                # 8100 s (run 37097968441) -> 0.0059 samples/s, 198 ~= 33,600 s; x1.25 margin.
                wall_clock_timeout_seconds=42000,
            ),
            EvalTask(
                task_name="mmlu_generative",  # base MMLU task in lm-eval-harness uses loglikelihood evaluation
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 0.000063,  # 15,908 samples * 0.00006286 ~= 1 sample per sub-task
                    EvalLimitMode.CI_NIGHTLY: 0.15,  # 15% of 15,902 samples ~= 42 samples per sub-task
                },
                score=EvalTaskScore(
                    published_score=85.9,  # MMLU score "low" reasoning level (without tools)
                    published_score_ref="https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf",
                    gpu_reference_score=85.9,  # TODO: MEASURE THIS https://github.com/tenstorrent/tt-inference-server/issues/1322
                    gpu_reference_score_ref="DUMMY VALUE",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,get_response",
                        ],
                        "unit": "percent",
                    },
                ),
                use_chat_api=True,
                max_concurrent=128,
                model_kwargs={
                    "timeout": "7200",
                },
                gen_kwargs={
                    "stream": "false",
                    "reasoning_effort": "low",
                    "do_sample": "true",
                    "temperature": 1.0,
                    "max_gen_toks": 64 * 1024,
                    "until": ["</s>"],
                },
                # 0.15-limited QB2 run (37996687040) took 2940 s, so full ~= 19,600 s; x1.3 margin.
                wall_clock_timeout_seconds=25600,
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="tiiuae/Falcon3-7B-Instruct",
        tasks=[
            EvalTask(
                task_name="ifeval",
                score=EvalTaskScore(
                    published_score=76.5,
                    published_score_ref="https://huggingface.co/tiiuae/Falcon3-7B-Instruct",
                    gpu_reference_score=72.79,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4733",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "prompt_level_strict_acc,none",
                            "inst_level_strict_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="gpqa_diamond_generative_n_shot",
                num_fewshot=5,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=43.43,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/4733",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,flexible-extract",
                        ],
                        "unit": "percent",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="Qwen/Qwen3.8-27B",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=89.2,
                    published_score_ref="https://huggingface.co/Qwen/Qwen3.8-27B",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=5,
                use_chat_api=True,
                model_kwargs={
                    "max_length": 262144,
                    "timeout": 7200,
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 80 * 1024,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 10,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="terminal_bench_2_1",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=73.0,
                    published_score_ref="https://huggingface.co/Qwen/Qwen3.8-27B",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2-1",
                    agent="terminus-2",
                    n_concurrent_trials=10,
                    n_attempts=1,
                    n_tasks=89,
                    agent_timeout_sec=6 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 160 * 1024,
                            "max_output_tokens": 16 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 16 * 1024,
                            "timeout": 60 * 60,
                            "extra_body": {
                                "top_k": 20,
                                "chat_template_kwargs": {"reasoning_effort": "medium"},
                            },
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/break-filter-js-from-html",
                            "terminal-bench/cobol-modernization",
                            "terminal-bench/compile-compcert",
                            "terminal-bench/feal-differential-cryptanalysis",
                            "terminal-bench/qemu-startup",
                            "terminal-bench/caffe-cifar-10",
                            "terminal-bench/password-recovery",
                            "terminal-bench/portfolio-optimization",
                            "terminal-bench/hf-model-inference",
                            "terminal-bench/financial-document-processor",
                        ],
                    },
                ),
                limit_samples_map={EvalLimitMode.SMOKE_TEST: 5},
            ),
            EvalTask(
                task_name="swe_bench_verified",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=61.7,
                    published_score_ref="QB2 requirements (SWE-bench Pro reference; provisional for Verified)",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=HarborEvalConfig(
                    dataset="swebench-verified",
                    agent="mini-swe-agent",
                    n_concurrent_trials=5,
                    n_attempts=1,
                    n_tasks=None,
                    agent_timeout_sec=6 * 60 * 60,
                    llm_timeout_sec=60 * 60,
                    agent_kwargs={
                        "version": MINI_SWE_AGENT_VERSION,
                        "max_tokens": 32 * 1024,
                        "config": {
                            "model": {
                                "model_kwargs": {
                                    "temperature": 1.0,
                                    "top_p": 0.95,
                                    "extra_body": {"top_k": 20},
                                }
                            }
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "django__django-11299",
                            "astropy__astropy-14096",
                            "matplotlib__matplotlib-25332",
                            "sympy__sympy-13551",
                            "scikit-learn__scikit-learn-14629",
                        ],
                    },
                ),
                limit_samples_map={EvalLimitMode.SMOKE_TEST: 5},
            ),
            EvalTask(
                # ChartQA Pro (ahmed-masry/ChartQAPro, 1,948 questions over 1,341
                # charts): image eval, relaxed accuracy. Runs on the GPU reference
                # row only: the TT rows serve the text decoder and skip image
                # tasks (llm_module/eval_configs.py). Our lmms-eval pin (v0.4.1)
                # predates the task, so it is vendored: lmms-eval v0.7.4's task
                # with the paper's per-type prompts and official scoring (as
                # VLMEvalKit runs it), comparable with published numbers.
                eval_class="openai_compatible",
                task_name="chartqapro",
                include_path=_CHARTQAPRO_LMMS_EVAL_TASKS,
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                # Thinking stays on (the serving default), as Qwen reports its
                # scores. The reasoning comes back separately and is not scored;
                # the official prompts ask for the final answer only, scored
                # as-is (relaxed_overall). relaxed_overall_extracted re-scores
                # the answer pulled out of any extra text, to show how often a
                # reply carried some.
                # One batch for the whole run. lmms-eval's openai_compatible
                # client waits for every request of a batch before sending the
                # next, and with thinking on one long answer stalls the batch
                # (16-request batches kept the server at 1-3 running). Within a
                # batch it keeps up to 32 requests in flight (its fixed thread
                # pool), so a batch larger than the 1,948 questions means 32 in
                # flight throughout, with vLLM scheduling them. The client
                # ignores num_concurrent, so on a device the eval command
                # clamps the batch to its max_concurrency, the only bound on
                # the requests in flight there.
                batch_size=2048,
                max_concurrent=32,
                score=EvalTaskScore(
                    # Qwen does not publish ChartQA Pro for Qwen3.8 (Mistral
                    # publishes it for Mistral Large 4, 63.1): graded against a
                    # same-protocol GPU reference.
                    published_score=None,
                    published_score_ref=None,
                    # Full 1,948 questions, 1x H100 NVL, vLLM 0.17.0, this
                    # config (thinking on, 32K budget); relaxed_overall_extracted
                    # 68.45. Per type: factoid 66.3, multi choice 83.2, fact
                    # checking 77.8, hypothetical 70.1, conversational 57.5.
                    gpu_reference_score=68.39,
                    gpu_reference_score_ref="Local H100 NVL run 2026-12-03 (lmms-eval 20261203_164437_results.json)",
                    mode_reference_scores={
                        # The same run's first 390 shuffled docs (lmms-eval
                        # rounds --limit 0.2 up: ceil(0.2 * 1948) = 390).
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=70.86,
                            ref="First 390 docs of the 2026-12-03 H100 NVL full run",
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["relaxed_overall,none"],
                        "unit": "percent",
                    },
                ),
                # One attempt per question; lmms-eval's "timeout" model arg is
                # only the sleep between its retries, so the real HTTP timeout
                # (SDK default 600 s) is set here.
                model_kwargs={
                    "max_retries": 1,
                },
                request_timeout=3600,
                gen_kwargs={
                    "stream": "False",
                    # lmms-eval's openai_compatible client caps max_new_tokens at
                    # 4096 and sends only max_tokens and temperature; the
                    # request_body below rides in the SDK's extra_body, which
                    # wins over both.
                    "max_new_tokens": "4096",
                    "temperature": "1.0",
                },
                # Model-card thinking-mode sampling. The task's own 128-token
                # budget would end every answer mid-thought, so allow 32K.
                request_body={
                    "max_tokens": 32 * 1024,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 20,
                },
                # CI takes lmms-eval's first 20% (--limit takes the first N docs),
                # about 390 questions; SMOKE about 20.
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                # CWE-bench v2 public set (Collinear AI, https://cwe-bench.com):
                # 100 audit-and-patch tasks over 91 CWEs in C/C++, Go, Java,
                # JS/TS, Python and Rust. The agent gets a repository checkout and
                # one instruction to audit and fix it; deterministic verifiers
                # check the exploit is blocked and behaviour is preserved.
                # Artificial Analysis's CWE-Bench-AA (Cyber Index) runs the same
                # benchmark on Collinear's private held-out tasks, so scores here
                # are not comparable to AA's. Downloaded from the gated HF dataset
                # (llm_module/agentic/cwe_bench.py).
                task_name="cwe_bench",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    # No published Qwen3.8 CWE-bench score: GPU-reference graded.
                    published_score=None,
                    published_score_ref=None,
                    # 37/100 tasks passed by the verifier (score_all_trials
                    # below). Harbor's own summary said 34.7 (25/72): it
                    # dropped 28 finished trials it mislabelled as rate-limit,
                    # network or authentication errors. By language: Rust 4/5,
                    # C 5/10, C++ 6/13, Go 10/27, Java 5/15, JS 4/14,
                    # Python 3/10, TS 0/3. 18 trials hit the 1 h limit.
                    gpu_reference_score=37.0,
                    gpu_reference_score_ref=(
                        "Local H100 NVL (310 W cap) run 2026-12-03, vLLM 0.32.0 "
                        "+ MTP (3 tokens) + FP8 KV cache, 4 concurrent "
                        "(job cwe_bench_20261203T134407)"
                    ),
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=45.0,
                            ref=(
                                "First 20 tasks (all C/C++) of the 2026-12-03 "
                                "H100 NVL full run: 9/20"
                            ),
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=HarborEvalConfig(
                    dataset="collinear-ai/cwe-bench",
                    # The CWE-bench leaderboard runs open-weight models (GLM-5.3,
                    # Qwen3.8-Max, Mistral Large 4) in opencode.
                    agent="opencode",
                    # opencode sends a provider named "openai" to the Responses
                    # API whatever its npm package; name the server "vllm".
                    model_provider="vllm",
                    # Tasks run the agent offline (network_mode = "no-network");
                    # opencode calls the model from inside the container, so let
                    # it reach the inference server.
                    allow_agent_endpoint=True,
                    # Sized for one H100 (vLLM 0.32, MTP, FP8 KV cache: ~854K
                    # tokens). Agent contexts reach 100-200K within the hour; 6
                    # at once with bf16 KV (~446K) caused constant preemption,
                    # with queued agents still spending their 1 h limit. Raise it
                    # with more KV room.
                    n_concurrent_trials=4,
                    # The leaderboard averages 4 rollouts per task; one keeps a
                    # GPU reference affordable (pass@1 over 100 tasks).
                    n_attempts=1,
                    n_tasks=None,
                    # The leaderboard's per-rollout limit.
                    agent_timeout_sec=60 * 60,
                    agent_kwargs={
                        "version": "1.19.6",
                        "opencode_config": {
                            "provider": {
                                # The served model is "vllm/<id>", over chat
                                # completions. Harbor fills in baseURL (and the
                                # API key) from OPENAI_BASE_URL/OPENAI_API_KEY.
                                "vllm": {
                                    "npm": "@ai-sdk/openai-compatible",
                                    "models": {
                                        "Qwen/Qwen3.8-27B": {
                                            "name": "Qwen3.8-27B",
                                            "reasoning": True,
                                            "tool_call": True,
                                            "temperature": True,
                                            "limit": {
                                                "context": 262144,
                                                "output": 32768,
                                            },
                                            # Sent as extra body fields.
                                            "options": {"top_k": 20},
                                        }
                                    },
                                }
                            },
                            # Model-card thinking-mode sampling for the default
                            # (build) agent.
                            "agent": {"build": {"temperature": 1.0, "top_p": 0.95}},
                        },
                    },
                    # opencode exits 1 after a finished session (an EPIPE from
                    # a git subprocess), and Harbor then labels the trial by
                    # searching the whole transcript; see the field's comment.
                    score_all_trials=True,
                ),
                # Agentic limits are task counts. Harbor sorts the local task
                # folders by name and keeps the first N, so CI_NIGHTLY always
                # runs the same 20 tasks (C and C++ only).
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 20,
                    EvalLimitMode.SMOKE_TEST: 1,
                },
            ),
        ],
    ),
    # =========================================================================
    # Gemma 4 family - GPU reference eval configs.
    #
    # Published GPQA Diamond (thinking) scores per variant come from the
    # official Gemma 4 model card:
    #   https://ai.google.dev/gemma/docs/core/model_card_4
    #   31B 84.3 | 26B-A4B 82.3 | 12B 78.8 | E4B 58.6 | E2B 43.4
    # Agentic harness recipe (TB2 / SWE-Verified): temp=1.0, top_p=0.95,
    # top_k=20; Terminus-2; 3h timeout; 32 CPU / 48 GB RAM where supported.
    # Agentic published scores: Terminal Bench Hard from the tech report
    # (https://arxiv.org/abs/2607.02770) — different suite than our TB2 harness;
    # used as published_score only. SWE-bench Verified is not published for
    # Gemma 4 (published_score=None). 31B keeps measured H100 gpu_reference_*
    # for GPQA/TB2/SWE; other variants leave gpu_reference unset until H100
    # runs land (do not gate CI subsets on full-set published scores).
    #
    # Context window per the Gemma 4 model card: the medium models
    # 31B / 26B-A4B / 12B support 256K tokens; the small E2B / E4B support 128K.
    # Agentic max_input_tokens + max_output_tokens are sized to fit the model's
    # native window (the agent sends ~input+output per request); run the vLLM
    # server with a matching --max-model-len (262144 for 256K models, 131072 for
    # the E-models). NOTE: only the 31B agentic tasks are bumped to 256K so far;
    # 26B-A4B / 12B still carry the 128K (96K+32K) placeholder budgets.
    # =========================================================================
    EvalConfig(
        hf_model_repo="Qwen/Qwen3.5-27B",
        tasks=[
            # Same task and sampling as Qwen/Qwen3.8-27B (same graph). The model
            # card's Language table reports GPQA Diamond 85.5 for Qwen3.5-27B in
            # its default thinking mode, and its recommended thinking sampling is
            # temperature 1.0, top_p 0.95, top_k 20, max_tokens 81920. The same
            # table reports MMLU-Pro 86.1 and IFEval 95.0; those are not enrolled
            # here because the card does not state the shot count or harness.
            # The two agentic tasks mirror Qwen3.8-27B's exactly (same harness, scaffold
            # and sampling); the card's Terminal Bench 2 / SWE-bench Verified values do not
            # state a scaffold, so both grade against colab GPU references.
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=85.5,
                    published_score_ref="https://huggingface.co/Qwen/Qwen3.5-27B/blob/fc05daec18b0a78c049392ed2e771dde82bdf654/README.md (Benchmark Results > Language, STEM & Reasoning: GPQA Diamond, Qwen3.5-27B column)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=5,
                use_chat_api=True,
                # The quetzal row serves --default-chat-template-kwargs
                # {"enable_thinking": false} (upstream stance). The card's 85.5
                # is thinking mode, so this task turns thinking on per request.
                thinking=True,
                model_kwargs={
                    "max_length": 262144,
                    "timeout": 7200,
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 80 * 1024,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 10,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="terminal_bench_2_1",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                # The pinned card (fc05daec, Coding table, Qwen3.5-27B column) reports
                # Terminal Bench 2 = 41.6, but it names neither the agent scaffold nor the
                # dataset revision; this task runs terminus-2 on terminal-bench-2-1, so the
                # card value is not like-for-like. Graded against a GPU reference measured
                # with exactly this config (issue #5353); NA until it lands.
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD: colab GPU reference with this task config (issue #5353)",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2-1",
                    agent="terminus-2",
                    n_concurrent_trials=10,
                    n_attempts=1,
                    n_tasks=89,
                    agent_timeout_sec=6 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 160 * 1024,
                            "max_output_tokens": 16 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 16 * 1024,
                            "timeout": 60 * 60,
                            # Qwen3.5-27B's template reads only enable_thinking (no
                            # reasoning_effort). The quetzal row serves it false by
                            # default, so thinking is turned on per request, as
                            # Qwen3.8-27B runs.
                            "extra_body": {
                                "top_k": 20,
                                "chat_template_kwargs": {"enable_thinking": True},
                            },
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/break-filter-js-from-html",
                            "terminal-bench/cobol-modernization",
                            "terminal-bench/compile-compcert",
                            "terminal-bench/feal-differential-cryptanalysis",
                            "terminal-bench/qemu-startup",
                            "terminal-bench/caffe-cifar-10",
                            "terminal-bench/password-recovery",
                            "terminal-bench/portfolio-optimization",
                            "terminal-bench/hf-model-inference",
                            "terminal-bench/financial-document-processor",
                        ],
                    },
                ),
                limit_samples_map={EvalLimitMode.SMOKE_TEST: 5},
            ),
            EvalTask(
                task_name="swe_bench_verified",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                # The pinned card (fc05daec, Coding table, Qwen3.5-27B column) reports
                # SWE-bench Verified = 72.4 with no scaffold stated; this task runs
                # mini-swe-agent, so the card value is not like-for-like. Graded against a
                # GPU reference measured with exactly this config (issue #5353); NA until
                # it lands.
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref="TBD: colab GPU reference with this task config (issue #5353)",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=HarborEvalConfig(
                    dataset="swebench-verified",
                    agent="mini-swe-agent",
                    n_concurrent_trials=5,
                    n_attempts=1,
                    n_tasks=None,
                    agent_timeout_sec=6 * 60 * 60,
                    llm_timeout_sec=60 * 60,
                    agent_kwargs={
                        "version": MINI_SWE_AGENT_VERSION,
                        "max_tokens": 32 * 1024,
                        "config": {
                            "model": {
                                "model_kwargs": {
                                    "temperature": 1.0,
                                    "top_p": 0.95,
                                    # The row serves enable_thinking=false by
                                    # default; think per request, as Qwen3.8 runs.
                                    "extra_body": {
                                        "top_k": 20,
                                        "chat_template_kwargs": {
                                            "enable_thinking": True
                                        },
                                    },
                                }
                            }
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "django__django-11299",
                            "astropy__astropy-14096",
                            "matplotlib__matplotlib-25332",
                            "sympy__sympy-13551",
                            "scikit-learn__scikit-learn-14629",
                        ],
                    },
                ),
                limit_samples_map={EvalLimitMode.SMOKE_TEST: 5},
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="google/gemma-4-31B-it",
        tasks=[
            # The model-card evals, which are what the ci-nightly (--ci-mode) and ci-long
            # presets run: GPQA Diamond in full (198), one 24-task Terminal-Bench 2 wave,
            # the LiveCodeBench v6 window (131) and 865 MMMU-Pro questions. Both presets
            # are the same sizes: no subset of GPQA judges accuracy against the published
            # score (a 40-question slice scores below the set average on every model
            # measured), and the other three are bounded by their own budgets.
            EvalTask(
                # R1-style zero-shot reasoning GPQA Diamond (thinking mode).
                # Model emits reasoning, then a final answer; the task's own
                # extractor scores exact_match,none. Published score is the
                # official Gemma 4 model-card GPQA Diamond (thinking) number.
                # The gpqa_diamond_generative_n_shot variant is wrong for a
                # reasoning model: its 5-shot examples demonstrate bare "(C)"
                # answers, suppressing reasoning (gemma-4 scored only ~53%).
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=84.3,
                    published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4",
                    # Full 198-sample r1_gpqa_diamond, single run, on an H100
                    # reference vLLM server (vllm 0.23.1rc1.dev, max-model-len
                    # 131072) with thinking enabled, temp=1.0/top_p=0.95/
                    # top_k=20, 124K output budget. 83.33% +/- 2.66 via the
                    # orchestrated run.py --workflow evals path, 2026-06-16
                    # (a prior direct lm-eval run scored 82.32% +/- 2.72; both
                    # CIs cover the published 84.3). (Without thinking the same
                    # task/sampling scored only 75.76 -- enable_thinking is the
                    # key: gemma-4's template otherwise injects an empty thought
                    # channel that suppresses native reasoning.)
                    gpu_reference_score=83.33,
                    gpu_reference_score_ref="run.py --workflow evals r1_gpqa_diamond full (198), H100 gemma-4-31B-it bring-your-own vLLM w/ enable_thinking=true, 2026-06-16",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                # Use the chat endpoint so the server applies the chat template
                # and the per-request chat_template_kwargs below; client-side
                # apply_chat_template on /v1/completions would render with the
                # template's default enable_thinking=false.
                use_chat_api=True,
                # Both references are thinking mode. Request it per task rather
                # than relying on the serving entry's default: every Gemma 4 eval
                # pins its own mode per request (MMMU-Pro runs thinking off), so
                # the server default never decides a graded mode.
                thinking=True,
                model_kwargs={
                    "max_length": 131072,
                    # lm-eval's default HTTP timeout is 1800 s. Under 32 concurrent
                    # thinking generations a QB2 answer can take 1-2 h (the 26B lost
                    # 52 samples to a 2 h timeout on one shield run), so allow 4 h.
                    "timeout": 14400,
                },
                # Thinking-mode sampling (Gemma 4 model card / HF README):
                # temperature=1.0, top_p=0.95, top_k=20.
                # stream=false is REQUIRED: lm-eval's local-chat-completions
                # streaming parser raises KeyError 'message' on every response.
                # max_gen_toks must stay strictly below max_length (131072)
                # minus the prompt (server 400s if output+prompt > ctx);
                # 124K leaves ~4K headroom for prompt + chat template.
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 124 * 1024,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                # Both presets run the full 198 questions (no preset entry).
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="terminal_bench_2",
                # Gating: graded against the published score with the 24-task preset wave.
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=39.33,
                    published_score_ref="https://www.vals.ai/models/google_gemma-4-31b-it",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2",
                    dataset_ref=TERMINAL_BENCH_2_DATASET_REF,
                    agent="terminus-2",
                    # Default Docker address pools allow ~31 compose networks per host (one per
                    # trial); 24 leaves headroom for the runner's own networks. More needs
                    # a daemon.json change on the runners (tt-shield #1248).
                    n_concurrent_trials=24,
                    n_attempts=1,
                    n_tasks=None,
                    agent_timeout_sec=5 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 96 * 1024,
                            "max_output_tokens": 32 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 32 * 1024,
                            "timeout": 60 * 60,
                            "extra_body": {
                                "top_k": 20,
                                # Thinking on per request (the published number is a
                                # thinking-mode run); every Gemma 4 eval pins its own
                                # mode per request.
                                "chat_template_kwargs": {"enable_thinking": True},
                            },
                        },
                    },
                    # Both presets: one wave of 24 fixed tasks (seed-42 sample of the 89;
                    # 24 concurrent trials x 3h20 budget keeps the job under 6 h).
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: GEMMA4_TERMINAL_BENCH_2_WAVE,
                        EvalLimitMode.CI_LONG: GEMMA4_TERMINAL_BENCH_2_WAVE,
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
            EvalTask(
                # LiveCodeBench on the chat endpoint with thinking on (same
                # sampling as r1_gpqa_diamond). Scored on the model card's "v6"
                # window via doc_ids (see LIVECODEBENCH_V6_DOC_IDS); the 31B
                # measured 78.6 on BLACKHOLE_GALAXY in 24 min.
                task_name="livecodebench",
                # Gating: graded against the published score on the full v6 window (131).
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=80.0,
                    published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["acc,none"],
                        "unit": "percent",
                    },
                ),
                use_chat_api=True,
                thinking=True,
                max_concurrent=64,
                allow_code_execution=True,
                model_kwargs={
                    "max_length": 131072,
                    "timeout": 7200,
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 64 * 1024,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                # Both presets run the whole v6 window (no preset entry): a subset would
                # not compare to the model card.
                doc_ids=LIVECODEBENCH_V6_DOC_IDS,
            ),
            EvalTask(
                # MMMU-Pro, standard (10 options) split, chain-of-thought prompt ("think
                # step by step", final line "Answer: X"): the image eval the Gemma 4 model
                # card publishes. lmms-eval's mmmu_pro group would also run the 1,730-sample
                # vision split (question rendered into the image), doubling the cost, so only
                # the standard split runs; mmmu_acc is the overall accuracy over the 30 subjects.
                # Stock lmms-eval openai_compatible client (as the other image evals), with
                # thinking off per request (thinking=False below rides in every request's
                # chat_template_kwargs through the request-overrides wrapper): the protocol
                # of the GPU references, and the client drops an answer whose content is
                # None, i.e. a thought that never closed. The client keeps up to 32 requests
                # of a --batch_size chunk in flight and caps max_new_tokens at 4096.
                eval_class="openai_compatible",
                task_name="mmmu_pro_standard_cot",
                # Graded against a same-protocol baseline GPU measurement of the preset subset:
                # lmms-eval's standard CoT protocol scores ~12 points under the model card on this
                # checkpoint on a GPU too (64.4 vs 76.9), so the published score is not the reference.
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                thinking=False,
                batch_size=32,
                max_concurrent=32,
                score=EvalTaskScore(
                    published_score=76.9,
                    published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4",
                    # Full 1730-doc set not measured on a GPU; the presets below cover the release runs.
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # Same protocol as this entry (lmms-eval v0.4.1 mmmu_pro_standard_cot, 865-doc
                    # subset = --limit 0.5, thinking off, greedy) on the baseline bf16 checkpoint
                    # google/gemma-4-31B-it served by vLLM 0.30.0 on an A100 80 GB: 64.39 (557/865).
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=64.39,
                            ref="same-protocol GPU run: lmms-eval v0.4.1 mmmu_pro_standard_cot, 865-doc subset, baseline google/gemma-4-31B-it (bf16) on vLLM 0.30.0 (A100 80 GB), thinking off, greedy",
                            tolerance=0.05,
                        ),
                        EvalLimitMode.CI_LONG: ModeReferenceScore(
                            score=64.39,
                            ref="same-protocol GPU run: lmms-eval v0.4.1 mmmu_pro_standard_cot, 865-doc subset, baseline google/gemma-4-31B-it (bf16) on vLLM 0.30.0 (A100 80 GB), thinking off, greedy",
                            tolerance=0.05,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "mmmu_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_retries": 1,
                    "timeout": "9999",
                },
                gen_kwargs={
                    "stream": "False",
                    # The client's cap; a thinking-off CoT answer fits in it.
                    "max_new_tokens": "4096",
                },
                # Both presets: 0.5 = 865 questions (standard error ~1.5 points; ~35 min on
                # the Galaxy at 128 requests in flight, about 4x that at the client's 32); no
                # preset = the full 1,730. A 173-question slice cannot judge the published
                # number (standard error ~3.4).
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.5,
                    EvalLimitMode.CI_LONG: 0.5,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # ---- Model-card evals added for the QB2 customer requirements. ----
            # priority="should" until each has a measured QB2 baseline. The
            # ci-nightly sizes fit one 18 h tt-shield job on the single-user
            # gemma4_31b_qb2 server (max_concurrency 1).
            EvalTask(
                # AIME 2026 (MathArena, 30 problems), thinking on, one sample each.
                task_name="aime_2026",
                include_path=_CARD_EVALS_LM_EVAL_TASKS,
                priority="should",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=89.2,
                    published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4",
                    gpu_reference_score=90.0,
                    gpu_reference_score_ref="run.py --workflow evals aime_2026 full (27/30), H200 gemma-4-31B-it bring-your-own vLLM 0.20.0 w/ enable_thinking=true, 2026-12-03",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                use_chat_api=True,
                model_kwargs={
                    "max_length": 131072,
                    "timeout": 7200,
                },
                gen_kwargs={
                    **_GEMMA4_SAMPLING_GEN_KWARGS,
                    "max_gen_toks": 64 * 1024,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 30,
                    EvalLimitMode.CI_LONG: 30,
                    EvalLimitMode.SMOKE_TEST: 2,
                },
            ),
            EvalTask(
                # MMMLU (14 languages), generative CoT with simple-evals' answer
                # extraction; the limit applies per language.
                task_name="mmmlu_cot",
                include_path=_CARD_EVALS_LM_EVAL_TASKS,
                priority="should",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=88.4,
                    published_score_ref="https://huggingface.co/google/gemma-4-31B",
                    gpu_reference_score=87.1,
                    gpu_reference_score_ref="run.py --workflow evals mmmlu_cot 5% seeded sample (first 702 of 14042 per language in the shuffled order, n=9828, 87.13 +/- 0.33), H200 gemma-4-31B-it bring-your-own vLLM 0.20.0 w/ enable_thinking=true, 2026-12-07",
                    mode_reference_scores={
                        mode: ModeReferenceScore(
                            score=86.0,
                            ref="first 25 per language (n=350) of the same H200 run",
                        )
                        for mode in (EvalLimitMode.CI_NIGHTLY, EvalLimitMode.CI_LONG)
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                use_chat_api=True,
                model_kwargs={
                    "max_length": 49152,
                    "timeout": 3600,
                },
                gen_kwargs={
                    **_GEMMA4_SAMPLING_GEN_KWARGS,
                    "max_gen_toks": 16384,
                },
                # 25 per language = 350 questions (SE ~1.7 points at 88%).
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 25,
                    EvalLimitMode.CI_LONG: 25,
                    EvalLimitMode.SMOKE_TEST: 1,
                },
            ),
            EvalTask(
                # BIG-Bench Extra Hard, micro average (the card's metric); docs are
                # interleaved across the 23 tasks, BBEH-mini first.
                task_name="bbeh",
                include_path=_CARD_EVALS_LM_EVAL_TASKS,
                priority="should",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=74.4,
                    published_score_ref="https://huggingface.co/google/gemma-4-31B",
                    gpu_reference_score=73.9,
                    gpu_reference_score_ref="run.py --workflow evals bbeh full (n=4520, micro avg 73.89), H200 gemma-4-31B-it bring-your-own vLLM 0.20.0 w/ enable_thinking=true, 2026-12-04",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                use_chat_api=True,
                model_kwargs={
                    "max_length": 131072,
                    "timeout": 7200,
                },
                gen_kwargs={
                    **_GEMMA4_SAMPLING_GEN_KWARGS,
                    "max_gen_toks": 32 * 1024,
                },
                # 115 = 5 BBEH-mini questions from each of the 23 tasks.
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 115,
                    EvalLimitMode.CI_LONG: 115,
                    EvalLimitMode.SMOKE_TEST: 2,
                },
            ),
            EvalTask(
                # OpenAI MRCR, 8 needles, the bins up to 128K tokens, sent as the
                # real multi-turn conversation (expand_chat_messages).
                task_name="mrcr_8needle_128k",
                include_path=_CARD_EVALS_LM_EVAL_TASKS,
                priority="should",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=66.4,
                    published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4",
                    gpu_reference_score=64.0,
                    gpu_reference_score_ref="run.py --workflow evals mrcr_8needle_128k full (n=500, 63.97), H200 gemma-4-31B-it bring-your-own vLLM 0.20.0 w/ enable_thinking=true, 2026-12-04",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["mrcr_score,none"],
                        "unit": "percent",
                    },
                ),
                use_chat_api=True,
                expand_chat_messages=True,
                min_context_required=131072 + 32 * 1024,
                model_kwargs={
                    "max_length": 262144,
                    "timeout": 7200,
                },
                gen_kwargs={
                    **_GEMMA4_SAMPLING_GEN_KWARGS,
                    "max_gen_toks": 32 * 1024,
                },
                # 100 = 20 samples from each of the five bins up to 128K tokens.
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 100,
                    EvalLimitMode.CI_LONG: 100,
                    EvalLimitMode.SMOKE_TEST: 2,
                },
            ),
            EvalTask(
                # Codeforces Elo on open-r1/codeforces' test split (late-2024 /
                # early-2025 contests): C++17 solutions compiled with the host's
                # g++ and judged on this host, rated by maximum likelihood over
                # the problem ratings. Not Google's (unpublished) protocol.
                task_name="codeforces_elo",
                include_path=_CARD_EVALS_LM_EVAL_TASKS,
                priority="should",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=2150,
                    published_score_ref="https://huggingface.co/google/gemma-4-31B",
                    gpu_reference_score=2152,
                    gpu_reference_score_ref="run.py --workflow evals codeforces_elo full (n=413, Elo 2152.4, pass@1 62.7 +/- 2.4), H200 gemma-4-31B-it bring-your-own vLLM 0.20.0 w/ enable_thinking=true, 2026-12-08",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["codeforces_elo,none"],
                        "unit": "elo",
                    },
                ),
                use_chat_api=True,
                allow_code_execution=True,
                model_kwargs={
                    "max_length": 131072,
                    "timeout": 7200,
                },
                gen_kwargs={
                    **_GEMMA4_SAMPLING_GEN_KWARGS,
                    "max_gen_toks": 32 * 1024,
                },
                # 40 problems interleaved across five rating buckets.
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 40,
                    EvalLimitMode.CI_LONG: 40,
                    EvalLimitMode.SMOKE_TEST: 2,
                },
            ),
            # ---- Model-card evals with image input (lmms-eval). The
            # gemma4_31b_qb2 profile is text only, so get_llm_eval_tasks skips
            # them there until it serves images. CI sizes assume ~38 tok/s single-user
            # decode (a few hours each once images are served).
            # MMMU-Pro, standard (10 options) CoT, thinking on.
            _gemma4_31b_lmms_task(
                "mmmu_pro_standard_cot_shuffled",
                published_score=76.9,
                published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4",
                result_key="mmmu_acc,none",
                unit="percent",
                enable_thinking=True,
                gen_kwargs={"temperature": "1.0", "max_new_tokens": "16384"},
                ci_limit=120,
                gpu_reference_score=75.2,
                gpu_reference_score_ref="run.py --workflow evals mmmu_pro_standard_cot_shuffled full (n=1730, 75.20 scored with the Answer-line parser), H200 gemma-4-31B-it bring-your-own vLLM 0.20.0 w/ enable_thinking=true, 2026-12-05",
            ),
            # MATH-Vision test, rule-based boxed-answer scoring, thinking on.
            _gemma4_31b_lmms_task(
                "mathvision_test_shuffled",
                published_score=85.6,
                published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4",
                result_key="mathvision_standard_eval,none",
                unit="points",
                enable_thinking=True,
                gen_kwargs={"temperature": "1.0", "max_new_tokens": "32768"},
                ci_limit=120,
                gpu_reference_score=80.8,
                gpu_reference_score_ref="run.py --workflow evals mathvision_test_shuffled full (n=3040, 80.79), H200 gemma-4-31B-it bring-your-own vLLM 0.20.0 w/ enable_thinking=true, 2026-12-08",
            ),
            # OmniDocBench v1.5 page-to-Markdown; the card's 0.131 overall edit
            # distance is graded as (1 - 0.131) * 100 = 86.9 edit score.
            _gemma4_31b_lmms_task(
                "omnidocbench_v15",
                published_score=86.9,
                published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4 (overall edit distance 0.131)",
                result_key="omnidocbench_edit_score,none",
                unit="points",
                enable_thinking=False,
                gen_kwargs={"temperature": "0", "max_new_tokens": "16384"},
                ci_limit=100,
                gpu_reference_score=72.6,
                gpu_reference_score_ref="run.py --workflow evals omnidocbench_v15 full (n=1355, overall edit 0.274 -> 72.63), H200 gemma-4-31B-it bring-your-own vLLM 0.20.0 w/ enable_thinking=false, 2026-12-07",
            ),
            # HLE without tools: text and image questions, judged by the served
            # model (thinking off) with the official judge prompt.
            _gemma4_31b_lmms_task(
                "hle_no_tools",
                published_score=19.5,
                published_score_ref="https://huggingface.co/google/gemma-4-31B",
                result_key="hle_accuracy,none",
                unit="points",
                enable_thinking=True,
                gen_kwargs={"temperature": "1.0", "max_new_tokens": "32768"},
                ci_limit=40,
                gpu_reference_score=23.4,
                gpu_reference_score_ref="run.py --workflow evals hle_no_tools full (n=2500, 23.36, 0 judge failures; text 24.8, image 14.0), judged by the served model, H200 gemma-4-31B-it bring-your-own vLLM 0.20.0 w/ enable_thinking=true, 2026-12-08",
            ),
            # HLE with search: hle_no_tools plus up to 5 Wikipedia SEARCH / OPEN
            # turns per question, run by the client. The card's search tool is
            # not published; this one is keyless English Wikipedia.
            _gemma4_31b_lmms_task(
                "hle_with_search",
                published_score=26.5,
                published_score_ref="https://huggingface.co/google/gemma-4-31B",
                result_key="hle_accuracy,none",
                unit="points",
                enable_thinking=True,
                gen_kwargs={"temperature": "1.0", "max_new_tokens": "32768"},
                ci_limit=30,
                search_rounds=5,
                gpu_reference_score=20.1,
                gpu_reference_score_ref="run.py --workflow evals hle_with_search seeded 1000 of 2500 (first 1000 in the shuffled order, 20.10, 0 judge failures; hle_no_tools on the same 1000: 22.0), judged by the served model, H200 gemma-4-31B-it bring-your-own vLLM 0.20.0 w/ enable_thinking=true, 2026-12-08",
            ),
        ],
    ),
    # =========================================================================
    # IFM/K2-Horizon-7B (TP4 autoport, P300X2). Reasoning model: the model card
    # asks for reasoning_effort=high (the chat template default), temperature
    # 1.0, top_p 0.95 and >= 32768 output tokens ("truncated reasoning is a
    # failed response"). The card's Full Results table publishes HMMT Feb 2026,
    # Terminal-Bench 2.1 and SWE-bench Verified; its FTPO (anti-doom-loop) table
    # also publishes GPQA Diamond. MMLU-Pro is published nowhere, so it is not
    # run: a score with neither a published nor a GPU reference is graded NA.
    # =========================================================================
    EvalConfig(
        hf_model_repo="IFM/K2-Horizon-7B",
        tasks=[
            EvalTask(
                # R1-style zero-shot reasoning GPQA Diamond; the task's own
                # extractor scores exact_match,none on the final answer. Chat
                # API so the server renders the native template and the
                # k2_horizon reasoning parser separates thinking from content.
                task_name="r1_gpqa_diamond",
                # 77.1 is the "7B before" column of the card's FTPO table, i.e. the
                # pre-anti-doom-loop checkpoint this spec pins (036114ce), measured by
                # the publisher with a 256K output budget. CI runs 40 docs at 64K and
                # one sample, so the row is a lower bound (65-80 across CI runs).
                score=EvalTaskScore(
                    published_score=77.1,
                    published_score_ref="https://huggingface.co/IFM/K2-Horizon-7B#anti-doom-loop-training",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                model_kwargs={
                    "max_length": 524288,
                    "timeout": 14400,
                },
                # 64K output: at 32K, 8/40 GPQA and 13/33 HMMT traces hit the cap with no
                # final answer (run 36837441412); the card asks for >= 32768.
                # Model-card sampling (temperature 1.0, top_p 0.95, no top_k). With no
                # top_k the TT plugin routes sampling to the host (device top-k is capped
                # at 32), so every K2 eval row runs the host sampling path; only the
                # greedy benchmarks sample on device (sample_on_device_mode: all).
                # stream=false is required by lm-eval's chat-completions parser.
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 65536,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                },
                # CI subset: doc_ids 0-39 (served at up to 32 concurrent users).
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                # HMMT February 2026 (MathArena), the model card's "Math" row (73.3).
                # Custom task (the pinned lm-eval fork has none): 33 problems graded by
                # the fork's r1_evals math equivalence checker, as for r1_aime24.
                task_name="k2_hmmt_feb_2026",
                include_path=_K2_HORIZON_LM_EVAL_TASKS,
                score=EvalTaskScore(
                    published_score=73.3,
                    published_score_ref="https://huggingface.co/IFM/K2-Horizon-7B#full-results",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                model_kwargs={
                    "max_length": 524288,
                    "timeout": 14400,
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 65536,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                },
                # All 33 problems, 1 sample each, nightly. The avg@4 variant
                # (task k2_hmmt_feb_2026_avg4, same include_path) took 15.5 h at 64K
                # in CI (run 37253570139), so it is for manual/full runs only; it must
                # run with propagate_seed_to_gen_kwargs=False (see the task YAML).
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 33,
                    EvalLimitMode.SMOKE_TEST: 2,
                },
            ),
            EvalTask(
                # Terminal-Bench 2.1 is the version the model card reports (39.1).
                # CI runs the 5 tasks listed in task_names_map below.
                task_name="terminal_bench_2_1",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=39.1,
                    published_score_ref="https://huggingface.co/IFM/K2-Horizon-7B#full-results",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # CI gate on the 5-task subset: at least one task solved.
                    # The subset check is floor(5 * 20% * (1 - 0)) = 1 task.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=20.0,
                            ref="CI gate: at least 1 of 5 tasks solved",
                            tolerance=0.0,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2-1",
                    agent="terminus-2",
                    n_concurrent_trials=5,
                    n_attempts=1,
                    n_tasks=89,
                    # 2 h per task keeps the release job inside the 12 h
                    # nightly cap: the 5 CI tasks run as one wave.
                    agent_timeout_sec=2 * 60 * 60,
                    # Model-card sampling (temperature 1.0, top_p 0.95, no top_k),
                    # host-sampled as for the evals above.
                    # 32K output is the card's minimum reasoning budget; 128K input
                    # plus 32K output stays well inside the 524288 context.
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 128 * 1024,
                            "max_output_tokens": 32 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 32 * 1024,
                            "timeout": 60 * 60,
                        },
                    },
                    task_names_map={
                        # Five tasks so the release job fits the 12 h nightly cap: with
                        # 5 concurrent trials the slowest task sets the wall time, so
                        # these are the tasks K2 usually finishes in about an hour
                        # (CI runs 10-08..10-19). Dropped: compile-compcert,
                        # cobol-modernization, feal-differential-cryptanalysis and
                        # largest-eigenval (3 h cap in most runs), db-wal-recovery
                        # (never solved) and qemu-startup (its verifier cannot run:
                        # apt-get 404 for curl in the task image, run 37249479221).
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/fix-git",
                            "terminal-bench/break-filter-js-from-html",
                            "terminal-bench/crack-7z-hash",
                            "terminal-bench/nginx-request-logging",
                            "terminal-bench/overfull-hbox",
                        ],
                    },
                ),
                limit_samples_map={EvalLimitMode.SMOKE_TEST: 5},
            ),
            EvalTask(
                # SWE-bench Verified: the model card reports 70.6. CI runs the
                # 5 instances listed in task_names_map below.
                task_name="swe_bench_verified",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=70.6,
                    published_score_ref="https://huggingface.co/IFM/K2-Horizon-7B#full-results",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # CI gate on the 5-task subset: at least one task solved.
                    # The subset check is floor(5 * 20% * (1 - 0)) = 1 task.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=20.0,
                            ref="CI gate: at least 1 of 5 tasks solved",
                            tolerance=0.0,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=HarborEvalConfig(
                    dataset="swebench-verified",
                    agent="mini-swe-agent",
                    n_concurrent_trials=5,
                    n_attempts=1,
                    n_tasks=None,
                    # 2 h per task keeps the release job inside the 12 h
                    # nightly cap: the 5 CI tasks run as one wave.
                    agent_timeout_sec=2 * 60 * 60,
                    llm_timeout_sec=60 * 60,
                    agent_kwargs={
                        "version": MINI_SWE_AGENT_VERSION,
                        "max_tokens": 32 * 1024,
                        "config": {
                            "model": {
                                "model_kwargs": {
                                    "temperature": 1.0,
                                    "top_p": 0.95,
                                }
                            }
                        },
                    },
                    task_names_map={
                        # Five instances for the 12 h nightly cap: each finished in
                        # under 2 h in both release runs that reached SWE-bench
                        # (37667673404, 38406747530). Four come from the subset shared
                        # by the other QB2 configs; pydata__xarray-4075 replaces
                        # matplotlib__matplotlib-25332, which hit the 3 h cap once.
                        EvalLimitMode.CI_NIGHTLY: [
                            "django__django-11299",
                            "astropy__astropy-14096",
                            "sympy__sympy-13551",
                            "scikit-learn__scikit-learn-14629",
                            "pydata__xarray-4075",
                        ],
                    },
                ),
                limit_samples_map={EvalLimitMode.SMOKE_TEST: 5},
            ),
        ],
    ),
    # ornith-ai/Ornith-1.5-9B (ornith15-9b-qb2): GPQA Diamond plus the five-task Terminal-Bench
    # 2.1 and SWE-bench Verified subsets of the QB2 agentic-models configs, each gated at 1 of 5
    # in CI. The server defaults enable_thinking=false, so every task turns it on.
    EvalConfig(
        hf_model_repo="ornith-ai/Ornith-1.5-9B",
        tasks=[
            # Model-card general sampling (T 1.0, top_p 0.95, top_k 20, presence 1.5), thinking
            # on, 131072-token generation cap (bring-up 87.5 mean; a 32K cap scores ~81).
            EvalTask(
                task_name="r1_gpqa_diamond",
                capture_reasoning=True,
                score=EvalTaskScore(
                    # Without a limit mode: graded against the card at 0.95 x card.
                    published_score=86.4,
                    published_score_ref="https://huggingface.co/ornith-ai/Ornith-1.5-9B (GPQA Diamond, avg of 5 runs)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # ci-nightly runs the first 40 questions (lm-eval --limit, dataset order)
                    # against the local QB2 accuracy on exactly those questions; tolerance
                    # 0.10 keeps P(fail) under 5% for a binomial at the local rate.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=87.5,
                            ref="local QB2 GPQA on the first 40 questions: 105/120 over 3 runs; needs 31/40",
                            tolerance=0.10,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=32,
                use_chat_api=True,
                thinking=True,
                model_kwargs={
                    "max_length": 262144,
                    "timeout": 14400,
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 131072,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_k": 20,
                    "top_p": 0.95,
                    "presence_penalty": 1.5,
                },
                # ci-nightly: the first 40 questions; all 198 without a limit mode.
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 40,
                    EvalLimitMode.SMOKE_TEST: 2,
                },
            ),
            _qb2_terminal_bench_2_1_task(
                sampling=_ORNITH_CODING_SAMPLING,
                max_input_tokens=224 * 1024,
                max_output_tokens=32 * 1024,
            ),
            _qb2_swe_bench_verified_task(sampling=_ORNITH_CODING_SAMPLING),
        ],
    ),
    # ornith-ai/Ornith-1.5-35B-A3B (ornith15-35b-a3b-qb2): GPQA Diamond plus the five-task
    # Terminal-Bench 2.1 and SWE-bench Verified subsets of the QB2 agentic-models configs, each
    # gated at 1 of 5 in CI.
    EvalConfig(
        hf_model_repo="ornith-ai/Ornith-1.5-35B-A3B",
        tasks=[
            # The bring-up's GPQA Diamond setting (186/198 = 93.9, thinking on, card sampling,
            # 0 truncations; a 32K cap would truncate 26/198). Long answers (max 248,568 tokens)
            # at ~12 tok/s/user: the full set takes ~8 h. max_gen_toks is the full 262144
            # context minus ~2K for the GPQA prompt and chat template (the server 400s when
            # prompt + output exceed max_model_len).
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    # Without a limit mode: graded against the card at 0.95 x card.
                    published_score=89.2,
                    published_score_ref="https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # ci-nightly runs the first 40 questions (lm-eval --limit, dataset order)
                    # against the local QB2 accuracy on exactly those questions; tolerance
                    # 0.10 keeps P(fail) under 5% for a binomial at the local rate.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=95.0,
                            ref="local QB2 GPQA on the first 40 questions: 38/40, 1 run; needs 34/40",
                            tolerance=0.10,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                thinking=True,
                model_kwargs={
                    "max_length": 262144,
                    "timeout": 28800,
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 254 * 1024,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 20,
                },
                # ci-nightly: the first 40 questions; all 198 without a limit mode.
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 40,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            _qb2_terminal_bench_2_1_task(
                sampling=_ORNITH_CODING_SAMPLING,
                max_input_tokens=224 * 1024,
                max_output_tokens=32 * 1024,
            ),
            _qb2_swe_bench_verified_task(sampling=_ORNITH_CODING_SAMPLING),
        ],
    ),
    # nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 (nemotron35-lightning-qb2): GPQA
    # Diamond plus the five-task Terminal-Bench 2.1 and SWE-bench Verified subsets of the QB2
    # agentic-models configs, each gated at 1 of 5 in CI.
    EvalConfig(
        hf_model_repo="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        tasks=[
            # The bring-up's GPQA Diamond setting (76.09 mean of 3 runs, thinking on, card
            # sampling T 1.0 / top_p 0.95 with top_k unset, 0 truncations, max answer 74.2K
            # tokens). The server defaults enable_thinking=false; thinking=True turns it on.
            # max_gen_toks is the full 262144 context minus ~2K for the GPQA prompt and chat
            # template (the server 400s when prompt + output exceed max_model_len).
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    # Without a limit mode: graded against the card at 0.95 x card.
                    published_score=75.44,
                    published_score_ref="https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # ci-nightly runs the first 80 questions (lm-eval --limit, dataset order)
                    # against the local QB2 accuracy on exactly those questions; tolerance
                    # 0.10 keeps P(fail) under 5% for a binomial at the local rate.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=81.7,
                            ref="local QB2 GPQA on the first 80 questions: 196/240 over 3 runs; needs 58/80",
                            tolerance=0.10,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                thinking=True,
                model_kwargs={
                    "max_length": 262144,
                    "timeout": 28800,
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 254 * 1024,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                },
                # ci-nightly: the first 80 questions; all 198 without a limit mode.
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 80,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            _qb2_terminal_bench_2_1_task(
                # Model-card sampling as in the local runs (temperature 1.0, top_p 0.95, top_k
                # unset), thinking on (the server defaults it off) and force_nonempty_content so
                # a turn never ends with only reasoning and no JSON for terminus-2 to parse.
                sampling=_QB2Sampling(
                    temperature=1.0,
                    top_p=0.95,
                    chat_template_kwargs={
                        "enable_thinking": True,
                        "force_nonempty_content": True,
                    },
                ),
                max_input_tokens=192 * 1024,
                max_output_tokens=64 * 1024,
                # Nemotron runs its own five tasks, the set its bring-up ran locally: 2/5 in
                # both rounds (fix-git and crack-7z-hash solved each time, 0 timeouts, about
                # 2 h for all five run one at a time). On the shared subset with Ornith
                # sampling it solved 0/5 (run 45834526097: three near misses, two 2 h timeouts).
                task_subset=_QB2_NEMOTRON_TERMINAL_BENCH_2_1_SUBSET,
            ),
            _qb2_swe_bench_verified_task(sampling=_ORNITH_CODING_SAMPLING),
        ],
    ),
    # Nanbeige/Nanbeige4.3-33B (nanbeige43-33b-qb2): GPQA Diamond plus the five-task Terminal-Bench
    # 2.1 and SWE-bench Verified subsets of the QB2 agentic-models configs, each gated at 1 of 5 in
    # CI. The server defaults thinking on; the agents use the bring-up's agentic sampling (T 1.0,
    # top_p 0.95, top_k unset, presence 0) within the 131072 context.
    EvalConfig(
        hf_model_repo="Nanbeige/Nanbeige4.3-33B",
        tasks=[
            EvalTask(
                # Card sampling (T 0.6, top_p 0.95), thinking on (the server default), up to
                # ~120K generated tokens as in the bring-up's local run.
                task_name="r1_gpqa_diamond",
                capture_reasoning=True,
                score=EvalTaskScore(
                    # Without a limit mode: graded against the card at 0.95 x card.
                    published_score=89.5,
                    published_score_ref="https://huggingface.co/Nanbeige/Nanbeige4.3-33B (GPQA Diamond)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # ci-nightly runs the first 40 questions (lm-eval --limit, dataset order)
                    # against the local QB2 accuracy on exactly those questions; tolerance
                    # 0.10 keeps P(fail) under 5% for a binomial at the local rate.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=90.0,
                            ref="local QB2 GPQA on the first 40 questions: 36/40 (1 run, m5 2026-11-26); needs 32/40",
                            tolerance=0.10,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=16,
                use_chat_api=True,
                thinking=True,
                model_kwargs={
                    "max_length": 131072,
                    "timeout": 14400,
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 120000,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 0.6,
                    "top_p": 0.95,
                },
                # ci-nightly: the first 40 questions; all 198 without a limit mode.
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 40,
                    EvalLimitMode.SMOKE_TEST: 2,
                },
            ),
            # The five-task Terminal-Bench 2.1 and SWE-bench Verified QB2 subsets in every mode,
            # each gated at 1 of 5 in ci-nightly; the bring-up's agentic sampling (temperature
            # 1.0, top_p 0.95, top_k unset, presence 0) with the server's default thinking.
            _qb2_terminal_bench_2_1_task(
                sampling=_NANBEIGE_AGENTIC_SAMPLING,
                max_input_tokens=96 * 1024,
                max_output_tokens=32 * 1024,
            ),
            _qb2_swe_bench_verified_task(
                sampling=_NANBEIGE_AGENTIC_SAMPLING,
                max_tokens=32 * 1024,
            ),
        ],
    ),
    # tencent/Hy4.1-flash (hy41-flash-qb2, the repo's only profile; plain bfp4 experts): GPQA Diamond
    # reported only, plus the bring-up's own agentic gates: SWE-bench Pro V1, its 10 tasks, >= 3 solved,
    # and Terminal-Bench 2.1, its 10 tasks, >= 3 solved. Both gates count audited solves (audit_solves:
    # a solve that reached upstream code or a package index, or read future history, counts as not solved).
    # The bring-up's evaluation settings: card sampling (temperature 0.9, top_p 1.0, sampled on device),
    # reasoning_effort not sent (the template's default "high"), a 131072-token context.
    EvalConfig(
        hf_model_repo="tencent/Hy4.1-flash",
        tasks=[
            EvalTask(
                # All 198 questions in every mode but smoke: there is no bar to grade against, so
                # the full set is the most useful report. Up to 65536 generated tokens per question
                # within a 131072-token request, as the bring-up's GPQA runs.
                task_name="r1_gpqa_diamond",
                capture_reasoning=True,
                # Reported, not a must-eval: with no score to grade against, a "must" GPQA is an
                # ungraded must-eval and fails qualification although nothing missed a bar. Decided
                # report only before the first release run (builder, 2026-12-28).
                priority="should",
                score=EvalTaskScore(
                    # Reported only (no gate). The card at e0835510 publishes no GPQA Diamond score
                    # (only SuperGPQA, for the base model). The bring-up's only full GPQA run
                    # (180/198) used fitted experts that this release does not ship, so it is no
                    # fair regression bar for the plain experts served here.
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=16,
                use_chat_api=True,
                model_kwargs={
                    "max_length": 131072,
                    "timeout": 21600,
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 65536,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 0.9,
                    "top_p": 1.0,
                },
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 2,
                },
            ),
            # The bring-up's agent settings (Harbor 0.31.0): 32768 output tokens per call, up to 6 h per
            # call, 4 tasks at a time. Terminal-Bench: terminus-2, context 131072, summarizing when fewer
            # than 34768 tokens are free, each task's own limit x 3, no turn cap.
            _HY41_FLASH_TERMINAL_BENCH_2_1_TASK,
            # SWE-bench Pro: mini-swe-agent 3.1.0, at most 250 steps, the conversation compacted at 70 %
            # of the context, each task's own 3000 s agent limit x 3 (9000 s), setup x 3, verifier and
            # environment build x 2.
            _qb2_swe_bench_pro_task(
                sampling=_HY41_FLASH_CARD_SAMPLING,
                task_subset=_HY41_FLASH_SWE_BENCH_PRO_TASKS,
                min_solved=3,
                audit_solves=True,
                max_tokens=32 * 1024,
                agent_version="3.1.0",
                agent_config={
                    "agent": {
                        "step_limit": 250,
                        "cost_limit": 0,
                        "context": {"context_class": "compact", "threshold": 0.7},
                    },
                    "model": {
                        "cost_tracking": "ignore_errors",
                        "context_window": 131072,
                    },
                },
                agent_timeout_sec=9000,
                timeout_multiplier=2.0,
                agent_setup_timeout_multiplier=3.0,
                llm_timeout_sec=6 * 60 * 60,
                n_concurrent_trials=4,
                # The helper's defaults stay on: history cut and agent network block (owner, Dec 29;
                # the first release run read fix commits from the images' history and GitHub).
            ),
        ],
    ),
    # thinkingmachines/Inkling-2-Mini (inkling2-mini-qb2, the repo's only profile; the Astra re-bring-up):
    # GPQA Diamond plus the QB2 five-task Terminal-Bench 2.1 and SWE-bench Verified subsets (>= 1/5 each).
    # The bring-up's evaluation sampling: temperature 1.0, top_p 1, top_k off (sampled on device),
    # reasoning_effort "high" = 0.9, the chat template's default, so no effort is sent. GPQA sends top_k 0
    # (off) as the bring-up's GPQA run did: without it lm-eval's r1_gpqa_diamond task default top_k 40 goes out.
    EvalConfig(
        hf_model_repo="thinkingmachines/Inkling-2-Mini",
        tasks=[
            EvalTask(
                # Up to 65536 generated tokens per question, as in the bring-up's GPQA run.
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    # Without a limit mode: graded against the card at 0.95 x card (163/198).
                    published_score=86.6,
                    published_score_ref="https://thinkingmachines.ai/model-card/inkling-2-mini/ (GPQA Diamond)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # ci-nightly runs the first 40 questions (lm-eval --limit, dataset order)
                    # against the local QB2 accuracy on exactly those questions; tolerance
                    # 0.10 needs 29/40, P(fail) 3.7% for a binomial at 33/40. The full 198 run scored
                    # 170/198 (85.86%; 9 replies at the 65536-token cap counted as answered).
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=82.5,
                            ref="local QB2 GPQA on the first 40 questions: 33/40 (full 198 run 170/198, qb2-120-p02t05, bring-up ad94251bfd6, 2026-12-22); needs 29/40",
                            tolerance=0.10,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=16,
                use_chat_api=True,
                model_kwargs={
                    "max_length": 1048576,
                    "timeout": 28800,
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 64 * 1024,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": 0,
                },
                # ci-nightly: the first 40 questions; all 198 without a limit mode.
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 40,
                    EvalLimitMode.SMOKE_TEST: 2,
                },
            ),
            # The bring-up's agent budgets: Terminal-Bench 16K output per request, SWE-bench 8K per turn
            # (inputs bounded here at 128K; the 1,048,576 context is far larger, prefill of 32K takes 20 s).
            _qb2_terminal_bench_2_1_task(
                sampling=_QB2Sampling(temperature=1.0, top_p=1.0),
                max_input_tokens=128 * 1024,
                max_output_tokens=16 * 1024,
            ),
            _qb2_swe_bench_verified_task(
                sampling=_QB2Sampling(temperature=1.0, top_p=1.0),
                max_tokens=8 * 1024,
            ),
        ],
    ),
    # mistralai/NemoChonk-Nano-95B-A7B-Preview (nemochonk-nano-qb2): GPQA Diamond plus the five-task
    # Terminal-Bench 2.1 and SWE-bench Verified subsets of the QB2 agentic-models configs, each gated at 1 of 5 in
    # CI. The server defaults to direct answers; every task asks for Max reasoning as the bring-up did. The
    # checkpoint ships only the Tekken tokenizer (no Hugging Face tokenizer files), so lm-eval runs without a
    # client tokenizer (chat requests are not tokenized client side).
    EvalConfig(
        hf_model_repo="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        tasks=[
            EvalTask(
                # The bring-up's GPQA Diamond setting (182/198 = 91.9, job 1797718656-3ec97591e2): reasoning_effort
                # max, temperature 1.0, top_p 1.0, min_p 0.005 (server default), one zero-shot request per question.
                # max_gen_toks is the shipped 73728 context minus 2K for the prompt and chat template.
                task_name="r1_gpqa_diamond",
                tokenizer_backend="none",
                capture_reasoning=True,
                score=EvalTaskScore(
                    # No card score for GPQA Diamond: no published or GPU reference (as the QB2 subset scores);
                    # the full set is reported ungraded.
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # ci-nightly runs the first 80 questions (lm-eval --limit, dataset order) against the local
                    # QB2 result on exactly those questions under this task's token cap: 74/80 at the bring-up's
                    # 122880-token cap, of which 3 correct answers (rows 8, 15, 48: 79.9K-96.0K tokens) cannot
                    # finish within 71680, so 71/80. Tolerance 0.10 keeps P(fail) at 0.3% for a binomial at that
                    # rate (agentic-models nemochonk_nano_95b_a7b_preview provenance/gpqa_diamond_198.json).
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=88.75,
                            ref="local QB2 GPQA on the first 80 questions: 71/80 within 71680 tokens (74/80 uncapped; 1 run, job 1797718656-3ec97591e2, m1 2026-12-20); needs 63/80",
                            tolerance=0.10,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=16,
                use_chat_api=True,
                model_kwargs={
                    "max_length": 73728,
                    "timeout": 14400,
                },
                gen_kwargs={
                    "stream": "false",
                    "reasoning_effort": "max",
                    "max_gen_toks": 71680,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 1.0,
                    # top_k off, as the bring-up sent none: without it lm-eval's task default top_k 40 goes out.
                    "top_k": 0,
                },
                # ci-nightly: the first 80 questions; all 198 without a limit mode.
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 80,
                    EvalLimitMode.SMOKE_TEST: 2,
                },
            ),
            # The five-task Terminal-Bench 2.1 and SWE-bench Verified QB2 subsets in every mode, each gated at 1
            # of 5 in ci-nightly, with Max reasoning (the bring-up's agentic setting). Budgets fit the 73728
            # context; 16384 output tokens per mini-swe-agent step as in the bring-up's SWE-bench run.
            _qb2_terminal_bench_2_1_task(
                sampling=_NEMOCHONK_AGENTIC_SAMPLING,
                max_input_tokens=56 * 1024,
                max_output_tokens=16 * 1024,
            ),
            _qb2_swe_bench_verified_task(
                sampling=_NEMOCHONK_AGENTIC_SAMPLING,
                max_tokens=16 * 1024,
            ),
        ],
    ),
    # meta-models/Muse-Glimmer-1.5-30B (muse-glimmer15-30b-qb2, the repo's only profile): GPQA Diamond plus the
    # bring-up's own agentic gates: DeepSWE v1.1, its 20 tasks, >= 11 solved, and Terminal-Bench 2.1, its 10
    # tasks, >= 3 solved (the gate counts the audited number, see the PR). The bring-up's evaluation
    # settings: card sampling (temperature 1.0, top_p 0.95, top_k 64, sampled on device), reasoning effort xhigh
    # (the served template's default; GPQA sends it explicitly, as the bring-up did).
    EvalConfig(
        hf_model_repo="meta-models/Muse-Glimmer-1.5-30B",
        tasks=[
            EvalTask(
                # Up to 120000 generated tokens per question within a 131072-token request, as in the
                # bring-up's GPQA run (its longest reply: 74208 tokens, none capped).
                task_name="r1_gpqa_diamond",
                capture_reasoning=True,
                score=EvalTaskScore(
                    # The card publishes no GPQA Diamond score and there is no GPU reference: the full
                    # set is reported ungraded.
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # ci-nightly runs the first 80 questions (lm-eval --limit, dataset order) against the
                    # local QB2 result on exactly those questions; tolerance 0.10 needs 66/80, P(fail)
                    # 0.1% for a binomial at 74/80. The full 198 run scored 178/198 (89.9%).
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=92.5,
                            ref="local QB2 GPQA on the first 80 questions: 74/80 (full 198 run 178/198, bring-up build b15 534fa47e450, m2 2026-12-27); needs 66/80",
                            tolerance=0.10,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=16,
                use_chat_api=True,
                model_kwargs={
                    "max_length": 131072,
                    "timeout": 14400,
                },
                gen_kwargs={
                    "stream": "false",
                    "reasoning_effort": "xhigh",
                    "max_gen_toks": 120000,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 64,
                },
                # ci-nightly: the first 80 questions; all 198 without a limit mode.
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 80,
                    EvalLimitMode.SMOKE_TEST: 2,
                },
            ),
            # The bring-up's agent settings: 65536 output tokens and up to 3 h per call; Terminal-Bench inputs up
            # to the served 1048576 context less that output, terminus-2 with interleaved thinking and at most 250
            # turns, 2 h per task (no drawn task's own limit is longer), 4 at a time; DeepSWE with mini-swe-agent
            # 2.4.6, no step limit, each task's own 3 h, 6 at a time.
            # Gates: CI grades the verifier's raw solve count against min_solved (3 of 10, 11 of 20). The release
            # gate counts audited solves, and that audit is manual, not graded by CI: after each full release run
            # the release driver reads every solved trial and does not count one that reached the answer through
            # its environment (git history, solution or test files, network). The audited counts are in this
            # model's TTI PR (#5824); a release passes only when they meet the same gates.
            _MUSE_GLIMMER15_TERMINAL_BENCH_2_1_TASK,
            _qb2_deepswe_task(
                sampling=_MUSE_GLIMMER15_CARD_SAMPLING,
                task_subset=_MUSE_GLIMMER15_DEEPSWE_TASKS,
                min_solved=11,
                max_tokens=64 * 1024,
            ),
        ],
    ),
    # IFM/K2-Horizon-MoVA-36B-A4B (TP4/EP4, P300X2): GPQA Diamond (evals workflow) and a
    # 5-task Terminal-Bench 2.1 subset (agentic workflow, --ci-mode). Model-card settings:
    # reasoning_effort=high (the chat template default), temperature 1.0, top_p 0.95; 32768
    # output tokens as in the card's HF example.
    EvalConfig(
        hf_model_repo="IFM/K2-Horizon-MoVA-36B-A4B",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=80.8,
                    published_score_ref="https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B#benchmark-results",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # ci-nightly runs the first 40 questions (lm-eval --limit, dataset order)
                    # against this model's QB2 CI accuracy on exactly those questions;
                    # tolerance 0.10 keeps P(fail) under 5% for a binomial at that rate.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=80.0,
                            ref="QB2 CI GPQA on the first 40 questions: 32/40 (tt-shield run 45616714055, 160/198 on the full set); needs 28/40",
                            tolerance=0.10,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                model_kwargs={
                    "max_length": 524288,
                    # A 32768-token answer at 32 users (~20 tok/s/user) takes ~30 min;
                    # the margin covers queueing when the KV pool is full.
                    "timeout": 14400,
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 32768,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                },
                # ci-nightly: the first 40 questions; all 198 with run-full-evals (no --ci-mode).
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 40,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # Set up as the K2-Horizon-7B row: dispatch the agentic workflow with --ci-mode
            # for its 5-task subset only (no limit mode runs all 89 tasks).
            _qb2_terminal_bench_2_1_task(
                # Model-card sampling (temperature 1.0, top_p 0.95), host-sampled; 128K input
                # plus 32K output; prefix caching serves the repeated history.
                sampling=_QB2Sampling(temperature=1.0, top_p=0.95),
                max_input_tokens=128 * 1024,
                max_output_tokens=32 * 1024,
                task_subset=_K2_HORIZON_TERMINAL_BENCH_2_1_CI_SUBSET,
                subset_in_every_mode=False,
                # The MoVA chat template rejects assistant history turns without a thinking
                # field, so feed reasoning_content back into the history.
                interleaved_thinking=True,
                smoke_test_limit=5,
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="google/gemma-4-26B-A4B-it",
        tasks=[
            # The model-card evals, which are what the ci-nightly (--ci-mode) and ci-long
            # presets run, sized as on the 31B: GPQA Diamond in full (198), one 24-task
            # Terminal-Bench 2 wave, the LiveCodeBench v6 window (131) and 865 MMMU-Pro
            # questions.
            EvalTask(
                # R1-style zero-shot reasoning GPQA Diamond; scores
                # exact_match,none. Published ref is the official Gemma 4
                # model-card score.
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=82.3,
                    published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4",
                    # Same protocol as this entry (pinned lm-eval fork r1_gpqa_diamond, full 198, thinking on,
                    # T=1.0/top-k 20/top-p 0.95, seed 42) on the baseline bf16 checkpoint google/gemma-4-26B-A4B-it
                    # served by vLLM 0.30.0 on an A100 80 GB: 80.81.
                    gpu_reference_score=80.81,
                    gpu_reference_score_ref="same-protocol GPU run: lm-eval r1_gpqa_diamond (198), baseline google/gemma-4-26B-A4B-it (bf16) on vLLM 0.30.0 (A100 80 GB), thinking on, T=1.0/top-k 20/top-p 0.95, seed 42",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                # Use the chat endpoint so the server applies the chat template
                # and the per-request chat_template_kwargs below.
                use_chat_api=True,
                # Both references are thinking-mode runs. The mode is pinned per profile
                # through the catalog's eval_task_request_body_overrides (two implementations
                # share this task): the tt-transformers entries pin thinking on, the dedicated
                # gemma4_26b_a4b_qb2 profile pins it off. No task-level pin, so neither
                # profile's override conflicts.
                model_kwargs={
                    "max_length": 131072,
                    # lm-eval's default HTTP timeout is 1800 s. Under 32 concurrent
                    # thinking generations a QB2 answer can take 1-2 h (this model lost
                    # 52 samples to a 2 h timeout on one shield run), so allow 4 h.
                    "timeout": 14400,
                },
                # Thinking-mode sampling (Gemma 4 model card / HF README):
                # temperature=1.0, top_p=0.95, top_k=20.
                # stream=false is REQUIRED: lm-eval's local-chat-completions
                # streaming parser raises KeyError 'message' on every response.
                gen_kwargs={
                    "stream": "false",
                    # 124K like the 31B / 12B tasks (strictly below max_length): the 32K cap
                    # truncated thinking traces on the full set, and a truncated trace scores 0.
                    "max_gen_toks": 124 * 1024,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                # Both presets run the full 198 questions (no preset entry), as on the 31B.
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="terminal_bench_2",
                request_body={
                    "seed": 9472,
                    "repetition_detection": {
                        "min_pattern_size": 16,
                        "max_pattern_size": 1024,
                        "min_count": 8,
                    },
                },
                # Gating: graded against the published score with the 24-task preset wave.
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=14.0,
                    published_score_ref="https://arxiv.org/abs/2607.02770",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2",
                    dataset_ref=TERMINAL_BENCH_2_DATASET_REF,
                    agent="terminus-2",
                    # Default Docker address pools allow ~31 compose networks per host (one per
                    # trial); 24 leaves headroom for the runner's own networks. More needs
                    # a daemon.json change on the runners (tt-shield #1248).
                    n_concurrent_trials=24,
                    n_attempts=1,
                    n_tasks=None,
                    # 5 h per task: the 3 h budget left 5 of the 24-task wave unfinished on the QB2
                    # release run (shield 40142241727), which writes no score for an errored wave.
                    agent_timeout_sec=5 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 96 * 1024,
                            "max_output_tokens": 32 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 32 * 1024,
                            "timeout": 60 * 60,
                            "extra_body": {
                                "top_k": 20,
                                # Thinking on per request (the published number is a
                                # thinking-mode run); every Gemma 4 eval pins its own
                                # mode per request.
                                "chat_template_kwargs": {"enable_thinking": True},
                            },
                        },
                    },
                    # Both presets: one wave of 24 fixed tasks (seed-42 sample of the 89;
                    # 24 concurrent trials x 3h20 budget keeps the job under 6 h).
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: GEMMA4_TERMINAL_BENCH_2_WAVE,
                        EvalLimitMode.CI_LONG: GEMMA4_TERMINAL_BENCH_2_WAVE,
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
            EvalTask(
                # LiveCodeBench on the chat endpoint with thinking on (same
                # sampling as r1_gpqa_diamond). Scored on the model card's "v6"
                # window via doc_ids (see LIVECODEBENCH_V6_DOC_IDS); same task
                # settings as the 31B entry.
                task_name="livecodebench",
                # Gating: graded against the published score on the full v6 window (131).
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=77.1,
                    published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4",
                    # Same protocol as this entry (pinned lm-eval fork, livecodebench v6 window, the same 131
                    # fixed problems, thinking on, T=1.0/top-k 20/top-p 0.95, seed 42) on the baseline bf16
                    # checkpoint google/gemma-4-26B-A4B-it served by vLLM 0.30.0 on an A100 80 GB: 75.57.
                    gpu_reference_score=75.57,
                    gpu_reference_score_ref="same-protocol GPU run: lm-eval livecodebench (131 fixed v6 problems), baseline google/gemma-4-26B-A4B-it (bf16) on vLLM 0.30.0 (A100 80 GB), thinking on, T=1.0/top-k 20/top-p 0.95, seed 42",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["acc,none"],
                        "unit": "percent",
                    },
                ),
                use_chat_api=True,
                thinking=True,
                max_concurrent=64,
                allow_code_execution=True,
                model_kwargs={
                    "max_length": 131072,
                    "timeout": 7200,
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 64 * 1024,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                # Both presets run the whole v6 window (no preset entry): a subset would
                # not compare to the model card.
                doc_ids=LIVECODEBENCH_V6_DOC_IDS,
            ),
            EvalTask(
                # MMMU-Pro standard split, chain-of-thought prompt, on the stock lmms-eval
                # openai_compatible client with thinking off per request: see the 31B entry
                # for the protocol and the client's limits (32 requests in flight,
                # max_new_tokens capped at 4096).
                eval_class="openai_compatible",
                task_name="mmmu_pro_standard_cot",
                # Graded against a same-protocol baseline GPU measurement of the preset subset:
                # lmms-eval's standard CoT protocol scores ~6 points under the model card on this
                # checkpoint on a GPU too (67.5 vs 73.8), so the published score is not the reference.
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                thinking=False,
                batch_size=32,
                max_concurrent=32,
                score=EvalTaskScore(
                    published_score=73.8,
                    published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4",
                    # Full 1730-doc set not measured on a GPU; the presets below cover the release runs.
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # Same protocol as this entry (lmms-eval v0.4.1 mmmu_pro_standard_cot, 865-doc
                    # subset = --limit 0.5, thinking off, greedy) on the baseline bf16 checkpoint
                    # google/gemma-4-26B-A4B-it served by vLLM 0.30.0 on an A100 80 GB: 67.51 (584/865).
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=67.51,
                            ref="same-protocol GPU run: lmms-eval v0.4.1 mmmu_pro_standard_cot, 865-doc subset, baseline google/gemma-4-26B-A4B-it (bf16) on vLLM 0.30.0 (A100 80 GB), thinking off, greedy",
                            tolerance=0.05,
                        ),
                        EvalLimitMode.CI_LONG: ModeReferenceScore(
                            score=67.51,
                            ref="same-protocol GPU run: lmms-eval v0.4.1 mmmu_pro_standard_cot, 865-doc subset, baseline google/gemma-4-26B-A4B-it (bf16) on vLLM 0.30.0 (A100 80 GB), thinking off, greedy",
                            tolerance=0.05,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "mmmu_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_retries": 1,
                    "timeout": "9999",
                },
                gen_kwargs={
                    "stream": "False",
                    # The client's cap; a thinking-off CoT answer fits in it.
                    "max_new_tokens": "4096",
                },
                # Both presets: 0.5 = 865 questions (standard error ~1.5 points); no preset =
                # the full 1,730. A 173-question slice cannot judge the published number.
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.5,
                    EvalLimitMode.CI_LONG: 0.5,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="google/gemma-4-12B-it",
        tasks=[
            # The model-card evals, which are what the ci-nightly (--ci-mode) and ci-long
            # presets run, sized as on the 31B: GPQA Diamond in full (198), one 24-task
            # Terminal-Bench 2 wave, the LiveCodeBench v6 window (131) and 865 MMMU-Pro
            # questions.
            EvalTask(
                # R1-style zero-shot reasoning GPQA Diamond (see gemma-4-31B-it
                # note above). Thinking-mode GPQA; scores exact_match,none.
                # Published ref is the official Gemma 4 model-card score.
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    # Official Gemma 4 model card / HF README (12B Unified).
                    published_score=78.8,
                    published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4",
                    # Same protocol as this entry (pinned lm-eval fork r1_gpqa_diamond, full 198, thinking on,
                    # T=1.0/top-k 20/top-p 0.95, seed 42) on the baseline bf16 checkpoint google/gemma-4-12B-it
                    # served by vLLM 0.30.0 on an A100 80 GB: 74.24.
                    gpu_reference_score=74.24,
                    gpu_reference_score_ref="same-protocol GPU run: lm-eval r1_gpqa_diamond (198), baseline google/gemma-4-12B-it (bf16) on vLLM 0.30.0 (A100 80 GB), thinking on, T=1.0/top-k 20/top-p 0.95, seed 42",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                # Use the chat endpoint so the server applies the chat template
                # and the per-request chat_template_kwargs below; client-side
                # apply_chat_template on /v1/completions would render with the
                # template's default enable_thinking=false and suppress native
                # reasoning (see gemma-4-31B-it note above).
                use_chat_api=True,
                # Thinking on per request (both references are thinking mode);
                # every Gemma 4 eval pins its own mode per request.
                thinking=True,
                # Default concurrency (32), same as the 31B task: the release entries'
                # KV pools hold 32 x 124K worst case with queueing rather than thrashing.
                model_kwargs={
                    "max_length": 131072,
                    # lm-eval's default HTTP timeout is 1800 s. Under 32 concurrent
                    # thinking generations a QB2 answer can take 1-2 h (the 26B lost
                    # 52 samples to a 2 h timeout on one shield run), so allow 4 h.
                    "timeout": 14400,
                },
                # Thinking-mode sampling for published-score GPQA (model card 78.8).
                # stream=false is REQUIRED: lm-eval's local-chat-completions
                # streaming parser raises KeyError 'message' on every response.
                gen_kwargs={
                    "stream": "false",
                    # 124K like the 31B task (strictly below max_length): a 32K cap cut
                    # 7/198 thinking traces on the full set and those items scored 0.
                    "max_gen_toks": 124 * 1024,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                # Both presets run the full 198 questions (no preset entry), as on the 31B.
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="terminal_bench_2",
                # Gating: graded against the published score with the 24-task preset wave.
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=18.0,
                    published_score_ref="https://arxiv.org/abs/2607.02770",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2",
                    dataset_ref=TERMINAL_BENCH_2_DATASET_REF,
                    agent="terminus-2",
                    # Default Docker address pools allow ~31 compose networks per host (one per
                    # trial); 24 leaves headroom for the runner's own networks. More needs
                    # a daemon.json change on the runners (tt-shield #1248).
                    n_concurrent_trials=24,
                    n_attempts=1,
                    n_tasks=None,
                    agent_timeout_sec=5 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 96 * 1024,
                            "max_output_tokens": 32 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 32 * 1024,
                            "timeout": 60 * 60,
                            "extra_body": {
                                "top_k": 20,
                                # Thinking on per request (the published number is a
                                # thinking-mode run); every Gemma 4 eval pins its own
                                # mode per request.
                                "chat_template_kwargs": {"enable_thinking": True},
                            },
                        },
                    },
                    # Both presets: one wave of 24 fixed tasks (seed-42 sample of the 89;
                    # 24 concurrent trials x 3h20 budget keeps the job under 6 h).
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: GEMMA4_TERMINAL_BENCH_2_WAVE,
                        EvalLimitMode.CI_LONG: GEMMA4_TERMINAL_BENCH_2_WAVE,
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
            EvalTask(
                # LiveCodeBench on the chat endpoint with thinking on, scored on
                # the model card's "v6" window (LIVECODEBENCH_V6_DOC_IDS).
                task_name="livecodebench",
                # Gating: graded against the published score on the full v6 window (131).
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=72.0,
                    published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4",
                    # Same protocol as this entry (pinned lm-eval fork, livecodebench v6 window, the same 131
                    # fixed problems, thinking on, T=1.0/top-k 20/top-p 0.95, seed 42) on the baseline bf16
                    # checkpoint google/gemma-4-12B-it served by vLLM 0.30.0 on an A100 80 GB: 73.28.
                    gpu_reference_score=73.28,
                    gpu_reference_score_ref="same-protocol GPU run: lm-eval livecodebench (131 fixed v6 problems), baseline google/gemma-4-12B-it (bf16) on vLLM 0.30.0 (A100 80 GB), thinking on, T=1.0/top-k 20/top-p 0.95, seed 42",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["acc,none"],
                        "unit": "percent",
                    },
                ),
                use_chat_api=True,
                thinking=True,
                max_concurrent=64,
                allow_code_execution=True,
                model_kwargs={
                    "max_length": 131072,
                    "timeout": 7200,
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 64 * 1024,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                # Both presets run the whole v6 window (no preset entry): a subset would
                # not compare to the model card.
                doc_ids=LIVECODEBENCH_V6_DOC_IDS,
            ),
            EvalTask(
                # MMMU-Pro standard split, chain-of-thought prompt, on the stock lmms-eval
                # openai_compatible client with thinking off per request: see the 31B entry
                # for the protocol and the client's limits (32 requests in flight,
                # max_new_tokens capped at 4096).
                eval_class="openai_compatible",
                task_name="mmmu_pro_standard_cot",
                # Graded against a same-protocol baseline GPU measurement of the preset subset:
                # lmms-eval's standard CoT protocol scores ~8 points under the model card on this
                # checkpoint on a GPU too (61.9 vs 69.1), so the published score is not the reference.
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                thinking=False,
                batch_size=32,
                max_concurrent=32,
                score=EvalTaskScore(
                    published_score=69.1,
                    published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4",
                    # Full 1730-doc set not measured on a GPU; the presets below cover the release runs.
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # Same protocol as this entry (lmms-eval v0.4.1 mmmu_pro_standard_cot, 865-doc
                    # subset = --limit 0.5, thinking off, greedy) on the baseline bf16 checkpoint
                    # google/gemma-4-12B-it served by vLLM 0.30.0 on an A100 80 GB: 61.85 (535/865).
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=61.85,
                            ref="same-protocol GPU run: lmms-eval v0.4.1 mmmu_pro_standard_cot, 865-doc subset, baseline google/gemma-4-12B-it (bf16) on vLLM 0.30.0 (A100 80 GB), thinking off, greedy",
                            tolerance=0.05,
                        ),
                        EvalLimitMode.CI_LONG: ModeReferenceScore(
                            score=61.85,
                            ref="same-protocol GPU run: lmms-eval v0.4.1 mmmu_pro_standard_cot, 865-doc subset, baseline google/gemma-4-12B-it (bf16) on vLLM 0.30.0 (A100 80 GB), thinking off, greedy",
                            tolerance=0.05,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "mmmu_acc,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_retries": 1,
                    "timeout": "9999",
                },
                gen_kwargs={
                    "stream": "False",
                    # The client's cap; a thinking-off CoT answer fits in it.
                    "max_new_tokens": "4096",
                },
                # Both presets: 0.5 = 865 questions (standard error ~1.5 points); no preset =
                # the full 1,730. A 173-question slice cannot judge the published number.
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.5,
                    EvalLimitMode.CI_LONG: 0.5,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                # FLEURS en_us speech recognition (WER), the model card's audio benchmark
                # for the 12B: the 647 test utterances on the stock lmms-eval
                # openai_compatible client, thinking off per request like MMMU-Pro. The
                # request-overrides wrapper sends each utterance as an OpenAI input_audio
                # part (16-bit PCM WAV; lmms-eval v0.4.1 forwards the HF Audio dict
                # unencoded). The task ships in the EVALS_VISION pin; the EVALS_AUDIO venv
                # is tt-media-server's /audio client, not a chat-completions client.
                eval_class="openai_compatible",
                task_name="fleurs_en",
                # Only profiles that serve audio run it (the 12B Blackhole QB2 / Galaxy /
                # GPU blocks); the text-only blocks skip it like MMMU-Pro.
                modalities=["audio"],
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                thinking=False,
                batch_size=32,
                max_concurrent=32,
                score=EvalTaskScore(
                    # Model card: WER 0.069 for the 12B, an average over the FLEURS
                    # languages except Chinese (the English split should score at least
                    # as well). Graded as 100 - WER so the higher-is-better accuracy
                    # check applies.
                    published_score=100 - 6.9,
                    published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4",
                    # Same-protocol GPU reference: lmms-eval v0.4.1 fleurs_en (647), baseline bf16 on an
                    # A100 80 GB via stock vLLM 0.30.0, thinking off, greedy, WAV input_audio (2026-10-19):
                    #   vllm serve google/gemma-4-12B-it --dtype bfloat16 --max-model-len 32768 --max-num-seqs 32 \
                    #     --reasoning-parser gemma4 --default-chat-template-kwargs '{"enable_thinking": true}' --port 8000
                    #   python run.py --model google/gemma-4-12B-it --workflow evals --tt-device gpu --dev-mode \
                    #     --server-url http://127.0.0.1 --service-port 8000 --eval-tasks fleurs_en
                    gpu_reference_score=100 - 6.63,
                    gpu_reference_score_ref="same-protocol GPU run: lmms-eval v0.4.1 fleurs_en (647), baseline bf16 A100 80 GB, stock vLLM, thinking off, greedy, WAV input_audio (2026-10-19, WER 6.63)",
                    # lmms-eval reports WER in percent; the gate itself scores a
                    # "WER"-unit task as 100 - WER (llm_eval_tests), so the raw key is
                    # returned here like the other WER tasks.
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "wer,none",
                        ],
                        "unit": "WER",
                    },
                ),
                model_kwargs={
                    "max_retries": 1,
                    "timeout": "9999",
                },
                gen_kwargs={
                    "stream": "False",
                    # Transcripts are short: the task's own budget (thinking off).
                    "max_new_tokens": "256",
                },
                # Both presets run the full 647 utterances (minutes at 32 in flight).
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="google/gemma-4-E4B-it",
        tasks=[
            EvalTask(
                # R1-style zero-shot reasoning GPQA Diamond (see gemma-4-31B-it
                # note above). Thinking-mode GPQA; scores exact_match,none.
                # Published/GPU refs are official Gemma 4 model-card scores.
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=58.6,
                    published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                # Use the chat endpoint so the server applies the chat template
                # (and thus --default-chat-template-kwargs '{"enable_thinking":
                # true}'); client-side apply_chat_template on /v1/completions
                # would render with the default enable_thinking=false and
                # suppress native reasoning (see gemma-4-31B-it note above).
                use_chat_api=True,
                model_kwargs={
                    "max_length": 131072,
                },
                # Thinking-mode sampling (Gemma 4 model card / HF README):
                # temperature=1.0, top_p=0.95, top_k=20.
                # stream=false is REQUIRED: lm-eval's local-chat-completions
                # streaming parser raises KeyError 'message' on every response.
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 32 * 1024,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="terminal_bench_2",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=8.0,
                    published_score_ref="https://arxiv.org/abs/2607.02770",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2",
                    agent="terminus-2",
                    n_concurrent_trials=5,
                    n_attempts=1,
                    n_tasks=None,
                    agent_timeout_sec=3 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 96 * 1024,
                            "max_output_tokens": 32 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 32 * 1024,
                            "timeout": 60 * 60,
                            "extra_body": {
                                "top_k": 20,
                            },
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/caffe-cifar-10",
                            "terminal-bench/password-recovery",
                            "terminal-bench/portfolio-optimization",
                            "terminal-bench/hf-model-inference",
                            "terminal-bench/financial-document-processor",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
            EvalTask(
                task_name="swe_bench_verified",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=HarborEvalConfig(
                    dataset="swebench-verified",
                    agent="mini-swe-agent",
                    n_concurrent_trials=5,
                    n_attempts=1,
                    n_tasks=None,
                    agent_timeout_sec=2 * 60 * 60,
                    agent_kwargs={
                        "version": MINI_SWE_AGENT_VERSION,
                        # Output cap left at the value the pre-Harbor runs used,
                        # chosen so input + output (96K + 32K = 128K) fit
                        # gemma-4's 131072 ctx.
                        "max_tokens": 32 * 1024,
                        "config": {
                            "model": {
                                "model_kwargs": {
                                    "temperature": 1.0,
                                    "top_p": 0.95,
                                    "extra_body": {"top_k": 20},
                                }
                            }
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "django__django-11299",
                            "astropy__astropy-14096",
                            "matplotlib__matplotlib-25332",
                            "sympy__sympy-13551",
                            "scikit-learn__scikit-learn-14629",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="google/gemma-4-E2B-it",
        tasks=[
            EvalTask(
                # R1-style zero-shot reasoning GPQA Diamond (see gemma-4-31B-it
                # note above). Thinking-mode GPQA; scores exact_match,none.
                # Published/GPU refs are official Gemma 4 model-card scores.
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=43.4,
                    published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                # Use the chat endpoint so the server applies the chat template
                # (and thus --default-chat-template-kwargs '{"enable_thinking":
                # true}'); client-side apply_chat_template on /v1/completions
                # would render with the default enable_thinking=false and
                # suppress native reasoning (see gemma-4-31B-it note above).
                use_chat_api=True,
                model_kwargs={
                    "max_length": 131072,
                },
                # Thinking-mode sampling (Gemma 4 model card / HF README):
                # temperature=1.0, top_p=0.95, top_k=20.
                # stream=false is REQUIRED: lm-eval's local-chat-completions
                # streaming parser raises KeyError 'message' on every response.
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 32 * 1024,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_k": 20,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="terminal_bench_2",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=3.0,
                    published_score_ref="https://arxiv.org/abs/2607.02770",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2",
                    agent="terminus-2",
                    n_concurrent_trials=5,
                    n_attempts=1,
                    n_tasks=None,
                    agent_timeout_sec=3 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            "max_input_tokens": 96 * 1024,
                            "max_output_tokens": 32 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 32 * 1024,
                            "timeout": 60 * 60,
                            "extra_body": {
                                "top_k": 20,
                            },
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/caffe-cifar-10",
                            "terminal-bench/password-recovery",
                            "terminal-bench/portfolio-optimization",
                            "terminal-bench/hf-model-inference",
                            "terminal-bench/financial-document-processor",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
            EvalTask(
                task_name="swe_bench_verified",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref="https://ai.google.dev/gemma/docs/core/model_card_4",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=HarborEvalConfig(
                    dataset="swebench-verified",
                    agent="mini-swe-agent",
                    n_concurrent_trials=5,
                    n_attempts=1,
                    n_tasks=None,
                    agent_timeout_sec=2 * 60 * 60,
                    agent_kwargs={
                        "version": MINI_SWE_AGENT_VERSION,
                        # Output cap left at the value the pre-Harbor runs used,
                        # chosen so input + output (96K + 32K = 128K) fit
                        # gemma-4's 131072 ctx.
                        "max_tokens": 32 * 1024,
                        "config": {
                            "model": {
                                "model_kwargs": {
                                    "temperature": 1.0,
                                    "top_p": 0.95,
                                    "extra_body": {"top_k": 20},
                                }
                            }
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "django__django-11299",
                            "astropy__astropy-14096",
                            "matplotlib__matplotlib-25332",
                            "sympy__sympy-13551",
                            "scikit-learn__scikit-learn-14629",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
        ],
    ),
    EvalConfig(
        hf_model_repo="google/diffusiongemma-26B-A4B-it",
        tasks=[
            EvalTask(
                # Official DiffusionGemma protocol: GPQA-Diamond 0-shot CoT with
                # flexible extraction of the final "(X)" answer. Scored serving
                # intentionally omits a reasoning parser so lm-eval receives the
                # complete answer in message.content.
                task_name="gpqa_diamond_cot_zeroshot",
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=70.0,
                    gpu_reference_score_ref=(
                        "DiffusionGemma GPU GPQA baseline: "
                        "https://github.com/tenstorrent/tt-shield/actions/runs/31434385185"
                    ),
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,flexible-extract"],
                        "unit": "percent",
                    },
                    # The shared gate accepts score/reference >= 1 - tolerance.
                    # A 3-point margin on the 70% GPU baseline sets the boundary
                    # at 67%; attainable GPQA scores are discrete, so the first
                    # passing score is strictly greater than 67%.
                    tolerance=3 / 70,
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                # GPQA prompts fit in a much smaller evaluation window than the
                # model's 256K serving capacity. Keeping the eval budget at 16K
                # avoids allocating context that the task cannot use.
                model_kwargs={"max_length": 16384},
                gen_kwargs={
                    # local-chat-completions requires non-streamed responses.
                    "stream": "false",
                    # Override this lm-eval task's deterministic defaults. DG
                    # samples on device and only accepts neutral API values.
                    "do_sample": "true",
                    "temperature": 1.0,
                    # Leave room for the longest 2432-token GPQA prompt and emit
                    # only whole 256-token diffusion canvases:
                    # (16384 - 2432) // 256 * 256 = 13824.
                    "max_gen_toks": 13824,
                    "until": [],
                },
                propagate_seed_to_gen_kwargs=False,
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                },
            ),
            EvalTask(
                task_name="terminal_bench_2_1",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2-1",
                    agent="terminus-2",
                    n_concurrent_trials=1,
                    n_attempts=1,
                    n_tasks=89,
                    # The selected tasks are estimated at 5-20 expert minutes.
                    # DiffusionGemma is slower than the reference agents, but a
                    # bounded 45-minute budget keeps a stuck trial from
                    # consuming an entire nightly window.
                    agent_timeout_sec=45 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            # The deterministic CI tasks have short
                            # instructions and artifacts. Bound accumulated
                            # tool history so an unproductive loop cannot grow
                            # into a device-fatal long prefill.
                            "max_input_tokens": 16 * 1024,
                            "max_output_tokens": 4 * 1024,
                        },
                        "llm_kwargs": {
                            # DiffusionGemma's model-owned sampler accepts only
                            # the neutral vLLM sampling values.
                            "top_p": 1.0,
                            # Emit only whole 256-token diffusion canvases.
                            "max_tokens": 4 * 1024,
                            "timeout": 15 * 60,
                        },
                    },
                    # Together these exercise OpenSSL/file verification, Git
                    # recovery, and edit/compile/formal-proof loops without the
                    # multi-hour build, cryptanalysis, or VM tasks.
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/fix-git",
                            "terminal-bench/openssl-selfsigned-cert",
                            "terminal-bench/prove-plus-comm",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 1,
                },
            ),
        ],
    ),
    # =========================================================================
    # Aleph-Alpha/Kolibri-1-BF16 (TP4 autoport, P300X2). Reasoning model; the
    # model card recommends temperature 1.0, top_p 0.97, top_k 128 with thinking
    # on (reasoning_effort=high, the chat template default). Published scores are
    # the model card's own single-harness table (GPQA Diamond EN 84.8, AIME 2025
    # EN 95.8). No GPU reference run exists yet (tt-agentic-bringup-qb2#76).
    # MMLU-Pro is not run: 3.4 h of CI for an EXPERIMENTAL-waived score that
    # needs the GPU reference (#76) to interpret.
    # Chat API so the server renders the native template and the kolibri1
    # reasoning parser separates thinking from the final answer.
    #
    # Nightly (= ci-long; tt-shield's --ci-mode always runs ci-nightly) is the
    # productization set: AIME full (30, one pass) and GPQA Diamond 80, both at
    # a 64K thinking budget. Measured on the 32-slot QB2 CI server (runs
    # 37777268044 and 37864081794): AIME 25K tokens/question, 16 slots -> ~54
    # tok/s (30 -> 3.8 h); GPQA at 64K ~21K+ tokens/question and KV-bound (the
    # 368K-token KV cache holds ~6 full 64K generations, so 8-20 requests run
    # instead of 32 and aggregate decode drops from ~114 to ~85 tok/s): 80 ->
    # ~6-7 h, full 198 -> >= 14.5 h, which does not fit next to anything in
    # tt-shield's 1080-minute job (run 37864081794 was cancelled at the cap with
    # GPQA at 142/198 and NO artifacts, losing the finished scores).
    # Hence: AIME first, GPQA last, and in the CI modes each task bounded
    # (wall_clock_timeout_seconds_map) with setup (~35 min) + sum of bounds
    # < 18 h (0.6 + 4.5 + 8 = 13.1 h). Full runs (no limit mode) score the whole
    # datasets and stay unbounded: the CI bounds would cut them off with no
    # score. A per-user 64K generation takes 3.6-5.2 h (3.6-5 tok/s per user)
    # plus queue wait, so the lm-eval per-request timeout equals the CI task
    # bound: a timed-out request is re-sent from scratch (7 times in run
    # 37864081794), pure waste.
    # =========================================================================
    EvalConfig(
        hf_model_repo="Aleph-Alpha/Kolibri-1-BF16",
        tasks=[
            # Order matters: tasks run sequentially and GPQA (bounded, longest)
            # goes last so AIME is always scored.
            # Long-generation math check for the batched-decode MoE path
            # (tt-agentic-bringup-qb2#75). Informational ("should"): one pass over
            # 30 problems is +/-4 pts, and the model card's thinking budget is
            # unknown; this has to produce correct answers through tens of
            # thousands of decode steps on the grouped/EP path.
            EvalTask(
                task_name="aime25",
                priority="should",
                score=EvalTaskScore(
                    # Model card: AIME 2025 (EN) 95.8.
                    published_score=95.8,
                    published_score_ref="https://huggingface.co/Aleph-Alpha/Kolibri-1-BF16",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                max_concurrent=16,
                # CI bound: 4.5 h (measured 3h50m for 30 problems at 16 slots: the
                # tail of 64K solutions at ~5 tok/s per user dominates).
                wall_clock_timeout_seconds_map={
                    EvalLimitMode.CI_NIGHTLY: 16200,
                    EvalLimitMode.CI_LONG: 16200,
                    EvalLimitMode.SMOKE_TEST: 16200,
                },
                model_kwargs={
                    "max_length": 262144,
                    "timeout": 16200,  # == CI wall bound: never retry a request
                },
                # Model-card sampling; a 64K generation budget because AIME
                # solutions regularly exceed the 32K that empties GPQA answers.
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 65536,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.97,
                    "top_k": 128,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 30,  # all 30 problems, one pass (+/-4 pts)
                    EvalLimitMode.CI_LONG: 30,
                    EvalLimitMode.SMOKE_TEST: 0.05,  # 30 * 0.05 ~= 1
                },
            ),
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=84.8,
                    published_score_ref="https://huggingface.co/Aleph-Alpha/Kolibri-1-BF16",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                # CI bound: 8 h for 80 questions (estimate 6-7 h: ~1.8M tokens at
                # ~85 tok/s KV-bound plus the tail of 64K generations). Exceeding
                # it marks GPQA incomplete (rc=124) instead of losing the run.
                # Full GPQA (198) at 64K measured >= 14.5 h alone, so full runs
                # are unbounded.
                wall_clock_timeout_seconds_map={
                    EvalLimitMode.CI_NIGHTLY: 28800,
                    EvalLimitMode.CI_LONG: 28800,
                    EvalLimitMode.SMOKE_TEST: 28800,
                },
                model_kwargs={
                    "max_length": 262144,
                    "timeout": 28800,  # == CI wall bound: never retry a request
                },
                # Model-card sampling (temperature 1.0, top_p 0.97, top_k 128).
                # stream=false is required by lm-eval's chat-completions parser.
                # 64K budget: at 32K, 9 of 40 nightly answers came back empty
                # (thinking truncated) in CI runs 37616282707 and 37777268044.
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 65536,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.97,
                    "top_k": 128,
                },
                # 80 of 198 (+/-4.5 pts); the first 80 docs, a superset of the
                # 40 scored in runs 37616282707 / 37777268044.
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 80,
                    EvalLimitMode.CI_LONG: 80,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # =========================================================================
    # GLM-5.3-Flash on the Blackhole Galaxy (the persistent stack of tt-metal
    # models/demos/glm53_flash): GPQA Diamond, Terminal-Bench 2 and LiveCodeBench
    # on the chat endpoint with GLM's sampling (model card: temperature 1.0 /
    # top_p 0.95, no top_k). MMMU runs on the image profiles only (glm53_flash_1m,
    # glm53_flash_128k_mm: EVAL_CONFIG_VARIANTS["glm53-flash-mm"]). Sampled requests draw on the
    # device (sample_on_device_mode: all: the head's top-10 sampler applies
    # temperature / top_p to the 10 most likely tokens). The chat
    # template thinks by default ("Reasoning Effort: Max" + <think>), so no
    # enable_thinking kwarg is needed; --reasoning-parser glm45 (catalog) puts
    # the thought channel into reasoning_content. Concurrency 8: the default
    # profile glm53_flash_1m (a release run's) and glm53_flash admit 8 users,
    # all resident.
    # The client is clamped to a profile's max_concurrency
    # (llm_module/eval_command.py), so glm53_flash_mtp runs 4 and the 16-user
    # profiles run 8. max_length = the 128 K context (every profile serves it).
    # Published
    # scores are the model card's (.eval_results/GLM-5.3-Flash.yaml):
    # Terminal-Bench 2.1 84.3 (Claude Code harness, not terminus-2), DeepSWE
    # 63.4 (not SWE-bench Verified), no GPQA / LiveCodeBench number; GPU
    # references are not measured yet. No swe_bench_verified entry: the card
    # reports DeepSWE, so the run would have no reference to grade against.
    # =========================================================================
    EvalConfig(
        hf_model_repo="zai-org/GLM-5.3-Flash",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref="https://huggingface.co/zai-org/GLM-5.3-Flash",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # ci-nightly runs the first 10 questions (0.05 of 198). No GPU control fits this model on hand; the
                    # reference is the TT stack's own full-set score (served glm53_flash_1m, all 198 questions, thinking,
                    # T 1.0 / top-p 0.95: 86.87, tt-metal 8bf49e5cddb), so the gate needs 8 / 10 at tolerance 0.05.
                    # The 2026-11-19 release run (tt-metal aa822f5df1e) scored 9 / 10 on this subset.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=86.87,
                            ref="TT full-set GPQA Diamond (198 questions), served glm53_flash_1m, tt-metal 8bf49e5cddb; not a GPU control",
                            tolerance=0.05,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                # Chat endpoint: the server applies the chat template (thinking on
                # by default) and the reasoning parser.
                use_chat_api=True,
                max_concurrent=8,  # = the default 1 M profile's admission (8 resident users)
                model_kwargs={
                    "max_length": 131072,
                    # Long thinking generations exceed lm-eval's 1800 s default.
                    "timeout": 7200,
                },
                # stream=false is REQUIRED: lm-eval's local-chat-completions
                # streaming parser raises KeyError 'message' on every response.
                # top_k 10: lm-eval's GPQA task default is 40, above the stack's device sampler bound, so its requests would
                # move every step they share to the plugin's host sampler; 10 = max_device_top_k (8x4), the top-k the
                # release references were measured with.
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 64 * 1024,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 10,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                task_name="terminal_bench_2",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    # Model card: Terminal-Bench 2.1 in Claude Code 2.1.207 (temp
                    # 1.0, top_p 1, 64 K new tokens, 6 h) -- a different harness
                    # than this terminus-2 TB2 run; kept as the published number.
                    published_score=84.3,
                    published_score_ref="https://huggingface.co/zai-org/GLM-5.3-Flash",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # ci-nightly runs the five tasks of task_names_map. No GPU control fits this model on hand and the
                    # card's 84.3 is another harness, so the subset's reference is the TT stack's own score there: 3 / 5
                    # (60) in the 2026-11-19 release run (terminus-2, tt-metal 5cc6ac5624b); the gate needs 2 / 5 at
                    # tolerance 0.05.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=60.0,
                            ref="TT-measured on the five ci-nightly tasks (terminus-2), release run 2026-11-19, tt-metal 5cc6ac5624b; the card's 84.3 is Terminal-Bench 2.1 in Claude Code",
                            tolerance=0.05,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2",
                    agent="terminus-2",
                    # eight trials in flight = the default 1 M profile's 8 resident users, on the task budgets
                    # (TB2 tasks ask for 1-4 CPUs and 2-8 GB; the model card states no resource setting, so none
                    # is overridden)
                    n_concurrent_trials=8,
                    n_attempts=1,
                    n_tasks=None,  # full dataset
                    agent_timeout_sec=3 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            # The eval profile's context is 128 K; the agent sends
                            # about max_input + max_output per request.
                            "max_input_tokens": 96 * 1024,
                            "max_output_tokens": 32 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 32 * 1024,
                            "timeout": 60 * 60,
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/break-filter-js-from-html",
                            "terminal-bench/cobol-modernization",
                            "terminal-bench/compile-compcert",
                            "terminal-bench/feal-differential-cryptanalysis",
                            "terminal-bench/qemu-startup",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
            EvalTask(
                # LiveCodeBench (coding) on the chat endpoint with server-side thinking, GLM's sampling
                # (temperature 1.0 / top_p 0.95; top_k 10, below) and the 128 K eval context; scored on the "v6" window
                # via doc_ids (LIVECODEBENCH_V6_DOC_IDS) as the Gemma 4 entries are. The model card publishes no
                # LiveCodeBench number (.eval_results/GLM-5.3-Flash.yaml holds Terminal-Bench 2.1, DeepSWE and
                # HLE only); GPU references are not measured yet.
                task_name="livecodebench",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref="https://huggingface.co/zai-org/GLM-5.3-Flash",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # ci-nightly runs 6 problems (0.05 of the v6 window). No published or GPU LiveCodeBench number: the
                    # reference is this subset's score in the 2026-11-19 release run (2 / 6, tt-metal aa822f5df1e), so the
                    # gate needs 1 / 6 at tolerance 0.05.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=33.33,
                            ref="TT-measured on this 6-problem ci-nightly subset, release run 2026-11-19, tt-metal aa822f5df1e; not a GPU control",
                            tolerance=0.05,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["acc,none"],
                        "unit": "percent",
                    },
                ),
                use_chat_api=True,
                max_concurrent=8,  # = the default 1 M profile's admission
                allow_code_execution=True,
                model_kwargs={
                    "max_length": 131072,
                    "timeout": 7200,
                },
                # top_k 10: the task sets none; pinned so the eval does not depend on the server's override_generation_config
                # (10 = max_device_top_k on the 8x4, the top-k the release references were measured with).
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 64 * 1024,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 10,
                },
                doc_ids=LIVECODEBENCH_V6_DOC_IDS,
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
    # Hy4-flash GPU reference (8xH200, FP8 checkpoint, DFly2-5, 1M context).
    # Same tasks and sampling as Hy4-preview (model card: temperature 0.9,
    # top_p 1.0); lengths raised to the 1M context. Of these benchmarks the
    # model card scores only DeepSWE and AutomationBench; the rest have
    # published_score None. The SUPER_CLUSTER (blaze) overrides scale request
    # and trial concurrency to that deployment's 9 slots.
    EvalConfig(
        hf_model_repo="tencent/Hy4-flash",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                max_concurrent=16,
                use_chat_api=True,
                capture_reasoning=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=91.41,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5691#issuecomment-7513460049",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_length": 1024 * 1024,
                    "timeout": 4 * 60 * 60,
                },
                gen_kwargs={
                    "max_gen_toks": 250 * 1024,
                    "do_sample": "true",
                    "temperature": 0.9,
                    "top_p": 1.0,
                    "stream": "true",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
                device_overrides={"SUPER_CLUSTER": {"max_concurrent": 9}},
            ),
            EvalTask(
                task_name="longbench2_generate",
                max_concurrent=16,
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=73.13,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5691#issuecomment-7513466166",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                model_kwargs={
                    "max_length": 1024 * 1024,
                    "timeout": 4 * 60 * 60,
                },
                gen_kwargs={
                    "max_gen_toks": 64 * 1024,
                    "do_sample": "true",
                    "temperature": 0.9,
                    "top_p": 1.0,
                    "stream": "true",
                    # The task YAML's empty `until` would reach the Dynamo frontend as "stop": [], which it rejects
                    # with HTTP 400. The model's own EOS (tokenizer_config.json; fullwidth U+FF5C bars) is harmless.
                    "until": ["<｜hy_end:opensource｜>"],
                },
                custom_dataset_kwargs={
                    "minimum_isl": 256 * 1024,  # 256K
                    "maximum_isl": 980 * 1000,  # 980K (< 1048576 - 64K gen)
                    "pretrained": "tencent/Hy4-flash",
                    "tokenizer_num_proc": 32,
                },
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
                device_overrides={"SUPER_CLUSTER": {"max_concurrent": 9}},
            ),
            EvalTask(
                task_name="terminal_bench_2_1",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=78.41,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5691#issuecomment-7519931773",
                    # CI nightly runs the dataset's first 20 tasks (registry
                    # order, not alphabetical); torch-pipeline-parallelism hit a
                    # verifier timeout in the H200 run, so 19 were graded.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=73.68,
                            ref="H200 run on the first 20 tasks: 14 of 19 scored; needs 12/19, https://github.com/tenstorrent/tt-inference-server/issues/5691#issuecomment-7519931773",
                            tolerance=0.10,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2-1",
                    agent="terminus-2",
                    n_concurrent_trials=16,
                    n_attempts=1,
                    n_tasks=89,
                    agent_timeout_sec=2 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 0.9,
                        "model_info": {
                            "max_input_tokens": 896 * 1024,
                            "max_output_tokens": 128 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 1.0,
                            "max_tokens": 128 * 1024,
                            "timeout": 60 * 60,
                        },
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 20,
                    EvalLimitMode.SMOKE_TEST: 5,
                },
                device_overrides={
                    "SUPER_CLUSTER": {"agentic_eval_config": {"n_concurrent_trials": 9}}
                },
            ),
            EvalTask(
                task_name="tau3_bench_banking",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=40.21,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5691#issuecomment-7519936636",
                    # CI nightly runs the first 20 tasks (task-001 to task-023).
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=60.0,
                            ref="H200 run on the first 20 tasks: 12/20; needs 10/20, https://github.com/tenstorrent/tt-inference-server/issues/5691#issuecomment-7519936636",
                            tolerance=0.10,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                    tolerance=0.10,
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="sierra-research/tau3-bench",
                    agent="tau3_llm_agent",
                    agent_import_path="adapters.tau3-bench.tau3_llm_agent:Tau3LLMAgent",
                    task_names=["sierra-research/tau3-bench__tau3-banking_knowledge-*"],
                    n_concurrent_trials=8,
                    n_attempts=1,
                    n_tasks=97,
                    override_cpus=4,
                    override_memory_mb=8 * 1024,
                    agent_timeout_sec=3600,
                    agent_kwargs={
                        "tau2_trial_index": 0,
                        "temperature": 0.9,
                        "llm_args_json": '{"top_p": 1.0}',
                        "max_steps": 200,
                        "tool_timeout_sec": 900,
                        "read_timeout_sec": 120,
                    },
                    environment_env={
                        "TAU2_USER_MODEL": "openai/tencent/Hy4-flash",
                    },
                    prepull_images=["python:3.12-slim"],
                    verifier_env={
                        "TAU2_NL_ASSERTIONS_MODEL": "openai/tencent/Hy4-flash",
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 20,
                    EvalLimitMode.SMOKE_TEST: 3,
                },
                # Agent, user simulator and verifier share the server's slots.
                device_overrides={
                    "SUPER_CLUSTER": {"agentic_eval_config": {"n_concurrent_trials": 4}}
                },
            ),
            EvalTask(
                task_name="deepswe",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    # Model card appendix (DeepSWE v1.1, mini-SWE-agent, 8 CPUs /
                    # 16 GB per task).
                    published_score=64.6,
                    published_score_ref="https://huggingface.co/tencent/Hy4-flash",
                    gpu_reference_score=64.29,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5691#issuecomment-7524252228",
                    # CI nightly runs the dataset's first 20 tasks (registry order).
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=60.0,
                            ref="H200 run on the first 20 tasks: 12/20; needs 10/20, https://github.com/tenstorrent/tt-inference-server/issues/5691#issuecomment-7524252228",
                            tolerance=0.10,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=HarborEvalConfig(
                    dataset="datacurve/deep-swe",
                    agent="mini-swe-agent",
                    allow_agent_endpoint=True,
                    environment_env=dict(DEEPSWE_TEST_WORKER_ENV),
                    verifier_env=dict(DEEPSWE_TEST_WORKER_ENV),
                    n_concurrent_trials=16,
                    n_attempts=1,
                    n_tasks=None,
                    agent_timeout_sec=None,
                    agent_kwargs={
                        "version": "2.3.0",
                        "max_tokens": 128 * 1024,
                        "config": {
                            "model": {
                                "model_kwargs": {
                                    "temperature": 0.9,
                                    "top_p": 1.0,
                                }
                            }
                        },
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 20,
                    EvalLimitMode.SMOKE_TEST: 1,
                },
                device_overrides={
                    "SUPER_CLUSTER": {"agentic_eval_config": {"n_concurrent_trials": 9}}
                },
            ),
            EvalTask(
                task_name="automation_bench",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    # Model card appendix: AutomationBench v1.0.6, the 600 public
                    # tasks, official method, highest reasoning setting.
                    published_score=52.2,
                    published_score_ref="https://huggingface.co/tencent/Hy4-flash",
                    gpu_reference_score=52.17,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5691#issuecomment-7524256523",
                    # CI nightly runs the 12 tasks in task_names_map below.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=50.0,
                            ref="H200 run on the 12 CI tasks: 6/12; needs 5/12, https://github.com/tenstorrent/tt-inference-server/issues/5691#issuecomment-7524256523",
                            tolerance=0.10,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=AutomationBenchEvalConfig(
                    domains=list(AUTOMATION_BENCH_DOMAINS),
                    toolset="api",
                    max_steps=50,
                    # One in-flight request per task, at the server's 16 slots.
                    n_concurrent_trials=16,
                    agent_kwargs={
                        "extra_body": {"temperature": 0.9, "top_p": 1.0},
                    },
                    task_names_map={
                        # The first two tasks of each scored domain.
                        EvalLimitMode.CI_NIGHTLY: [
                            "sales.multi_hop_lookup",
                            "sales.negative_selection",
                            "marketing.social_engagement_response",
                            "marketing.lead_enrichment",
                            "operations.asana_fire_drill",
                            "operations.trello_basecamp_compliance",
                            "support.zendesk_sf_case_sync",
                            "support.helpscout_jira_bugs",
                            "finance.invoice_email_extract",
                            "finance.expense_anomaly_detection",
                            "hr.offboarding_automation",
                            "hr.training_compliance",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
                device_overrides={
                    "SUPER_CLUSTER": {"agentic_eval_config": {"n_concurrent_trials": 9}}
                },
            ),
        ],
    ),
    # Mistral Large 4 GPU references. TB 4.1, DeepSWE and CWE-bench: 8xB300
    # vLLM serving the base FP8 checkpoint, 1M context. GPQA and ChartQA Pro:
    # 8xH200 TP8 serving AMD's Quark MXFP4 checkpoint
    # (amd/Mistral-Large-4-1T-A52B-Quark-MXFP4: routed experts MXFP4,
    # everything else as the base FP8 checkpoint; AMD reports 98.9-100%
    # recovery vs FP8), since one H200 node only fits MXFP4; DSpark 3 drafts,
    # 1M context (the recipe validates 256K, but mini-swe-agent's TB 4.1
    # histories outgrow it). Model-card sampling for every task: temperature
    # 1.0, top_p 0.95, reasoning_effort high (the default).
    EvalConfig(
        hf_model_repo="mistralai/Mistral-Large-4-1T-A52B",
        tasks=[
            EvalTask(
                # R1-style zero-shot GPQA Diamond, set up as for Mistral Small 4.
                task_name="r1_gpqa_diamond",
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=90.4,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5704#issuecomment-7550163443",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                # Chat endpoint so reasoning_effort reaches the server's
                # mistral chat template and reasoning parser.
                use_chat_api=True,
                max_concurrent=32,
                model_kwargs={
                    "max_length": 1048576,
                    "timeout": 4 * 60 * 60,
                },
                # stream=false: lm-eval's local-chat-completions streaming
                # parser raises KeyError 'message' on every response.
                # max_gen_toks 64K left 15/198 answers empty.
                gen_kwargs={
                    "stream": "false",
                    "reasoning_effort": "high",
                    "max_gen_toks": 256 * 1024,
                    # Never empty: the Dynamo frontend (blaze) rejects
                    # `stop: []` with 400. </s> is the checkpoint's EOS (id 2).
                    "until": ["</s>"],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            EvalTask(
                # Same harness as Ergo's TB 4.1 (mini-swe-agent, 500 steps).
                # Artificial Analysis also runs the 66 tasks with mini-swe-agent
                # (pass@1, mean of 3 repeats per task).
                task_name="terminal_bench_4_1",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=24.7,
                    published_score_ref="https://artificialanalysis.ai/evaluations/terminalbench-4-1",
                    gpu_reference_score=28.12,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5704#issuecomment-7579381411",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench",
                    dataset_ref=TERMINAL_BENCH_4_1_DATASET_REF,
                    agent="mini-swe-agent",
                    # Contexts near the server's limit preempted at 16 on 8xH200.
                    n_concurrent_trials=12,
                    n_attempts=1,
                    n_tasks=len(TERMINAL_BENCH_4_1_TASKS),
                    task_names=list(TERMINAL_BENCH_4_1_TASKS),
                    agent_kwargs={
                        "version": MINI_SWE_AGENT_VERSION,
                        "max_tokens": 64 * 1024,
                        "config": {
                            "agent": {"step_limit": 500},
                            "model": {
                                "model_kwargs": {
                                    "temperature": 1.0,
                                    "top_p": 0.95,
                                    "reasoning_effort": "high",
                                }
                            },
                        },
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
            ),
            EvalTask(
                task_name="deepswe",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    # Launch post: DeepSWE v1.1.
                    published_score=61.7,
                    published_score_ref="https://mistral.ai/news/mistral-large-4/",
                    gpu_reference_score=61.82,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5704#issuecomment-7579384021",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=HarborEvalConfig(
                    # Checked out from datacurve-ai/deep-swe (see
                    # llm_module/agentic/deepswe.py); not a registry dataset.
                    dataset="datacurve/deep-swe",
                    # The DeepSWE leaderboard runs every model with mini-swe-agent.
                    agent="mini-swe-agent",
                    allow_agent_endpoint=True,
                    environment_env=dict(DEEPSWE_TEST_WORKER_ENV),
                    verifier_env=dict(DEEPSWE_TEST_WORKER_ENV),
                    n_concurrent_trials=16,
                    n_attempts=1,
                    n_tasks=None,
                    # None keeps each task's own 3h agent timeout.
                    agent_timeout_sec=None,
                    agent_kwargs={
                        "version": "2.3.0",
                        "max_tokens": 64 * 1024,
                        "config": {
                            "model": {
                                "model_kwargs": {
                                    "temperature": 1.0,
                                    "top_p": 0.95,
                                    "reasoning_effort": "high",
                                }
                            }
                        },
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 20,
                    EvalLimitMode.SMOKE_TEST: 1,
                },
            ),
            EvalTask(
                # CWE-bench v2 public set (100 tasks), as for Qwen3.8-27B.
                # Mistral's 46.3 (HF card) and the leaderboard's 45.6 pass@1
                # are over the 250-task combined set (100 public + 150 held
                # out), 4 rollouts at high reasoning, so not the same tasks.
                task_name="cwe_bench",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=46.3,
                    published_score_ref="https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B",
                    gpu_reference_score=46.0,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5704#issuecomment-7584497435",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=HarborEvalConfig(
                    dataset="collinear-ai/cwe-bench",
                    # The CWE-bench leaderboard runs Mistral Large 4 in opencode.
                    agent="opencode",
                    model_provider="vllm",
                    allow_agent_endpoint=True,
                    n_concurrent_trials=16,
                    n_attempts=1,
                    n_tasks=None,
                    # The leaderboard's per-rollout limit.
                    agent_timeout_sec=60 * 60,
                    agent_kwargs={
                        "version": "1.19.6",
                        "opencode_config": {
                            "provider": {
                                "vllm": {
                                    "npm": "@ai-sdk/openai-compatible",
                                    "models": {
                                        "mistralai/Mistral-Large-4-1T-A52B": {
                                            "name": "Mistral-Large-4",
                                            "reasoning": True,
                                            "tool_call": True,
                                            "temperature": True,
                                            "limit": {
                                                "context": 262144,
                                                "output": 64 * 1024,
                                            },
                                            # Sent as extra body fields.
                                            "options": {"reasoning_effort": "high"},
                                        }
                                    },
                                }
                            },
                            "agent": {"build": {"temperature": 1.0, "top_p": 0.95}},
                        },
                    },
                    score_all_trials=True,
                ),
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 20,
                    EvalLimitMode.SMOKE_TEST: 1,
                },
            ),
            EvalTask(
                # ChartQA Pro (1,948 questions), the vendored lmms-eval task
                # as for Qwen3.8-27B; image eval on the GPU reference row.
                eval_class="openai_compatible",
                task_name="chartqapro",
                include_path=_CHARTQAPRO_LMMS_EVAL_TASKS,
                workflow_venv_type=WorkflowVenvType.EVALS_VISION,
                apply_chat_template=False,
                use_chat_api=True,
                # One batch for the whole run (see the Qwen3.8-27B entry).
                batch_size=2048,
                max_concurrent=32,
                score=EvalTaskScore(
                    # Launch post, Multimodal Benchmarks chart, ChartQA Pro tab
                    # (labelled Mistral Large 4 Preview).
                    published_score=63.1,
                    published_score_ref="https://mistral.ai/news/mistral-large-4/",
                    gpu_reference_score=69.77,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5704#issuecomment-7550630927",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["relaxed_overall,none"],
                        "unit": "percent",
                    },
                ),
                # One attempt per question; lmms-eval's "timeout" model arg is
                # only the sleep between its retries, so the real HTTP timeout
                # (SDK default 600 s) is set here.
                model_kwargs={
                    "max_retries": 1,
                },
                request_timeout=3600,
                gen_kwargs={
                    "stream": "False",
                    "max_new_tokens": "4096",
                    "temperature": "1.0",
                },
                # At 32K some replies came back with no answer (content null).
                request_body={
                    "max_tokens": 256 * 1024,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "reasoning_effort": "high",
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.2,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
        ],
    ),
]


_eval_config_map = map_configs_by_attr(
    config_list=_eval_config_list, attr="hf_model_repo"
)
# Keyed by the full HF repo id (e.g. "meta-llama/Llama-3.1-8B-Instruct") so
# lookups are unambiguous even when two repos share a basename.
EVAL_CONFIGS = {
    model_spec.hf_model_repo: _eval_config_map[model_spec.hf_model_repo]
    for _, model_spec in MODEL_SPECS.items()
    if model_spec.hf_model_repo in _eval_config_map
}
# Every eval config, including models with no ModelSpec on this branch.
# EVAL_CONFIGS is what a run dispatches from, so it stays spec-gated; callers
# that only need a task *definition* to copy (see
# RequirementsTargetPack._find_task_template) read this instead, so dropping a
# task from one model's run set cannot make it unreachable catalog-wide.
ALL_EVAL_CONFIGS = _eval_config_map


# Per-profile eval configs. A model spec selects one with the catalog metadata key
# ``eval_config_variant: <name>``; for that profile it replaces the HF repo's shared
# EvalConfig, so other implementations of the same checkpoint keep the shared one.
# Resolve through resolve_eval_config (engine: workflow_module.target_pack.eval_config_for_spec),
# never EVAL_CONFIGS directly, so every run path sees the profile's variant.
# GLM-5.3-Flash MMMU (validation, 900 questions) on its image profiles: lmms-eval's openai_compatible client on the
# chat endpoint. The template always thinks (it opens <think>; reasoning_effort low / high / max sets the length) and
# the reasoning parser keeps the thought out of the scored content. lmms-eval caps max_tokens at 4,096 and drops an
# answer with no content (a thought cut at the cap), which breaks its scoring, so the request body sets
# reasoning_effort low and max_tokens 16,384 (the SDK's extra_body replaces the client's field) and adds the card's
# top_p, which the client does not send (T 1.0 it does; the server's top-k 10). The model card reports no MMMU and no
# GPU control fits this model on hand: the reference is the TT stack's own full-set score (as for GPQA Diamond).
_GLM53_MMMU_TASK = EvalTask(
    eval_class="openai_compatible",
    task_name="mmmu_val",
    workflow_venv_type=WorkflowVenvType.EVALS_VISION,
    max_concurrent=8,  # = the 1 M profile's admission (8 resident users)
    batch_size=8,  # lmms-eval's concurrency (its openai_compatible client ignores num_concurrent)
    apply_chat_template=False,
    use_chat_api=True,
    score=EvalTaskScore(
        published_score=None,
        published_score_ref="https://huggingface.co/zai-org/GLM-5.3-Flash",
        gpu_reference_score=None,
        gpu_reference_score_ref=None,
        # ci-nightly runs 45 questions (0.05 of 900), graded against the full-set TT score at tolerance 0.05.
        mode_reference_scores={
            EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                score=71.22,
                ref="TT full-set MMMU val (900 questions), served glm53_flash_1m, reasoning effort low, tt-metal #69043 "
                "65e914ab24d; not a GPU control",
                tolerance=0.05,
            ),
        },
        score_func=score_task_single_key,
        score_func_kwargs={
            "result_keys": [
                "mmmu_acc,none",
            ],
            "unit": "percent",
        },
    ),
    model_kwargs={
        "num_concurrent": 8,
        "max_retries": 1,
        "tokenized_requests": "False",
        "timeout": "7200",  # long thinking generations
    },
    gen_kwargs={
        "stream": "False",
        "max_new_tokens": "4096",  # (lmms-eval's own cap; request_body raises it)
        "temperature": "1.0",
    },
    request_body={
        "max_tokens": 16384,
        "top_p": 0.95,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    },
    limit_samples_map={
        EvalLimitMode.CI_NIGHTLY: 0.05,
        EvalLimitMode.SMOKE_TEST: 0.01,
    },
)

EVAL_CONFIG_VARIANTS: Dict[str, EvalConfig] = {
    # glm53-flash-mm: the shared GLM-5.3-Flash tasks plus MMMU, for the profiles that take images
    # (glm53_flash_1m, glm53_flash_128k_mm); the text profiles keep the shared config.
    "glm53-flash-mm": EvalConfig(
        hf_model_repo="zai-org/GLM-5.3-Flash",
        tasks=list(_eval_config_map["zai-org/GLM-5.3-Flash"].tasks)
        + [_GLM53_MMMU_TASK],
    ),
    # glm53-flash-gpu: the GPU reference spec (8xH200 vLLM, 1M context). GPQA Diamond,
    # Terminal-Bench 2.1 and tau3 banking as GLM-5.3 runs them, with the model card's sampling
    # (temperature 1.0, top_p 0.95) and no device top_k, plus AutomationBench. GPU references:
    # 8xH200 vLLM (#5781). The super_cluster (blaze) spec uses the same tasks at 9 concurrent.
    "glm53-flash-gpu": EvalConfig(
        hf_model_repo="zai-org/GLM-5.3-Flash",
        tasks=[
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref="https://huggingface.co/zai-org/GLM-5.3-Flash",
                    gpu_reference_score=89.39,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5781#issuecomment-7864591795",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["exact_match,none"],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                max_concurrent=32,
                model_kwargs={
                    "max_length": 1048576,
                    "timeout": 7200,
                },
                # The card's maximum generation length (its HLE footnote).
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 163840,
                    # The EOS; Dynamo (super_cluster) rejects the stop: [] an
                    # empty until sends.
                    "until": ["<|endoftext|>"],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                },
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 0.05,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
                device_overrides={"SUPER_CLUSTER": {"max_concurrent": 9}},
            ),
            EvalTask(
                task_name="terminal_bench_2_1",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    # Model card: Claude Code 2.1.207 (temperature 1.0, top_p 1,
                    # 64K new tokens, 6 h), not the terminus-2 harness below.
                    published_score=84.3,
                    published_score_ref="https://huggingface.co/zai-org/GLM-5.3-Flash",
                    gpu_reference_score=78.41,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5781#issuecomment-7864594159",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="terminal-bench/terminal-bench-2-1",
                    agent="terminus-2",
                    # Below Docker's ~30 default network pools (one per trial);
                    # at 32 the extra trials could not create theirs.
                    n_concurrent_trials=28,
                    n_attempts=1,
                    n_tasks=89,
                    agent_timeout_sec=2 * 60 * 60,
                    agent_kwargs={
                        "parser_name": "json",
                        "temperature": 1.0,
                        "model_info": {
                            # input + output = the 1M context
                            "max_input_tokens": 960 * 1024,
                            "max_output_tokens": 64 * 1024,
                        },
                        "llm_kwargs": {
                            "top_p": 0.95,
                            "max_tokens": 64 * 1024,
                            "timeout": 60 * 60,
                        },
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "terminal-bench/break-filter-js-from-html",
                            "terminal-bench/cobol-modernization",
                            "terminal-bench/compile-compcert",
                            "terminal-bench/feal-differential-cryptanalysis",
                            "terminal-bench/qemu-startup",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
                device_overrides={
                    "SUPER_CLUSTER": {"agentic_eval_config": {"n_concurrent_trials": 9}}
                },
            ),
            EvalTask(
                task_name="automation_bench",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    # The model card reports AutomationBench v1.0.6 (with the
                    # null-type fix of its PR #13); no number recorded here yet.
                    published_score=None,
                    published_score_ref="https://huggingface.co/zai-org/GLM-5.3-Flash",
                    gpu_reference_score=46.17,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5781#issuecomment-7864597456",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                ),
                agentic_eval_config=AutomationBenchEvalConfig(
                    domains=list(AUTOMATION_BENCH_DOMAINS),
                    toolset="api",
                    max_steps=50,
                    # One in-flight request per task.
                    n_concurrent_trials=32,
                    agent_kwargs={
                        "extra_body": {"temperature": 1.0, "top_p": 0.95},
                    },
                    task_names_map={
                        # The first two tasks of each scored domain.
                        EvalLimitMode.CI_NIGHTLY: [
                            "sales.multi_hop_lookup",
                            "sales.negative_selection",
                            "marketing.social_engagement_response",
                            "marketing.lead_enrichment",
                            "operations.asana_fire_drill",
                            "operations.trello_basecamp_compliance",
                            "support.zendesk_sf_case_sync",
                            "support.helpscout_jira_bugs",
                            "finance.invoice_email_extract",
                            "finance.expense_anomaly_detection",
                            "hr.offboarding_automation",
                            "hr.training_compliance",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 5,
                },
                device_overrides={
                    "SUPER_CLUSTER": {"agentic_eval_config": {"n_concurrent_trials": 9}}
                },
            ),
            EvalTask(
                task_name="tau3_bench_banking",
                workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
                score=EvalTaskScore(
                    published_score=None,
                    published_score_ref=None,
                    gpu_reference_score=37.11,
                    gpu_reference_score_ref="https://github.com/tenstorrent/tt-inference-server/issues/5781#issuecomment-7864595835",
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": ["accuracy"],
                        "unit": "percent",
                    },
                    tolerance=0.10,
                ),
                agentic_eval_config=TerminalBenchEvalConfig(
                    dataset="sierra-research/tau3-bench",
                    agent="tau3_llm_agent",
                    agent_import_path="adapters.tau3-bench.tau3_llm_agent:Tau3LLMAgent",
                    task_names=["sierra-research/tau3-bench__tau3-banking_knowledge-*"],
                    # A single served instance is shared by the agent,
                    # the simulated user, and the Natural Language verifier.
                    n_concurrent_trials=14,
                    n_attempts=1,
                    n_tasks=97,
                    override_cpus=4,
                    override_memory_mb=8 * 1024,
                    agent_timeout_sec=3600,
                    agent_kwargs={
                        "tau2_trial_index": 0,
                        "temperature": 1.0,
                        "max_steps": 200,
                        "tool_timeout_sec": 900,
                        "read_timeout_sec": 120,
                    },
                    # Passed to the Harbor container verbatim: literal values only
                    # (see the GLM-5.3 tau3 task).
                    environment_env={
                        "TAU2_USER_MODEL": "openai/zai-org/GLM-5.3-Flash",
                    },
                    verifier_env={
                        "TAU2_NL_ASSERTIONS_MODEL": "openai/zai-org/GLM-5.3-Flash",
                    },
                    task_names_map={
                        EvalLimitMode.CI_NIGHTLY: [
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-031",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-032",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-052",
                            "sierra-research/tau3-bench__tau3-banking_knowledge-task-002",
                        ],
                    },
                ),
                limit_samples_map={
                    EvalLimitMode.SMOKE_TEST: 3,
                },
                device_overrides={
                    "SUPER_CLUSTER": {"agentic_eval_config": {"n_concurrent_trials": 9}}
                },
            ),
        ],
    ),
    # gemma4_12b_qb2: the shared gemma-4-12B-it lm-eval tasks (their GPQA / LiveCodeBench
    # gates for this profile come from its catalog eval_task_score_overrides), with the QB2
    # five-task agentic subsets in place of the shared 24-task Terminal-Bench 2 wave.
    # Sampling of the shared Terminal-Bench 2 task (T 1.0, top_p 0.95, top_k 20, thinking on
    # per request, 96K input / 32K output). On that task's full 89-task CI run (tt-shield
    # 45719501496) this profile solved 4 of the 5 Terminal-Bench subset tasks (TB 2.0
    # versions): openssl-selfsigned-cert, fix-git, nginx-request-logging and overfull-hbox;
    # sqlite-db-truncate failed.
    "gemma4-12b-qb2": EvalConfig(
        hf_model_repo="google/gemma-4-12B-it",
        tasks=[
            t
            for t in _eval_config_map["google/gemma-4-12B-it"].tasks
            if t.workflow_venv_type != WorkflowVenvType.EVALS_AGENTIC
        ]
        + [
            _qb2_terminal_bench_2_1_task(
                sampling=_QWEN36_CARD_SAMPLING,
                max_input_tokens=96 * 1024,
                max_output_tokens=32 * 1024,
            ),
            _qb2_swe_bench_verified_task(sampling=_QWEN36_CARD_SAMPLING),
        ],
    ),
    # gemma4_12b_p300 (agentic-models gemma_4_12b_it_p300, one p300 card, TP2): the shared GPQA
    # Diamond task unchanged, so every mode (ci-nightly included) scores all 198 questions with
    # the protocol of the A100 bf16 reference 74.24 (thinking on, T=1.0 / top-k 20 / top-p 0.95,
    # 124K cap) and grades against that reference (ratio rule with the task's tolerance, or the
    # shortfall within 1.96 binomial SE: pass from 135/198), plus the QB2 five-task
    # Terminal-Bench 2.1 and SWE-bench Verified subsets (>= 1/5 each) as for gemma4-12b-qb2.
    # The other gemma-4-12B-it profiles keep their configs.
    "gemma4-12b-p300": EvalConfig(
        hf_model_repo="google/gemma-4-12B-it",
        tasks=[
            task
            for task in _eval_config_map["google/gemma-4-12B-it"].tasks
            if task.task_name == "r1_gpqa_diamond"
        ]
        + [
            _qb2_terminal_bench_2_1_task(
                sampling=_QWEN36_CARD_SAMPLING,
                max_input_tokens=96 * 1024,
                max_output_tokens=32 * 1024,
            ),
            _qb2_swe_bench_verified_task(sampling=_QWEN36_CARD_SAMPLING),
        ],
    ),
    # qwen36_27b_qb2 (agentic-models qwen3_6_27b): GPQA Diamond plus the QB2 five-task
    # Terminal-Bench 2.1 and SWE-bench Verified subsets. The qwen36_blackhole and quetzal
    # profiles keep the shared Qwen/Qwen3.6-27B config.
    "qwen36-27b-qb2": EvalConfig(
        hf_model_repo="Qwen/Qwen3.6-27B",
        tasks=[
            # The bring-up's GPQA Diamond setting (170/198 = 85.9, thinking on, card sampling,
            # presence 0). The 131072-token budget is required: at 81,920 the misses are
            # truncations (~80).
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    # Without a limit mode: graded against the card at 0.95 x card.
                    published_score=87.8,
                    published_score_ref="https://huggingface.co/Qwen/Qwen3.6-27B",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # ci-nightly runs the first 80 questions (lm-eval --limit, dataset order)
                    # against the local QB2 accuracy on exactly those questions; tolerance
                    # 0.10 keeps P(fail) under 5% for a binomial at the local rate.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=88.1,
                            ref="local QB2 GPQA on the first 80 questions: 141/160 over 2 runs; needs 63/80",
                            tolerance=0.10,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                thinking=True,
                model_kwargs={
                    "max_length": 262144,
                    "timeout": 14400,
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 131072,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 20,
                },
                # ci-nightly: the first 80 questions; all 198 without a limit mode.
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 80,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # The Qwen3.6 model-card Terminal-Bench harness (80K output, 256K context);
            # thinking on explicitly, since the qwen36-27b-qb2 server defaults it off.
            _qb2_terminal_bench_2_1_task(
                sampling=_QWEN36_CARD_SAMPLING,
                max_input_tokens=256 * 1024,
                max_output_tokens=80 * 1024,
            ),
            _qb2_swe_bench_verified_task(sampling=_QWEN36_CARD_SAMPLING),
        ],
    ),
    # qwen36_35b_a3b_qb2 (agentic-models qwen3_6_35b_a3b): GPQA Diamond plus the QB2 five-task
    # Terminal-Bench 2.1 and SWE-bench Verified subsets. Quetzal runs of this checkpoint keep
    # the shared Qwen/Qwen3.6-35B-A3B config.
    "qwen36-35b-a3b-qb2": EvalConfig(
        hf_model_repo="Qwen/Qwen3.6-35B-A3B",
        tasks=[
            # The bring-up's GPQA Diamond setting (168/198 = 84.8, thinking on, card sampling
            # incl. presence_penalty 1.5). max_gen_toks is the full 262144 context minus ~2K
            # for the GPQA prompt and chat template (the server 400s when prompt + output
            # exceed max_model_len).
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    # Without a limit mode: graded against the card at 0.95 x card.
                    published_score=86.0,
                    published_score_ref="https://huggingface.co/Qwen/Qwen3.6-35B-A3B",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # ci-nightly runs the first 40 questions (lm-eval --limit, dataset order)
                    # against the local QB2 accuracy on exactly those questions; tolerance
                    # 0.10 keeps P(fail) under 5% for a binomial at the local rate.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=88.8,
                            ref="local QB2 GPQA on the first 40 questions: 71/80 over 2 runs; needs 31/40",
                            tolerance=0.10,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                thinking=True,
                model_kwargs={
                    "max_length": 262144,
                    "timeout": 28800,
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 254 * 1024,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 20,
                    "presence_penalty": 1.5,
                },
                # ci-nightly: the first 40 questions; all 198 without a limit mode.
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 40,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # The same model-card Terminal-Bench harness as qwen36-27b-qb2.
            _qb2_terminal_bench_2_1_task(
                sampling=_QWEN36_CARD_SAMPLING,
                max_input_tokens=256 * 1024,
                max_output_tokens=80 * 1024,
            ),
            _qb2_swe_bench_verified_task(sampling=_QWEN36_CARD_SAMPLING),
        ],
    ),
    # qwen4_35b_a3b_p300 (agentic-models qwen4_35b_a3b_p300, one p300 card, TP2): GPQA Diamond with the
    # bring-up's protocol and this profile's own ci-nightly bar, plus the QB2 five-task Terminal-Bench 2.1
    # and SWE-bench Verified subsets. A variant so that any shared Qwen/Qwen4-35B-A3B config stays the
    # other profiles'.
    "qwen4-35b-a3b-p300": EvalConfig(
        hf_model_repo="Qwen/Qwen4-35B-A3B",
        tasks=[
            # The bring-up's GPQA Diamond setting: thinking on at the server default (reasoning_effort
            # high, as the bring-up sent it), the card's sampling (T 1.0, top_p 0.95, top_k 20), 32 at
            # once, no output cap short of the context: max_gen_toks is the 262144 context minus ~2K for
            # the prompt and chat template.
            EvalTask(
                task_name="r1_gpqa_diamond",
                score=EvalTaskScore(
                    # Without a limit mode: graded against the card at 0.95 x card.
                    published_score=86.9,
                    published_score_ref="https://huggingface.co/Qwen/Qwen4-35B-A3B (Benchmark Results image, GPQA panel)",
                    gpu_reference_score=None,
                    gpu_reference_score_ref=None,
                    # ci-nightly runs the first 40 questions (lm-eval --limit, dataset order) against the
                    # bring-up's accuracy on exactly those questions; tolerance 0.10 keeps P(fail) under 5%
                    # for a binomial at that rate (0.9% at 37/40). 40, not 80: one of the first 40 took 98 min.
                    mode_reference_scores={
                        EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                            score=92.5,
                            ref="local p300 GPQA on the first 40 questions: 37/40 (bring-up gpqa198_release, release root bcf9a1605a2 = the packaged model code 609810346f9, 2026-12-20, full set 176/198); needs 33/40",
                            tolerance=0.10,
                        ),
                    },
                    score_func=score_task_single_key,
                    score_func_kwargs={
                        "result_keys": [
                            "exact_match,none",
                        ],
                        "unit": "percent",
                    },
                ),
                workflow_venv_type=WorkflowVenvType.EVALS_COMMON,
                use_chat_api=True,
                # The checkpoint's tokenizer is remote code the eval venv cannot load; chat requests need none.
                tokenizer_backend="None",
                model_kwargs={
                    "max_length": 262144,
                    "timeout": 4 * 60 * 60,
                },
                gen_kwargs={
                    "stream": "false",
                    "max_gen_toks": 254 * 1024,
                    "until": [],
                    "do_sample": "true",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 20,
                },
                # ci-nightly: the first 40 questions; all 198 without a limit mode.
                limit_samples_map={
                    EvalLimitMode.CI_NIGHTLY: 40,
                    EvalLimitMode.SMOKE_TEST: 0.01,
                },
            ),
            # The Qwen3.6 model-card Terminal-Bench harness (the same card sampling); thinking on per
            # request (enable_thinking true = reasoning_effort high in this chat template).
            _qb2_terminal_bench_2_1_task(
                sampling=_QWEN36_CARD_SAMPLING,
                max_input_tokens=256 * 1024,
                max_output_tokens=80 * 1024,
            ),
            _qb2_swe_bench_verified_task(sampling=_QWEN36_CARD_SAMPLING),
        ],
    ),
    # gemma4_12b_p150 (agentic-models gemma_4_12b_it_p150, one Blackhole chip): GPQA Diamond in
    # full against the A100 same-protocol reference, plus the QB2 five-task Terminal-Bench 2.1
    # and SWE-bench Verified subsets. The tt_transformers and gemma4_12b_qb2 profiles keep
    # their own configs.
    "gemma4-12b-p150": EvalConfig(
        hf_model_repo="google/gemma-4-12B-it",
        tasks=[
            # The shared google/gemma-4-12B-it GPQA task (all 198 questions, thinking on,
            # T 1.0 / top-k 20 / top-p 0.95, 124K output cap, A100 reference 74.24), so the
            # two profiles are graded alike. Owner decision of 2026-12-22: the earlier first-40
            # ci-nightly bar passed a port that is right 50% of the time about 32% of the time.
            # Only override: 16 concurrent requests = the server's max_num_seqs; more would
            # only queue inside the 4 h timeout.
            replace(task, max_concurrent=16)
            for task in _eval_config_map["google/gemma-4-12B-it"].tasks
            if task.task_name == "r1_gpqa_diamond"
        ]
        + [
            # The QB2 five-task subsets with the card sampling (thinking on), 96K input /
            # 32K output as the gemma4-12b-qb2 profile.
            _qb2_terminal_bench_2_1_task(
                sampling=_GEMMA4_CARD_SAMPLING,
                max_input_tokens=96 * 1024,
                max_output_tokens=32 * 1024,
            ),
            _qb2_swe_bench_verified_task(sampling=_GEMMA4_CARD_SAMPLING),
        ],
    ),
}


def resolve_eval_config(
    hf_model_repo: str, model_spec: Any = None, shared_configs: Any = None
):
    """The EvalConfig a run of ``model_spec`` uses: its variant if it names one, else the repo's.

    ``shared_configs`` is where the repo's own config is looked up: None means
    EVAL_CONFIGS (what a run dispatches from); tools that also handle repos
    without a catalog spec pass ALL_EVAL_CONFIGS.
    """
    metadata = getattr(model_spec, "metadata", None) or {}
    variant = (
        metadata.get("eval_config_variant") if isinstance(metadata, dict) else None
    )
    if variant:
        cfg = EVAL_CONFIG_VARIANTS.get(variant)
        if cfg is None:
            raise ValueError(
                f"eval_config_variant {variant!r} of "
                f"{getattr(model_spec, 'model_name', hf_model_repo)} is not in EVAL_CONFIG_VARIANTS"
            )
        if cfg.hf_model_repo != hf_model_repo:
            raise ValueError(
                f"eval_config_variant {variant!r} is for {cfg.hf_model_repo}, not {hf_model_repo}"
            )
        return cfg
    return (EVAL_CONFIGS if shared_configs is None else shared_configs).get(
        hf_model_repo
    )
