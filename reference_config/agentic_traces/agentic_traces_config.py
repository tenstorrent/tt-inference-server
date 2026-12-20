# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

"""Per-ModelSpec configuration for the ``agentic_traces`` workflow.

Mirrors the authoring style of :mod:`reference_config.evals.eval_config`, with
one deliberate difference: entries are keyed by ``ModelSpec.model_id`` rather
than ``hf_model_repo``. Agentic trace replay is sensitive to the served context
window and to the impl/device the weights run on, so two specs for the same
weights can legitimately need different datasets, concurrency, or a different
pinned InferenceX revision.

Unlike ``EVAL_CONFIGS`` this registry is NOT intersected with ``MODEL_SPECS``:
the catalog that gets loaded depends on ``MODEL_SPECS_ENV`` (``--dev-mode``),
and filtering would silently drop configs for dev-only models. Typos surface
instead at lookup time, where the workflow refuses to run for a model with no
config, and in ``tests/reference_config/test_agentic_traces_config.py``.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from llm_module.agentic_traces.schema import TraceSource
from workflows.utils import map_configs_by_attr
from workflows.workflow_types import AgenticTracesMode

logger = logging.getLogger(__name__)

# The InferenceX ``inferencex-agentx-mvp`` scenario rejects a profiling window
# shorter than this (see its scenario definition in the InferenceX repo:
# utils/aiperf/src/aiperf/common/scenario/inferencex_agentx_mvp.py). It is the
# floor for CI mode too -- there is no shorter "smoke" shape available.
AGENTIC_TRACES_MIN_PROFILE_SECONDS = 900

# Scenarios known to enforce AGENTIC_TRACES_MIN_PROFILE_SECONDS.
_MIN_DURATION_SCENARIOS = frozenset({"inferencex-agentx-mvp"})


# Sources that a sweep only runs when it names them explicitly via
# ``--agentic-traces-sources``. SwarmOne's swo-bench needs a paid SwarmOne
# license, so having it configured for a model must not make that license a
# precondition for the model's plain ``--workflow agentic_traces`` run.
OPT_IN_TRACE_SOURCES: Tuple[TraceSource, ...] = (TraceSource.SWARMONE,)


@dataclass(frozen=True)
class AgenticTracesRunSpec:
    """One ``aiperf profile`` invocation, minus the duration knobs.

    Everything that does not change between a CI run and a full run lives here;
    the wall-clock knobs live in :class:`AgenticTracesModeSettings` so a single
    run spec can be replayed at either length.

    ``max_context_length`` and ``tokenizer_trust_remote_code`` default to
    ``None`` meaning "derive from the ModelSpec" (``device_model_spec.max_context``
    and ``metadata.tokenizer_trust_remote_code`` respectively), so they cannot
    drift away from the catalog. Set them explicitly only to override.
    """

    trace_source: TraceSource = TraceSource.INFERENCEX_AGENTX
    scenario: str = "inferencex-agentx-mvp"
    public_dataset: str = "semianalysis_cc_traces_weka_062126_256k"
    endpoint: str = "/v1/chat/completions"
    endpoint_type: str = "chat"
    streaming: bool = True
    concurrency: int = 8
    random_seed: int = 42
    failed_request_threshold: float = 0.10
    trajectory_start_min_ratio: float = 0.25
    trajectory_start_max_ratio: float = 0.75
    slice_duration: float = 1.0
    max_context_length: Optional[int] = None
    tokenizer_trust_remote_code: Optional[bool] = None
    # True reads token counts off the streaming ``usage`` chunk; TT endpoints
    # honour ``stream_options.include_usage``, so this works and matches the
    # served token counts. False would count ISL/OSL with the local tokenizer
    # instead, ``vllm bench serve`` style.
    use_server_token_count: bool = True
    gpu_telemetry: bool = False
    # Caps any single recorded idle gap in a trace (``--trace-idle-gap-cap-seconds``).
    # 300 is InferenceX's own default (``AIPERF_TRACE_IDLE_GAP_CAP_SECONDS`` in
    # benchmarks/benchmark_lib.sh). Without it a lane whose trace recorded an
    # overnight pause sits idle for the whole profiling window. ``None`` omits
    # the flag, which is required on InferenceX pins before agentx-v1.0.0: their
    # scenario rejects it.
    trace_idle_gap_cap_seconds: Optional[float] = 300.0
    # AIPerf ``--goodput`` SLO string: space-separated TAG:VALUE bars deciding
    # whether a request counts as good. Empty means the run measures no
    # goodput, since AIPerf reports it only when the bars are passed. Catalog
    # entries leave this empty; a requirements document supplies its SLOs.
    goodput: str = ""
    # The document's expected ``agenticSweep``, kept verbatim (one camelCase
    # point per concurrency) so the report can grade the measurement against
    # it -- including the points a truncated sweep never reached. Empty for
    # catalog runs, which have no expectations to grade against.
    expected_sweep: List[Dict[str, Any]] = field(default_factory=list)
    # SwarmOne (``swo-bench replay``) knobs. Ignored by the InferenceX/AIPerf
    # driver, so they can stay at their defaults on ``inferencex_agentx`` specs.
    # ``task`` selects a single task from a multi-task swo-bench scenario (its
    # ``-t``); ``None`` replays every task. ``resident`` is swo-bench's ``-r``
    # (distinct conversations kept active); ``None`` defaults to ``concurrency``.
    # ``cache_mode`` / ``history_mode`` / ``max_tokens`` / ``max_tokens_mode``
    # mirror the swo-bench defaults documented in SWO_BENCH_REPORT.md.
    task: Optional[str] = None
    resident: Optional[int] = None
    cache_mode: str = "realistic"
    history_mode: str = "faithful"
    max_tokens: int = 4096
    max_tokens_mode: str = "flat"
    # Modes this run participates in. ``None`` means every mode (the InferenceX
    # default). SwarmOne uses it to give FULL and CI different task/concurrency
    # shapes without a shared mode-settings override leaking across sources.
    modes: Optional[Tuple[AgenticTracesMode, ...]] = None
    # AIPERF_* process env. These are read by AIPerf itself, not passed as
    # flags: the two timeouts cover dataset download plus per-service profile
    # configuration for the ~400-trace Weka datasets, the WEKA_LIVE toggle
    # replays recorded assistant turns instead of re-generating them, and the
    # TCP user timeout keeps long idle agentic turns from being reaped.
    env: Dict[str, str] = field(
        default_factory=lambda: {
            "AIPERF_DATASET_CONFIGURATION_TIMEOUT": "1800",
            "AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT": "1800",
            "AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES": "0",
            "AIPERF_HTTP_TCP_USER_TIMEOUT": "900000",
        }
    )

    def __post_init__(self) -> None:
        if not self.scenario.strip():
            raise ValueError("AgenticTracesRunSpec.scenario must not be empty")
        if self.concurrency < 1:
            raise ValueError(
                f"AgenticTracesRunSpec.concurrency must be >= 1, got {self.concurrency}"
            )
        if not 0.0 <= self.failed_request_threshold <= 1.0:
            raise ValueError(
                "AgenticTracesRunSpec.failed_request_threshold must be a "
                f"fraction in [0, 1], got {self.failed_request_threshold}"
            )
        if not (
            0.0
            <= self.trajectory_start_min_ratio
            <= self.trajectory_start_max_ratio
            <= 1.0
        ):
            raise ValueError(
                "AgenticTracesRunSpec trajectory ratios must satisfy "
                "0 <= min <= max <= 1, got min="
                f"{self.trajectory_start_min_ratio} max="
                f"{self.trajectory_start_max_ratio}"
            )
        if (
            self.trace_idle_gap_cap_seconds is not None
            and self.trace_idle_gap_cap_seconds <= 0
        ):
            raise ValueError(
                "AgenticTracesRunSpec.trace_idle_gap_cap_seconds must be > 0 "
                f"when set, got {self.trace_idle_gap_cap_seconds}"
            )
        if self.resident is not None and self.resident < 1:
            raise ValueError(
                f"AgenticTracesRunSpec.resident must be >= 1 when set, "
                f"got {self.resident}"
            )
        if self.max_tokens < 1:
            raise ValueError(
                f"AgenticTracesRunSpec.max_tokens must be >= 1, got {self.max_tokens}"
            )
        valid_cache_modes = {"realistic", "allcold", "allwarm"}
        if self.cache_mode not in valid_cache_modes:
            raise ValueError(
                f"AgenticTracesRunSpec.cache_mode must be one of "
                f"{sorted(valid_cache_modes)}, got {self.cache_mode!r}"
            )
        valid_history_modes = {"live", "recorded", "faithful"}
        if self.history_mode not in valid_history_modes:
            raise ValueError(
                f"AgenticTracesRunSpec.history_mode must be one of "
                f"{sorted(valid_history_modes)}, got {self.history_mode!r}"
            )
        valid_max_tokens_modes = {"flat", "recorded-completion"}
        if self.max_tokens_mode not in valid_max_tokens_modes:
            raise ValueError(
                f"AgenticTracesRunSpec.max_tokens_mode must be one of "
                f"{sorted(valid_max_tokens_modes)}, got {self.max_tokens_mode!r}"
            )

    @property
    def label(self) -> str:
        """Short identifier used for artifact dirs and report rows.

        SwarmOne specs key on scenario (+ optional task) rather than the
        InferenceX ``public_dataset``, which they leave unset.
        """
        if self.trace_source is TraceSource.SWARMONE:
            parts = [self.trace_source.value, self.scenario]
            if self.task:
                parts.append(self.task)
            parts.append(f"c{self.concurrency}")
            return "_".join(parts)
        return f"{self.trace_source.value}_{self.public_dataset}_c{self.concurrency}"

    @property
    def enforces_min_duration(self) -> bool:
        return self.scenario in _MIN_DURATION_SCENARIOS


@dataclass(frozen=True)
class AgenticTracesModeSettings:
    """Wall-clock knobs for one :class:`AgenticTracesMode`.

    ``concurrency`` overrides the run spec's value when set, so a CI run can
    also shrink the load, not just the duration.

    ``warmup_requests_per_lane`` sizes the cache-pressure warmup by request
    count rather than wall-clock. It is deliberately not a duration: a faster
    server gets through more warmup requests in a fixed time window, so a
    time-bounded warmup primes the KV cache to a different depth on every run
    and makes ``measured_prefix_cache_hit_pct`` incomparable across configs.
    Being per-lane, it is also independent of ``concurrency``.
    """

    benchmark_duration: int
    warmup_requests_per_lane: int
    warmup_grace_period: int
    num_dataset_entries: int
    concurrency: Optional[int] = None

    def __post_init__(self) -> None:
        for name in (
            "benchmark_duration",
            "warmup_requests_per_lane",
            "warmup_grace_period",
            "num_dataset_entries",
        ):
            if getattr(self, name) < 0:
                raise ValueError(
                    f"AgenticTracesModeSettings.{name} must be >= 0, "
                    f"got {getattr(self, name)}"
                )
        if self.num_dataset_entries < 1:
            raise ValueError(
                "AgenticTracesModeSettings.num_dataset_entries must be >= 1, "
                f"got {self.num_dataset_entries}"
            )
        if self.warmup_requests_per_lane < 1:
            raise ValueError(
                "AgenticTracesModeSettings.warmup_requests_per_lane must be >= 1, "
                f"got {self.warmup_requests_per_lane}"
            )
        if self.concurrency is not None and self.concurrency < 1:
            raise ValueError(
                "AgenticTracesModeSettings.concurrency must be >= 1 when set, "
                f"got {self.concurrency}"
            )


# Reference full-length run: the shape validated by hand before this workflow
# existed (1h profiling, all 393 eligible traces).
#
# 10 requests/lane matches InferenceX's reference warmup.
FULL_MODE_SETTINGS = AgenticTracesModeSettings(
    benchmark_duration=3600,
    warmup_requests_per_lane=10,
    warmup_grace_period=int(os.environ.get("AGENTX_WARMUP_GRACE", "1800")),
    num_dataset_entries=393,
)

# Shortest run the scenario permits. Warmup and the trace pool shrink so a CI
# run is dominated by profiling; 3/lane keeps the old 1:5 CI:FULL warmup ratio.
CI_MODE_SETTINGS = AgenticTracesModeSettings(
    benchmark_duration=AGENTIC_TRACES_MIN_PROFILE_SECONDS,
    warmup_requests_per_lane=3,
    warmup_grace_period=600,
    num_dataset_entries=32,
)

DEFAULT_MODE_SETTINGS: Dict[AgenticTracesMode, AgenticTracesModeSettings] = {
    AgenticTracesMode.FULL: FULL_MODE_SETTINGS,
    AgenticTracesMode.CI: CI_MODE_SETTINGS,
}


@dataclass(frozen=True)
class AgenticTracesConfig:
    """Agentic-trace benchmark configuration for a single ``ModelSpec``.

    ``inferencex_git_ref`` pins the InferenceX revision cloned into the
    AGENTIC_TRACES venv. It is per-spec on purpose: the client, the scenario
    definition, and the dataset loaders all live in that repo, so reproducing a
    number means reproducing the client that produced it.
    """

    model_id: str
    inferencex_git_ref: str
    runs: Tuple[AgenticTracesRunSpec, ...] = (AgenticTracesRunSpec(),)
    mode_settings: Dict[AgenticTracesMode, AgenticTracesModeSettings] = field(
        default_factory=lambda: dict(DEFAULT_MODE_SETTINGS)
    )

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("AgenticTracesConfig.model_id must not be empty")
        # The InferenceX pin is only meaningful when an InferenceX run is
        # configured; a swarmone-only config leaves it empty and never clones
        # the repo (see setup_agentic_traces).
        needs_inferencex_ref = any(
            run.trace_source is TraceSource.INFERENCEX_AGENTX for run in self.runs
        )
        if needs_inferencex_ref and not self.inferencex_git_ref.strip():
            raise ValueError(
                f"AgenticTracesConfig.inferencex_git_ref must not be empty "
                f"for model_id={self.model_id!r} (it has inferencex_agentx runs)"
            )
        if not self.runs:
            raise ValueError(
                f"AgenticTracesConfig.runs must not be empty for "
                f"model_id={self.model_id!r}"
            )
        missing = [m.name for m in AgenticTracesMode if m not in self.mode_settings]
        if missing:
            raise ValueError(
                f"AgenticTracesConfig for model_id={self.model_id!r} is missing "
                f"mode_settings for: {', '.join(missing)}"
            )
        # Fail at import rather than 15 minutes into a run that the scenario
        # would reject for being too short.
        if any(run.enforces_min_duration for run in self.runs):
            for mode, settings in self.mode_settings.items():
                if settings.benchmark_duration < AGENTIC_TRACES_MIN_PROFILE_SECONDS:
                    raise ValueError(
                        f"AgenticTracesConfig for model_id={self.model_id!r} sets "
                        f"{mode.name} benchmark_duration="
                        f"{settings.benchmark_duration}s, below the "
                        f"{AGENTIC_TRACES_MIN_PROFILE_SECONDS}s minimum enforced "
                        f"by scenario(s) "
                        f"{sorted(_MIN_DURATION_SCENARIOS)}"
                    )

    def settings_for_mode(self, mode: AgenticTracesMode) -> AgenticTracesModeSettings:
        return self.mode_settings[mode]

    def trace_sources(self) -> Tuple[TraceSource, ...]:
        """Distinct trace sources referenced by this config, in run order."""
        seen: List[TraceSource] = []
        for run in self.runs:
            if run.trace_source not in seen:
                seen.append(run.trace_source)
        return tuple(seen)


def for_model_ids(model_ids: List[str], **kwargs) -> List[AgenticTracesConfig]:
    """Fan one parameter set out across several ``model_id``s.

    Keeps a model whose weights run on multiple devices/impls from needing a
    duplicated literal block per spec.
    """
    return [AgenticTracesConfig(model_id=mid, **kwargs) for mid in model_ids]


# InferenceX revision every agentx config below pins. See the Kimi entry for why
# this commit.
INFERENCEX_AGENTX_GIT_REF = "8f12037728d6fc118422318d5472f147dcc2a291"


def _agentx_concurrency(default: int) -> int:
    """An agentx run's concurrency, overridable with ``AGENTX_CONCURRENCY``."""
    return int(os.environ.get("AGENTX_CONCURRENCY", str(default)))


_agentic_traces_config_list: List[AgenticTracesConfig] = [
    # Kimi K2.7-Code on SUPER_CLUSTER (dev catalog). 256k dataset variant to
    # match the spec's 262144 max_context
    #
    # Pin commits reachable from InferenceX ``main``. The repo force-pushes and
    # deletes its agent/* and PR branches, so a sha taken from one stops
    # resolving ("reference is not a tree") once that branch is gone, and the
    # server then refuses it outright as "not our ref".
    #
    # Pinned to the InferenceX main commit that landed SemiAnalysis's B300 GLM
    # agentic sweep (#2829), so replays run the same client as InferenceX's GPU
    # reference runs: vendored aiperf 754356e9 (agentx-v1.0.5). Earlier pins
    # (ddeb02eb, aiperf be758d62) prefixed warmup requests at token 0 even
    # under cache-bust, so warmup primed cache entries profiling never read
    # and the first ~5 min of profiling ran cold (aiperf b60d3a9a fixes it).
    # Keep every model on the same pin so numbers stay comparable.
    AgenticTracesConfig(
        model_id="id_blaze_Kimi-K2.7-Code_super_cluster",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126_256k",
                concurrency=_agentx_concurrency(64),
            ),
            # SwarmOne swo-bench replay of the recorded Kimi Claude-Code
            # SWE-bench sessions. FULL replays all three tasks (sympy-bugfix,
            # httpx-coverage, monorepo-refactor) at concurrency 8; CI replays
            # only the short sympy-bugfix task at concurrency 1. The scenario id
            # is the swo-bench catalog name (see `swo-bench list-scenarios`),
            # not the InferenceX ``public_dataset``. Both shapes match the
            # hand-validated runs in SWO_BENCH_REPORT.md.
            AgenticTracesRunSpec(
                trace_source=TraceSource.SWARMONE,
                scenario="claude-code-swe-bench-python-kimi-k2.7-code",
                public_dataset="",
                concurrency=8,
                modes=(AgenticTracesMode.FULL,),
            ),
            AgenticTracesRunSpec(
                trace_source=TraceSource.SWARMONE,
                scenario="claude-code-swe-bench-python-kimi-k2.7-code",
                public_dataset="",
                task="sympy-bugfix",
                concurrency=1,
                modes=(AgenticTracesMode.CI,),
            ),
        ),
    ),
    # GLM-5.2 on SUPER_CLUSTER (dev catalog). InferenceX agentx replay only;
    # no SwarmOne scenario is recorded for this model. Same InferenceX pin as
    # Kimi above so numbers stay comparable across the two models.
    AgenticTracesConfig(
        model_id="id_blaze_GLM-5.2_super_cluster",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126",
                concurrency=_agentx_concurrency(80),
            ),
        ),
    ),
    AgenticTracesConfig(
        model_id="id_blaze_GLM-5.3_super_cluster",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126",
                concurrency=_agentx_concurrency(80),
            ),
        ),
    ),
    # GLM-5.3-Flash on BLACKHOLE_GALAXY (dev catalog, the 8x4 persistent-stack 1 M profile: tt-metal #64931).
    # Full (1M) dataset to match the spec's 1048576 max_context; concurrency 8 = one lane per resident slot
    # (max_concurrency 8: no lane's request queues). Same InferenceX pin as Kimi above.
    AgenticTracesConfig(
        model_id="id_glm53-flash_GLM-5.3-Flash_blackhole_galaxy",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126",
                concurrency=_agentx_concurrency(8),
            ),
        ),
    ),
    # The 1 M profile with the stack's MTP speculative step (glm53_flash_mtp, EXPERIMENTAL): same dataset and 8 lanes
    # (two per resident slot: it admits 4).
    AgenticTracesConfig(
        model_id="id_glm53-flash-mtp_GLM-5.3-Flash_blackhole_galaxy",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126",
                concurrency=_agentx_concurrency(8),
            ),
        ),
    ),
    # The 1 M agentic-loop profile (glm53_flash_1m, EXPERIMENTAL: 8 resident 1 M users on the B 16 build, narrow width 4,
    # exact snapshots + host spill, sparse multi-user MTP with the lone / 4 x 3 / 8 x 1 steps): same dataset; concurrency 8
    # = one lane per resident slot; AGENTX_CONCURRENCY sweeps 4 / 8 / 16 (16 is above the 8 resident slots: half the
    # lanes queue).
    AgenticTracesConfig(
        model_id="id_glm53-flash-1m_GLM-5.3-Flash_blackhole_galaxy",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126",
                concurrency=_agentx_concurrency(8),
            ),
        ),
    ),
    # MiMo-V2.6-Flash-MOPD on SUPER_CLUSTER (dev catalog, the Blaze d-gen 1P3D on 110-D Quad5). Full (1M) dataset: the
    # spec's 1,044,480-token window is derived into the run, so no request exceeds it. concurrency 9 = one lane per
    # slot (max_concurrency 9, three on each decode: no lane queues); AGENTX_CONCURRENCY overrides. The InferenceX pin
    # of the other models.
    AgenticTracesConfig(
        model_id="id_blaze_MiMo-V2.6-Flash-MOPD_super_cluster",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126",
                concurrency=_agentx_concurrency(9),
            ),
        ),
    ),
    # Qwen4-35B-A3B, the OpenRouter product on one QB2 (4 seats at 1M, host KV offload): full dataset, FULL mode, at
    # c4 (the product's 4 clients) and c2, straight to vLLM (it queues fan-out beyond the 4 seats). expected_sweep:
    # TTFT / TPOT ceilings, graded exactly = 1.15 x / 1.10 x the RC1.5 Shield Release means (run 48811037553).
    # Measured prefix-cache hit >= 90 % at both points (a floor; RC2.1 measured c2 94.9 %, c4 92.9 %) and errors = 0
    # (failed_request_threshold 0.0: aiperf cancels the run once failed / total > 0, which tti reports as a blocker).
    AgenticTracesConfig(
        model_id="id_qwen4-35b-a3b-qb2-or1m_Qwen4-35B-A3B_p300x2",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=tuple(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126",
                concurrency=c,
                failed_request_threshold=0.0,
                expected_sweep=[
                    {
                        "concurrency": 2,
                        "ttftMeanMs": 2774.0,
                        "tpotMeanMs": 13.97,
                        "kvCacheHitRatePct": 90.0,
                    },
                    {
                        "concurrency": 4,
                        "ttftMeanMs": 3129.0,
                        "tpotMeanMs": 14.19,
                        "kvCacheHitRatePct": 90.0,
                    },
                ],
            )
            for c in (4, 2)
        ),
    ),
    # Qwen4-35B-A3B with MTP speculative decoding (impl qwen4-35b-a3b-qb2-or1m-spec, the P300X2 default): same runs and
    # targets as or1m.
    AgenticTracesConfig(
        model_id="id_qwen4-35b-a3b-qb2-or1m-spec_Qwen4-35B-A3B_p300x2",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=tuple(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126",
                concurrency=c,
                failed_request_threshold=0.0,
                expected_sweep=[
                    {
                        "concurrency": 2,
                        "ttftMeanMs": 2774.0,
                        "tpotMeanMs": 13.97,
                        "kvCacheHitRatePct": 90.0,
                    },
                    {
                        "concurrency": 4,
                        "ttftMeanMs": 3129.0,
                        "tpotMeanMs": 14.19,
                        "kvCacheHitRatePct": 90.0,
                    },
                ],
            )
            for c in (4, 2)
        ),
    ),
    # Qwen4-35B-A3B or1m-spec with the PLE host table (agentic-models recipe variant qwen4-35b-a3b-qb2-or1m-spec-plehost,
    # test profile, served from the recipe): same runs and targets as or1m-spec.
    AgenticTracesConfig(
        model_id="id_qwen4-35b-a3b-qb2-or1m-spec-plehost_Qwen4-35B-A3B_p300x2",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=tuple(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126",
                concurrency=c,
                failed_request_threshold=0.0,
                expected_sweep=[
                    {
                        "concurrency": 2,
                        "ttftMeanMs": 2774.0,
                        "tpotMeanMs": 13.97,
                        "kvCacheHitRatePct": 90.0,
                    },
                    {
                        "concurrency": 4,
                        "ttftMeanMs": 3129.0,
                        "tpotMeanMs": 14.19,
                        "kvCacheHitRatePct": 90.0,
                    },
                ],
            )
            for c in (4, 2)
        ),
    ),
    # Gemma-4 31B on SUPER_CLUSTER (dev catalog). InferenceX agentx replay
    # only; no SwarmOne scenario is recorded for this model. Same InferenceX
    # pin as Kimi above so numbers stay comparable across the two models.
    AgenticTracesConfig(
        model_id="id_blaze_gemma-4-31B-it_super_cluster",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126_256k",
                concurrency=_agentx_concurrency(8),
            ),
        ),
    ),
    # Gemma-4 31B tt-transformers on BLACKHOLE_GALAXY (dev catalog). 256k dataset variant to match the spec's 262144
    # max_context; concurrency 32, the entry's max_concurrency (4 per-row engines; AgentX c32 measured above c64).
    # Same InferenceX pin as the entries above.
    AgenticTracesConfig(
        model_id="id_tt-transformers_gemma-4-31B-it_blackhole_galaxy",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126_256k",
                concurrency=_agentx_concurrency(32),
            ),
        ),
    ),
    # The other default Gemma-4 tt-transformers entries (dev catalog), as the 31B Galaxy one above: the 256k dataset
    # variant (their max_context is 262144) at the entry's max_concurrency, the AgentX peak (2026-11-18: 8 users per
    # 4-chip engine for the 12B / 26B; 6 for the 31B on a QB2). Same InferenceX pin.
    AgenticTracesConfig(
        model_id="id_tt-transformers_gemma-4-12B-it_blackhole_galaxy",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126_256k",
                concurrency=_agentx_concurrency(64),
            ),
        ),
    ),
    AgenticTracesConfig(
        model_id="id_tt-transformers_gemma-4-26B-A4B-it_blackhole_galaxy",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126_256k",
                concurrency=_agentx_concurrency(64),
            ),
        ),
    ),
    AgenticTracesConfig(
        model_id="id_tt-transformers_gemma-4-12B-it_p300x2",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126_256k",
                concurrency=_agentx_concurrency(8),
            ),
        ),
    ),
    AgenticTracesConfig(
        model_id="id_tt-transformers_gemma-4-26B-A4B-it_p300x2",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126_256k",
                concurrency=_agentx_concurrency(8),
            ),
        ),
    ),
    AgenticTracesConfig(
        model_id="id_tt-transformers_gemma-4-31B-it_p300x2",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126_256k",
                concurrency=_agentx_concurrency(6),
            ),
        ),
    ),
    # MiniMax-M3 on SUPER_CLUSTER (dev catalog). InferenceX agentx replay
    # only. Full (1M) dataset to match the spec's 1048576 max_context, and
    # concurrency at the spec's max_concurrency of 62.
    AgenticTracesConfig(
        model_id="id_blaze_MiniMax-M3_super_cluster",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126",
                concurrency=_agentx_concurrency(62),
            ),
        ),
    ),
    # Kimi-K3.1 on SUPER_CLUSTER (dev catalog), disaggregated prefill ->
    # decode endpoint. Full (1M) dataset, with prompts capped at the prefill
    # worker's 1018880-token ceiling (the spec's 1048576 max_context is
    # decode's).
    AgenticTracesConfig(
        model_id="id_blaze_Kimi-K3.1-Pro_super_cluster",
        inferencex_git_ref=INFERENCEX_AGENTX_GIT_REF,
        runs=(
            AgenticTracesRunSpec(
                trace_source=TraceSource.INFERENCEX_AGENTX,
                public_dataset="semianalysis_cc_traces_weka_062126",
                concurrency=_agentx_concurrency(10),
                max_context_length=1018880,
            ),
        ),
    ),
]

AGENTIC_TRACES_CONFIGS: Dict[str, AgenticTracesConfig] = map_configs_by_attr(
    config_list=_agentic_traces_config_list, attr="model_id"
)


def get_agentic_traces_config(model_spec) -> Optional[AgenticTracesConfig]:
    """Config for ``model_spec``, or ``None`` when the model has none.

    Callers treat ``None`` as "this model is not onboarded to agentic traces"
    and refuse to run, the same way an eval workflow refuses a model missing
    from ``EVAL_CONFIGS``.
    """
    model_id = getattr(model_spec, "model_id", None)
    if not model_id:
        return None
    return AGENTIC_TRACES_CONFIGS.get(model_id)


# impl_id stamped on specs synthesized from a requirements document for
# off-catalog models (see workflows/model_spec_provider.py). Such a model can
# never have an AGENTIC_TRACES_CONFIGS entry, so the strict lookup above would
# always refuse it.
_REQUIREMENTS_SYNTHESIZED_IMPL_ID = "requirements_synthesized"

# Template borrowed for requirements-driven runs: the Kimi K2.7-Code config,
# currently the only onboarded one. Its default sweep is the
# InferenceX Weka replay (SwarmOne is opt-in, so no swo-bench license is
# needed); the InferenceX pin and mode settings carry over unchanged.
_REQUIREMENTS_TEMPLATE_MODEL_ID = "id_blaze_Kimi-K2.7-Code_super_cluster"


def _borrows_template(model_spec) -> bool:
    """Whether ``model_spec`` may fall back to the template.

    Two cases, both requirements-driven. A synthesized spec is off-catalog and
    so can never have an entry. A *catalog* spec without one is the same
    situation in practice: being in the catalog says the model can be served,
    not that it is onboarded to this workflow, so adding a model for evals
    would otherwise turn a working requirements sweep into a refusal.

    Requirements mode is read from argv rather than passed in, because every
    process that needs this already receives ``--requirements-json``: run.py
    and run_workflows.py from the operator, the launchers because
    workflow_dispatch forwards it.
    """
    impl_id = getattr(getattr(model_spec, "impl", None), "impl_id", None)
    if impl_id == _REQUIREMENTS_SYNTHESIZED_IMPL_ID:
        return True
    from workflows.requirements_cli import requirements_mode_in_argv

    return requirements_mode_in_argv()


def get_agentic_traces_config_or_template(model_spec) -> Optional[AgenticTracesConfig]:
    """Config for ``model_spec``, borrowing a template for requirements runs.

    Strict catalog lookup first. When the model has no entry and the run is
    requirements-driven, returns the Kimi K2.7-Code config retargeted at this
    ``model_id`` — the traces are recorded traffic replayed against whatever
    server is under test, so the run shape is not model-specific. A plain
    ``--workflow agentic_traces`` on a model with no entry still gets ``None``
    (refuse to run), unchanged.
    """
    config = get_agentic_traces_config(model_spec)
    if config is not None:
        return config
    if not _borrows_template(model_spec):
        return None
    template = AGENTIC_TRACES_CONFIGS.get(_REQUIREMENTS_TEMPLATE_MODEL_ID)
    if template is None:
        return None
    model_id = getattr(model_spec, "model_id", None)
    if not model_id:
        return None
    logger.warning(
        "No agentic-traces config for model_id=%r; borrowing the %r template "
        "(requirements-driven run).",
        model_id,
        _REQUIREMENTS_TEMPLATE_MODEL_ID,
    )
    return replace(template, model_id=model_id)


def replace_agentic_runs(
    config: AgenticTracesConfig,
    concurrencies: Sequence[int],
    goodput: Union[str, Mapping[int, str]] = "",
    expected_sweep: Sequence[Mapping[str, Any]] = (),
) -> AgenticTracesConfig:
    """Replay ``config``'s runs at each of ``concurrencies``, grading ``goodput``.

    A requirements document sweeps concurrency while holding the run shape
    fixed, so each configured run is duplicated once per concurrency rather
    than replaced: a config carrying both an InferenceX and a SwarmOne spec
    still sweeps both. An empty ``concurrencies`` leaves the config alone, so a
    document with no agentic sweep keeps the catalog's single operating point.

    ``goodput`` accepts a mapping of concurrency -> SLO string (per-row
    overrides via ``requirements_schema.effective_slo``), or a plain string
    broadcast to every run; an omitted concurrency keeps its run spec's own
    ``goodput``.

    Every run carries the whole ``expected_sweep``, so the report can call out
    points a truncated sweep never measured.
    """
    if not concurrencies:
        return config
    expected = [dict(point) for point in expected_sweep]

    def _goodput_for(concurrency: int) -> str:
        if isinstance(goodput, Mapping):
            return goodput.get(concurrency, "")
        return goodput

    runs = tuple(
        replace(
            run,
            concurrency=concurrency,
            goodput=_goodput_for(concurrency) or run.goodput,
            expected_sweep=list(expected),
        )
        for run in config.runs
        for concurrency in concurrencies
    )
    return replace(config, runs=runs)


def default_run_specs(
    config: AgenticTracesConfig,
) -> Tuple[AgenticTracesRunSpec, ...]:
    """The runs a sweep gets when it does not name its sources explicitly.

    Opt-in sources (see :data:`OPT_IN_TRACE_SOURCES`) are held back: merely
    registering a SwarmOne run for a model must not turn a SwarmOne license
    into a precondition for that model's plain ``--workflow agentic_traces``
    run, which otherwise only needed the InferenceX client.

    The exception is a config with *nothing but* opt-in runs -- there the
    opt-in source is the only harness available, so withholding it would leave
    an empty sweep. Such a run does require the license, unavoidably.
    """
    always_on = tuple(
        run for run in config.runs if run.trace_source not in OPT_IN_TRACE_SOURCES
    )
    return always_on or config.runs


def resolve_run_specs(
    config: AgenticTracesConfig,
    *,
    trace_sources: Optional[Tuple[TraceSource, ...]] = None,
    git_ref_override: Optional[str] = None,
) -> Tuple[AgenticTracesConfig, Tuple[AgenticTracesRunSpec, ...]]:
    """Apply CLI-level narrowing/overrides to a config.

    Returns the (possibly ref-overridden) config alongside the selected run
    specs so the caller can pass both to the run builder. With no explicit
    ``trace_sources`` the selection comes from :func:`default_run_specs`, which
    holds back opt-in sources.
    """
    effective = config
    if git_ref_override:
        effective = replace(config, inferencex_git_ref=git_ref_override)
    if not trace_sources:
        return effective, default_run_specs(effective)

    wanted = set(trace_sources)
    runs = tuple(run for run in effective.runs if run.trace_source in wanted)
    if not runs:
        raise ValueError(
            f"No agentic-trace runs for model_id={config.model_id!r} match "
            f"trace source(s) {sorted(s.value for s in wanted)}. "
            f"Configured: {sorted(s.value for s in config.trace_sources())}"
        )
    return effective, runs


__all__ = [
    "AGENTIC_TRACES_CONFIGS",
    "AGENTIC_TRACES_MIN_PROFILE_SECONDS",
    "AgenticTracesConfig",
    "AgenticTracesModeSettings",
    "AgenticTracesRunSpec",
    "CI_MODE_SETTINGS",
    "DEFAULT_MODE_SETTINGS",
    "FULL_MODE_SETTINGS",
    "INFERENCEX_AGENTX_GIT_REF",
    "OPT_IN_TRACE_SOURCES",
    "TraceSource",
    "default_run_specs",
    "for_model_ids",
    "get_agentic_traces_config",
    "get_agentic_traces_config_or_template",
    "replace_agentic_runs",
    "resolve_run_specs",
]
