# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

"""Parser for Harbor-format agentic eval results."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

from report_module.schema import Block
from utils.model_naming import slugify_name_parts
from workflow_module.engine_types import ReportCheckTypes
from workflow_module.target_pack import get_target_pack

from ..agentic.solve_audit import SolveAudit, UnauditableTrial, audit_trial
from .base import LLMResultParser


class AgenticEvalParser(LLMResultParser):
    kind = "evals"

    def __init__(
        self,
        *,
        task_name: str,
        score: Any = None,
        result_path: Optional[Path] = None,
        limit_mode: Any = None,
        priority: str = "must",
        score_all_trials: bool = False,
        n_expected_trials: Optional[int] = None,
        solve_audit: Optional[SolveAudit] = None,
    ) -> None:
        self.task_name = task_name
        # See HarborEvalConfig.score_all_trials: rescore from the per-trial
        # result.json files next to result_path.
        self.score_all_trials = score_all_trials
        # HarborEvalConfig.score_requested_tasks: the trials the run asked for.
        # Scored like score_all_trials, over at least this many trials, so a
        # requested task that never ran counts as not solved.
        self.n_expected_trials = n_expected_trials
        # HarborEvalConfig.audit_solves: rescore from the trials, counting a
        # rewarded trial only when the automatic solve audit finds nothing.
        self.solve_audit = solve_audit
        self.score = score
        self.result_path = result_path
        # EvalLimitMode (or None). Under --ci-mode the accuracy check compares
        # against the task's CI-subset reference instead of the full-set one.
        self.limit_mode = limit_mode
        # The EvalTask's priority ("must" blocks acceptance, "should" is
        # informational). The lm-eval emitter stamps it on every block; the
        # acceptance check reads it from block data and defaults to "must"
        # when absent, so it has to travel with the block here too.
        self.priority = priority

    def parse(self, raw: Mapping[str, Any], *, device: str = "") -> Block:
        metrics = extract_harbor_metrics(raw)
        if (
            self.score_all_trials or self.n_expected_trials or self.solve_audit
        ) and self.result_path is not None:
            metrics.update(
                score_all_harbor_trials(
                    self.result_path.parent,
                    raw,
                    n_expected=self.n_expected_trials,
                    solve_audit=self.solve_audit,
                )
            )
        targets: Dict[str, Any] = {"task_name": self.task_name}
        if device:
            targets["device"] = device
        if self.score is not None:
            ref = get_target_pack().resolve_eval_reference(self.score, self.limit_mode)
            targets.update(
                {
                    "tolerance": ref["tolerance"],
                    "published_score": self.score.published_score,
                    "published_score_ref": self.score.published_score_ref,
                    "gpu_reference_score": ref["reference_score"],
                    "gpu_reference_score_ref": ref["reference_ref"],
                }
            )
        if self.result_path is not None:
            targets["job_result_path"] = str(self.result_path)
        _attach_harbor_targets(targets, metrics)

        return Block(
            kind=self.kind,
            task_type="llm",
            title=f"LLM Eval — {self.task_name}",
            id=slugify_name_parts(self.task_name, device),
            targets=targets,
            data=_build_evals_data(
                task_name=self.task_name,
                score=self.score,
                metrics=metrics,
                limit_mode=self.limit_mode,
                priority=self.priority,
            ),
        )

    def failure_block(
        self, *, return_code: int, device: str = "", error: Optional[str] = None
    ) -> Block:
        targets: Dict[str, Any] = {"task_name": self.task_name}
        if device:
            targets["device"] = device
        return Block(
            kind=self.kind,
            task_type="llm",
            title=f"LLM Eval — {self.task_name}",
            id=slugify_name_parts(self.task_name, device),
            targets=targets,
            data=_build_evals_data(
                task_name=self.task_name,
                score=self.score,
                metrics={},
                success=False,
                error=error,
                subprocess_rc=return_code,
                priority=self.priority,
            ),
        )


def _build_evals_data(
    *,
    task_name: str,
    score: Any,
    metrics: Mapping[str, Any],
    limit_mode: Any = None,
    success: bool = True,
    error: Optional[str] = None,
    subprocess_rc: Optional[int] = None,
    priority: str = "must",
) -> Dict[str, Any]:
    """Shape agentic results like standard lm-eval Blocks for report rendering."""

    tolerance = getattr(score, "tolerance", None)
    published = getattr(score, "published_score", None)
    published_ref = getattr(score, "published_score_ref", None)
    reference = getattr(score, "gpu_reference_score", None)

    accuracy = metrics.get("accuracy")
    normalized_score: Optional[float]
    if accuracy is None:
        normalized_score = None
    else:
        normalized_score = _normalize_accuracy_to_percent(accuracy)

    if normalized_score is not None and score is not None:
        ratio_pub: Union[float, str] = (
            normalized_score / published if published else "N/A"
        )
        ratio_ref: Union[float, str] = (
            normalized_score / reference if reference else "N/A"
        )
        accuracy_check = compute_accuracy_check(metrics, score, limit_mode)
    elif not success:
        ratio_pub = "N/A"
        ratio_ref = "N/A"
        accuracy_check = ReportCheckTypes.FAIL
    else:
        ratio_pub = "N/A"
        ratio_ref = "N/A"
        accuracy_check = ReportCheckTypes.NA

    data: Dict[str, Any] = {
        "task_name": task_name,
        "tolerance": tolerance,
        "published_score": published,
        "published_score_ref": published_ref,
        "gpu_reference_score": reference,
        "score": normalized_score,
        "ratio_to_published": ratio_pub,
        "ratio_to_reference": ratio_ref,
        "accuracy_check": accuracy_check,
        "mean_seconds_per_task": metrics.get("mean_seconds_per_task"),
        "priority": priority,
    }
    if not success:
        data["success"] = False
        if subprocess_rc is not None:
            data["subprocess_rc"] = subprocess_rc
        if error:
            data["error"] = error
    return data


def _attach_harbor_targets(targets: Dict[str, Any], metrics: Mapping[str, Any]) -> None:
    """Keep Harbor-specific counters in targets for JSON export only.

    ``n_trials`` counts trials the verifier rewarded; ``n_errors`` trials that
    raised (infrastructure or agent errors, a trial can be both); and
    ``n_total_trials`` the trials the job ran, so a consumer can check the
    scored coverage."""
    for key in (
        "n_trials",
        "n_errors",
        "n_total_trials",
        "n_resolved",
        "pass_at_1",
        "n_unrewarded",
        "harbor_accuracy",
        "harbor_n_trials",
        "n_requested_trials",
        "n_trials_found",
        "n_resolved_before_audit",
        "audit_disqualified",
        "audit_unverified",
    ):
        if key in metrics:
            targets[key] = metrics[key]
    for key, value in metrics.items():
        if key.startswith("pass_at_") and key != "pass_at_1":
            targets[key] = value


def extract_harbor_metrics(raw: Mapping[str, Any]) -> Dict[str, Any]:
    metrics = _extract_harbor_summary_metrics(raw)
    n_total = raw.get("n_total_trials")
    if isinstance(n_total, int) and not isinstance(n_total, bool):
        metrics["n_total_trials"] = n_total
    _add_harbor_pass_at_metrics(raw, metrics)
    mean_seconds = _mean_seconds_per_task(raw, metrics)
    if mean_seconds is not None:
        metrics["mean_seconds_per_task"] = mean_seconds
    return metrics


def score_all_harbor_trials(
    job_dir: Path,
    raw: Mapping[str, Any],
    n_expected: Optional[int] = None,
    solve_audit: Optional[SolveAudit] = None,
) -> Dict[str, Any]:
    """Accuracy over every trial in a Harbor job dir, unrewarded trials as 0.

    Reads ``<job_dir>/<trial>/result.json`` (Harbor's per-trial results) and
    takes each one's verifier ``reward``. The denominator is the job's
    ``n_total_trials`` when larger than the trials found, so a trial that never
    wrote a result also counts as 0. Harbor's own summary is kept under
    ``harbor_accuracy`` / ``harbor_n_trials`` for comparison. Returns {} when no
    trial results are found, leaving Harbor's summary in place.

    *n_expected* (the trials the run asked for) raises the denominator further,
    so a requested task Harbor never ran counts as 0 too; with it, a job with
    no trial results scores 0 instead of falling back to Harbor's summary.

    *solve_audit* (HarborEvalConfig.audit_solves) counts a rewarded trial as 0
    when the automatic solve audit (llm_module/agentic/solve_audit.py) finds a
    command that disqualifies it. ``n_resolved_before_audit`` keeps the
    verifier's count and ``audit_disqualified`` maps each such trial to its
    reasons. A rewarded trial whose command log cannot be audited (missing,
    truncated or empty ``agent/trajectory.json``) is unverified: it counts 0
    too and is listed in ``audit_unverified`` with the reason. ``accuracy`` and
    ``n_resolved`` are the audited values.
    """
    rewards: List[float] = []
    n_found = 0
    n_rewarded_raw = 0
    disqualified: Dict[str, List[str]] = {}
    unverified: Dict[str, str] = {}
    for path in sorted(job_dir.glob("*/result.json")):
        try:
            trial = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(trial, Mapping) or "trial_name" not in trial:
            continue
        n_found += 1
        verifier = trial.get("verifier_result") or {}
        reward = (verifier.get("rewards") or {}).get("reward")
        if isinstance(reward, (int, float)) and not isinstance(reward, bool):
            if reward > 0:
                n_rewarded_raw += 1
            if reward > 0 and solve_audit is not None:
                try:
                    reasons = audit_trial(
                        path.parent,
                        task_name=str(trial.get("task_name") or trial["trial_name"]),
                        audit=solve_audit,
                    )
                except UnauditableTrial as unauditable:
                    unverified[str(trial["trial_name"])] = str(unauditable)
                    reward = 0.0
                else:
                    if reasons:
                        disqualified[str(trial["trial_name"])] = reasons
                        reward = 0.0
            rewards.append(float(reward))
    if not n_found and not n_expected:
        return {}

    n_total = raw.get("n_total_trials")
    if not isinstance(n_total, int) or isinstance(n_total, bool):
        n_total = 0
    n_total = max(n_total, n_found, n_expected or 0)
    if not n_total:
        return {}
    accuracy = sum(rewards) / n_total

    summary = _extract_harbor_summary_metrics(raw)
    metrics: Dict[str, Any] = {
        "accuracy": accuracy,
        "pass_at_1": accuracy,
        "n_trials": n_total,
        "n_resolved": sum(1 for r in rewards if r > 0),
        "n_unrewarded": n_total - len(rewards),
    }
    if n_expected:
        metrics["n_requested_trials"] = n_expected
        metrics["n_trials_found"] = n_found
    if solve_audit is not None:
        metrics["n_resolved_before_audit"] = n_rewarded_raw
        metrics["audit_disqualified"] = disqualified
        metrics["audit_unverified"] = unverified
    if "accuracy" in summary:
        metrics["harbor_accuracy"] = summary["accuracy"]
    if "n_trials" in summary:
        metrics["harbor_n_trials"] = summary["n_trials"]
    return metrics


def _mean_seconds_per_task(
    raw: Mapping[str, Any],
    metrics: Mapping[str, Any],
) -> Optional[float]:
    """Mean wall-clock seconds per trial from the run's start/finish window.

    Terminal-bench (Harbor) writes ``started_at``/``finished_at``/
    ``n_total_trials`` at the top level of result.json. SWE-bench has no native
    timing, so its harness normalization injects the same three fields from the
    agent log. The denominator falls back to the summary ``n_trials`` when
    ``n_total_trials`` is absent.
    """
    started = _parse_timestamp(raw.get("started_at"))
    finished = _parse_timestamp(raw.get("finished_at"))
    if started is None or finished is None:
        return None

    n_tasks = raw.get("n_total_trials")
    if not isinstance(n_tasks, int) or isinstance(n_tasks, bool):
        n_tasks = metrics.get("n_trials")
    if not isinstance(n_tasks, int) or n_tasks <= 0:
        return None

    duration = (finished - started).total_seconds()
    if duration < 0:
        return None
    return duration / n_tasks


def _parse_timestamp(value: Any) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp, tolerating a trailing ``Z`` and the
    ``YYYY-MM-DD HH:MM:SS,mmm`` log format (comma milliseconds)."""
    if not isinstance(value, str) or not value:
        return None
    text = value.strip().replace(",", ".")
    if text.endswith("Z"):
        text = text[:-1]
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def compute_accuracy_check(
    metrics: Mapping[str, Any], score: Any = None, limit_mode: Any = None
) -> int:
    """Map accuracy to the report check convention: NA=1, PASS=2, FAIL=3.

    Under a limit mode (--ci-mode / --limit-samples-mode) with a matching
    ``mode_reference_scores`` entry, compares against the subset reference using
    the sample-count-aware check (n_trials = subset size), which gives tiny
    agentic subsets the right leniency without a hand-tuned margin.
    """

    accuracy = metrics.get("accuracy")
    if accuracy is None or score is None:
        return ReportCheckTypes.NA
    accuracy = _normalize_accuracy_to_percent(accuracy)
    ref = get_target_pack().resolve_eval_reference(score, limit_mode)
    n_total = metrics.get("n_trials")
    passed = get_target_pack().accept_eval_score(ref, accuracy, n_total=n_total)
    if passed is None:
        # No gpu reference; fall back to published score ratio.
        published = getattr(score, "published_score", None)
        if not published:
            return ReportCheckTypes.NA
        tol = ref["tolerance"] or 0.05
        passed = accuracy >= published * (1 - tol)
    return ReportCheckTypes.PASS if passed else ReportCheckTypes.FAIL


def _normalize_accuracy_to_percent(accuracy: Any) -> Any:
    if isinstance(accuracy, (int, float)) and 0 <= accuracy <= 1:
        return accuracy * 100
    return accuracy


def _extract_harbor_summary_metrics(raw: Mapping[str, Any]) -> Dict[str, Any]:
    stats = raw.get("stats", {})
    evals = stats.get("evals", {}) if isinstance(stats, Mapping) else {}
    if not evals:
        return {}

    eval_stats = next(iter(evals.values()))
    if not isinstance(eval_stats, Mapping):
        return {}

    metrics_list = eval_stats.get("metrics", [])
    # A verifier that writes one reward gets {"mean": x}; one that writes
    # several (DeepSWE: reward, f2p, p2p, partial) gets each key's mean under
    # its own name, and "reward" is the pass/fail score.
    mean_metric = next(
        (
            metric[key]
            for metric in metrics_list
            if isinstance(metric, Mapping)
            for key in ("mean", "reward")
            if isinstance(metric.get(key), (int, float))
        ),
        None,
    )
    n_trials = eval_stats.get("n_trials")
    n_errors = eval_stats.get("n_errors")
    n_resolved = _count_harbor_resolved_trials(eval_stats)

    metrics: Dict[str, Any] = {}
    if mean_metric is not None:
        metrics["accuracy"] = mean_metric
        metrics["pass_at_1"] = mean_metric
    if isinstance(n_trials, int):
        metrics["n_trials"] = n_trials
    if isinstance(n_errors, int):
        metrics["n_errors"] = n_errors
    if n_resolved is not None:
        metrics["n_resolved"] = n_resolved
    return metrics


def _add_harbor_pass_at_metrics(
    raw: Mapping[str, Any],
    metrics: Dict[str, Any],
) -> None:
    stats = raw.get("stats", {})
    evals = stats.get("evals", {}) if isinstance(stats, Mapping) else {}
    for eval_stats in evals.values():
        if not isinstance(eval_stats, Mapping):
            continue
        pass_at_k = eval_stats.get("pass_at_k", {})
        if not isinstance(pass_at_k, Mapping):
            continue
        for key, value in pass_at_k.items():
            metrics[f"pass_at_{key}"] = value


def _count_harbor_resolved_trials(eval_stats: Mapping[str, Any]) -> Optional[int]:
    reward_stats = eval_stats.get("reward_stats", {})
    rewards = (
        reward_stats.get("reward", {}) if isinstance(reward_stats, Mapping) else {}
    )
    if not isinstance(rewards, Mapping):
        return None

    n_resolved = 0
    has_reward_counts = False
    for reward, trial_names in rewards.items():
        try:
            reward_value = float(reward)
        except (TypeError, ValueError):
            continue
        if reward_value <= 0 or not isinstance(trial_names, list):
            continue
        n_resolved += len(trial_names)
        has_reward_counts = True
    return n_resolved if has_reward_counts else None
