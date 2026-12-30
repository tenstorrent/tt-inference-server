# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Pure loss-trajectory checking for the training workflow.

The media server exposes per-step LoRA training loss via
``GET /v1/jobs/{id}/metrics`` as a list of records shaped like::

    {"global_step": 5, "metric_name": "train_loss", "value": 5.71, ...}

This module compares that trajectory against a checked-in expectation and
produces ``spec_tests``-shaped report records (consumed by
``report_module.generator``) plus an overall pass/fail verdict.

It is deliberately free of any HTTP / server / torch dependency so the whole
grading logic is unit-testable on a laptop. The expectation is intentionally
LOOSE ("did it converge?"): the trajectory moves with the tt-metal build the
server image carries, so exact per-step equality is not a usable gate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

TRAIN_LOSS = "train_loss"
VAL_LOSS = "val_loss"

# Local string constants so this module carries no report_module import; the
# values match report_module.status.TestStatus.{PASS,FAIL}.value.
TestStatus_PASS = "pass"
TestStatus_FAIL = "fail"


@dataclass(frozen=True)
class LossExpectation:
    """One expected metric value at a given optimizer step."""

    global_step: int
    metric_name: str
    value: float


@dataclass(frozen=True)
class LossCheckConfig:
    """Parsed expectation for a single (model, device, dataset) training run."""

    rtol: float = 0.5
    atol: float = 0.1
    require_decreasing: bool = True
    final_train_loss_max: Optional[float] = None
    expectations: List[LossExpectation] = field(default_factory=list)
    # Opaque request overrides forwarded verbatim into the TrainingRequest body
    # (batch_size, stopping_criteria, metrics, model.lora, ...). Kept here so the run's
    # hyperparameters and its expected losses live in one file and version
    # together.
    request: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CheckResult:
    passed: bool
    records: List[Dict[str, Any]]
    summary: str


def parse_config(raw: Mapping[str, Any]) -> LossCheckConfig:
    """Build a :class:`LossCheckConfig` from the raw YAML mapping."""
    if not isinstance(raw, Mapping):
        raise TypeError("training expectation config must be a mapping")

    tolerances = raw.get("tolerances") or {}
    checks = raw.get("checks") or {}

    expectations: List[LossExpectation] = []
    for entry in raw.get("expected_losses") or []:
        if "global_step" not in entry or "value" not in entry:
            raise ValueError(
                "each expected_losses entry needs 'global_step' and 'value'"
            )
        expectations.append(
            LossExpectation(
                global_step=int(entry["global_step"]),
                metric_name=str(entry.get("metric_name", TRAIN_LOSS)),
                value=float(entry["value"]),
            )
        )

    final_max = checks.get("final_train_loss_max")
    return LossCheckConfig(
        rtol=float(tolerances.get("rtol", 0.5)),
        atol=float(tolerances.get("atol", 0.1)),
        require_decreasing=bool(checks.get("require_decreasing", True)),
        final_train_loss_max=None if final_max is None else float(final_max),
        expectations=expectations,
        request=dict(raw.get("request") or {}),
    )


def index_metrics(metrics: Sequence[Mapping[str, Any]]) -> Dict[Tuple[int, str], float]:
    """Flatten the server metrics list into ``{(step, metric_name): value}``.

    Later records for the same (step, metric) win, so a re-reported value
    overrides an earlier one.
    """
    indexed: Dict[Tuple[int, str], float] = {}
    for record in metrics or []:
        if "global_step" not in record or "metric_name" not in record:
            continue
        try:
            step = int(record["global_step"])
            value = float(record["value"])
        except (TypeError, ValueError, KeyError):
            continue
        indexed[(step, str(record["metric_name"]))] = value
    return indexed


def _record(
    *,
    model: str,
    device: str,
    test_name: str,
    status: str,
    description: str,
) -> Dict[str, Any]:
    """Build one ``spec_tests``-shaped report record."""
    return {
        "kind": "spec_tests",
        "model": model,
        "device": device,
        "test_name": test_name,
        "status": status,
        "attempts": 1,
        "elapsed_seconds": 0.0,
        "description": description,
    }


def _train_losses_in_step_order(
    indexed: Mapping[Tuple[int, str], float],
) -> List[Tuple[int, float]]:
    steps = sorted(step for (step, metric) in indexed if metric == TRAIN_LOSS)
    return [(step, indexed[(step, TRAIN_LOSS)]) for step in steps]


def _non_finite_records(metrics: Sequence[Mapping[str, Any]]) -> List[str]:
    """Describe records whose loss value is null (JSON serialization of NaN/inf)
    or a non-finite float."""
    bad: List[str] = []
    for record in metrics or []:
        if "global_step" not in record or "metric_name" not in record:
            continue
        raw = record.get("value")
        metric = str(record["metric_name"])
        step = record["global_step"]
        if raw is None:
            bad.append(f"{metric}@step{step}=null")
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            bad.append(f"{metric}@step{step}={raw!r}")
            continue
        if not math.isfinite(val):
            bad.append(f"{metric}@step{step}={val}")
    return bad


def evaluate(
    metrics: Sequence[Mapping[str, Any]],
    config: LossCheckConfig,
    *,
    model: str,
    device: str,
) -> CheckResult:
    """Grade ``metrics`` against ``config`` and return records + verdict."""
    indexed = index_metrics(metrics)
    records: List[Dict[str, Any]] = []

    non_finite = _non_finite_records(metrics)
    if non_finite:
        records.append(
            _record(
                model=model,
                device=device,
                test_name="training_metrics_finite",
                status=TestStatus_FAIL,
                description=f"non-finite or null metric values: {', '.join(non_finite)}",
            )
        )
        return CheckResult(
            passed=False,
            records=records,
            summary="0/1 training checks passed",
        )

    # 1) No metrics at all is an unambiguous failure (job never produced loss).
    if not indexed:
        records.append(
            _record(
                model=model,
                device=device,
                test_name="training_produced_metrics",
                status=TestStatus_FAIL,
                description="server returned no training metrics",
            )
        )
        return CheckResult(
            passed=False, records=records, summary="no training metrics returned"
        )

    # 2) Per-checkpoint tolerance comparison against the expectation.
    for expectation in config.expectations:
        key = (expectation.global_step, expectation.metric_name)
        observed = indexed.get(key)
        name = f"{expectation.metric_name}@step{expectation.global_step}"
        if observed is None:
            records.append(
                _record(
                    model=model,
                    device=device,
                    test_name=name,
                    status=TestStatus_FAIL,
                    description=(
                        f"missing {expectation.metric_name} at step "
                        f"{expectation.global_step} (expected ~{expectation.value})"
                    ),
                )
            )
            continue
        close = math.isclose(
            observed, expectation.value, rel_tol=config.rtol, abs_tol=config.atol
        )
        records.append(
            _record(
                model=model,
                device=device,
                test_name=name,
                status=TestStatus_PASS if close else TestStatus_FAIL,
                description=(
                    f"observed={observed:.4f} expected={expectation.value:.4f} "
                    f"rtol={config.rtol} atol={config.atol}"
                ),
            )
        )

    train_curve = _train_losses_in_step_order(indexed)

    # 3) The checks below grade train_loss; a run that reports only val_loss
    # has nothing for them to grade.
    if not train_curve and (
        config.require_decreasing or config.final_train_loss_max is not None
    ):
        records.append(
            _record(
                model=model,
                device=device,
                test_name="training_produced_train_loss",
                status=TestStatus_FAIL,
                description=f"server returned no {TRAIN_LOSS} metrics",
            )
        )

    # 4) Decreasing check: the final training loss must be strictly below the
    # first recorded one (LoRA fine-tuning must make progress). Fewer than two
    # points cannot show a decrease, so they fail rather than skip the check.
    if config.require_decreasing and train_curve:
        first_step, first_loss = train_curve[0]
        last_step, last_loss = train_curve[-1]
        if len(train_curve) < 2:
            decreasing = False
            description = (
                f"need >= 2 {TRAIN_LOSS} points to check a decrease, "
                f"got 1 (step{first_step})"
            )
        else:
            decreasing = last_loss < first_loss
            description = (
                f"first(step{first_step})={first_loss:.4f} "
                f"last(step{last_step})={last_loss:.4f}"
            )
        records.append(
            _record(
                model=model,
                device=device,
                test_name="train_loss_decreasing",
                status=TestStatus_PASS if decreasing else TestStatus_FAIL,
                description=description,
            )
        )

    # 5) Absolute final-loss threshold, if configured.
    if config.final_train_loss_max is not None and train_curve:
        last_step, last_loss = train_curve[-1]
        within = last_loss <= config.final_train_loss_max
        records.append(
            _record(
                model=model,
                device=device,
                test_name="final_train_loss_threshold",
                status=TestStatus_PASS if within else TestStatus_FAIL,
                description=(
                    f"final(step{last_step})={last_loss:.4f} "
                    f"max={config.final_train_loss_max:.4f}"
                ),
            )
        )

    # 6) A config with every check disabled grades nothing; that is not a pass.
    if not records:
        records.append(
            _record(
                model=model,
                device=device,
                test_name="training_checks_configured",
                status=TestStatus_FAIL,
                description=(
                    "no checks ran: set expected_losses, require_decreasing, "
                    "or final_train_loss_max"
                ),
            )
        )

    passed = all(r["status"] == TestStatus_PASS for r in records)
    n_pass = sum(1 for r in records if r["status"] == TestStatus_PASS)
    summary = f"{n_pass}/{len(records)} training checks passed"
    return CheckResult(passed=passed, records=records, summary=summary)
