# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

"""Parser for script evals (``ScriptEvalConfig``): result.json -> one evals Block, graded on a count bar."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from report_module.schema import Block
from utils.model_naming import slugify_name_parts
from workflow_module.engine_types import ReportCheckTypes
from workflow_module.target_pack import get_target_pack

from .agentic import AgenticEvalParser, _build_evals_data


def count_bar(n: int, reference_percent: float, tolerance: float) -> int:
    """Correct answers needed: floor(n * reference * (1 - tolerance)), reference in percent."""
    return math.floor(
        n * (reference_percent / 100.0) * (1.0 - (tolerance or 0.0)) + 1e-9
    )


class ScriptEvalParser(AgenticEvalParser):
    def __init__(
        self,
        *,
        task_name: str,
        score: Any = None,
        result_path: Optional[Path] = None,
        limit_mode: Any = None,
        priority: str = "must",
        zero_counters: Sequence[str] = (),
        report_only: bool = False,
        not_run_ok: bool = False,
    ) -> None:
        super().__init__(
            task_name=task_name,
            score=score,
            result_path=result_path,
            limit_mode=limit_mode,
            priority=priority,
        )
        self.zero_counters = tuple(zero_counters)
        self.report_only = report_only
        self.not_run_ok = not_run_ok

    def grade(self, raw: Mapping[str, Any]) -> Dict[str, Any]:
        """{check, bar, reference, tolerance, nonzero}: PASS iff correct >= bar and every zero counter is 0."""
        out: Dict[str, Any] = {
            "check": ReportCheckTypes.NA,
            "bar": None,
            "reference": None,
            "tolerance": None,
            "nonzero": {},
        }
        if raw.get("not_run"):
            out["check"] = (
                ReportCheckTypes.NA if self.not_run_ok else ReportCheckTypes.FAIL
            )
            return out
        n, correct = raw.get("n"), raw.get("correct")
        out["nonzero"] = {k: raw.get(k) for k in self.zero_counters if raw.get(k)}
        if self.score is None or not isinstance(n, int) or not isinstance(correct, int):
            return out
        ref = get_target_pack().resolve_eval_reference(self.score, self.limit_mode)
        reference = ref.get("reference_score") or getattr(
            self.score, "published_score", None
        )
        if reference is None:
            return out
        tolerance = ref.get("tolerance") or 0.0
        bar = count_bar(n, reference, tolerance)
        out.update(bar=bar, reference=reference, tolerance=tolerance)
        passed = n > 0 and correct >= bar and not out["nonzero"]
        out["check"] = ReportCheckTypes.PASS if passed else ReportCheckTypes.FAIL
        return out

    def parse(self, raw: Mapping[str, Any], *, device: str = "") -> Block:
        metrics: Dict[str, Any] = {}
        if not raw.get("not_run"):
            if isinstance(raw.get("accuracy"), (int, float)):
                metrics["accuracy"] = raw["accuracy"]
            if isinstance(raw.get("n"), int):
                metrics["n_trials"] = raw["n"]
        graded = self.grade(raw)
        data = _build_evals_data(
            task_name=self.task_name,
            score=self.score,
            metrics=metrics,
            limit_mode=self.limit_mode,
            priority=self.priority,
        )
        data["accuracy_check"] = graded["check"]
        data.update(
            {
                "correct": raw.get("correct"),
                "n": raw.get("n"),
                "pass_bar": graded["bar"],
                "bar_rule": "correct >= floor(n * reference * (1 - tolerance)), error counters 0",
                "nonzero_counters": graded["nonzero"],
                "report_only": self.report_only,
            }
        )
        for key in ("errors", "empty", "truncated", "http_5xx"):
            if key in raw:
                data[key] = raw[key]
        if raw.get("not_run"):
            data["not_run"] = True
            data["not_run_reason"] = raw.get("reason")
        targets: Dict[str, Any] = {"task_name": self.task_name}
        if device:
            targets["device"] = device
        if graded["reference"] is not None:
            targets.update(
                {
                    "tolerance": graded["tolerance"],
                    "gpu_reference_score": graded["reference"],
                    "gpu_reference_score_ref": getattr(
                        self.score, "gpu_reference_score_ref", None
                    ),
                    "published_score": getattr(self.score, "published_score", None),
                    "pass_bar": graded["bar"],
                }
            )
        if self.result_path is not None:
            targets["job_result_path"] = str(self.result_path)
        if isinstance(raw.get("details"), Mapping):
            targets["details"] = dict(raw["details"])
        return Block(
            kind=self.kind,
            task_type="llm",
            title=f"LLM Eval — {self.task_name}",
            id=slugify_name_parts(self.task_name, device),
            targets=targets,
            data=data,
        )


__all__ = ["ScriptEvalParser", "count_bar"]
