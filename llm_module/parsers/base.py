# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

"""Parser interface: raw tool output (dict) -> report ``Block``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Mapping, Optional

from report_module.schema import Block
from utils.model_naming import slugify_name_parts

BENCHMARKS_KIND = "benchmarks"


class LLMResultParser(ABC):
    """Adapt one LLM perf tool's raw JSON output into a report Block.

    Each concrete parser knows the schema of one tool's result file and
    names that tool in ``tool`` / ``tool_label``; ``kind`` stays the
    canonical report kind so the block is routed like every other
    benchmark. Drivers must not call parsers themselves; the runner
    orchestrates ``driver.run() -> parser.parse()``.
    """

    kind: str = BENCHMARKS_KIND
    tool: str = ""
    tool_label: str = ""

    @abstractmethod
    def parse(self, raw: Mapping[str, Any], *, device: str = "") -> Block:
        """Convert a raw result dict into a single Block for the report."""

    def _wrap_record(
        self, record: Dict[str, Any], *, title: Optional[str] = None
    ) -> Block:
        """Wrap a flat report record in the canonical Block shape.

        ``data`` carries the report sections only — never a duplicate of
        the envelope fields (``kind``/``tool``/``model``/``device``/
        ``timestamp``). Per-block envelope fields move to
        ``Block.targets`` so the runner can build report-level metadata
        without hunting them out of section data, while the renderer
        pulls model/device from the schema's metadata via its existing
        fallback in :func:`report_module.renderers._resolve_model_device`.

        ``title`` sets the section heading the generic renderer emits;
        leave it ``None`` to fall back to the tool-derived heading (or,
        for parsers with no ``tool``, to the kind-derived one).
        """
        model = str(record.get("model", ""))
        device = str(record.get("device", ""))
        timestamp = str(record.get("timestamp", ""))
        block_id = slugify_name_parts(model, device)
        section_data = {
            k: v
            for k, v in record.items()
            if k not in ("kind", "tool", "model", "device", "timestamp")
        }
        targets: Dict[str, Any] = {}
        if self.tool:
            targets["tool"] = self.tool
        if model:
            targets["model"] = model
        if device:
            targets["device"] = device
        if timestamp:
            targets["timestamp"] = timestamp
        return Block(
            kind=self.kind,
            id=block_id or None,
            title=title or self._default_title(record),
            data=section_data,
            targets=targets,
        )

    def _default_title(self, record: Mapping[str, Any]) -> Optional[str]:
        """Heading for a benchmark block, naming the tool that ran it."""
        del record  # title depends on the tool only
        if not self.tool:
            return None
        label = self.tool_label or self.tool.replace("_", " ").title()
        return f"{label} Benchmark"


def round_metric(value: Any, digits: int) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return round(value, digits)
    return value


def metric_stat(raw: Mapping[str, Any], key: str, stat: str = "avg") -> Any:
    metric = raw.get(key)
    if not isinstance(metric, Mapping):
        return None
    return round_metric(metric.get(stat), 4)


def per_user_throughput_from_itl(mean_itl_ms: Any) -> Optional[float]:
    """Per-user output speed (tokens/s/user) as ``1000 / mean ITL``.

    AIPerf and genai-perf report ``output_token_throughput_per_user.avg`` as
    the mean over requests of ``1000 / ITL``. A short answer streamed in one
    chunk has an ITL of ~0 ms, so one request can score 400k tok/s and that
    mean explodes (MiniMax-M3.1-Flash agentic c150: avg 3200.5 vs p50 110.2 vs
    1000 / mean ITL 119). The reciprocal of the mean ITL stays bounded and is
    the definition the vLLM path grades (``1000 / mean_tpot_ms``) and the Blaze
    release uses. ``None`` when the ITL is missing or not positive.
    """
    if isinstance(mean_itl_ms, bool) or not isinstance(mean_itl_ms, (int, float)):
        return None
    if mean_itl_ms <= 0:
        return None
    return 1000.0 / float(mean_itl_ms)


def metric_tput_user(raw: Mapping[str, Any]) -> Any:
    """``tput_user`` for the AIPerf / genai-perf summary shape (1000 / mean ITL)."""
    itl = raw.get("inter_token_latency")
    mean_itl = itl.get("avg") if isinstance(itl, Mapping) else None
    return round_metric(per_user_throughput_from_itl(mean_itl), 4)


def metric_stat_int(raw: Mapping[str, Any], key: str) -> Any:
    value = metric_stat(raw, key)
    return int(value) if isinstance(value, (int, float)) else None
