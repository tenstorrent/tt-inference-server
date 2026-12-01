# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC


from __future__ import annotations

import importlib.util
import logging
import shlex
import sys
from pathlib import Path
from typing import List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from report_module.schema import Block

from workflow_module import accept_blocks
from workflow_module.context_helpers import get_num_calls

from .._test_common import ReportCheckTypes, block_id, sweep_envelope
from ..context import HardwareRequirement, MediaContext, require_health

logger = logging.getLogger(__name__)

# avg WER at or below this threshold passes the quality bar (20% WER).
DEFAULT_WER_THRESHOLD = 0.20
# Matches TTSQualityTest's own default so WER is averaged over enough utterances.
DEFAULT_QUALITY_SAMPLE_COUNT = 10
_NUM_CALLS_SENTINEL = 2
TTS_QUALITY_DEPS = ("numpy", "torch", "transformers", "librosa", "datasets")
# SECS additionally decodes/resamples audio client-side.
TTS_SECS_DEPS = TTS_QUALITY_DEPS + ("soundfile",)
# Naturalness scores clips with a torch.hub MOS predictor (needs torchaudio).
TTS_NATURALNESS_DEPS = TTS_QUALITY_DEPS + ("soundfile", "torchaudio")
# Correctness and cross-talk transcribe with faster-whisper (CTranslate2, int8) on CPU.
TTS_WHISPER_DEPS = ("numpy", "scipy", "faster_whisper")

# WER speaks only the Python media server's contract; SECS/naturalness use tts_client.
TASK_WER = "tts_generation"
TASK_SECS = "tts_speaker_similarity"
TASK_NATURALNESS = "tts_naturalness"
# tt-tts: one prompt sent many times, every response transcribed (any failure fails).
TASK_CORRECTNESS = "tts_correctness"
CORRECTNESS_DIR = "tts_correctness"
# tt-tts: different sentences sent at the same moment; a word of one in another's
# transcript fails.
TASK_CROSSTALK = "tts_crosstalk"
CROSSTALK_DIR = "tts_crosstalk"
# ``--workflow-args`` overrides, prefixed so ``--workflow release`` can pass the
# benchmark's own ``concurrency=`` in the same string.
_CORRECTNESS_ARG_PREFIX = "eval_"
_CORRECTNESS_ARG_KEYS = ("refs", "requests", "concurrency")


def _tts_sample_count(ctx: MediaContext) -> int:
    base = get_num_calls(ctx)
    if base != _NUM_CALLS_SENTINEL:
        return base
    return DEFAULT_QUALITY_SAMPLE_COUNT


class _PlaceholderScore:
    """Report-metadata stand-in used when no EvalConfig is registered."""

    published_score = None
    published_score_ref = ""
    tolerance = None


class _PlaceholderTask:
    """Minimal task shape _tts_eval_block needs to render an NA block."""

    task_name = "tts_generation"
    score = _PlaceholderScore()


_PLACEHOLDER_TASK = _PlaceholderTask()


def _resolve_eval_tasks(ctx: MediaContext) -> list:
    """Return all eval tasks for this model ([] if none is registered)."""
    tasks = getattr(ctx.all_params, "tasks", None)
    return list(tasks) if tasks else []


# EVALS_META injects add_bos_token for lm-eval; it is not a TTS eval target.
_NON_TARGET_MODEL_KWARGS = frozenset({"add_bos_token"})


def _task_targets(task) -> dict:
    """Eval targets for a SECS/naturalness task, from its ``model_kwargs``."""
    kwargs = getattr(task, "model_kwargs", None) or {}
    return {k: v for k, v in kwargs.items() if k not in _NON_TARGET_MODEL_KWARGS}


def _missing_deps(deps) -> List[str]:
    """Return the subset of ``deps`` that cannot be imported."""
    return [name for name in deps if not _can_import(name)]


def _can_import(module_name: str) -> bool:
    """Return True if ``module_name`` looks importable, without executing it."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def _intelligibility_score(avg_wer: float) -> float:
    """Map average WER (0..1, lower is better) to a 0..100 intelligibility
    score (higher is better), matching the audio eval's score convention."""
    return round(max(0.0, 1.0 - avg_wer) * 100.0, 2)


def _wer_accuracy_check(
    avg_wer: Optional[float], wer_threshold: float, valid_samples: int
) -> ReportCheckTypes:
    """PASS when measured WER meets the threshold, FAIL when it exceeds it,
    NA when no sample produced a usable measurement."""
    if valid_samples <= 0 or avg_wer is None:
        return ReportCheckTypes.NA
    if avg_wer <= wer_threshold:
        return ReportCheckTypes.PASS
    return ReportCheckTypes.FAIL


def _tts_eval_block(
    ctx: MediaContext,
    task,
    *,
    score: Optional[float],
    accuracy_check: ReportCheckTypes,
    error: Optional[str] = None,
    metrics: Optional[dict] = None,
) -> Block:
    """Build a canonical TTS eval Block (accuracy/quality fields only)."""
    data = {
        "task_name": task.task_name,
        "tolerance": task.score.tolerance,
        "published_score": task.score.published_score,
        "score": score,
        "published_score_ref": task.score.published_score_ref,
        "accuracy_check": accuracy_check,
    }
    data.update(metrics or {})
    if error is not None:
        data["error"] = error
    return Block(
        kind="evals",
        task_type="text_to_speech",
        title="Text-to-Speech Eval",
        id=block_id(ctx) or None,
        targets={
            "task_name": task.task_name,
            "tolerance": task.score.tolerance,
            "published_score": task.score.published_score,
            "published_score_ref": task.score.published_score_ref,
        },
        data=data,
    )


def _run_tts_quality_eval(ctx: MediaContext) -> dict:
    """Run ``TTSQualityTest`` against the live server and return its result data.

    Imported lazily so the module doesn't pull in numpy/torch at import time;
    callers must gate on :func:`_missing_quality_deps` first.

    The test runs through :meth:`BaseTest.run_tests`, so it inherits the shared
    retry/timeout/hardware-gate envelope; the WER metrics are
    read back from the returned Block's ``data``.
    """
    from .._test_common import TestConfig
    from .tts_quality_test import TTSQualityTest

    sample_count = _tts_sample_count(ctx)
    test = TTSQualityTest(
        TestConfig(
            {
                "timeout": 3600,
                "retry_attempts": 1,
                "retry_delay": 10,
                "break_on_failure": False,
            }
        ),
        targets={
            "sample_count": sample_count,
            "wer_threshold": DEFAULT_WER_THRESHOLD,
            "cleanup": True,
        },
        ctx=ctx,
    )
    logger.info(
        "Running TTSQualityTest: samples=%s wer_threshold=%s base_url=%s",
        sample_count,
        DEFAULT_WER_THRESHOLD,
        ctx.base_url,
    )
    return dict(test.run_tests().data)


def _run_wer_task(ctx: MediaContext, task) -> Block:
    """WER intelligibility eval (task_name=tts_generation) -> one Block."""
    missing = _missing_deps(TTS_QUALITY_DEPS)
    if missing:
        reason = f"TTS quality eval dependencies unavailable: {', '.join(missing)}"
        logger.error(reason)
        return _tts_eval_block(
            ctx,
            task,
            score=None,
            accuracy_check=ReportCheckTypes.NA,
            error=reason,
            metrics={"wer": None},
        )

    try:
        result = _run_tts_quality_eval(ctx)
    except Exception as e:
        reason = f"TTS quality eval failed to run: {type(e).__name__}: {e}"
        logger.exception(reason)
        return _tts_eval_block(
            ctx,
            task,
            score=None,
            accuracy_check=ReportCheckTypes.NA,
            error=reason,
            metrics={"wer": None},
        )

    avg_wer = result.get("avg_wer")
    valid_samples = int(result.get("valid_samples") or 0)
    wer_threshold = float(result.get("wer_threshold", DEFAULT_WER_THRESHOLD))
    accuracy_check = _wer_accuracy_check(avg_wer, wer_threshold, valid_samples)
    score = (
        _intelligibility_score(avg_wer)
        if accuracy_check is not ReportCheckTypes.NA
        else None
    )

    logger.info(
        "TTS eval: avg_wer=%s valid_samples=%s threshold=%s -> score=%s check=%s",
        avg_wer,
        valid_samples,
        wer_threshold,
        score,
        accuracy_check.name,
    )
    return _tts_eval_block(
        ctx,
        task,
        score=score,
        accuracy_check=accuracy_check,
        metrics={"wer": avg_wer},
    )


def _run_tts_secs_eval(ctx: MediaContext, task) -> dict:
    """Run ``TTSSpeakerSimilarityTest`` against the live server (lazy imports)."""
    from .._test_common import TestConfig
    from .tts_speaker_similarity_test import TTSSpeakerSimilarityTest

    targets = _task_targets(task)
    test = TTSSpeakerSimilarityTest(
        TestConfig(
            {
                "timeout": 3600,
                "retry_attempts": 1,
                "retry_delay": 10,
                "break_on_failure": False,
            }
        ),
        targets=targets,
        ctx=ctx,
    )
    logger.info(
        "Running TTSSpeakerSimilarityTest: base_url=%s targets=%s",
        ctx.base_url,
        targets,
    )
    return dict(test.run_tests().data)


def _sample_counts(result: dict) -> dict:
    """Valid, failed and total sample counts of an eval result, for the report."""
    return {
        key: result.get(key)
        for key in ("valid_samples", "failed_samples", "sample_count")
    }


def _run_secs_task(ctx: MediaContext, task) -> Block:
    """Speaker-similarity eval (task_name=tts_speaker_similarity) -> one Block."""
    missing = _missing_deps(TTS_SECS_DEPS)
    if missing:
        reason = f"TTS speaker-similarity deps unavailable: {', '.join(missing)}"
        logger.error(reason)
        return _tts_eval_block(
            ctx,
            task,
            score=None,
            accuracy_check=ReportCheckTypes.NA,
            error=reason,
            metrics={"mean_secs": None},
        )

    try:
        result = _run_tts_secs_eval(ctx, task)
    except Exception as e:
        reason = f"TTS speaker-similarity eval failed to run: {type(e).__name__}: {e}"
        logger.exception(reason)
        return _tts_eval_block(
            ctx,
            task,
            score=None,
            accuracy_check=ReportCheckTypes.NA,
            error=reason,
            metrics={"mean_secs": None},
        )

    mean_secs = result.get("mean_secs")
    mean_margin = result.get("mean_margin")
    valid_samples = int(result.get("valid_samples") or 0)
    if valid_samples <= 0 or mean_secs is None or mean_margin is None:
        # Requests ran but none produced audio: that is a failed eval, not a missing one.
        sampled = int(result.get("sample_count") or 0) > 0
        accuracy_check = ReportCheckTypes.FAIL if sampled else ReportCheckTypes.NA
        score = None
    else:
        accuracy_check = (
            ReportCheckTypes.PASS if result.get("success") else ReportCheckTypes.FAIL
        )
        score = round(max(0.0, mean_secs) * 100.0, 2)
    logger.info(
        "TTS SECS eval: mean_secs=%s mean_margin=%s valid_samples=%s -> score=%s check=%s",
        mean_secs,
        mean_margin,
        valid_samples,
        score,
        accuracy_check.name,
    )
    return _tts_eval_block(
        ctx,
        task,
        score=score,
        accuracy_check=accuracy_check,
        metrics={
            "mean_secs": mean_secs,
            "mean_margin": mean_margin,
            **_sample_counts(result),
        },
    )


def _run_tts_naturalness_eval(ctx: MediaContext, task) -> dict:
    """Run ``TTSNaturalnessTest`` against the live server (lazy imports)."""
    from .._test_common import TestConfig
    from .tts_naturalness_test import TTSNaturalnessTest

    targets = _task_targets(task)
    test = TTSNaturalnessTest(
        TestConfig(
            {
                "timeout": 3600,
                "retry_attempts": 1,
                "retry_delay": 10,
                "break_on_failure": False,
            }
        ),
        targets=targets,
        ctx=ctx,
    )
    logger.info(
        "Running TTSNaturalnessTest: base_url=%s targets=%s", ctx.base_url, targets
    )
    return dict(test.run_tests().data)


def _run_naturalness_task(ctx: MediaContext, task) -> Block:
    """Naturalness eval (task_name=tts_naturalness) -> one Block."""
    missing = _missing_deps(TTS_NATURALNESS_DEPS)
    if missing:
        reason = f"TTS naturalness deps unavailable: {', '.join(missing)}"
        logger.error(reason)
        return _tts_eval_block(
            ctx,
            task,
            score=None,
            accuracy_check=ReportCheckTypes.NA,
            error=reason,
            metrics={"mean_utmos": None},
        )

    try:
        result = _run_tts_naturalness_eval(ctx, task)
    except Exception as e:
        reason = f"TTS naturalness eval failed to run: {type(e).__name__}: {e}"
        logger.exception(reason)
        return _tts_eval_block(
            ctx,
            task,
            score=None,
            accuracy_check=ReportCheckTypes.NA,
            error=reason,
            metrics={"mean_utmos": None},
        )

    mean_utmos = result.get("mean_utmos")
    valid_samples = int(result.get("valid_samples") or 0)
    if valid_samples <= 0 or mean_utmos is None:
        sampled = int(result.get("sample_count") or 0) > 0
        accuracy_check = ReportCheckTypes.FAIL if sampled else ReportCheckTypes.NA
        score = None
    else:
        accuracy_check = (
            ReportCheckTypes.PASS if result.get("success") else ReportCheckTypes.FAIL
        )
        # MOS is 1..5; map to the suite's 0..100 scale.
        score = round((mean_utmos - 1.0) / 4.0 * 100.0, 2)
    logger.info(
        "TTS naturalness eval: mean_utmos=%s valid_samples=%s -> score=%s check=%s",
        mean_utmos,
        valid_samples,
        score,
        accuracy_check.name,
    )
    return _tts_eval_block(
        ctx,
        task,
        score=score,
        accuracy_check=accuracy_check,
        metrics={"mean_utmos": mean_utmos, **_sample_counts(result)},
    )


def _correctness_overrides(ctx: MediaContext) -> dict:
    """``eval_refs``/``eval_requests``/``eval_concurrency`` from ``--workflow-args``."""
    overrides = {}
    rc = getattr(ctx, "runtime_config", None)
    for token in shlex.split(getattr(rc, "workflow_args", None) or ""):
        key, _, value = token.partition("=")
        if not key.startswith(_CORRECTNESS_ARG_PREFIX):
            continue
        key = key[len(_CORRECTNESS_ARG_PREFIX) :]
        if key not in _CORRECTNESS_ARG_KEYS:
            logger.warning(
                f"TTS correctness eval ignores workflow arg {token!r}; supported: "
                f"{[_CORRECTNESS_ARG_PREFIX + k for k in _CORRECTNESS_ARG_KEYS]}"
            )
            continue
        try:
            overrides[key] = int(value)
        except ValueError:
            overrides[key] = -1
        if overrides[key] < (0 if key == "refs" else 1):
            raise ValueError(f"TTS correctness eval workflow arg {token!r} is invalid")
    return overrides


def _run_live_test(ctx: MediaContext, test_cls, targets: dict) -> dict:
    """Run ``test_cls`` against the live server and return its result data."""
    from .._test_common import TestConfig

    test = test_cls(
        TestConfig(
            {
                "timeout": 3600,
                "retry_attempts": 1,
                "retry_delay": 10,
                "break_on_failure": False,
            }
        ),
        targets=targets,
        ctx=ctx,
    )
    logger.info(
        "Running %s: base_url=%s targets=%s", test_cls.__name__, ctx.base_url, targets
    )
    return dict(test.run_tests().data)


def _run_tts_correctness_eval(ctx: MediaContext, task) -> dict:
    """Run ``TTSCorrectnessTest`` against the live server (lazy imports)."""
    from .tts_correctness_test import TTSCorrectnessTest

    targets = {
        **_task_targets(task),
        **_correctness_overrides(ctx),
        "outdir": str(Path(ctx.output_path) / CORRECTNESS_DIR),
    }
    return _run_live_test(ctx, TTSCorrectnessTest, targets)


def _run_tts_crosstalk_eval(ctx: MediaContext, task) -> dict:
    """Run ``TTSCrossTalkTest`` against the live server (lazy imports)."""
    from ..tts_tests.tts_crosstalk_test import TTSCrossTalkTest

    targets = {
        **_task_targets(task),
        "outdir": str(Path(ctx.output_path) / CROSSTALK_DIR),
    }
    return _run_live_test(ctx, TTSCrossTalkTest, targets)


def _whisper_graded_block(ctx: MediaContext, task, name: str, run, metrics) -> Block:
    """Run a Whisper-graded task -> one Block.

    ``run(ctx, task)`` returns the test's result: the score is the % of
    responses that pass, and any failed response is a FAIL. ``metrics(result)``
    picks the task's own report fields.
    """
    missing = _missing_deps(TTS_WHISPER_DEPS)
    if missing:
        reason = f"{name} deps unavailable: {', '.join(missing)}"
        logger.error(reason)
        return _tts_eval_block(
            ctx,
            task,
            score=None,
            accuracy_check=ReportCheckTypes.NA,
            error=reason,
            metrics=metrics({}),
        )

    try:
        result = run(ctx, task)
    except Exception as e:
        reason = f"{name} failed to run: {type(e).__name__}: {e}"
        logger.exception(reason)
        return _tts_eval_block(
            ctx,
            task,
            score=None,
            accuracy_check=ReportCheckTypes.NA,
            error=reason,
            metrics=metrics({}),
        )

    score = result.get("pass_rate")
    if score is None:
        accuracy_check = ReportCheckTypes.NA
    else:
        accuracy_check = (
            ReportCheckTypes.PASS if result.get("success") else ReportCheckTypes.FAIL
        )
    logger.info("%s: pass_rate=%s -> check=%s", name, score, accuracy_check.name)
    return _tts_eval_block(
        ctx,
        task,
        score=round(score, 2) if score is not None else None,
        accuracy_check=accuracy_check,
        metrics={
            **metrics(result),
            "failed_responses": ", ".join(result.get("failed_responses") or []) or None,
            "results_file": result.get("results_file"),
        },
    )


def _run_correctness_task(ctx: MediaContext, task) -> Block:
    """Same-prompt correctness eval (task_name=tts_correctness) -> one Block."""
    return _whisper_graded_block(
        ctx,
        task,
        "TTS correctness eval",
        _run_tts_correctness_eval,
        lambda result: {
            "wer": result.get("mean_wer"),
            "max_wer": result.get("max_wer"),
            "concurrency": result.get("concurrency"),
            "load_requests": result.get("load_requests"),
            "load_failures": result.get("load_failures"),
            "reference_requests": result.get("reference_requests"),
            "reference_failures": result.get("reference_failures"),
        },
    )


def _run_crosstalk_task(ctx: MediaContext, task) -> Block:
    """Cross-talk eval (task_name=tts_crosstalk) -> one Block."""
    return _whisper_graded_block(
        ctx,
        task,
        "TTS cross-talk eval",
        _run_tts_crosstalk_eval,
        lambda result: {
            "leaks": result.get("leaks"),
            "control_requests": result.get("control_requests"),
            "control_failures": result.get("control_failures"),
            "round_requests": result.get("round_requests"),
            "round_failures": result.get("round_failures"),
        },
    )


_TASK_RUNNERS = {
    TASK_WER: _run_wer_task,
    TASK_SECS: _run_secs_task,
    TASK_NATURALNESS: _run_naturalness_task,
    TASK_CORRECTNESS: _run_correctness_task,
    TASK_CROSSTALK: _run_crosstalk_task,
}


def run_tts_eval(ctx: MediaContext) -> Block:
    """Run every eval task the model's EvalConfig registers."""
    logger.info(
        f"Running evals for model: {ctx.model_spec.model_name} on device: {ctx.device.name}"
    )
    require_health(ctx, HardwareRequirement.ANY_CHIP)

    tasks = _resolve_eval_tasks(ctx)
    if not tasks:
        reason = (
            f"No EvalConfig registered for {ctx.model_spec.model_name!r} "
            f"(hf_model_repo={ctx.model_spec.hf_model_repo!r}) in "
            "reference_config/evals/eval_config.py; cannot run the TTS quality eval."
        )
        logger.error(reason)
        return _tts_eval_block(
            ctx,
            _PLACEHOLDER_TASK,
            score=None,
            accuracy_check=ReportCheckTypes.NA,
            error=reason,
            metrics={"wer": None},
        )

    blocks: List[Block] = []
    for task in tasks:
        runner = _TASK_RUNNERS.get(task.task_name)
        if runner is None:
            reason = (
                f"Unknown TTS eval task {task.task_name!r}; "
                f"known: {sorted(_TASK_RUNNERS)}"
            )
            logger.error(reason)
            blocks.append(
                _tts_eval_block(
                    ctx,
                    task,
                    score=None,
                    accuracy_check=ReportCheckTypes.NA,
                    error=reason,
                )
            )
            continue
        blocks.append(runner(ctx, task))

    if len(blocks) > 1:
        accept_blocks(blocks[:-1], envelope=sweep_envelope(ctx))
    return blocks[-1]


__all__ = ["run_tts_eval"]
