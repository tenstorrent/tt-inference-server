# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC


from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import aiohttp

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from report_module.schema import Block

from workflow_module import accept_blocks
from workflow_module.context_helpers import (
    get_num_calls,
    is_preprocessing_enabled_for_whisper,
    is_streaming_enabled_for_whisper,
)

from .._test_common import ReportCheckTypes, block_id, sweep_envelope
from ..context import HardwareRequirement, MediaContext, count_tokens, require_health
from ..test_status import AudioTestStatus

logger = logging.getLogger(__name__)


def _audio_ttft(status_list: list[AudioTestStatus]) -> float:
    valid = [s.ttft for s in status_list if s.ttft is not None]
    return sum(valid) / len(valid) if valid else 0


def _audio_rtr(status_list: list[AudioTestStatus]) -> float:
    valid = [s.rtr for s in status_list if s.rtr is not None]
    return sum(valid) / len(valid) if valid else 0


def _audio_tsu(status_list: list[AudioTestStatus]) -> float:
    valid = [s.tsu for s in status_list if s.tsu is not None]
    return sum(valid) / len(valid) if valid else 0


async def _transcribe_audio_streaming_off(
    ctx: MediaContext, is_preprocessing_enabled: bool
) -> tuple[bool, float, Optional[float], Optional[float], Optional[float]]:
    logger.info("Transcribing audio without streaming")
    with open(Path(ctx.test_payloads_path) / "image_client_audio_payload", "r") as f:
        audio_file = json.load(f)

    headers = {
        "accept": "application/json",
        "Authorization": "Bearer your-secret-key",
        "Content-Type": "application/json",
    }
    payload = {
        "file": audio_file["file"],
        "stream": False,
        "is_preprocessing_enabled": is_preprocessing_enabled,
    }

    start_time = time.time()
    status_ok = False
    response_data = None
    async with aiohttp.ClientSession() as session:
        async with session.post(
            f"{ctx.base_url}/v1/audio/transcriptions",
            json=payload,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=90),
        ) as response:
            status_ok = response.status == 200
            if status_ok:
                response_data = await response.json()
    elapsed = time.time() - start_time
    ttft = elapsed
    tsu = None

    rtr = None
    if status_ok and response_data is not None:
        try:
            audio_duration = response_data.get("duration")
            if audio_duration is not None:
                rtr = audio_duration / elapsed
                logger.info(
                    f"Calculated RTR: {rtr:.2f} (audio_duration={audio_duration}s, "
                    f"processing_time={elapsed:.2f}s)"
                )
            else:
                logger.warning("Duration not found in response data")
        except Exception as e:
            logger.error(f"Failed to calculate RTR: {e}")

    return status_ok, elapsed, ttft, tsu, rtr


async def _transcribe_audio_streaming_on(
    ctx: MediaContext, is_preprocessing_enabled: bool
) -> tuple[bool, float, Optional[float], Optional[float], Optional[float]]:
    """Streaming transcription. Measures TTFT excluding speaker markers."""
    logger.info("Transcribing audio with streaming enabled")

    with open(
        Path(ctx.test_payloads_path) / "image_client_audio_streaming_payload", "r"
    ) as f:
        audio_file = json.load(f)

    hf_model_repo = ctx.model_spec.hf_model_repo
    headers = {
        "accept": "application/json",
        "Authorization": "Bearer your-secret-key",
        "Content-Type": "application/json",
    }
    payload = {
        "file": audio_file["file"],
        "stream": True,
        "is_preprocessing_enabled": is_preprocessing_enabled,
    }

    url = f"{ctx.base_url}/v1/audio/transcriptions"
    start_time = time.monotonic()
    ttft: Optional[float] = None
    total_text = ""
    total_tokens = 0
    chunk_texts: list[str] = []
    audio_duration: Optional[float] = None

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=90),
            ) as response:
                if response.status != 200:
                    return False, 0.0, None, None, None

                async for line in response.content:
                    if not line.strip():
                        continue
                    try:
                        line_str = line.decode("utf-8").strip()
                        if not line_str:
                            continue
                        result = json.loads(line_str)
                        logger.info(f"Received chunk: {result}")
                    except (UnicodeDecodeError, json.JSONDecodeError) as e:
                        logger.error(f"Failed to parse chunk: {e}")
                        continue

                    text = result.get("text", "")
                    chunk_id = result.get("chunk_id", "final")

                    if "duration" in result:
                        audio_duration = result.get("duration")
                        logger.info(f"Found audio duration in chunk: {audio_duration}s")

                    chunk_tokens = count_tokens(hf_model_repo, text)

                    if text.strip():
                        total_text += text + " "
                        chunk_texts.append(text)
                        total_tokens += chunk_tokens

                    is_speaker_marker = text.strip().startswith(
                        "[SPEAKER_"
                    ) and text.strip().endswith("]")
                    now = time.monotonic()
                    if ttft is None and chunk_tokens > 0 and not is_speaker_marker:
                        ttft = now - start_time
                        logger.info(
                            f"🎯 TTFT set at {ttft:.2f}s for first meaningful content: {text!r}"
                        )

                    elapsed = now - start_time
                    tokens_per_sec = total_tokens / elapsed if elapsed > 0 else 0
                    logger.info(
                        f"[{elapsed:.2f}s] chunk={chunk_id} chunk_tokens={chunk_tokens} "
                        f"total_tokens={total_tokens} tps={tokens_per_sec:.2f} "
                        f"t/s/u={tokens_per_sec:.2f} text={text!r}"
                    )

        end_time = time.monotonic()
        total_duration = end_time - start_time
        content_streaming_time = total_duration - (ttft if ttft is not None else 0)
        final_tokens = total_tokens
        final_tps = (
            final_tokens / content_streaming_time if content_streaming_time > 0 else 0
        )
        final_tokens_per_user_per_sec = final_tps

        rtr = None
        if audio_duration is not None:
            rtr = audio_duration / total_duration
            logger.info(
                f"Calculated RTR: {rtr:.2f} (audio_duration={audio_duration}s, "
                f"processing_time={total_duration:.2f}s)"
            )
        else:
            logger.warning("Audio duration not found in streaming response")

        final_ttft = ttft if ttft is not None else 0.0
        rtr_display = f"{rtr:.2f}" if rtr is not None else "N/A"
        logger.info(
            f"\n✅ Done in {total_duration:.2f}s | TTFT={final_ttft:.2f}s | "
            f"Total tokens={final_tokens} | TPS={final_tps:.2f} | "
            f"T/S/U={final_tokens_per_user_per_sec:.2f} | RTR={rtr_display}"
        )

        return True, total_duration, final_ttft, final_tokens_per_user_per_sec, rtr

    except Exception as e:
        logger.error(f"Streaming transcription failed: {e}")
        return False, 0.0, None, None, None


async def _transcribe_audio(
    ctx: MediaContext,
) -> tuple[bool, float, Optional[float], Optional[float], Optional[float]]:
    logger.info("🔈 Calling whisper")
    is_preprocessing_enabled = is_preprocessing_enabled_for_whisper(ctx)
    logger.info(f"Preprocessing enabled: {is_preprocessing_enabled}")

    if is_streaming_enabled_for_whisper(ctx):
        return await _transcribe_audio_streaming_on(ctx, is_preprocessing_enabled)

    return await _transcribe_audio_streaming_off(ctx, is_preprocessing_enabled)


def _run_audio_transcription_benchmark(
    ctx: MediaContext, num_calls: int
) -> list[AudioTestStatus]:
    logger.info(f"Running audio transcription benchmark with {num_calls} calls.")
    status_list: list[AudioTestStatus] = []
    for i in range(num_calls):
        logger.info(f"Transcribing audio {i + 1}/{num_calls}...")
        status, elapsed, ttft, tsu, rtr = asyncio.run(_transcribe_audio(ctx))
        logger.info(f"Transcribed audio in {elapsed:.2f} seconds.")
        status_list.append(
            AudioTestStatus(status=status, elapsed=elapsed, ttft=ttft, tsu=tsu, rtr=rtr)
        )
    return status_list


def _is_whisper(ctx: MediaContext) -> bool:
    impl = getattr(ctx.model_spec, "impl", None)
    return getattr(impl, "impl_name", None) == "whisper"


def _wer_from_task_block(task_block: dict) -> Optional[float]:
    if not isinstance(task_block, dict):
        return None
    for key in ("wer,none", "wer"):
        val = task_block.get(key)
        if isinstance(val, (int, float)):
            return float(val)
    for key, val in task_block.items():
        if (
            isinstance(key, str)
            and key.lower().startswith("wer")
            and isinstance(val, (int, float))
        ):
            return float(val)
    return None


def _extract_wer(results: dict, task_name: str) -> Optional[float]:
    metrics = results.get("metrics") or {}
    for key in (f"{task_name}_wer", "wer"):
        val = metrics.get(key)
        if isinstance(val, (int, float)):
            return float(val)

    detailed = results.get("detailed_results") or {}
    wer = _wer_from_task_block(detailed.get(task_name) or {})
    if wer is not None:
        return wer
    for tname, block in detailed.items():
        if isinstance(tname, str) and task_name in tname:
            wer = _wer_from_task_block(block)
            if wer is not None:
                return wer
    for block in detailed.values():
        wer = _wer_from_task_block(block)
        if wer is not None:
            return wer

    raw = results.get("evaluation_results") or {}
    json_files = raw.get("json_results") or {}
    for data in json_files.values():
        nested = (data or {}).get("results") or {}
        wer = _wer_from_task_block(nested.get(task_name) or {})
        if wer is not None:
            return wer
        for tname, block in nested.items():
            if isinstance(tname, str) and task_name in tname:
                wer = _wer_from_task_block(block)
                if wer is not None:
                    return wer
        for block in nested.values():
            wer = _wer_from_task_block(block)
            if wer is not None:
                return wer
    return None


def _audio_eval_fail_block(ctx: MediaContext, task, error: str) -> Block:
    return Block(
        kind="evals",
        task_type="audio",
        title="Audio Eval",
        id=block_id(ctx) or None,
        targets={
            "task_name": task.task_name,
            "tolerance": task.score.tolerance,
            "published_score": task.score.published_score,
            "published_score_ref": task.score.published_score_ref,
        },
        data={
            "task_name": task.task_name,
            "tolerance": task.score.tolerance,
            "published_score": task.score.published_score,
            "score": None,
            "published_score_ref": task.score.published_score_ref,
            "accuracy_check": ReportCheckTypes.FAIL,
            "wer": None,
            "error": error,
        },
    )


def _run_whisper_lmms_eval(ctx: MediaContext) -> Block:
    """Run the real lmms-eval librispeech_test_other WER eval via WhisperEvalTest."""
    from .._test_common import TestConfig
    from .whisper_eval_test import WhisperEvalTest

    task = ctx.all_params.tasks[0]
    timeout_s = 3600  # full serial LibriSpeech run on n150 (concurrency=1) is ~45 min

    test = WhisperEvalTest(
        config=TestConfig.create_default(timeout=timeout_s),
        targets={},
    )
    test.hf_model_repo = ctx.model_spec.hf_model_repo
    test.base_url = ctx.base_url
    test.task_name = task.task_name
    test.test_limit = None
    test.debug_mode = False
    test.mock_mode = False

    if not test.lmms_eval_exec:
        logger.error(
            "lmms-eval executable not found; the EVALS_AUDIO venv is not provisioned. "
            "Cannot run audio eval for %s.",
            ctx.model_spec.model_name,
        )
        return _audio_eval_fail_block(
            ctx,
            task,
            "lmms-eval executable not found (EVALS_AUDIO venv not provisioned)",
        )

    logger.info(
        "Invoking WhisperEvalTest (lmms-eval): task=%s base_url=%s hf_model_repo=%s",
        test.task_name,
        test.base_url,
        test.hf_model_repo,
    )

    results = asyncio.run(test._run_specific_test_async())

    wer = _extract_wer(results, task.task_name)

    if wer is None:
        logger.error(
            "Could not parse WER from lmms-eval results; emitting FAIL block. "
            "results keys=%s",
            list(results.keys()),
        )
        return _audio_eval_fail_block(ctx, task, "WER not found in lmms-eval results")
    return _wer_block(ctx, task, wer)


# EVALS_META-style keys that are not options for openai_asr_wer.py.
_NON_OPTION_MODEL_KWARGS = frozenset({"add_bos_token", "opt_in"})
# eval_class of tasks scored through the server's /v1/audio/transcriptions
# (openai_asr_wer.py); any ASR server that speaks the OpenAI API can use them.
OPENAI_TRANSCRIPTIONS = "openai_transcriptions"
# eval_class of tau2-bench voice calls whose agent hears through the server's
# /v1/audio/transcriptions (tau2_voice/); scored by tau2's pass rate.
TAU2_VOICE = "tau2_voice"


# A task whose model_kwargs name an "opt_in" group runs only when --workflow-args
# lists that group, e.g. eval_opt_in=talk2agent (comma-separate several).
_OPT_IN_ARG = "eval_opt_in"


def _opted_in_groups(ctx: MediaContext) -> set:
    import shlex

    rc = getattr(ctx, "runtime_config", None)
    groups = set()
    for token in shlex.split(getattr(rc, "workflow_args", None) or ""):
        key, _, value = token.partition("=")
        if key == _OPT_IN_ARG:
            groups.update(g for g in value.split(",") if g)
    return groups


def _server_eval_tasks(ctx: MediaContext) -> list:
    """The run's tasks scored through the server's OpenAI API, opt-in ones if asked."""
    tasks = getattr(ctx.all_params, "tasks", None) or []
    opted_in = _opted_in_groups(ctx)
    selected = []
    for task in tasks:
        if getattr(task, "eval_class", None) not in _TASK_RUNNERS:
            continue
        group = (getattr(task, "model_kwargs", None) or {}).get("opt_in")
        if group and group not in opted_in:
            logger.info(
                "Skipping %s: opt-in only (--workflow-args %s=%s)",
                task.task_name,
                _OPT_IN_ARG,
                group,
            )
            continue
        selected.append(task)
    return selected


def _sample_limit(ctx: MediaContext, task) -> Optional[float]:
    """The task's sample limit for the run's --limit-samples-mode; None runs all."""
    from workflow_module.engine_types import EvalLimitMode

    rc = getattr(ctx, "runtime_config", None)
    mode = EvalLimitMode.from_string(getattr(rc, "limit_samples_mode", None))
    return (task.limit_samples_map or {}).get(mode) if mode else None


def _run_openai_wer_eval(ctx: MediaContext, task) -> Block:
    """One task's error rate through the server's OpenAI transcriptions endpoint."""
    import os
    import subprocess

    from workflow_module.engine_types import WorkflowVenvType
    from workflow_module.venv_provisioner import get_venv_provisioner

    from .tts_client import auth_headers

    concurrency = (
        task.max_concurrent or ctx.model_spec.device_model_spec.max_concurrency
    )
    out = Path(ctx.output_path) / "asr_evals" / f"{task.task_name}.json"
    # lmms-eval, whose LibriSpeech scoring this uses, is only in the EVALS_AUDIO venv.
    command = [
        get_venv_provisioner().venv_python(WorkflowVenvType.EVALS_AUDIO),
        str(Path(__file__).with_name("openai_asr_wer.py")),
        "--base-url", ctx.base_url,
        "--model", ctx.model_spec.hf_model_repo,
        "--task", task.task_name,
        "--concurrency", str(concurrency),
        "--out", str(out),
    ]  # fmt: skip
    limit = _sample_limit(ctx, task)
    if limit is not None:
        command += ["--limit", str(limit)]
    options = {
        k: v
        for k, v in (getattr(task, "model_kwargs", None) or {}).items()
        if k not in _NON_OPTION_MODEL_KWARGS
    }
    if options:
        command += ["--options", json.dumps(options)]
    token = auth_headers()["Authorization"].removeprefix("Bearer ")
    try:
        subprocess.run(command, env={**os.environ, "ASR_API_KEY": token}, check=True)
        summary = json.loads(out.read_text())
        metric = summary["metric"]
        error_rate = float(summary[metric])
    except Exception as e:
        logger.exception("%s through /v1/audio/transcriptions failed", task.task_name)
        return _audio_eval_fail_block(ctx, task, str(e))
    # Per-language rows and other details stay in the results file.
    extra = {
        "metric": metric,
        "samples": summary.get("samples"),
        "results_file": str(out),
    }
    for key in (
        "entity_accuracy",
        "retention",
        "retention_upper",
        "retention_error",
        "judge_model",
    ):
        if summary.get(key) is not None:
            extra[key] = summary[key]
    return _wer_block(ctx, task, error_rate, extra)


# The tau2 voice evals' TTS server (both voices) and the key of the LLM server
# the agent, caller and judges run on (console.tenstorrent.com by default).
TAU2_TTS_URL_ENV = "TAU2_TTS_BASE_URL"
TAU2_TTS_MODEL_ENV = "TAU2_TTS_MODEL"
TAU2_TTS_KEY_ENV = "TAU2_TTS_API_KEY"
DEFAULT_TAU2_TTS_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
TAU2_LLM_KEY_ENV = "TT_CONSOLE_API_KEY"
TAU2_RUNNER = Path(__file__).with_name("tau2_voice") / "run_tau2_voice.py"
# model_kwargs of a tau2_voice task passed on as runner options.
_TAU2_OPTIONS = (
    "benchmark",
    "domain",
    "task_split_name",
    "elicitation_strategy",
    "num_trials",
    "agent_llm",
    "caller_llm",
    "judge_llm",
)


def _tau2_runner_args(ctx: MediaContext, task, options: dict) -> list:
    """Runner options of a tau2_voice task; a sample run when limited.

    A released benchmark (voice-v1) refuses partial runs, so its sample is a
    custom run of ``sample_domain`` (``sample_split``) instead.
    """
    options = dict(options)
    limit = _sample_limit(ctx, task)
    if limit is not None:
        if options.get("benchmark", "none") != "none":
            options["benchmark"] = "none"
            options["domain"] = options.get("sample_domain")
            options["task_split_name"] = options.get("sample_split")
        options["sample_fraction"] = limit
    args = []
    for key in (*_TAU2_OPTIONS, "sample_fraction"):
        if options.get(key) is not None:
            args += [f"--{key.replace('_', '-')}", str(options[key])]
    return args


def _run_tau2(command: list, env: dict, out: Path) -> dict:
    import subprocess

    subprocess.run(command, env=env, check=True)
    return json.loads(out.read_text())


def _run_tau2_voice_eval(ctx: MediaContext, task) -> Block:
    """tau2-bench calls whose agent hears the caller through this ASR server.

    The score is the voice pass rate. With model_kwargs text_baseline, the same
    tasks also run in text with the same agent and caller: text_score, what
    the agent scores when nothing is lost to speech.
    """
    import os

    from workflow_module.engine_types import WorkflowVenvType
    from workflow_module.venv_provisioner import get_venv_provisioner
    from workflows.workflow_venvs import TAU2_BENCH_DIR_NAME, TAU2_VOICES_DIR_NAME

    from .tts_client import auth_headers

    tts_url = os.environ.get(TAU2_TTS_URL_ENV)
    if not tts_url:
        return _audio_eval_fail_block(
            ctx, task, f"{TAU2_TTS_URL_ENV} must name the TTS server's /v1 URL"
        )
    if not os.environ.get(TAU2_LLM_KEY_ENV):
        return _audio_eval_fail_block(
            ctx, task, f"{TAU2_LLM_KEY_ENV} must hold the LLM server's key"
        )
    provisioner = get_venv_provisioner()
    venv_type = WorkflowVenvType.EVALS_TAU2_VOICE
    try:
        if not provisioner.provision(venv_type, ctx.model_spec):
            raise RuntimeError(f"Failed to provision the {venv_type.name} venv")
    except Exception as e:
        logger.exception("%s: venv setup failed", task.task_name)
        return _audio_eval_fail_block(ctx, task, str(e))
    venv = Path(provisioner.venv_path(venv_type))
    options = getattr(task, "model_kwargs", None) or {}
    out_dir = Path(ctx.output_path) / "tau2" / task.task_name
    command = [
        provisioner.venv_python(venv_type),
        str(TAU2_RUNNER),
        "--asr-base-url", f"{ctx.base_url}/v1",
        "--asr-model", ctx.model_spec.hf_model_repo,
        "--tts-base-url", tts_url,
        "--tts-model", os.environ.get(TAU2_TTS_MODEL_ENV) or DEFAULT_TAU2_TTS_MODEL,
        "--voices-dir", str(venv / TAU2_VOICES_DIR_NAME),
        "--tau2-data-dir", str(venv / TAU2_BENCH_DIR_NAME / "data"),
        "--max-concurrency", str(task.max_concurrent),
        "--seed", str(task.seed),
        *_tau2_runner_args(ctx, task, options),
    ]  # fmt: skip
    token = auth_headers()["Authorization"].removeprefix("Bearer ")
    env = {
        **os.environ,
        "TT_ASR_API_KEY": token,
        "TT_TTS_API_KEY": os.environ.get(TAU2_TTS_KEY_ENV) or token,
    }

    def run(mode: str) -> dict:
        save, out = out_dir / mode, out_dir / f"{mode}_summary.json"
        return _run_tau2(
            [*command, "--mode", mode, "--save-dir", str(save), "--out", str(out)],
            env,
            out,
        )

    try:
        voice = run("voice")
        if voice.get("pass_rate") is None:
            raise RuntimeError("tau2 ran no simulations")
    except Exception as e:
        logger.exception("%s: tau2 voice run failed", task.task_name)
        return _audio_eval_fail_block(ctx, task, str(e))
    settings = voice.get("settings") or {}
    extra = {
        "metric": "pass_rate",
        "mean_reward": voice.get("mean_reward"),
        "tasks": voice.get("tasks"),
        "simulations": voice.get("simulations"),
        "unscored": voice.get("unscored"),
        "termination_reasons": voice.get("termination_reasons"),
        "agent_llm": settings.get("agent_llm_model"),
        "caller_llm": settings.get("caller_llm"),
        "judge_llm": settings.get("judge_llm"),
        "tts_model": settings.get("tts_model"),
        "results_file": str(out_dir / "voice_summary.json"),
    }
    if options.get("text_baseline"):
        try:
            text = run("text")
            extra["text_score"] = text.get("pass_rate")
        except Exception as e:
            logger.exception("%s: tau2 text baseline failed", task.task_name)
            extra["text_error"] = str(e)
    return _score_block(ctx, task, float(voice["pass_rate"]), extra)


def _wer_block(
    ctx: MediaContext, task, wer: float, extra: Optional[dict] = None
) -> Block:
    """Score 100 - WER (or CER), checked against the task's reference."""
    return _score_block(ctx, task, 100.0 - wer, {"wer": wer, **(extra or {})})


def _score_block(
    ctx: MediaContext, task, score: float, extra: Optional[dict] = None
) -> Block:
    published = task.score.published_score
    reference = getattr(task.score, "gpu_reference_score", None) or published
    tolerance = task.score.tolerance if task.score.tolerance is not None else 0.05
    if reference:
        ratio = score / reference
        accuracy_check = (
            ReportCheckTypes.PASS
            if ratio >= (1.0 - tolerance)
            else ReportCheckTypes.FAIL
        )
    else:
        accuracy_check = ReportCheckTypes.NA

    logger.info(
        "Audio eval %s score=%.4f published=%s tolerance=%s check=%s",
        task.task_name,
        score,
        published,
        tolerance,
        accuracy_check,
    )

    return Block(
        kind="evals",
        task_type="audio",
        title="Audio Eval",
        id=block_id(ctx) or None,
        targets={
            "task_name": task.task_name,
            "tolerance": tolerance,
            "published_score": published,
            "published_score_ref": task.score.published_score_ref,
        },
        data={
            "task_name": task.task_name,
            "tolerance": tolerance,
            "published_score": published,
            "score": score,
            "published_score_ref": task.score.published_score_ref,
            "accuracy_check": accuracy_check,
            **(extra or {}),
        },
    )


def run_audio_eval(ctx: MediaContext) -> Block:
    """Run evaluations for an audio model (Whisper, etc.)."""
    logger.info(
        f"Running evals for model: {ctx.model_spec.model_name} on device: {ctx.device.name}"
    )
    require_health(ctx, HardwareRequirement.ANY_CHIP)

    if _is_whisper(ctx):
        return _run_whisper_lmms_eval(ctx)
    server_tasks = _server_eval_tasks(ctx)
    if server_tasks:
        blocks = [_TASK_RUNNERS[task.eval_class](ctx, task) for task in server_tasks]
        if len(blocks) > 1:
            accept_blocks(blocks[:-1], envelope=sweep_envelope(ctx))
        return blocks[-1]

    try:
        num_calls = get_num_calls(ctx)
        status_list = _run_audio_transcription_benchmark(ctx, num_calls)
    except Exception as e:
        logger.error(f"Eval execution encountered an error: {e}")
        raise

    logger.info("Generating eval report...")
    ttft_value = _audio_ttft(status_list)
    rtr_value = _audio_rtr(status_list)
    tsu_value = _audio_tsu(status_list)
    logger.info(f"Extracted TTFT value: {ttft_value}")
    logger.info(f"Extracted RTR value: {rtr_value}")
    logger.info(f"Extracted T/S/U value: {tsu_value}")

    task = ctx.all_params.tasks[0]
    return Block(
        kind="evals",
        task_type="audio",
        title="Audio Eval",
        id=block_id(ctx) or None,
        targets={
            "task_name": task.task_name,
            "tolerance": task.score.tolerance,
            "published_score": task.score.published_score,
            "published_score_ref": task.score.published_score_ref,
        },
        data={
            "task_name": task.task_name,
            "tolerance": task.score.tolerance,
            "published_score": task.score.published_score,
            "score": ttft_value,
            "published_score_ref": task.score.published_score_ref,
            # Non-whisper audio models have no accuracy evaluation implemented,
            # so accuracy is Not Applicable (non-blocking)
            "accuracy_check": ReportCheckTypes.NA,
            "t/s/u": tsu_value,
            "rtr": rtr_value,
        },
    )


# Runners of the tasks scored through the server's OpenAI API, by eval_class.
_TASK_RUNNERS = {
    OPENAI_TRANSCRIPTIONS: _run_openai_wer_eval,
    TAU2_VOICE: _run_tau2_voice_eval,
}

__all__ = ["run_audio_eval"]
