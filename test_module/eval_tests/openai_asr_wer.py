# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""ASR accuracy for any server with OpenAI ``/v1/audio/transcriptions``.

lmms-eval's audio models either post tt-media-server's JSON payload (whisper_tt) or
run vLLM in-process (whisper_vllm), so neither reaches a served vLLM model. This
sends a dataset's audio to the server and scores the replies. Each dataset is an
entry in ``DATASETS``; LibriSpeech uses lmms-eval's own split and task functions,
so its WER is the one lmms-eval reports.

Runs in the EVALS_AUDIO venv. Writes a JSON summary to ``--out``.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
from pathlib import Path
from typing import Callable, Optional, Sequence

import aiohttp

logger = logging.getLogger(__name__)

TRANSCRIPTIONS = "/v1/audio/transcriptions"
REQUEST_TIMEOUT_S = 600
# Bearer token for the ASR server; unset sends no Authorization header.
API_KEY_ENV = "ASR_API_KEY"


def _wav_bytes(audio: dict) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(
        buf, audio["array"], audio["sampling_rate"], format="WAV", subtype="PCM_16"
    )
    return buf.getvalue()


async def _transcribe(
    session,
    url: str,
    model: str,
    wav: bytes,
    language: Optional[str] = None,
    prompt: Optional[str] = None,
    headers: Optional[dict] = None,
) -> str:
    form = aiohttp.FormData()
    form.add_field("file", wav, filename="audio.wav", content_type="audio/wav")
    form.add_field("model", model)
    form.add_field("temperature", "0")
    if language:
        form.add_field("language", language)
    if prompt:
        form.add_field("prompt", prompt)
    async with session.post(
        url,
        data=form,
        headers=headers or {},
        timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_S),
    ) as response:
        if response.status != 200:
            raise RuntimeError(
                f"transcription failed: {response.status} {await response.text()}"
            )
        return (await response.json())["text"]


async def transcribe_all(
    base_url: str,
    model: str,
    wavs: Sequence[bytes],
    concurrency: int,
    *,
    languages: Optional[Sequence[Optional[str]]] = None,
    prompts: Optional[Sequence[Optional[str]]] = None,
    headers: Optional[dict] = None,
) -> list[str]:
    """Transcribe ``wavs`` in order; ``languages``/``prompts`` are per clip."""
    url = base_url + TRANSCRIPTIONS
    languages = languages or [None] * len(wavs)
    prompts = prompts or [None] * len(wavs)
    limit = asyncio.Semaphore(concurrency)
    done = 0

    async with aiohttp.ClientSession() as session:

        async def one(i: int) -> str:
            nonlocal done
            async with limit:
                text = await _transcribe(
                    session, url, model, wavs[i], languages[i], prompts[i], headers
                )
            done += 1
            if done % 100 == 0 or done == len(wavs):
                logger.info(f"Transcribed {done}/{len(wavs)}")
            return text

        return await asyncio.gather(*(one(i) for i in range(len(wavs))))


def resolve_limit(limit: Optional[float], total: int) -> int:
    """A sample limit as a count: below 1 it is a fraction of ``total``."""
    if limit is None:
        return total
    if 0 < limit < 1:
        return max(1, round(total * limit))
    return min(int(limit), total)


def _auth_headers() -> dict:
    token = os.getenv(API_KEY_ENV)
    return {"Authorization": f"Bearer {token}"} if token else {}


def librispeech(
    base_url: str,
    model: str,
    task_name: str,
    concurrency: int,
    limit: Optional[float] = None,
) -> dict:
    """WER in percent on lmms-eval's ``task_name`` split, e.g. librispeech_test_other."""
    from datasets import load_dataset
    from lmms_eval.tasks.librispeech.utils import (
        librispeech_process_result,
        librispeech_wer as aggregate_wer,
    )

    docs = load_dataset("lmms-lab/librispeech", task_name, split=task_name, token=True)
    docs = docs.select(range(resolve_limit(limit, len(docs))))
    logger.info(f"{task_name}: {len(docs)} utterances, concurrency {concurrency}")
    wavs = [_wav_bytes(doc["audio"]) for doc in docs]
    preds = asyncio.run(
        transcribe_all(base_url, model, wavs, concurrency, headers=_auth_headers())
    )
    results = [
        librispeech_process_result(doc, [pred])["wer"] for doc, pred in zip(docs, preds)
    ]
    # lmms-eval's aggregation takes its task args second; the LibriSpeech one reads none.
    wer = float(aggregate_wer(results, None))
    return {
        "metric": "wer",
        "wer": wer,
        "samples": len(docs),
        "predictions": [
            {"reference": doc["gt"], "hypothesis": pred}
            for doc, pred in zip(docs, preds)
        ],
    }


# Task-name prefix -> runner(base_url, model, task_name, concurrency, limit) -> summary.
# A summary has "metric" (the error rate it reports, in percent), that metric's value,
# "samples", and "predictions" (written next to the summary, not inside it).
DATASETS: dict[str, Callable[..., dict]] = {
    "librispeech_": librispeech,
}


def runner_for(task_name: str) -> Callable[..., dict]:
    for prefix, runner in DATASETS.items():
        if task_name.startswith(prefix):
            return runner
    raise ValueError(f"no ASR dataset for task {task_name!r}; known: {list(DATASETS)}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--limit", type=float)
    parser.add_argument("--out", required=True, type=Path)
    opts = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    summary = runner_for(opts.task)(
        opts.base_url, opts.model, opts.task, opts.concurrency, opts.limit
    )
    predictions = summary.pop("predictions", [])
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    with open(opts.out.with_suffix(".predictions.jsonl"), "w") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    opts.out.write_text(json.dumps({"task": opts.task, **summary}, indent=2))
    print(f"{summary['metric'].upper()} {summary[summary['metric']]}")


if __name__ == "__main__":
    main()
