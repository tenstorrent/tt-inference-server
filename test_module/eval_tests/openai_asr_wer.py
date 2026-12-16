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
    import aiohttp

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
    import aiohttp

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
    options: Optional[dict] = None,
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


# FLEURS (CC-BY-4.0) test split, from the dataset's parquet conversion at a pinned
# commit (google/fleurs itself is a loading script).
FLEURS_DATASET = "google/fleurs"
FLEURS_REVISION = "d5f215a493cfee7cb1c6cf53fca907904cd02f61"
# The 12 languages of Qwen3-ASR's "Fleurs" row (model card, Multilingual ASR).
FLEURS_12 = (
    "en_us", "cmn_hans_cn", "yue_hant_hk", "ar_eg", "de_de", "es_419",
    "fr_fr", "it_it", "ja_jp", "ko_kr", "pt_br", "ru_ru",
)  # fmt: skip
FLEURS_TASKS = {
    "fleurs_en": ("en_us",),
    "fleurs_zh": ("cmn_hans_cn",),
    "fleurs_multi12": FLEURS_12,
}
# Scored by characters, not words: Qwen3-ASR reports CER for Mandarin, Cantonese
# and Korean, and Japanese has no spaces between words.
FLEURS_CER = frozenset({"cmn_hans_cn", "yue_hant_hk", "ja_jp", "ko_kr"})
# The OpenAI ``language`` code sent when options["send_language"] is set.
_ISO_639_1 = {"cmn": "zh"}


def fleurs_language(config: str) -> str:
    code = config.split("_")[0]
    return _ISO_639_1.get(code, code)


def _strip_punctuation(text: str) -> str:
    import unicodedata

    return "".join(
        " " if unicodedata.category(c).startswith("P") else c for c in text
    ).lower()


def fleurs_normalizer(config: str) -> Callable[[str], str]:
    """lmms-eval's FLEURS normalization for ``config``, then punctuation removal."""
    from lmms_eval.tasks.librispeech.cn_tn import TextNorm
    from lmms_eval.tasks.librispeech.whisper_normalizer.basic import (
        BasicTextNormalizer,
    )
    from lmms_eval.tasks.librispeech.whisper_normalizer.english import (
        EnglishTextNormalizer,
    )

    if config == "en_us":
        base = EnglishTextNormalizer()
    elif config == "cmn_hans_cn":
        base = TextNorm(
            to_banjiao=False, to_upper=False, to_lower=False, remove_fillers=False,
            remove_erhua=False, check_chars=False, remove_space=False, cc_mode="",
        )  # fmt: skip
    elif config == "yue_hant_hk":
        import zhconv

        basic = BasicTextNormalizer()

        def base(text: str) -> str:
            return basic(zhconv.convert(text, "zh-cn"))
    else:
        base = BasicTextNormalizer()
    return lambda text: _strip_punctuation(base(text))


def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def error_rate(
    refs: Sequence[str], hyps: Sequence[str], by_char: bool, normalize=str.lower
) -> float:
    """Corpus error rate in percent: total edits over total reference units."""
    edits = units = 0
    for ref, hyp in zip(refs, hyps):
        ref, hyp = normalize(ref), normalize(hyp)
        if by_char:
            ref_units, hyp_units = (
                list("".join(ref.split())),
                list("".join(hyp.split())),
            )
        else:
            ref_units, hyp_units = ref.split(), hyp.split()
        edits += edit_distance(ref_units, hyp_units)
        units += len(ref_units)
    return 100.0 * edits / units if units else 0.0


def load_fleurs(config: str, limit: Optional[float]) -> tuple[list[bytes], list[str]]:
    """The first ``limit`` test clips of ``config``: original WAV bytes and texts."""
    from datasets import Audio, load_dataset

    docs = load_dataset(
        "parquet",
        data_files=f"hf://datasets/{FLEURS_DATASET}@{FLEURS_REVISION}/{config}/test/*.parquet",
        split="train",
    ).cast_column("audio", Audio(decode=False))
    docs = docs.select(range(resolve_limit(limit, len(docs))))
    return [doc["audio"]["bytes"] for doc in docs], list(docs["transcription"])


def fleurs(
    base_url: str,
    model: str,
    task_name: str,
    concurrency: int,
    limit: Optional[float] = None,
    options: Optional[dict] = None,
) -> dict:
    """FLEURS test error rate in percent; several languages are macro-averaged.

    ``options["send_language"]`` sends each clip's language. Off by default:
    Qwen3-ASR's published numbers were measured without it.
    """
    configs = FLEURS_TASKS[task_name]
    send_language = bool((options or {}).get("send_language"))
    per_language, predictions, samples = {}, [], 0
    for config in configs:
        wavs, refs = load_fleurs(config, limit)
        logger.info(f"FLEURS {config}: {len(wavs)} utterances")
        language = fleurs_language(config) if send_language else None
        preds = asyncio.run(
            transcribe_all(
                base_url,
                model,
                wavs,
                concurrency,
                languages=[language] * len(wavs),
                headers=_auth_headers(),
            )
        )
        by_char = config in FLEURS_CER
        per_language[config] = {
            "metric": "cer" if by_char else "wer",
            "value": error_rate(refs, preds, by_char, fleurs_normalizer(config)),
            "samples": len(wavs),
        }
        samples += len(wavs)
        predictions += [
            {"language": config, "reference": ref, "hypothesis": pred}
            for ref, pred in zip(refs, preds)
        ]
    rates = [row["value"] for row in per_language.values()]
    metric = per_language[configs[0]]["metric"] if len(configs) == 1 else "wer"
    return {
        "metric": metric,
        metric: sum(rates) / len(rates),
        "samples": samples,
        "send_language": send_language,
        "per_language": per_language,
        "dataset": f"{FLEURS_DATASET}@{FLEURS_REVISION}",
        "predictions": predictions,
    }


# Spoken OSWorld: OSWorld desktop-agent instructions (xlang-ai/OSWorld, Apache-2.0)
# read by 5 people each (ElocinZhan/AudioPrompts, Apache-2.0), the recordings
# Talk2Agent (arXiv:2609.38867) uses. references.json holds the 343 tasks whose
# read text is in OSWorld's history, with the commit and file each comes from.
SPOKEN_OSWORLD_REFERENCES = (
    Path(__file__).resolve().parent / "spoken_osworld" / "references.json"
)
SPOKEN_OSWORLD_AUDIO = "ElocinZhan/AudioPrompts"
SPOKEN_OSWORLD_AUDIO_REVISION = "d3397563e56515351453b51e1f3440230001a0b7"
# Per-task bias lists (terms from each task's config and first screenshot) come
# from Talk2AgentBench, which has no license: the _bias task is opt-in.
T2A_DATASET = "tterumiimurett1/Talk2AgentBench"
T2A_REVISION = "a521bf8725f37cce415f3f20c790f471b4574fc4"
T2A_BIAS_LIST = "osworld/bias_lists/OSWorld_biasing_list.json"
# Each task's intentions, extracted once by intent_retention.py extract and
# reviewed; a run judges every transcript against them (flat retention).
SPOKEN_OSWORLD_INTENTIONS = SPOKEN_OSWORLD_REFERENCES.with_name("intentions.json")
SPOKEN_OSWORLD_TASKS = {
    "spoken_osworld": False,  # task -> whether each clip's bias list is sent
    "spoken_osworld_bias": True,
}
# Strings an agent must get exactly right: quoted text, URLs, paths and file names.
_ENTITY_PATTERNS = (
    r'"([^"]+)"',
    r"(?<![A-Za-z])'([^']+)'(?![A-Za-z])",
    r"(https?://\S+?)[.,;)]*(?=\s|$)",
    r"((?:~|\.{0,2})/[\w./~-]+)",
    r"\b([\w-]+\.(?:[a-z]{2,4}x?|json|yaml|xlsx|docx|pptx|jpeg|tar\.gz))\b",
)


def talk2agent_words(text: str) -> list[str]:
    """Talk2Agent's WER tokens: jiwer's ToLowerCase, RemovePunctuation (deletes
    Unicode P* characters), RemoveMultipleSpaces, Strip, then split on spaces."""
    import re
    import unicodedata

    text = "".join(
        c for c in text.lower() if not unicodedata.category(c).startswith("P")
    )
    text = re.sub(r"\s\s+", " ", text).strip()
    return [w for w in text.split(" ") if w]


def entities(instruction: str) -> list[str]:
    """The execution-critical strings of ``instruction``, deduplicated.

    Patterns run in order; text an earlier pattern took (a quoted path, a URL)
    is not matched again in part by a later one.
    """
    import re

    found, taken = [], []
    for pattern in _ENTITY_PATTERNS:
        for match in re.finditer(pattern, instruction):
            start, end = match.span(1)
            if any(start < t_end and t_start < end for t_start, t_end in taken):
                continue
            taken.append((start, end))
            value = match.group(1).strip().rstrip(".,;:")
            if value and value not in found:
                found.append(value)
    return found


def entity_hits(instruction: str, transcript: str) -> tuple[int, int]:
    """(entities found verbatim in ``transcript``, ignoring case; entities)."""
    wanted = entities(instruction)
    text = transcript.lower()
    return sum(e.lower() in text for e in wanted), len(wanted)


def spoken_osworld_recordings(limit: Optional[float]) -> list[dict]:
    """The first ``limit`` recordings, in task then take order: id, task id, instruction."""
    tasks = json.loads(SPOKEN_OSWORLD_REFERENCES.read_text())["tasks"]
    rows = [
        {"recording_id": rec, "task_id": task_id, "instruction": task["instruction"]}
        for task_id, task in tasks.items()
        for rec in task["recordings"]
    ]
    return rows[: resolve_limit(limit, len(rows))]


def load_spoken_osworld(limit: Optional[float], with_bias: bool) -> list[dict]:
    """Recordings with their WAV bytes and, ``with_bias``, their task's bias terms."""
    import soundfile as sf
    from huggingface_hub import hf_hub_download, snapshot_download

    rows = spoken_osworld_recordings(limit)
    bias = {}
    if with_bias:
        path = hf_hub_download(
            T2A_DATASET, T2A_BIAS_LIST, repo_type="dataset", revision=T2A_REVISION
        )
        with open(path) as f:
            bias = {t["task_id"]: t["biasing_list"] for t in json.load(f)["tasks"]}
    audio_dir = Path(
        snapshot_download(
            SPOKEN_OSWORLD_AUDIO,
            repo_type="dataset",
            revision=SPOKEN_OSWORLD_AUDIO_REVISION,
            allow_patterns=[f"All Recordings/{r['recording_id']}.mp3" for r in rows],
        )
    )
    for row in rows:
        # Sent as 16-bit WAV: not every server decodes MP3.
        samples, rate = sf.read(
            audio_dir / "All Recordings" / f"{row['recording_id']}.mp3"
        )
        row["wav"] = _wav_bytes({"array": samples, "sampling_rate": rate})
        row["bias"] = bias.get(row["task_id"], [])
    return rows


def spoken_osworld_intentions() -> dict[str, list[str]]:
    """Task id -> intentions, for tasks whose instruction is still the reference's."""
    if not SPOKEN_OSWORLD_INTENTIONS.exists():
        return {}
    references = json.loads(SPOKEN_OSWORLD_REFERENCES.read_text())["tasks"]
    extracted = json.loads(SPOKEN_OSWORLD_INTENTIONS.read_text())["tasks"]
    return {
        task_id: entry["intentions"]
        for task_id, entry in extracted.items()
        if task_id in references
        and entry["instruction"] == references[task_id]["instruction"]
    }


def _retention(predictions: list[dict], options: dict) -> dict:
    """Flat intention retention of ``predictions``; adds each one's labels.

    A judge that is not configured or fails leaves retention None with the
    reason, so the WER and entity numbers still report.
    """
    try:
        from . import intent_retention
    except ImportError:  # run as a script from this directory
        import intent_retention

    intentions = spoken_osworld_intentions()
    if not intentions:
        return {"retention": None, "retention_error": "no intentions extracted"}
    config = intent_retention.judge_config()
    judge = {"judge_model": config["model"], "judge_base_url": config["base_url"]}
    try:
        result = intent_retention.score_retention(
            predictions,
            intentions,
            concurrency=int(
                options.get(
                    "judge_concurrency", intent_retention.DEFAULT_JUDGE_CONCURRENCY
                )
            ),
        )
    except Exception as e:
        logger.exception("intention retention failed")
        return {"retention": None, "retention_error": str(e), **judge}
    return {**result, **judge}


def spoken_osworld(
    base_url: str,
    model: str,
    task_name: str,
    concurrency: int,
    limit: Optional[float] = None,
    options: Optional[dict] = None,
) -> dict:
    """Spoken OSWorld micro WER in percent, normalized as Talk2Agent's wer_report
    (so the paper's numbers compare), the share of execution-critical strings
    transcribed verbatim, and flat intention retention by an LLM judge (off with
    ``options["retention"] = False``).

    With bias, each clip's task bias list is sent as the ``prompt``, its terms
    joined by ", ".
    """
    send_bias = SPOKEN_OSWORLD_TASKS[task_name]
    clips = load_spoken_osworld(limit, send_bias)
    logger.info(f"{task_name}: {len(clips)} recordings, bias={send_bias}")
    preds = asyncio.run(
        transcribe_all(
            base_url,
            model,
            [c["wav"] for c in clips],
            concurrency,
            prompts=[
                ", ".join(c["bias"]) if send_bias and c["bias"] else None for c in clips
            ],
            headers=_auth_headers(),
        )
    )
    edits = ref_words = hits = wanted = 0
    predictions = []
    for clip, pred in zip(clips, preds):
        ref = talk2agent_words(clip["instruction"])
        edits += edit_distance(ref, talk2agent_words(pred))
        ref_words += len(ref)
        clip_hits, clip_wanted = entity_hits(clip["instruction"], pred)
        hits += clip_hits
        wanted += clip_wanted
        predictions.append(
            {
                "recording_id": clip["recording_id"],
                "task_id": clip["task_id"],
                "reference": clip["instruction"],
                "hypothesis": pred,
                "entities_found": clip_hits,
                "entities": clip_wanted,
            }
        )
    options = options or {}
    # Judged only once every clip is transcribed, so the two never compete.
    retention = (
        _retention(predictions, options) if options.get("retention", True) else {}
    )
    return {
        "metric": "wer",
        "wer": 100.0 * edits / ref_words if ref_words else 0.0,
        "entity_accuracy": 100.0 * hits / wanted if wanted else None,
        "entities": wanted,
        "samples": len(clips),
        "bias": send_bias,
        "audio": f"{SPOKEN_OSWORLD_AUDIO}@{SPOKEN_OSWORLD_AUDIO_REVISION}",
        **retention,
        "predictions": predictions,
    }


# Task-name prefix -> runner(base_url, model, task_name, concurrency, limit, options)
# -> summary. A summary has "metric" (the error rate it reports, in percent), that
# metric's value, "samples", and "predictions" (written next to the summary, not
# inside it); anything else is kept in the summary.
DATASETS: dict[str, Callable[..., dict]] = {
    "librispeech_": librispeech,
    "fleurs_": fleurs,
    "spoken_osworld": spoken_osworld,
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
    parser.add_argument("--options", type=json.loads, default={})
    parser.add_argument("--out", required=True, type=Path)
    opts = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    summary = runner_for(opts.task)(
        opts.base_url, opts.model, opts.task, opts.concurrency, opts.limit, opts.options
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
