# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Flat intention retention: how much of a spoken instruction survives ASR.

Talk2Agent (arXiv:2609.38867, Sec. 4) splits each task into the smallest
requirements a user states ("intentions"), has an LLM judge label each one in a
transcript as retained, changed, omitted or unresolved, and counts changed and
omitted as lost. Flat retention weights every intention equally; unresolved
labels give an interval, from all lost to all retained. Its Table 4 finds flat
retention tracks agent success per task better than WER (PCC 0.349 vs 0.220).

Intentions are extracted once per task with ``extract`` and committed, so every
run judges against the same list. Judging is one chat call per transcript, all
of its task's intentions in that call, with a bounded number in flight: a run of
N recordings costs at most N judge calls, fewer when transcripts repeat.

The judge is any OpenAI-compatible chat server, console.tenstorrent.com by
default. Standard library only, so ``extract`` runs in any Python:

    JUDGE_API_KEY=... python intent_retention.py extract \\
        --references spoken_osworld/references.json \\
        --out spoken_osworld/intentions.json
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional, Sequence

logger = logging.getLogger(__name__)

JUDGE_API_KEY_ENV = "JUDGE_API_KEY"
JUDGE_BASE_URL_ENV = "JUDGE_BASE_URL"
JUDGE_MODEL_ENV = "JUDGE_MODEL"
DEFAULT_JUDGE_BASE_URL = "https://console.tenstorrent.com/v1"
DEFAULT_JUDGE_MODEL = "moonshotai/Kimi-K3.1-Pro"
DEFAULT_JUDGE_CONCURRENCY = 4
REQUEST_TIMEOUT_S = 300
MAX_ATTEMPTS = 6
RETRY_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
# Reasoning models spend tokens before the answer; leave room for both.
MAX_TOKENS = 8192

LABELS = ("retained", "changed", "omitted", "unresolved")

EXTRACT_PROMPT = """\
You split an instruction for a computer-use agent into its intentions: the \
smallest requirements the user states, each of which the agent must receive to \
do the task the user wants.

Rules:
- One requirement per intention: an action, its target, a value, a constraint, \
an output format or location, a condition.
- Copy exact values verbatim from the instruction: file names, paths, URLs, \
numbers, dates, cell ranges, quoted text, names, settings.
- Keep a value whole; do not split one file name or one URL across intentions.
- State only what the instruction states. Add nothing, and leave out greetings, \
politeness and filler.
- Write each intention as a short imperative sentence that stands on its own.

Reply with JSON only: {"intentions": ["...", "..."]}"""

JUDGE_PROMPT = """\
A user spoke an instruction to a computer-use agent. A speech recognizer \
transcribed it, and the agent will act on the transcript alone. For each \
intention of the original instruction, decide whether the transcript still \
gives it to the agent.

Labels:
- retained: an agent reading only the transcript would do this, with the same \
values. A value said in spoken form is retained when it can be recovered \
without guessing (e.g. "report dot x l s x" for report.xlsx).
- changed: the transcript gives a different action, target or value (a wrong \
file name, number, path, URL or setting), or a value that cannot be recovered \
without guessing.
- omitted: the transcript does not give this intention at all.
- unresolved: you cannot decide between retained and lost. Use rarely.

Reply with JSON only, one entry per intention id, in order:
{"labels": [{"id": 1, "label": "retained"}, ...]}"""


def judge_config() -> dict:
    """Judge server, model and key from the environment (key may be None)."""
    return {
        "base_url": os.getenv(JUDGE_BASE_URL_ENV, DEFAULT_JUDGE_BASE_URL).rstrip("/"),
        "model": os.getenv(JUDGE_MODEL_ENV, DEFAULT_JUDGE_MODEL),
        "api_key": os.getenv(JUDGE_API_KEY_ENV) or None,
    }


class JudgeError(RuntimeError):
    """The judge server refused a request in a way retrying will not fix."""


def _post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _retry_after(error: urllib.error.HTTPError) -> Optional[float]:
    try:
        return float(error.headers.get("Retry-After"))
    except (TypeError, ValueError):
        return None


def chat(
    messages: list[dict],
    *,
    base_url: str,
    model: str,
    api_key: Optional[str],
    post: Callable[[str, dict, dict, float], dict] = _post_json,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """One chat completion at temperature 0, retried with backoff on 429, 5xx,
    timeouts and dropped connections. Other HTTP errors raise ``JudgeError``."""
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
    }
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    url = base_url + "/chat/completions"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        delay = min(60.0, 2.0**attempt) * (0.5 + random.random() / 2)
        try:
            reply = post(url, payload, headers, REQUEST_TIMEOUT_S)
            return reply["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_STATUSES:
                raise JudgeError(f"judge returned HTTP {e.code}: {e.reason}") from e
            delay = _retry_after(e) or delay
            reason = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            reason = type(e).__name__
        if attempt == MAX_ATTEMPTS:
            raise JudgeError(f"judge failed {MAX_ATTEMPTS} times, last: {reason}")
        logger.warning(f"judge {reason}, retry {attempt} in {delay:.0f}s")
        sleep(delay)
    raise AssertionError("unreachable")


def parse_json_object(text: str) -> dict:
    """The JSON object in a reply, ignoring a code fence or text around it."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"no JSON object in reply: {text[:200]!r}")
    return json.loads(text[start : end + 1])


def parse_labels(text: str, count: int) -> list[str]:
    """``count`` labels from a judge reply, in intention order.

    Raises ``ValueError`` unless every id from 1 to ``count`` has one known label.
    """
    entries = parse_json_object(text).get("labels")
    if not isinstance(entries, list):
        raise ValueError("reply has no labels list")
    labels: dict[int, str] = {}
    for entry in entries:
        label = str(entry.get("label", "")).strip().lower()
        if label not in LABELS:
            raise ValueError(f"unknown label {label!r}")
        labels[int(entry["id"])] = label
    if sorted(labels) != list(range(1, count + 1)):
        raise ValueError(f"labels for ids {sorted(labels)}, expected 1..{count}")
    return [labels[i] for i in range(1, count + 1)]


def judge_transcript(
    instruction: str,
    intentions: Sequence[str],
    transcript: str,
    *,
    chat_fn: Callable[[list[dict]], str],
) -> list[str]:
    """Each intention's label in ``transcript``. A reply that does not parse is
    asked again once; if that fails too, every intention is unresolved."""
    numbered = "\n".join(f"{i}. {text}" for i, text in enumerate(intentions, 1))
    messages = [
        {"role": "system", "content": JUDGE_PROMPT},
        {
            "role": "user",
            "content": f"Original instruction:\n{instruction}\n\n"
            f"Intentions:\n{numbered}\n\nTranscript:\n{transcript}",
        },
    ]
    for _ in range(2):
        reply = chat_fn(messages)
        try:
            return parse_labels(reply, len(intentions))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            logger.warning(f"unparseable judge reply ({e}), asking again")
    return ["unresolved"] * len(intentions)


def flat_retention(labels: Sequence[str]) -> tuple[float, float]:
    """(lower, upper) retained share: unresolved counted lost, then retained."""
    if not labels:
        raise ValueError("no intentions")
    retained = labels.count("retained")
    unresolved = labels.count("unresolved")
    return retained / len(labels), (retained + unresolved) / len(labels)


def score_retention(
    items: Sequence[dict],
    intentions: dict[str, list[str]],
    *,
    concurrency: int = DEFAULT_JUDGE_CONCURRENCY,
    chat_fn: Optional[Callable[[list[dict]], str]] = None,
) -> dict:
    """Flat retention over transcripts, each weighted equally.

    ``items`` have task_id, reference (the instruction) and hypothesis; tasks
    with no entry in ``intentions`` are skipped. Identical (task, transcript) pairs are judged once.
    Adds ``labels`` to each judged item in place. Returns retention (unresolved
    counted lost) and retention_upper in percent, label counts and the number
    of judge calls.
    """
    if chat_fn is None:
        config = judge_config()
        if not config["api_key"]:
            raise JudgeError(f"{JUDGE_API_KEY_ENV} is not set")

        def chat_fn(messages: list[dict]) -> str:
            return chat(
                messages,
                base_url=config["base_url"],
                model=config["model"],
                api_key=config["api_key"],
            )

    judged = [item for item in items if intentions.get(item["task_id"])]
    unique: dict[tuple[str, str], dict] = {}
    for item in judged:
        unique.setdefault((item["task_id"], item["hypothesis"].strip()), item)
    logger.info(
        f"Judging {len(unique)} distinct transcripts of {len(judged)}, "
        f"{concurrency} at a time"
    )
    done = 0
    lock = threading.Lock()

    def judge(key: tuple[str, str]) -> list[str]:
        nonlocal done
        item = unique[key]
        labels = judge_transcript(
            item["reference"], intentions[key[0]], key[1], chat_fn=chat_fn
        )
        with lock:
            done += 1
            if done % 50 == 0 or done == len(unique):
                logger.info(f"Judged {done}/{len(unique)}")
        return labels

    keys = list(unique)
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        results = dict(zip(keys, pool.map(judge, keys)))

    lower = upper = 0.0
    counts = dict.fromkeys(LABELS, 0)
    for item in judged:
        item["labels"] = results[(item["task_id"], item["hypothesis"].strip())]
        item_lower, item_upper = flat_retention(item["labels"])
        lower += item_lower
        upper += item_upper
        for label in item["labels"]:
            counts[label] += 1
    n = len(judged)
    return {
        "retention": 100.0 * lower / n if n else None,
        "retention_upper": 100.0 * upper / n if n else None,
        "retention_samples": n,
        "intention_labels": counts,
        "judge_calls": len(unique),
    }


def extract_intentions(
    instruction: str, *, chat_fn: Callable[[list[dict]], str]
) -> list[str]:
    """The intentions of ``instruction``, asked again once if the reply does not parse."""
    messages = [
        {"role": "system", "content": EXTRACT_PROMPT},
        {"role": "user", "content": instruction},
    ]
    for _ in range(2):
        reply = chat_fn(messages)
        try:
            found = parse_json_object(reply)["intentions"]
            found = [str(text).strip() for text in found if str(text).strip()]
            if found:
                return found
        except (ValueError, KeyError, TypeError) as e:
            logger.warning(f"unparseable extraction reply ({e}), asking again")
    raise ValueError(f"no intentions extracted for: {instruction[:80]!r}")


def missing_values(instruction: str, intentions: Sequence[str]) -> list[str]:
    """Execution-critical strings of ``instruction`` that no intention quotes."""
    try:
        from .openai_asr_wer import entities
    except ImportError:
        from openai_asr_wer import entities

    text = "\n".join(intentions).lower()
    return [value for value in entities(instruction) if value.lower() not in text]


def extract_all(
    references: Path,
    out: Path,
    *,
    concurrency: int = DEFAULT_JUDGE_CONCURRENCY,
    chat_fn: Optional[Callable[[list[dict]], str]] = None,
    model: Optional[str] = None,
) -> dict:
    """Extract every task's intentions from ``references`` into ``out``.

    Tasks already in ``out`` with the same instruction are kept, so an
    interrupted run resumes. ``out`` is rewritten after each task.
    """
    config = judge_config()
    if chat_fn is None:
        if not config["api_key"]:
            raise JudgeError(f"{JUDGE_API_KEY_ENV} is not set")

        def chat_fn(messages: list[dict]) -> str:
            return chat(
                messages,
                base_url=config["base_url"],
                model=config["model"],
                api_key=config["api_key"],
            )

    tasks = json.loads(references.read_text())["tasks"]
    result = {"source": {}, "tasks": {}}
    if out.exists():
        result = json.loads(out.read_text())
    result["source"] = {
        "references": references.name,
        "model": model or config["model"],
        "prompt": EXTRACT_PROMPT,
    }
    done = result["tasks"]
    todo = [
        task_id
        for task_id, task in tasks.items()
        if done.get(task_id, {}).get("instruction") != task["instruction"]
    ]
    logger.info(f"Extracting {len(todo)} tasks, {len(tasks) - len(todo)} kept")
    lock = threading.Lock()

    def save() -> None:
        ordered = {k: done[k] for k in tasks if k in done}
        text = json.dumps({**result, "tasks": ordered}, indent=1, ensure_ascii=False)
        out.write_text(text + "\n")

    def one(task_id: str) -> None:
        instruction = tasks[task_id]["instruction"]
        found = extract_intentions(instruction, chat_fn=chat_fn)
        entry = {"instruction": instruction, "intentions": found}
        missing = missing_values(instruction, found)
        if missing:
            entry["review"] = f"no intention quotes: {missing}"
        with lock:
            done[task_id] = entry
            save()

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        list(pool.map(one, todo))
    save()
    review = [k for k, v in done.items() if "review" in v]
    logger.info(f"{len(done)} tasks in {out}; {len(review)} flagged for review")
    return {"tasks": len(done), "review": review}


def main(argv: Optional[Sequence[str]] = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    extract = sub.add_parser("extract", help="extract intentions with the judge model")
    extract.add_argument("--references", type=Path, required=True)
    extract.add_argument("--out", type=Path, required=True)
    extract.add_argument("--concurrency", type=int, default=DEFAULT_JUDGE_CONCURRENCY)
    opts = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    summary = extract_all(opts.references, opts.out, concurrency=opts.concurrency)
    for task_id in summary["review"]:
        print(f"review: {task_id}")


if __name__ == "__main__":
    main()
