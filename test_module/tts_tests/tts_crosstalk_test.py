# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Cross-talk test for the tt-tts server.

    python -m test_module.tts_tests.tts_crosstalk_test --server-url http://HOST:8000

It also runs as the ``tts_crosstalk`` eval task (``run.py --workflow evals``).

Requests in flight together must not leak words into each other's audio. The
sentences in ``TEXTS`` share no words except a few short ``SHARED_WORDS``, so a
word of one sentence in another's transcript is a leak. Each sentence is first
sent alone (control), then all of them are sent at the same moment, ``--rounds``
times. A response fails on any of:
  * no audio: HTTP error, transport error, or a header-only WAV;
  * leak: its transcript has a word that only another sentence has;
  * transcript: Whisper WER against its own sentence above ``--max-wer``.
A failing control response means the server or the ASR is broken even without
overlap. Exits 1 if any response fails; WAVs and per-response results go to
``--outdir``.

Needs aiohttp, numpy, scipy and faster-whisper. The API key is read from
OPENAI_API_KEY or API_KEY.
"""

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

import aiohttp

from utils.url_helpers import build_base_url, default_service_port, normalize_server_url

from .._test_common import BaseTest, TestConfig
from ..eval_tests.tts_client import auth_headers, stream_speech, tt_tts_payload
from ..eval_tests.tts_correctness_test import (
    DEFAULT_ASR_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    SAMPLE_RATE,
    asr_threads,
    cpu_budget,
    default_asr_workers,
    load_asr,
    normalize,
    word_errors,
)

logger = logging.getLogger(__name__)

TEXTS = (
    "A purple kite drifted over the harbor at sunset.",
    "The baker sliced warm bread for the morning market.",
    "Our violin teacher practiced scales in an empty chapel.",
    "Heavy snow buried the mountain cabin during winter.",
    "The detective found a muddy boot behind the library.",
    "Playful dolphins jumped beside the old ferry.",
    "Grandma planted yellow tulips along the stone wall.",
    "A robot vacuum bumped into the kitchen chair.",
)
# Short words any sentence may say; never counted as a leak.
SHARED_WORDS = frozenset(
    "a an the at in on of for to our over into along behind beside during".split()
)
DEFAULT_ROUNDS = 5
# One wrong word in these short sentences is already over 10% WER; leaks are
# checked on their own, so WER only has to catch garbled or missing speech.
DEFAULT_MAX_WER = 0.2
DEFAULT_OUTDIR = "tts_crosstalk"
RESULTS_FILE = "crosstalk.json"


def word_owners(texts) -> dict:
    """Each word only one of ``texts`` has, outside ``SHARED_WORDS`` -> its index."""
    owners: dict = {}
    for k, text in enumerate(texts):
        for word in set(normalize(text)) - SHARED_WORDS:
            owners.setdefault(word, set()).add(k)
    return {word: ks.pop() for word, ks in owners.items() if len(ks) == 1}


def grade(records: list, texts, max_wer: float) -> None:
    """Mark every record pass/fail, with the reasons it failed."""
    owners = word_owners(texts)
    for r in records:
        reasons = []
        if not r["ok"]:
            reasons.append(r["error"] or "no audio")
        else:
            k = r["text_index"]
            hyp = normalize(r["transcript"])
            r.update(word_errors(normalize(texts[k]), hyp))
            leaked = sorted({w for w in hyp if owners.get(w, k) != k})
            r["leaked_words"] = leaked
            if leaked:
                reasons.append(
                    "words of other texts: "
                    + ", ".join(f"{w} (t{owners[w]})" for w in leaked)
                )
            if r["wer"] > max_wer:
                reasons.append(f"wer {r['wer']:.1%} > {max_wer:.1%}")
        r["reasons"] = reasons
        r["pass"] = not reasons


class TTSCrossTalkTest(BaseTest):
    """Different sentences in flight together; each response must say only its own."""

    KIND = "tts_crosstalk"
    TASK_TYPE = "audio"

    _load_asr = staticmethod(load_asr)

    async def _run_specific_test_async(self):
        start = time.time()
        t = self.targets
        rounds = int(t.get("rounds", DEFAULT_ROUNDS))
        max_wer = float(t.get("max_wer", DEFAULT_MAX_WER))
        outdir = Path(t.get("outdir", DEFAULT_OUTDIR))
        (outdir / "wav").mkdir(parents=True, exist_ok=True)
        url = f"{self.base_url}/v1/audio/speech"
        cpus = cpu_budget()
        workers = default_asr_workers(cpus)
        asr_model = t.get("asr_model", DEFAULT_ASR_MODEL)
        # Loads while the requests run.
        loader = asyncio.ensure_future(
            asyncio.to_thread(
                self._load_asr, asr_model, workers, asr_threads(cpus, workers)
            )
        )
        try:
            async with aiohttp.ClientSession(
                headers=auth_headers(), connector=aiohttp.TCPConnector(limit=0)
            ) as session:
                logger.info(f"Control: {len(TEXTS)} texts, one at a time")
                records = []
                for k in range(len(TEXTS)):
                    records += await self._send(session, url, [k], "solo", outdir)
                for n in range(rounds):
                    logger.info(f"Round {n + 1}/{rounds}: {len(TEXTS)} texts at once")
                    records += await self._send(
                        session, url, range(len(TEXTS)), f"r{n:02d}", outdir
                    )
            asr = await loader
        finally:
            loader.cancel()

        slots = asyncio.Semaphore(workers)

        async def transcribe(r: dict) -> None:
            async with slots:
                r["transcript"] = await asyncio.to_thread(asr, r["wav"])

        logger.info(f"Transcribing {sum(r['ok'] for r in records)} responses")
        await asyncio.gather(*(transcribe(r) for r in records if r["ok"]))
        grade(records, TEXTS, max_wer)

        control = [r for r in records if r["tag"] == "solo"]
        failed = [r for r in records if not r["pass"]]
        result = {
            "success": not failed,
            "pass_rate": 100.0 * (len(records) - len(failed)) / len(records),
            "control_requests": len(control),
            "control_failures": sum(not r["pass"] for r in control),
            "rounds": rounds,
            "round_requests": len(records) - len(control),
            "round_failures": sum(r["tag"] != "solo" for r in failed),
            "leaks": sum(bool(r.get("leaked_words")) for r in records),
            "failed_responses": [r["id"] for r in failed],
            "results_file": str(outdir / RESULTS_FILE),
        }
        with open(outdir / RESULTS_FILE, "w") as f:
            json.dump({"summary": result, "records": records}, f, indent=1)
        for r in failed[:10]:
            logger.warning(
                f"{r['id']}: {'; '.join(r['reasons'])}"
                + (f' "{r["transcript"][:160]}"' if r.get("transcript") else "")
            )
        logger.info(
            f"TTS cross-talk: {len(records) - len(failed)}/{len(records)} pass, "
            f"control failures={result['control_failures']}, "
            f"leaks={result['leaks']}, duration={time.time() - start:.0f}s"
        )
        return result

    async def _send(self, session, url, indices, tag: str, outdir: Path) -> list:
        """One request per text in ``indices``, all sent at once; save the WAVs."""

        async def one(k: int) -> dict:
            body = bytearray()
            rec = await stream_speech(
                session,
                url,
                tt_tts_payload(TEXTS[k]),
                sample_rate=SAMPLE_RATE,
                timeout_s=DEFAULT_TIMEOUT_SECONDS,
                body=body,
            )
            name = f"{tag}_t{k}"
            wav = outdir / "wav" / f"{name}.wav"
            wav.write_bytes(body)
            return {
                "id": name,
                "tag": tag,
                "text_index": k,
                "ok": rec["ok"],
                "status": rec["status"],
                "error": rec["error"],
                "audio_s": rec["audio_s"],
                "wav": str(wav),
            }

        return list(await asyncio.gather(*(one(k) for k in indices)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--server-url", required=True, help="e.g. http://HOST:8000")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--max-wer", type=float, default=DEFAULT_MAX_WER)
    parser.add_argument("--asr-model", default=DEFAULT_ASR_MODEL)
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR)
    args = parser.parse_args(argv)
    if args.rounds < 1:
        parser.error("--rounds must be >= 1")
    try:
        server_url = normalize_server_url(args.server_url)
    except ValueError as e:
        parser.error(str(e))

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    test = TTSCrossTalkTest(
        TestConfig({"timeout": 3600, "retry_attempts": 0, "break_on_failure": False}),
        targets={
            "rounds": args.rounds,
            "max_wer": args.max_wer,
            "asr_model": args.asr_model,
            "outdir": args.outdir,
        },
    )
    test.base_url = build_base_url(server_url, default_service_port(server_url))
    data = test.run_tests().data
    passed = bool(data.get("success"))
    logger.info(
        f"TTS cross-talk: {'PASS' if passed else 'FAIL'}, results in "
        f"{data.get('results_file')}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
