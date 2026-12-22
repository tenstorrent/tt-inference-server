# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Cross-talk test for the tt-tts server.

    python -m test_module.tts_tests.tts_crosstalk_test --server-url http://HOST:8000

Requests in flight together must not leak words into each other's audio. Apart
from short function words (``SHARED_WORDS``, never counted), every word in
``TEXTS`` belongs to one sentence only, so a word of one sentence in another's
transcript is a leak. Each sentence is first sent alone (control); then, for
``--rounds`` rounds, all of them in a new order each round, started at the same
moment or, every other round, a quarter second apart so they join work already
in flight. A response fails on any of:
  * no audio: HTTP error, transport error, a header-only or unreadable WAV;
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
import random
import sys
import time
from pathlib import Path

import aiohttp

from utils.url_helpers import build_base_url, default_service_port, normalize_server_url

from .._test_common import BaseTest, TestConfig
from ..eval_tests.tts_client import (
    auth_headers,
    parse_pcm16_wav_header,
    stream_speech,
    tt_tts_payload,
)
from ..eval_tests.tts_correctness_test import (
    DEFAULT_ASR_MODEL,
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
    "A robot vacuum crashed into the kitchen chair.",
)
# Short function words, never counted as a leak: Whisper may add them anywhere.
SHARED_WORDS = frozenset(
    "a an the at in on of for to our over into along behind beside during".split()
)
DEFAULT_ROUNDS = 5
# Leaks are checked on their own, so WER only has to catch garbled, cut-off or
# missing speech. On these short sentences a split word ("sun set") or a closing
# "Thank you." that Whisper adds is already 20-30%.
DEFAULT_MAX_WER = 0.4
# Gap between request starts in a staggered round.
DEFAULT_STAGGER_S = 0.25
# These sentences take seconds to speak; a hung server should fail in minutes.
REQUEST_TIMEOUT_S = 60.0
DEFAULT_OUTDIR = "tts_crosstalk"
RESULTS_FILE = "crosstalk.json"


def stem(word: str) -> str:
    """Crude stem, so "dolphin", "grandmas" and "harbour" match "dolphins",
    "grandma" and "harbor"."""
    if word.endswith("our"):
        word = word[:-3] + "or"
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def word_owners(texts) -> dict:
    """Stem of each word only one of ``texts`` has, outside ``SHARED_WORDS`` ->
    that text's index."""
    owners: dict = {}
    for k, text in enumerate(texts):
        for word in set(normalize(text)) - SHARED_WORDS:
            owners.setdefault(stem(word), set()).add(k)
    return {word: ks.pop() for word, ks in owners.items() if len(ks) == 1}


def peak_streams(records: list) -> int:
    """Most of ``records`` streaming audio at the same moment (first audio chunk
    to end)."""
    events = sorted(
        event
        for r in records
        if r["ok"] and r["ttfb_s"] is not None
        for event in ((r["t_send"] + r["ttfb_s"], 1), (r["t_end"], -1))
    )
    peak = streaming = 0
    for _, step in events:
        streaming += step
        peak = max(peak, streaming)
    return peak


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
            leaked = sorted({w for w in hyp if owners.get(stem(w), k) != k})
            r["leaked_words"] = leaked
            if leaked:
                reasons.append(
                    "words of other texts: "
                    + ", ".join(f"{w} (t{owners[stem(w)]})" for w in leaked)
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
        if rounds < 1:
            raise ValueError(f"rounds must be >= 1, got {rounds}")
        max_wer = float(t.get("max_wer", DEFAULT_MAX_WER))
        stagger_s = float(t.get("stagger_s", DEFAULT_STAGGER_S))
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
                if loader.done() and loader.exception() is not None:
                    raise loader.exception()
                if not any(r["ok"] for r in records):
                    logger.error("Every control request failed; skipping the rounds")
                    rounds = 0
                for n in range(rounds):
                    # A new order each round, so no server slot keeps serving the
                    # same text; every other round starts the requests one by one,
                    # so they join work already in flight.
                    order = random.Random(n).sample(range(len(TEXTS)), len(TEXTS))
                    gap = stagger_s if n % 2 else 0.0
                    logger.info(
                        f"Round {n + 1}/{rounds}: {len(TEXTS)} texts, "
                        + (f"{gap}s apart" if gap else "at once")
                    )
                    records += await self._send(
                        session, url, order, f"r{n:02d}", outdir, gap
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
            # Per round: most responses streaming at once. Below 2, nothing in
            # that round could leak.
            "streams_at_once": [
                peak_streams([r for r in records if r["tag"] == f"r{n:02d}"])
                for n in range(rounds)
            ],
            "failed_responses": [r["id"] for r in failed],
            "results_file": str(outdir / RESULTS_FILE),
        }
        with open(outdir / RESULTS_FILE, "w") as f:
            json.dump({"summary": result, "records": records}, f, indent=1)
        if any(peak < 2 for peak in result["streams_at_once"]):
            logger.warning(
                f"Streams at once per round: {result['streams_at_once']}; a round "
                "below 2 never overlapped (does the server run one request at a time?)"
            )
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

    async def _send(
        self, session, url, order, tag: str, outdir: Path, gap: float = 0.0
    ) -> list:
        """One request per text in ``order``, started together or ``gap`` seconds
        apart in that order; save the WAVs."""

        async def one(i: int, k: int) -> dict:
            if gap:
                await asyncio.sleep(i * gap)
            body = bytearray()
            rec = await stream_speech(
                session,
                url,
                tt_tts_payload(TEXTS[k]),
                sample_rate=SAMPLE_RATE,
                timeout_s=REQUEST_TIMEOUT_S,
                body=body,
            )
            name = f"{tag}_t{k}"
            wav = outdir / "wav" / f"{name}.wav"
            wav.write_bytes(body)
            if rec["ok"]:
                # Interleaved streams can break the header; that is the server's
                # failure, not one the ASR should raise on.
                try:
                    parse_pcm16_wav_header(bytes(body))
                except ValueError as e:
                    rec.update(ok=False, error=f"unreadable WAV: {e}")
            return {
                "id": name,
                "tag": tag,
                "text_index": k,
                "ok": rec["ok"],
                "status": rec["status"],
                "error": rec["error"],
                "audio_s": rec["audio_s"],
                "t_send": rec["t_send"],
                "ttfb_s": rec["ttfb_s"],
                "t_end": rec["t_end"],
                "wav": str(wav),
            }

        return list(await asyncio.gather(*(one(i, k) for i, k in enumerate(order))))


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
