# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Standalone check that the tt-tts server reads numbers written as digits.

    python -m test_module.tts_tests.tts_numbers_test --server-url http://HOST:8000

Each sentence in ``TEXTS`` gets its own correctness run
(``test_module/eval_tests/tts_correctness_test.py``): ``--refs`` requests one
at a time, then ``--requests`` at ``--concurrency``. Every response is
transcribed by Whisper and fails if the numbers it says differ from the
sentence's, or if its WER is above ``--max-wer`` (garbled or missing speech).
Exits 1 if any response fails. Each sentence's WAVs and ``correctness.json``
go to ``--outdir/t<k>``.

Needs aiohttp, numpy, scipy and faster-whisper. The API key is read from
OPENAI_API_KEY or API_KEY.
"""

import argparse
import logging
import sys
from pathlib import Path

from utils.url_helpers import build_base_url, default_service_port, normalize_server_url

from .._test_common import TestConfig
from ..eval_tests.tts_correctness_test import DEFAULT_ASR_MODEL, TTSCorrectnessTest

logger = logging.getLogger(__name__)

TEXTS = (
    "There are 128 workers and 640 concurrent requests.",
    "There are 42 tables and 16 chairs, and the arena seats 12,480.",
    # The same number in other formats, each graded on its own.
    "The arena seats 12480 people.",
    "The arena seats 12'480 people.",
)
DEFAULT_REFS = 2
DEFAULT_REQUESTS = 20
DEFAULT_CONCURRENCY = 20
# One wrong word in these short sentences is already over 10% WER; numbers are
# checked on their own, so WER only has to catch garbled or missing speech.
DEFAULT_MAX_WER = 0.2
DEFAULT_OUTDIR = "tts_numbers"


def numbers_tests(
    base_url: str,
    outdir: str = DEFAULT_OUTDIR,
    refs: int = DEFAULT_REFS,
    requests: int = DEFAULT_REQUESTS,
    concurrency: int = DEFAULT_CONCURRENCY,
    max_wer: float = DEFAULT_MAX_WER,
    asr_model: str = DEFAULT_ASR_MODEL,
) -> list:
    """One correctness test per sentence in ``TEXTS`` against ``base_url``."""
    tests = []
    for k, text in enumerate(TEXTS):
        test = TTSCorrectnessTest(
            TestConfig(
                {"timeout": 3600, "retry_attempts": 0, "break_on_failure": False}
            ),
            targets={
                "text": text,
                "refs": refs,
                "requests": requests,
                "concurrency": concurrency,
                "max_wer": max_wer,
                "asr_model": asr_model,
                "outdir": str(Path(outdir) / f"t{k}"),
            },
        )
        test.base_url = base_url
        tests.append(test)
    return tests


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--server-url", required=True, help="e.g. http://HOST:8000")
    parser.add_argument("--refs", type=int, default=DEFAULT_REFS)
    parser.add_argument("--requests", type=int, default=DEFAULT_REQUESTS)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--max-wer", type=float, default=DEFAULT_MAX_WER)
    parser.add_argument("--asr-model", default=DEFAULT_ASR_MODEL)
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR)
    args = parser.parse_args(argv)
    if args.refs < 0 or args.requests < 1 or args.concurrency < 1:
        parser.error("--refs must be >= 0, --requests and --concurrency >= 1")
    try:
        server_url = normalize_server_url(args.server_url)
    except ValueError as e:
        parser.error(str(e))

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    tests = numbers_tests(
        build_base_url(server_url, default_service_port(server_url)),
        outdir=args.outdir,
        refs=args.refs,
        requests=args.requests,
        concurrency=args.concurrency,
        max_wer=args.max_wer,
        asr_model=args.asr_model,
    )
    results = [test.run_tests().data for test in tests]
    for k, data in enumerate(results):
        logger.info(
            f"[t{k}] {'PASS' if data.get('success') else 'FAIL'}, pass rate "
            f"{data.get('pass_rate')}%: {TEXTS[k]!r}"
        )
    failed = sum(not data.get("success") for data in results)
    logger.info(
        f"TTS numbers: {len(TEXTS) - failed}/{len(TEXTS)} sentences pass, "
        f"results in {args.outdir}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
