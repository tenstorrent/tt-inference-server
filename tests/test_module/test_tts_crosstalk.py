# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""tt-tts cross-talk test: leak grading, a run against a fake streaming server
(ASR stubbed) and the command line."""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web

from test_module._test_common import TestConfig as _TestConfig
from test_module.tts_tests import tts_crosstalk_test as crosstalk

TEXTS = crosstalk.TEXTS


def test_texts_share_only_shared_words():
    owners = crosstalk.word_owners(TEXTS)
    for k, text in enumerate(TEXTS):
        own = set(crosstalk.normalize(text)) - crosstalk.SHARED_WORDS
        assert {owners.get(crosstalk.stem(w)) for w in own} == {k}, text
        assert len(own) >= 4, text


def test_peak_streams_counts_overlapping_audio():
    def rec(start, end, ok=True):
        return {"ok": ok, "t_send": start, "ttfb_s": 0.0, "t_end": end}

    overlapping = [rec(0, 2), rec(1, 3), rec(2.5, 4), rec(0, 9, ok=False)]
    assert crosstalk.peak_streams(overlapping) == 2
    assert crosstalk.peak_streams([rec(0, 1), rec(1, 2)]) == 1  # back to back


def _rec(k, transcript, ok=True):
    return {"text_index": k, "ok": ok, "transcript": transcript, "error": None}


class TestGrade:
    def test_own_sentence_passes(self):
        records = [
            _rec(0, TEXTS[0]),
            _rec(0, "A purple kite drifted over the harbour at sunset"),
        ]
        crosstalk.grade(records, TEXTS, max_wer=0.2)
        assert [r["pass"] for r in records] == [True, True]

    def test_word_of_another_text_is_a_leak(self):
        records = [_rec(0, "A purple kite drifted over the snow at sunset.")]
        crosstalk.grade(records, TEXTS, max_wer=0.2)
        assert records[0]["leaked_words"] == ["snow"]
        assert records[0]["reasons"] == ["words of other texts: snow (t3)"]

    def test_other_forms_of_a_word_still_leak(self):
        records = [_rec(3, "Heavy snow during winter, harbour dolphin grandma's")]
        crosstalk.grade(records, TEXTS, max_wer=1.0)
        assert records[0]["leaked_words"] == ["dolphin", "grandmas", "harbour"]

    @pytest.mark.parametrize(
        "k,transcript",
        [
            (0, "A purple kite drifted over the harbor at sun set."),
            (5, "Playful dolphins jumped beside the old ferry. Thank you."),
            (4, "The detective found a muddy boot behind the library. Thanks for watching!"),
        ],
    )  # fmt: skip
    def test_whisper_quirks_pass_at_the_default_max_wer(self, k, transcript):
        records = [_rec(k, transcript)]
        crosstalk.grade(records, TEXTS, max_wer=crosstalk.DEFAULT_MAX_WER)
        assert records[0]["pass"], records[0]["reasons"]

    def test_words_in_no_text_and_shared_words_are_not_leaks(self):
        records = [_rec(0, "A purple kite drifted over the harbor at sunset, the end.")]
        crosstalk.grade(records, TEXTS, max_wer=0.5)
        assert records[0]["leaked_words"] == []

    def test_garbled_and_missing_audio_fail(self):
        records = [_rec(1, "The baker"), _rec(1, None, ok=False)]
        records[1]["error"] = "http 500"
        crosstalk.grade(records, TEXTS, max_wer=0.2)
        assert records[0]["reasons"] == ["wer 77.8% > 20.0%"]
        assert records[1]["reasons"] == ["http 500"]


def _wav_header():
    return b"RIFF\xff\xff\xff\xffWAVEfmt " + bytes.fromhex(
        "10000000" "0100" "0100" "80bb0000" "00770100" "0200" "1000"
    ) + b"data\xff\xff\xff\xff"  # fmt: skip


async def _run_against_fake_server(
    tmp_path,
    transcribe,
    rounds=2,
    stagger_s=0.01,
    bad_header_text=None,
    load_asr=None,
    status=200,
):
    """Serve every request a short WAV in two chunks (or ``status`` with no
    audio), except that ``bad_header_text`` gets a broken header the second
    time it is asked for. Record the texts, their arrival times and, per
    request, how many were in flight when it arrived."""
    seen = SimpleNamespace(texts=[], arrivals=[], in_flight=0, peak=[])

    async def speech(request):
        text = (await request.json())["text"]
        seen.texts.append(text)
        seen.arrivals.append(asyncio.get_running_loop().time())
        if status != 200:
            return web.Response(status=status, text="boom")
        broken = text == bad_header_text and seen.texts.count(text) == 2
        seen.in_flight += 1
        seen.peak.append(seen.in_flight)
        await asyncio.sleep(0.05)
        seen.in_flight -= 1
        response = web.StreamResponse()
        response.enable_chunked_encoding()
        await response.prepare(request)
        half = b"\1\0" * 2400
        await response.write((b"JUNK" * 11 if broken else _wav_header()) + half)
        await asyncio.sleep(0.02)
        await response.write(half)
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/audio/speech", speech)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        test = crosstalk.TTSCrossTalkTest(
            _TestConfig({}),
            {"outdir": str(tmp_path), "rounds": rounds, "stagger_s": stagger_s},
        )
        test.base_url = f"http://127.0.0.1:{port}"
        test._load_asr = load_asr or (lambda model, workers, threads: transcribe)
        return await test._run_specific_test_async(), seen
    finally:
        await runner.cleanup()


def test_crosstalk_run_end_to_end(tmp_path):
    def transcribe(path):
        name = Path(path).stem  # e.g. "r01_t2"
        text = TEXTS[int(name.rsplit("_t", 1)[1])]
        return text + " Heavy snow." if name == "r01_t2" else text

    result, seen = asyncio.run(_run_against_fake_server(tmp_path, transcribe))
    n = len(TEXTS)
    # Control: each text alone, in order; then every text at once, per round.
    assert seen.texts[:n] == list(TEXTS)
    assert max(seen.peak[:n]) == 1
    assert sorted(seen.texts[n : 2 * n]) == sorted(TEXTS)
    assert max(seen.peak[n : 2 * n]) == n
    assert (result["control_requests"], result["round_requests"]) == (n, 2 * n)
    assert result["success"] is False
    assert result["failed_responses"] == ["r01_t2"]
    assert (result["leaks"], result["round_failures"]) == (1, 1)
    assert min(result["streams_at_once"]) >= 2
    saved = json.loads(Path(result["results_file"]).read_text())
    bad = next(r for r in saved["records"] if r["id"] == "r01_t2")
    assert bad["leaked_words"] == ["heavy", "snow"]
    assert len(list((tmp_path / "wav").glob("*.wav"))) == 3 * n


def _own_text(path):
    return TEXTS[int(Path(path).stem.rsplit("_t", 1)[1])]


def test_unreadable_wav_fails_its_response_not_the_run(tmp_path):
    result, _ = asyncio.run(
        _run_against_fake_server(tmp_path, _own_text, bad_header_text=TEXTS[3])
    )
    assert result["failed_responses"] == ["r00_t3"]
    saved = json.loads(Path(result["results_file"]).read_text())
    bad = next(r for r in saved["records"] if r["id"] == "r00_t3")
    assert bad["reasons"] == ["unreadable WAV: not a RIFF/WAVE stream"]


def test_rounds_change_order_and_every_other_one_is_staggered(tmp_path):
    stagger = 0.05
    result, seen = asyncio.run(
        _run_against_fake_server(tmp_path, _own_text, stagger_s=stagger)
    )
    n = len(TEXTS)
    together, staggered = seen.arrivals[n : 2 * n], seen.arrivals[2 * n :]
    assert max(together) - min(together) < stagger / 2
    assert max(staggered) - min(staggered) > (n - 1) * stagger / 2
    records = json.loads(Path(result["results_file"]).read_text())["records"]
    orders = [
        [r["text_index"] for r in records if r["tag"] == f"r0{i}"] for i in (0, 1)
    ]
    assert orders == [random.Random(i).sample(range(n), n) for i in (0, 1)]
    assert orders[0] != orders[1]
    assert result["success"] is True


def test_rounds_are_skipped_when_every_control_request_fails(tmp_path):
    result, seen = asyncio.run(
        _run_against_fake_server(tmp_path, _own_text, status=500)
    )
    assert len(seen.texts) == len(TEXTS)
    assert result["control_failures"] == len(TEXTS)
    assert (result["rounds"], result["round_requests"]) == (0, 0)
    assert result["success"] is False


def test_asr_load_failure_stops_before_the_rounds(tmp_path):
    def broken_load(model, workers, threads):
        raise RuntimeError("no model")

    seen = {}

    async def run():
        try:
            await _run_against_fake_server(tmp_path, None, load_asr=broken_load)
        finally:
            seen["texts"] = len(list((tmp_path / "wav").glob("*.wav")))

    with pytest.raises(RuntimeError, match="no model"):
        asyncio.run(run())
    assert seen["texts"] == len(TEXTS)  # the control requests only


def test_zero_rounds_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="rounds"):
        asyncio.run(_run_against_fake_server(tmp_path, _own_text, rounds=0))


def test_main_exits_1_on_failure(monkeypatch):
    tests = []

    async def fake_run(self):
        tests.append(self)
        return {"success": False}

    cls = crosstalk.TTSCrossTalkTest
    monkeypatch.setattr(cls, "_run_specific_test_async", fake_run)
    monkeypatch.setattr(cls, "_assert_hardware_ready", lambda self: None)
    assert crosstalk.main(["--server-url", "tts-host", "--rounds", "3"]) == 1
    assert tests[0].base_url == "http://tts-host:8000"
    assert tests[0].targets["rounds"] == 3


def test_main_rejects_zero_rounds():
    with pytest.raises(SystemExit):
        crosstalk.main(["--server-url", "tts-host", "--rounds", "0"])
