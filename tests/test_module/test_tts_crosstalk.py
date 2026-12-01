# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""tt-tts cross-talk test: leak grading, a run against a fake streaming server
(ASR stubbed), the command line and the eval task."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web

from reference_config.evals.eval_config import ALL_EVAL_CONFIGS
from test_module._test_common import ReportCheckTypes
from test_module._test_common import TestConfig as _TestConfig
from test_module.eval_tests import tts_eval_tests
from test_module.tts_tests import tts_crosstalk_test as crosstalk

TEXTS = crosstalk.TEXTS


def test_texts_share_only_shared_words():
    owners = crosstalk.word_owners(TEXTS)
    for k, text in enumerate(TEXTS):
        own = set(crosstalk.normalize(text)) - crosstalk.SHARED_WORDS
        assert {owners.get(w) for w in own} == {k}, text
        assert len(own) >= 4, text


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


async def _run_against_fake_server(tmp_path, transcribe, rounds=2):
    """Serve every request a short WAV; record the texts and, per request, how
    many were in flight when it arrived."""
    seen = SimpleNamespace(texts=[], in_flight=0, peak=[])

    async def speech(request):
        seen.texts.append((await request.json())["text"])
        seen.in_flight += 1
        seen.peak.append(seen.in_flight)
        await asyncio.sleep(0.05)
        seen.in_flight -= 1
        response = web.StreamResponse()
        response.enable_chunked_encoding()
        await response.prepare(request)
        await response.write(_wav_header() + b"\1\0" * 4800)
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
            _TestConfig({}), {"outdir": str(tmp_path), "rounds": rounds}
        )
        test.base_url = f"http://127.0.0.1:{port}"
        test._load_asr = lambda model, workers, threads: transcribe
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
    saved = json.loads(Path(result["results_file"]).read_text())
    bad = next(r for r in saved["records"] if r["id"] == "r01_t2")
    assert bad["leaked_words"] == ["heavy", "snow"]
    assert len(list((tmp_path / "wav").glob("*.wav"))) == 3 * n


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


def _crosstalk_task():
    (task,) = [
        t
        for cfg in ALL_EVAL_CONFIGS.values()
        for t in cfg.tasks
        if t.task_name == tts_eval_tests.TASK_CROSSTALK
    ]
    return task


class TestEvalTask:
    def test_registered_with_the_correctness_eval(self):
        (cfg,) = [
            cfg
            for cfg in ALL_EVAL_CONFIGS.values()
            if any(t.task_name == tts_eval_tests.TASK_CROSSTALK for t in cfg.tasks)
        ]
        assert [t.task_name for t in cfg.tasks] == [
            tts_eval_tests.TASK_CORRECTNESS,
            tts_eval_tests.TASK_CROSSTALK,
        ]
        runner = tts_eval_tests._TASK_RUNNERS[tts_eval_tests.TASK_CROSSTALK]
        assert runner is tts_eval_tests._run_crosstalk_task

    def test_runs_the_test_with_the_task_settings(self, monkeypatch, tmp_path):
        seen = {}

        def fake_live_test(ctx, test_cls, targets):
            seen.update(cls=test_cls, targets=targets)
            return {}

        monkeypatch.setattr(tts_eval_tests, "_run_live_test", fake_live_test)
        ctx = SimpleNamespace(output_path=str(tmp_path))
        tts_eval_tests._run_tts_crosstalk_eval(ctx, _crosstalk_task())
        assert seen["cls"] is crosstalk.TTSCrossTalkTest
        assert seen["targets"] == {
            "rounds": 5,
            "max_wer": 0.2,
            "outdir": str(tmp_path / tts_eval_tests.CROSSTALK_DIR),
        }

    def test_a_leak_fails_the_eval(self, monkeypatch):
        result = {
            "success": False,
            "pass_rate": 97.92,
            "leaks": 1,
            "round_failures": 1,
            "failed_responses": ["r01_t2"],
        }
        monkeypatch.setattr(tts_eval_tests, "_missing_deps", lambda deps: [])
        monkeypatch.setattr(
            tts_eval_tests, "_run_tts_crosstalk_eval", lambda ctx, task: result
        )
        monkeypatch.setattr(tts_eval_tests, "block_id", lambda ctx: None)
        block = tts_eval_tests._run_crosstalk_task(SimpleNamespace(), _crosstalk_task())
        assert block.data["accuracy_check"] is ReportCheckTypes.FAIL
        assert block.data["score"] == 97.92
        assert (block.data["leaks"], block.data["round_failures"]) == (1, 1)
        assert block.data["failed_responses"] == "r01_t2"

    def test_missing_whisper_is_na(self, monkeypatch):
        monkeypatch.setattr(tts_eval_tests, "_missing_deps", lambda deps: deps)
        monkeypatch.setattr(tts_eval_tests, "block_id", lambda ctx: None)
        block = tts_eval_tests._run_crosstalk_task(SimpleNamespace(), _crosstalk_task())
        assert block.data["accuracy_check"] is ReportCheckTypes.NA
        assert "faster_whisper" in block.data["error"]
        assert block.data["leaks"] is None
