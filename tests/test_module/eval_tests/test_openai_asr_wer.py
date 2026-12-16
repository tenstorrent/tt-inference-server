# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The vLLM LibriSpeech WER client's requests (no server)."""

from __future__ import annotations

import asyncio
import json

import aiohttp
import pytest

from test_module.eval_tests import openai_asr_wer


class _Response:
    def __init__(self, text, status=200):
        self.status = status
        self._text = text

    async def json(self):
        return {"text": self._text}

    async def text(self):
        return self._text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _Session:
    def __init__(self, calls, status):
        self._calls = calls
        self._status = status

    def post(self, url, **kwargs):
        self._calls.append((url, kwargs))
        wav = {f[0]["name"]: f[2] for f in kwargs["data"]._fields}["file"]
        return _Response(f"text of {wav.decode()}", self._status)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


@pytest.fixture
def server(monkeypatch):
    calls = []

    def install(status=200):
        monkeypatch.setattr(
            aiohttp, "ClientSession", lambda **kwargs: _Session(calls, status)
        )
        return calls

    return install


def test_replies_come_back_in_input_order(server):
    calls = server()
    wavs = [b"a", b"b", b"c"]

    texts = asyncio.run(openai_asr_wer.transcribe_all("http://h", "m", wavs, 2))

    assert texts == ["text of a", "text of b", "text of c"]
    assert [url for url, _ in calls] == ["http://h/v1/audio/transcriptions"] * 3
    fields = {f[0]["name"]: f[2] for f in calls[0][1]["data"]._fields}
    assert fields["model"] == "m"
    assert fields["temperature"] == "0"


def test_a_failed_request_fails_the_eval(server):
    server(status=500)

    with pytest.raises(RuntimeError, match="transcription failed: 500"):
        asyncio.run(openai_asr_wer.transcribe_all("http://h", "m", [b"a"], 1))


def test_language_prompt_and_auth_go_with_each_clip(server):
    calls = server()

    asyncio.run(
        openai_asr_wer.transcribe_all(
            "http://h",
            "m",
            [b"a", b"b"],
            1,
            languages=["en", None],
            prompts=[None, "Qwen, Tenstorrent"],
            headers={"Authorization": "Bearer k"},
        )
    )

    first = {f[0]["name"]: f[2] for f in calls[0][1]["data"]._fields}
    second = {f[0]["name"]: f[2] for f in calls[1][1]["data"]._fields}
    assert first["language"] == "en" and "prompt" not in first
    assert second["prompt"] == "Qwen, Tenstorrent" and "language" not in second
    assert calls[0][1]["headers"] == {"Authorization": "Bearer k"}


@pytest.mark.parametrize(
    "limit, total, expected",
    [(None, 50, 50), (0.2, 50, 10), (0.001, 50, 1), (7, 50, 7), (500, 50, 50)],
)
def test_a_limit_below_one_is_a_fraction(limit, total, expected):
    assert openai_asr_wer.resolve_limit(limit, total) == expected


def test_tasks_resolve_by_prefix():
    assert openai_asr_wer.runner_for("librispeech_test_other") is (
        openai_asr_wer.librispeech
    )
    assert openai_asr_wer.runner_for("fleurs_multi12") is openai_asr_wer.fleurs
    with pytest.raises(ValueError, match="no ASR dataset"):
        openai_asr_wer.runner_for("common_voice_en")


def test_main_writes_the_summary_and_predictions(tmp_path, monkeypatch):
    def fake(base_url, model, task_name, concurrency, limit, options):
        assert (base_url, model, task_name, concurrency, limit, options) == (
            "http://h", "m", "fake_x", 4, 0.5, {"send_language": True},
        )  # fmt: skip
        return {
            "metric": "wer",
            "wer": 3.5,
            "samples": 1,
            "predictions": [{"reference": "a b", "hypothesis": "a c"}],
        }

    monkeypatch.setitem(openai_asr_wer.DATASETS, "fake_", fake)
    out = tmp_path / "asr" / "fake_x.json"

    openai_asr_wer.main(
        ["--base-url", "http://h", "--model", "m", "--task", "fake_x",
         "--concurrency", "4", "--limit", "0.5",
         "--options", '{"send_language": true}', "--out", str(out)]
    )  # fmt: skip

    assert json.loads(out.read_text()) == {
        "task": "fake_x", "metric": "wer", "wer": 3.5, "samples": 1,
    }  # fmt: skip
    rows = out.with_suffix(".predictions.jsonl").read_text().splitlines()
    assert [json.loads(r) for r in rows] == [{"reference": "a b", "hypothesis": "a c"}]


def test_edit_distance_counts_substitutions_insertions_and_deletions():
    assert openai_asr_wer.edit_distance("kitten", "sitting") == 3
    assert openai_asr_wer.edit_distance([], ["a"]) == 1
    assert openai_asr_wer.edit_distance(["a", "b"], ["a", "b"]) == 0


def test_error_rate_is_corpus_level_by_words_or_characters():
    refs, hyps = ["the cat sat", "a dog"], ["the cat sat down", "a log"]
    # 1 insertion + 1 substitution over 5 reference words.
    assert openai_asr_wer.error_rate(refs, hyps, by_char=False) == 40.0
    # Spaces are dropped before splitting into characters.
    assert openai_asr_wer.error_rate(["你好 世界"], ["你好世介"], by_char=True) == 25.0


def test_fleurs_tasks_match_the_model_card_rows():
    assert openai_asr_wer.FLEURS_TASKS["fleurs_en"] == ("en_us",)
    assert len(openai_asr_wer.FLEURS_12) == 12
    assert {c.split("_")[0] for c in openai_asr_wer.FLEURS_12} == {
        "en", "cmn", "yue", "ar", "de", "es", "fr", "it", "ja", "ko", "pt", "ru",
    }  # fmt: skip
    assert openai_asr_wer.fleurs_language("cmn_hans_cn") == "zh"
    assert openai_asr_wer.fleurs_language("es_419") == "es"


def test_fleurs_macro_averages_languages(monkeypatch):
    rows = {
        "en_us": ([b"e"], ["hello world"], ["hello word"]),
        "cmn_hans_cn": ([b"z"], ["你好"], ["你好"]),
    }
    sent = []

    async def transcribe(base_url, model, wavs, concurrency, *, languages, headers):
        sent.append((wavs, languages))
        config = {b"e": "en_us", b"z": "cmn_hans_cn"}[wavs[0]]
        return rows[config][2]

    monkeypatch.setattr(
        openai_asr_wer, "load_fleurs", lambda config, limit: rows[config][:2]
    )
    monkeypatch.setitem(
        openai_asr_wer.FLEURS_TASKS, "fleurs_two", ("en_us", "cmn_hans_cn")
    )
    monkeypatch.setattr(openai_asr_wer, "transcribe_all", transcribe)
    monkeypatch.setattr(openai_asr_wer, "fleurs_normalizer", lambda config: str.lower)

    summary = openai_asr_wer.fleurs(
        "http://h", "m", "fleurs_two", 2, options={"send_language": True}
    )

    assert [languages for _, languages in sent] == [["en"], ["zh"]]
    assert summary["per_language"] == {
        "en_us": {"metric": "wer", "value": 50.0, "samples": 1},
        "cmn_hans_cn": {"metric": "cer", "value": 0.0, "samples": 1},
    }
    assert summary["metric"] == "wer" and summary["wer"] == 25.0
    assert len(summary["predictions"]) == 2


def test_fleurs_sends_no_language_by_default(monkeypatch):
    sent = []

    async def transcribe(base_url, model, wavs, concurrency, *, languages, headers):
        sent.extend(languages)
        return ["你好"]

    monkeypatch.setattr(
        openai_asr_wer, "load_fleurs", lambda config, limit: ([b"z"], ["你好"])
    )
    monkeypatch.setattr(openai_asr_wer, "transcribe_all", transcribe)
    monkeypatch.setattr(openai_asr_wer, "fleurs_normalizer", lambda config: str.lower)

    summary = openai_asr_wer.fleurs("http://h", "m", "fleurs_zh", 1)

    assert sent == [None]
    assert summary["metric"] == "cer" and summary["cer"] == 0.0
