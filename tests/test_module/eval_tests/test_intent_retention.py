# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Flat intention retention: judge client, label parsing, scoring, extraction."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from test_module.eval_tests import intent_retention, openai_asr_wer


def _labels(*labels):
    return json.dumps(
        {"labels": [{"id": i, "label": label} for i, label in enumerate(labels, 1)]}
    )


def test_labels_parse_in_intention_order_around_fences_and_thinking():
    reply = (
        "<think>id 2 first?</think>```json\n"
        '{"labels": [{"id": 2, "label": "Omitted"}, {"id": 1, "label": "retained"}]}'
        "\n```"
    )
    assert intent_retention.parse_labels(reply, 2) == ["retained", "omitted"]


@pytest.mark.parametrize(
    "reply",
    [
        _labels("retained"),  # an id missing
        _labels("retained", "lost"),  # an unknown label
        '{"verdict": "fine"}',  # no labels
        "all retained",  # no JSON
    ],
)
def test_labels_must_cover_every_intention_with_a_known_label(reply):
    with pytest.raises(ValueError):
        intent_retention.parse_labels(reply, 2)


def test_the_judge_sees_numbered_intentions_and_is_asked_again_once():
    calls = []

    def chat_fn(messages):
        calls.append(messages)
        return "sorry" if len(calls) == 1 else _labels("retained", "changed")

    labels = intent_retention.judge_transcript(
        'Open "a.txt"', ["Open the file.", "Use a.txt."], "open a dot txt",
        chat_fn=chat_fn,
    )  # fmt: skip

    assert labels == ["retained", "changed"]
    prompt = calls[0][1]["content"]
    assert "1. Open the file.\n2. Use a.txt." in prompt
    assert prompt.endswith("Transcript:\nopen a dot txt")


def test_two_unparseable_replies_leave_every_intention_unresolved():
    labels = intent_retention.judge_transcript(
        "x", ["a", "b"], "x", chat_fn=lambda messages: "no"
    )
    assert labels == ["unresolved", "unresolved"]


def test_flat_retention_is_an_interval_over_unresolved():
    labels = ["retained", "changed", "omitted", "unresolved"]
    assert intent_retention.flat_retention(labels) == (0.25, 0.5)


def test_retention_judges_each_distinct_transcript_once_with_bounded_concurrency():
    items = [
        {"task_id": "t1", "reference": "r1", "hypothesis": "same"},
        {"task_id": "t1", "reference": "r1", "hypothesis": " same "},
        {"task_id": "t1", "reference": "r1", "hypothesis": "other"},
        {"task_id": "t2", "reference": "r2", "hypothesis": "a"},
        {"task_id": "t2", "reference": "r2", "hypothesis": "b"},
        {"task_id": "t3", "reference": "r3", "hypothesis": "no intentions"},
    ]
    intentions = {"t1": ["i1", "i2"], "t2": ["j1"]}
    replies = {
        ("t1", "same"): _labels("retained", "retained"),
        ("t1", "other"): _labels("retained", "omitted"),
        ("t2", "a"): _labels("unresolved"),
        ("t2", "b"): _labels("changed"),
    }
    in_flight = peak = 0
    lock = threading.Lock()

    def chat_fn(messages):
        nonlocal in_flight, peak
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
        time.sleep(0.02)
        with lock:
            in_flight -= 1
        text = messages[1]["content"]
        task = "t1" if "i1" in text else "t2"
        return replies[(task, text.rsplit("\n", 1)[1])]

    result = intent_retention.score_retention(
        items, intentions, concurrency=2, chat_fn=chat_fn
    )

    assert result["judge_calls"] == 4
    assert peak <= 2
    # Per transcript: 1, 1, 0.5, [0, 1], 0 -> mean 2.5/5, upper 3.5/5.
    assert result["retention"] == pytest.approx(50.0)
    assert result["retention_upper"] == pytest.approx(70.0)
    assert result["retention_samples"] == 5
    assert result["intention_labels"] == {
        "retained": 5, "changed": 1, "omitted": 1, "unresolved": 1,
    }  # fmt: skip
    assert items[1]["labels"] == ["retained", "retained"]
    assert "labels" not in items[5]


def test_retention_without_a_judge_key_raises(monkeypatch):
    monkeypatch.delenv(intent_retention.JUDGE_API_KEY_ENV, raising=False)
    with pytest.raises(intent_retention.JudgeError, match="JUDGE_API_KEY"):
        intent_retention.score_retention(
            [{"task_id": "t", "reference": "r", "hypothesis": "h"}], {"t": ["i"]}
        )


def _http_error(code, retry_after=None):
    headers = {"Retry-After": retry_after} if retry_after else {}
    return urllib.error.HTTPError("http://j", code, "err", headers, None)


def _chat(post, sleeps):
    return intent_retention.chat(
        [{"role": "user", "content": "hi"}],
        base_url="http://j/v1",
        model="judge",
        api_key="k",
        post=post,
        sleep=sleeps.append,
    )


def test_chat_retries_rate_limits_and_server_errors():
    errors = [_http_error(429, "7"), _http_error(503), TimeoutError()]
    sleeps = []

    def post(url, payload, headers, timeout):
        if errors:
            raise errors.pop(0)
        return {"choices": [{"message": {"content": "ok"}}]}

    assert _chat(post, sleeps) == "ok"
    assert len(sleeps) == 3 and sleeps[0] == 7.0


def test_chat_fails_fast_on_a_refused_key_and_gives_up_eventually():
    def refused(url, payload, headers, timeout):
        raise _http_error(401)

    sleeps = []
    with pytest.raises(intent_retention.JudgeError, match="401"):
        _chat(refused, sleeps)
    assert sleeps == []

    def down(url, payload, headers, timeout):
        raise _http_error(502)

    with pytest.raises(intent_retention.JudgeError, match="6 times"):
        _chat(down, sleeps)
    assert len(sleeps) == intent_retention.MAX_ATTEMPTS - 1


def test_chat_posts_an_openai_request_at_temperature_zero():
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["auth"] = self.headers["Authorization"]
            seen["body"] = json.loads(
                self.rfile.read(int(self.headers["Content-Length"]))
            )
            body = json.dumps({"choices": [{"message": {"content": "hi"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        reply = intent_retention.chat(
            [{"role": "user", "content": "hello"}],
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            model="judge-model",
            api_key="k",
        )
    finally:
        server.shutdown()

    assert reply == "hi"
    assert seen["path"] == "/v1/chat/completions"
    assert seen["auth"] == "Bearer k"
    assert seen["body"]["model"] == "judge-model"
    assert seen["body"]["temperature"] == 0


def test_extraction_resumes_and_flags_unquoted_values(tmp_path):
    references = tmp_path / "references.json"
    references.write_text(json.dumps({"tasks": {
        "t1": {"instruction": 'Rename "a.txt" to "b.txt".'},
        "t2": {"instruction": "Close the window."},
        "t3": {"instruction": "Mute the volume."},
    }}))  # fmt: skip
    out = tmp_path / "intentions.json"
    out.write_text(json.dumps({"tasks": {
        "t2": {"instruction": "Close the window.", "intentions": ["Kept."]},
        "t3": {"instruction": "Older wording.", "intentions": ["Stale."]},
    }}))  # fmt: skip
    asked = []

    def chat_fn(messages):
        asked.append(messages[1]["content"])
        if "a.txt" in messages[1]["content"]:
            return '{"intentions": ["Rename the file a.txt.", "Name it b"]}'
        return '{"intentions": ["Mute the volume."]}'

    summary = intent_retention.extract_all(
        references, out, chat_fn=chat_fn, model="judge"
    )

    doc = json.loads(out.read_text())
    assert sorted(asked) == ["Mute the volume.", 'Rename "a.txt" to "b.txt".']
    assert list(doc["tasks"]) == ["t1", "t2", "t3"]
    assert doc["tasks"]["t2"]["intentions"] == ["Kept."]
    assert doc["tasks"]["t3"]["intentions"] == ["Mute the volume."]
    assert "b.txt" in doc["tasks"]["t1"]["review"]
    assert summary == {"tasks": 3, "review": ["t1"]}
    assert doc["source"]["model"] == "judge"


def test_spoken_osworld_uses_only_intentions_of_unchanged_instructions(
    tmp_path, monkeypatch
):
    references = tmp_path / "references.json"
    references.write_text(json.dumps({"tasks": {
        "t1": {"instruction": "A"}, "t2": {"instruction": "B"},
    }}))  # fmt: skip
    intentions = tmp_path / "intentions.json"
    intentions.write_text(json.dumps({"tasks": {
        "t1": {"instruction": "A", "intentions": ["a"]},
        "t2": {"instruction": "B changed", "intentions": ["b"]},
        "t9": {"instruction": "Z", "intentions": ["z"]},
    }}))  # fmt: skip
    monkeypatch.setattr(openai_asr_wer, "SPOKEN_OSWORLD_REFERENCES", references)
    monkeypatch.setattr(openai_asr_wer, "SPOKEN_OSWORLD_INTENTIONS", intentions)

    assert openai_asr_wer.spoken_osworld_intentions() == {"t1": ["a"]}


def test_a_failing_judge_leaves_retention_empty_with_the_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(
        openai_asr_wer, "spoken_osworld_intentions", lambda: {"t1": ["a"]}
    )
    monkeypatch.delenv(intent_retention.JUDGE_API_KEY_ENV, raising=False)
    monkeypatch.setenv(intent_retention.JUDGE_MODEL_ENV, "judge-x")
    predictions = [{"task_id": "t1", "reference": "A", "hypothesis": "a"}]

    result = openai_asr_wer._retention(predictions, {})

    assert result["retention"] is None
    assert "JUDGE_API_KEY" in result["retention_error"]
    assert result["judge_model"] == "judge-x"

    monkeypatch.setattr(openai_asr_wer, "spoken_osworld_intentions", lambda: {})
    assert openai_asr_wer._retention(predictions, {})["retention_error"] == (
        "no intentions extracted"
    )


def test_judge_concurrency_comes_from_the_task_options(monkeypatch):
    seen = {}

    def score(predictions, intentions, concurrency):
        seen["concurrency"] = concurrency
        return {"retention": 80.0}

    monkeypatch.setattr(
        openai_asr_wer, "spoken_osworld_intentions", lambda: {"t1": ["a"]}
    )
    monkeypatch.setattr(intent_retention, "score_retention", score)

    result = openai_asr_wer._retention([], {"judge_concurrency": 2})

    assert seen["concurrency"] == 2
    assert result["retention"] == 80.0
