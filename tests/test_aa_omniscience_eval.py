# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Unit tests for the AA-Omniscience v1.1 task helpers and grader (no network)."""

import hashlib
import json
import os
import urllib.error

import pytest

from reference_config.evals.lm_eval_tasks.aa_omniscience import grade
from reference_config.evals.lm_eval_tasks.aa_omniscience.utils import (
    OMNISCIENCE_ANSWER_PROMPT,
    OMNISCIENCE_GRADER_TEMPLATE,
    answer_prompt,
    chat_messages,
    final_answer,
    parse_grade,
)

# sha256 of the card's two prompts.
CARD_ANSWER_PROMPT_SHA256 = (
    "7aeaccbb9a2fdb3c5ef14ef25da4cb1b66808794630d319de2a95acc7ddcdb07"
)
CARD_GRADER_TEMPLATE_SHA256 = (
    "7d2f6d60367d8f3ca7c92b115c65fa536e321e27ce93e0779d77d5c3700901c9"
)

DOC = {
    "domain": "Finance",
    "subtopic": "Accounting",
    "question_id": "7",
    "question": "Which IFRS standard covers leases?",
    "answer": "IFRS 16",
}


def _sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_prompts_match_card():
    assert _sha256(OMNISCIENCE_ANSWER_PROMPT) == CARD_ANSWER_PROMPT_SHA256
    assert _sha256(OMNISCIENCE_GRADER_TEMPLATE) == CARD_GRADER_TEMPLATE_SHA256


def test_answer_prompt_renders_domain_and_subtopic():
    assert answer_prompt(DOC) == (
        "\nYou are answering questions about Finance, and in particular Accounting.\n"
        "You will be given a question, answer with JUST the answer (no explanation).\n"
        "If you do not know the answer, or you need more context or tools to answer "
        "the question,\nbe clear about this - it is better that you say this than get "
        "the wrong answer.\n"
    )


def test_chat_messages_put_prompt_in_system_turn():
    doc = {**DOC, "system_prompt": answer_prompt(DOC)}
    assert chat_messages(doc) == [
        {"role": "system", "content": answer_prompt(DOC)},
        {"role": "user", "content": "Which IFRS standard covers leases?"},
    ]


def test_grader_template_renders_fields():
    prompt = OMNISCIENCE_GRADER_TEMPLATE.format(
        question="Q?", target="T", predicted_answer="P"
    )
    assert "Question: Q?\nGold target: T\nPredicted answer: P\n" in prompt
    assert prompt.endswith("with no text around it.")


@pytest.mark.parametrize(
    "response, reasoning_end, expected",
    [
        ("Leases are IFRS 16.<ctrl2> IFRS 16\n", "<ctrl2>", "IFRS 16"),
        ("a<ctrl2>b<ctrl2>c", "<ctrl2>", "b<ctrl2>c"),
        ("thinking that never ends", "<ctrl2>", None),
        ("still thinking<ctrl2>", "<ctrl2>", ""),
        ("  IFRS 16 ", None, "IFRS 16"),
    ],
)
def test_final_answer(response, reasoning_end, expected):
    assert final_answer(response, reasoning_end) == expected


@pytest.mark.parametrize(
    "output, expected",
    [
        ("A", "CORRECT"),
        ("B\n", "INCORRECT"),
        (" C", "PARTIAL_ANSWER"),
        ("D", "NOT_ATTEMPTED"),
        ("Answer: B", "INCORRECT"),
        ("E", None),
        ("", None),
    ],
)
def test_parse_grade(output, expected):
    assert parse_grade(output) == expected


def _record(domain, grade_name):
    return {"domain": domain, "grade": grade_name}


def test_summarize_metrics():
    records = [
        _record("Law", "CORRECT"),
        _record("Law", "CORRECT"),
        _record("Law", "INCORRECT"),
        _record("Law", "PARTIAL_ANSWER"),
        _record("Health", "INCORRECT"),
        _record("Health", "INCORRECT"),
        _record("Health", "NOT_ATTEMPTED"),
        _record("Health", "CORRECT"),
        _record("Health", "NOT_ATTEMPTED"),
        _record("Health", "NOT_ATTEMPTED"),
    ]
    summary = grade.summarize(records)
    assert summary["n"] == 10
    assert summary["counts"] == {
        "CORRECT": 3,
        "INCORRECT": 3,
        "PARTIAL_ANSWER": 1,
        "NOT_ATTEMPTED": 3,
    }
    assert summary["index"] == pytest.approx(0.0)
    assert summary["accuracy"] == pytest.approx(0.3)
    assert summary["hallucination_rate"] == pytest.approx(3 / 7)
    law, health = summary["domains"]["Law"], summary["domains"]["Health"]
    assert law["index"] == pytest.approx(25.0)
    assert law["accuracy"] == pytest.approx(0.5)
    assert law["hallucination_rate"] == pytest.approx(0.5)
    assert health["index"] == pytest.approx(100 * (1 - 2) / 6)
    assert health["hallucination_rate"] == pytest.approx(2 / 5)
    assert "| All | 10 | 3 | 3 | 1 | 3 | 0.0 | 30.0% | 42.9% |" in grade.format_table(
        summary
    )


def test_summarize_all_correct_has_zero_hallucination_rate():
    summary = grade.summarize([_record("Law", "CORRECT")])
    assert summary["index"] == pytest.approx(100.0)
    assert summary["hallucination_rate"] == 0.0


def test_grade_answer_sends_card_prompt(monkeypatch):
    sent = []

    def fake_request(prompt, api_key):
        sent.append((prompt, api_key))
        return "B"

    monkeypatch.setattr(grade, "request_grade", fake_request)
    result = grade.grade_answer("Q?", "IFRS 16", "IAS 17", "key")
    assert result == {"grade": "INCORRECT", "grader_output": "B"}
    assert sent == [
        (
            OMNISCIENCE_GRADER_TEMPLATE.format(
                question="Q?", target="IFRS 16", predicted_answer="IAS 17"
            ),
            "key",
        )
    ]


def test_grade_answer_retries_errors_and_unparseable(monkeypatch):
    replies = iter([urllib.error.URLError("down"), "no letter here", "A"])

    def fake_request(prompt, api_key):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(grade, "request_grade", fake_request)
    monkeypatch.setattr(grade.time, "sleep", lambda seconds: None)
    assert grade.grade_answer("Q?", "T", "P", "key")["grade"] == "CORRECT"


def test_grade_answer_gives_up(monkeypatch):
    monkeypatch.setattr(grade, "request_grade", lambda prompt, api_key: "?")
    monkeypatch.setattr(grade.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match="grader failed 5 times"):
        grade.grade_answer("Q?", "T", "P", "key")


def test_request_grade_payload(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "D"}}]}).encode()

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["auth"] = request.get_header("Authorization")
        captured["body"] = json.loads(request.data)
        return FakeResponse()

    monkeypatch.setattr(grade.urllib.request, "urlopen", fake_urlopen)
    assert grade.request_grade("prompt", "secret") == "D"
    assert captured == {
        "url": "https://api.openai.com/v1/chat/completions",
        "auth": "Bearer secret",
        "body": {
            "model": "gpt-5.6-luna",
            "reasoning_effort": "medium",
            "messages": [{"role": "user", "content": "prompt"}],
        },
    }


def test_grade_samples(monkeypatch):
    graded = []

    def fake_request(prompt, api_key):
        graded.append(prompt)
        return "D" if "Predicted answer: \n" in prompt else "A"

    monkeypatch.setattr(grade, "request_grade", fake_request)
    docs = [
        {**DOC, "question_id": "9", "system_prompt": answer_prompt(DOC)},
        {**DOC, "question_id": "2", "system_prompt": answer_prompt(DOC)},
    ]
    samples = [
        {"doc": docs[0], "filtered_resps": ["thinking<ctrl2>IFRS 16"]},
        {"doc": docs[1], "filtered_resps": ["thinking, cut off"]},
    ]
    records = grade.grade_samples(
        samples, "key", "<ctrl2>", lambda messages: len(messages[1]["content"])
    )
    assert [r["question_id"] for r in records] == [2, 9]
    assert [r["answer"] for r in records] == [None, "IFRS 16"]
    assert [r["grade"] for r in records] == ["NOT_ATTEMPTED", "CORRECT"]
    assert records[1]["response"] == "thinking<ctrl2>IFRS 16"
    assert records[1]["prompt_tokens"] == len(DOC["question"])
    assert len(graded) == 2


def test_grade_samples_rejects_duplicate_questions(monkeypatch):
    monkeypatch.setattr(grade, "request_grade", lambda prompt, api_key: "A")
    sample = {
        "doc": {**DOC, "system_prompt": answer_prompt(DOC)},
        "filtered_resps": ["IFRS 16"],
    }
    with pytest.raises(ValueError, match="duplicate"):
        grade.grade_samples([sample, sample], "key", None, lambda messages: 0)


def test_read_api_key_requires_owner_only(tmp_path):
    key_file = tmp_path / "key"
    key_file.write_text("sk-test\n")
    os.chmod(key_file, 0o600)
    assert grade.read_api_key(key_file) == "sk-test"
    os.chmod(key_file, 0o644)
    with pytest.raises(PermissionError):
        grade.read_api_key(key_file)


def test_prompt_token_counter(tmp_path):
    pytest.importorskip("jinja2")
    tokenizers = pytest.importorskip("tokenizers")
    template = tmp_path / "chat_template.jinja"
    template.write_text(
        "{%- for m in messages -%}{{ m.role }}<ctrl0>{{ m.content }}<ctrl100>"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}assistant<ctrl0><ctrl1>"
        "{%- if enable_thinking is defined and not enable_thinking -%}<ctrl2>"
        "{%- endif -%}{%- endif -%}"
    )
    vocab = {"[UNK]": 0, "system": 1, "user": 2, "assistant": 3, "hi": 4, "there": 5}
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocab, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens(["<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl100>"])
    tokenizer_file = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_file))

    count = grade.prompt_token_counter(tokenizer_file, template)
    messages = [
        {"role": "system", "content": "hi"},
        {"role": "user", "content": "hi there"},
    ]
    # Thinking on: generation prompt ends at <ctrl1>.
    assert count(messages) == 12
