# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Chat API smoke test of a running Qwen3.8-Flash-Next server (the spec's reasoning and tool-call parsers).

Checks what a client of the served model sees, streaming and not: the thinking comes back in the message's
``reasoning`` field and the answer in ``content``, with no ``<think>`` / ``</think>`` tag in the answer, and a tool
call comes back as structured ``tool_calls`` (name and JSON arguments) rather than as ``<tool_call>`` text. A full
tool-call cycle (tools -> tool call -> tool result -> the model's answer from that result) checks that the parsed call
and the result go back through the chat template as an agentic eval sends them.

Needs a server started from the spec (run.py --workflow server); skipped otherwise. Point it at the server with
QWEN38_SERVER_URL, e.g.

    QWEN38_SERVER_URL=http://localhost:8000 pytest tests/test_qwen38_flash_next_chat_api.py -v

The requests ask for reasoning_effort "low" (the spec's default is "xhigh") so that the thinking stays short.
"""

from __future__ import annotations

import json
import os
import urllib.request

import pytest

SERVER_URL = os.environ.get("QWEN38_SERVER_URL", "").rstrip("/")
TIMEOUT_S = 1800  # a decode step is about 0.5 s on the Galaxy
MAX_TOKENS = 1536  # with the prompt, within the spec's max_model_len of 2048
TAGS = ("<think>", "</think>")
TOOL_TAGS = ("<tool_call>", "</tool_call>", "<function=")

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "The city name"}},
            "required": ["city"],
        },
    },
}

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.e2e,
    pytest.mark.galaxy,
    pytest.mark.skipif(not SERVER_URL, reason="QWEN38_SERVER_URL is not set (needs a running server)"),
]


def _post(path, body):
    request = urllib.request.Request(
        SERVER_URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(request, timeout=TIMEOUT_S)


@pytest.fixture(scope="module")
def model():
    with urllib.request.urlopen(SERVER_URL + "/v1/models", timeout=60) as r:
        return json.load(r)["data"][0]["id"]


def _request(model, content, tools=None, stream=False):
    """content: the user's message, or the whole conversation (a list of messages)."""
    messages = [{"role": "user", "content": content}] if isinstance(content, str) else content
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "chat_template_kwargs": {"reasoning_effort": "low"},
        "stream": stream,
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    return body


def _complete(model, content, tools=None):
    """Non-streaming -> (choice, message)."""
    with _post("/v1/chat/completions", _request(model, content, tools)) as r:
        choice = json.load(r)["choices"][0]
    return choice, choice["message"]


def _stream(model, content, tools=None):
    """Streaming -> (finish_reason, [(kind, text)] in arrival order, {index: {"name", "arguments"}})."""
    parts, calls, finish = [], {}, None
    with _post("/v1/chat/completions", _request(model, content, tools, stream=True)) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            choices = json.loads(line[len("data: ") :]).get("choices") or [{}]  # a usage chunk has none
            choice = choices[0]
            delta = choice.get("delta") or {}
            for kind in ("reasoning", "content"):
                if delta.get(kind):
                    parts.append((kind, delta[kind]))
            for call in delta.get("tool_calls") or []:
                acc = calls.setdefault(call["index"], {"name": "", "arguments": ""})
                function = call.get("function") or {}
                acc["name"] += function.get("name") or ""
                acc["arguments"] += function.get("arguments") or ""
            finish = choice.get("finish_reason") or finish
    return finish, parts, calls


def _assert_no_tags(text, tags=TAGS):
    for tag in tags:
        assert tag not in text, f"{tag!r} leaked into {text[:200]!r}"


def test_reasoning_is_separated_from_content(model):
    choice, message = _complete(model, "What is 17 + 25? Answer with the number only.")
    assert choice["finish_reason"] == "stop"
    assert (message.get("reasoning") or "").strip(), "no reasoning returned"
    assert (message.get("content") or "").strip(), "no answer returned"
    _assert_no_tags(message["content"])
    _assert_no_tags(message["reasoning"])
    assert "42" in message["content"]


def test_streamed_reasoning_is_separated_from_content(model):
    finish, parts, _ = _stream(model, "What is 17 + 25? Answer with the number only.")
    assert finish == "stop"
    kinds = [kind for kind, _ in parts]
    assert "reasoning" in kinds, "no reasoning delta"
    assert "content" in kinds, "no content delta"
    assert kinds.index("reasoning") < kinds.index("content"), "content arrived before the reasoning"
    reasoning = "".join(text for kind, text in parts if kind == "reasoning")
    content = "".join(text for kind, text in parts if kind == "content")
    _assert_no_tags(content)
    _assert_no_tags(reasoning)
    assert "42" in content


def test_tool_call_is_structured(model):
    choice, message = _complete(model, "What is the weather in Belgrade right now?", tools=[WEATHER_TOOL])
    assert choice["finish_reason"] == "tool_calls"
    [call] = message.get("tool_calls") or [None]
    assert call is not None, f"no tool_calls; content: {message.get('content')!r}"
    assert call["type"] == "function" and call["function"]["name"] == "get_weather"
    assert "belgrade" in json.loads(call["function"]["arguments"])["city"].lower()
    _assert_no_tags(message.get("content") or "", TAGS + TOOL_TAGS)


def test_streamed_tool_call_is_structured(model):
    finish, parts, calls = _stream(model, "What is the weather in Belgrade right now?", tools=[WEATHER_TOOL])
    assert finish == "tool_calls"
    assert list(calls) == [0], f"expected one tool call, got {calls}"
    assert calls[0]["name"] == "get_weather"
    assert "belgrade" in json.loads(calls[0]["arguments"])["city"].lower()
    _assert_no_tags("".join(text for kind, text in parts if kind == "content"), TAGS + TOOL_TAGS)


@pytest.mark.parametrize("stream", [False, True], ids=["answer", "streamed_answer"])
def test_tool_call_cycle(model, stream):
    """Request with tools -> parsed call -> tool result -> the model answers from the result (a value it cannot
    know otherwise), with no tag or further call in the answer."""
    conversation = [{"role": "user", "content": "What is the weather in Belgrade right now?"}]
    choice, message = _complete(model, conversation, tools=[WEATHER_TOOL])
    assert choice["finish_reason"] == "tool_calls"
    [call] = message["tool_calls"]
    assert call["function"]["name"] == "get_weather"

    result = {"city": "Belgrade", "temperature_c": 13, "condition": "light rain"}
    conversation += [
        {
            "role": "assistant",
            "content": message.get("content") or "",
            "reasoning": message.get("reasoning"),
            "tool_calls": [call],
        },
        {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)},
    ]
    if stream:
        finish, parts, calls = _stream(model, conversation, tools=[WEATHER_TOOL])
        answer = "".join(text for kind, text in parts if kind == "content")
        assert not calls, f"called a tool again: {calls}"
    else:
        choice, message = _complete(model, conversation, tools=[WEATHER_TOOL])
        finish, answer = choice["finish_reason"], message.get("content") or ""
        assert not message.get("tool_calls"), f"called a tool again: {message['tool_calls']}"
    assert finish == "stop"
    assert "13" in answer and "rain" in answer.lower(), f"answer does not use the tool result: {answer!r}"
    _assert_no_tags(answer, TAGS + TOOL_TAGS)
