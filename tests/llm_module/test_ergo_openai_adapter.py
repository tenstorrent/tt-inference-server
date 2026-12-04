# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""``ergo_openai_adapter``: Ergo's raw replies parse back to the message they render from.

``RAW_REPLIES`` are what the model generates for each message: the checkpoint's chat template
(Amazon-FMR/Ergo-bf16) renders the conversation with the assistant turn, minus the conversation
rendered with the generation prompt. The proxy is driven over HTTP against a fake Dynamo frontend
that streams that text one piece at a time, down to one character per chunk, so every marker
split is covered.
"""

from __future__ import annotations

import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from llm_module.agentic import ergo_openai_adapter as adapter
from workflows.model_spec import load_templates_from_yaml
from workflows.utils import get_repo_root_path

MODEL = "Amazon-FMR/Ergo-bf16"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_balance",
            "description": "Balance of one account.",
            "parameters": {
                "type": "object",
                "properties": {"account_id": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "transfer",
            "description": "Move money.",
            "parameters": {
                "type": "object",
                "properties": {
                    "src": {"type": "string"},
                    "dst": {"type": "string"},
                    "amount": {"type": "number"},
                },
            },
        },
    },
]
USER = [
    {"role": "system", "content": "You are a bank agent."},
    {"role": "user", "content": "Move 5 € to Bob."},
]
CALLS = [
    {
        "id": "c0",
        "type": "function",
        "function": {"name": "get_balance", "arguments": {"account_id": "A-1"}},
    },
    {
        "id": "c1",
        "type": "function",
        "function": {
            "name": "transfer",
            "arguments": '{"src":"A-1","dst":"Bob","amount":5}',
        },
    },
]
CASES = {
    "reasoning_content": (
        {
            "role": "assistant",
            "reasoning_content": "Bob is a payee.\n<think>",
            "content": "Done: 5 € sent.",
        },
        True,
    ),
    "tool_calls": (
        {
            "role": "assistant",
            "reasoning_content": "Check first.",
            "content": "Checking.",
            "tool_calls": CALLS,
        },
        True,
    ),
    "tool_calls_only": (
        {
            "role": "assistant",
            "reasoning_content": "",
            "content": "",
            "tool_calls": CALLS[:1],
        },
        True,
    ),
    "thinking_off": ({"role": "assistant", "content": "Sent <b>5</b> €."}, False),
}
RAW_REPLIES = {
    "reasoning_content": "Bob is a payee.\n<think><ctrl2>Done: 5 € sent.<ctrl100>",
    "tool_calls": (
        'Check first.<ctrl2>Checking.<ctrl3>{"name":"get_balance","arguments":{"account_id":"A-1"}}<ctrl4>'
        '<ctrl3>{"name":"transfer","arguments":{"src":"A-1","dst":"Bob","amount":5}}<ctrl4><ctrl100>'
    ),
    "tool_calls_only": '<ctrl2><ctrl3>{"name":"get_balance","arguments":{"account_id":"A-1"}}<ctrl4><ctrl100>',
    "thinking_off": "Sent <b>5</b> €.<ctrl100>",
}


def expected(message: dict) -> tuple[str, str, list]:
    """reasoning, content and (name, parsed arguments) pairs the parser must recover."""
    calls = [
        (c["function"]["name"], c["function"]["arguments"])
        for c in message.get("tool_calls", [])
    ]
    calls = [(n, json.loads(a) if isinstance(a, str) else a) for n, a in calls]
    return message.get("reasoning_content") or "", message.get("content") or "", calls


class FakeFrontend(BaseHTTPRequestHandler):
    """Dynamo stand-in: replies with `raw` as the message text, streamed `piece` characters at a time."""

    raw = ""
    piece = 1
    requests: list = []

    def do_GET(self):
        self._json(200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeFrontend.requests.append(body)
        if body.get("max_tokens") == -1:
            self._json(400, {"error": {"message": "bad max_tokens"}})
            return
        base = {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": MODEL,
        }
        if not body.get("stream"):
            message = {"role": "assistant", "content": self.raw}
            self._json(
                200,
                dict(
                    base,
                    object="chat.completion",
                    choices=[{"index": 0, "message": message, "finish_reason": "stop"}],
                ),
            )
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        events = [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": ""},
                "finish_reason": None,
            }
        ]
        for at in range(0, len(self.raw), self.piece):
            events.append(
                {
                    "index": 0,
                    "delta": {"content": self.raw[at : at + self.piece]},
                    "finish_reason": None,
                }
            )
        events.append({"index": 0, "delta": {"content": ""}, "finish_reason": "stop"})
        for choice in events:
            self.wfile.write(
                f"data: {json.dumps(dict(base, choices=[choice]))}\n\n".encode()
            )
        usage = {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}
        self.wfile.write(
            f"data: {json.dumps(dict(base, choices=[], usage=usage))}\n\ndata: [DONE]\n\n".encode()
        )

    def _json(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        pass


@pytest.fixture(scope="module")
def proxy():
    """(proxy port) with a fake frontend behind it."""
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeFrontend)
    server = adapter.serve("127.0.0.1", 0, f"http://127.0.0.1:{upstream.server_port}")
    for s in (upstream, server):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    yield server.server_port
    for s in (server, upstream):
        s.shutdown()


def request(
    port: int, method: str, path: str, body: dict | None = None
) -> http.client.HTTPResponse:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request(
        method,
        path,
        body=json.dumps(body) if body else None,
        headers={"Content-Type": "application/json"},
    )
    return conn.getresponse()


def chat_body(thinking: bool, stream: bool) -> dict:
    body = {
        "model": MODEL,
        "messages": USER,
        "tools": TOOLS,
        "tool_choice": "required",
        "stream": stream,
    }
    if not thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return body


def collect_stream(
    response: http.client.HTTPResponse,
) -> tuple[str, str, list, str, list]:
    """reasoning, content, tool calls, finish reason and raw chunks of an SSE reply."""
    reasoning, content, calls, finish, chunks = "", "", [], None, []
    lines = response.read().decode().split("\n")
    assert lines[-3:] == ["data: [DONE]", "", ""]
    for line in lines:
        if not line.startswith("data: {"):
            continue
        chunk = json.loads(line[6:])
        chunks.append(chunk)
        for choice in chunk["choices"]:
            delta = choice["delta"]
            reasoning += delta.get("reasoning_content") or ""
            content += delta.get("content") or ""
            calls += delta.get("tool_calls") or []
            finish = choice["finish_reason"] or finish
    return reasoning, content, calls, finish, chunks


@pytest.mark.parametrize(
    "turn_end", [True, False], ids=["with_ctrl100", "stop_token_hidden"]
)
@pytest.mark.parametrize("case", CASES)
def test_parse_message_round_trips(case, turn_end):
    message, thinking = CASES[case]
    raw = RAW_REPLIES[case]
    assert raw.endswith("<ctrl100>")
    raw = raw if turn_end else raw[: -len("<ctrl100>")]
    parsed, called = adapter.parse_message(
        {"role": "assistant", "content": raw}, thinking
    )
    reasoning, content, calls = expected(message)
    assert (parsed["reasoning_content"] or "") == reasoning
    assert (parsed["content"] or "") == content
    got = [
        (c["function"]["name"], json.loads(c["function"]["arguments"]))
        for c in parsed.get("tool_calls", [])
    ]
    assert got == calls
    assert called == bool(calls)
    assert all(
        c["id"].startswith("call_") and c["type"] == "function"
        for c in parsed.get("tool_calls", [])
    )
    if calls and not content:
        assert parsed["content"] is None


@pytest.mark.parametrize("piece", [1, 2, 3, 7, 1000])
@pytest.mark.parametrize("case", CASES)
def test_stream_through_proxy(proxy, case, piece):
    message, thinking = CASES[case]
    FakeFrontend.raw, FakeFrontend.piece = RAW_REPLIES[case][: -len("<ctrl100>")], piece
    response = request(proxy, "POST", "/v1/chat/completions", chat_body(thinking, True))
    assert response.status == 200
    reasoning, content, calls, finish, chunks = collect_stream(response)
    assert (reasoning, content) == expected(message)[:2]
    assert [
        (c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls
    ] == expected(message)[2]
    assert [c["index"] for c in calls] == list(range(len(calls)))
    assert finish == ("tool_calls" if calls else "stop")
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert chunks[-1]["usage"]["total_tokens"] == 7
    assert all("<ctrl" not in json.dumps(c) for c in chunks)
    sent = FakeFrontend.requests[-1]
    assert (
        sent["skip_special_tokens"] is False
        and "tool_choice" not in sent
        and sent["tools"] == TOOLS
    )


@pytest.mark.parametrize("case", CASES)
def test_non_stream_through_proxy(proxy, case):
    message, thinking = CASES[case]
    FakeFrontend.raw = RAW_REPLIES[case]
    response = request(
        proxy, "POST", "/v1/chat/completions", chat_body(thinking, False)
    )
    assert response.status == 200
    choice = json.loads(response.read())["choices"][0]
    reasoning, content, calls = expected(message)
    assert (
        choice["message"]["reasoning_content"] or "",
        choice["message"]["content"] or "",
    ) == (reasoning, content)
    got = [
        (c["function"]["name"], json.loads(c["function"]["arguments"]))
        for c in choice["message"].get("tool_calls", [])
    ]
    assert got == calls
    assert choice["finish_reason"] == ("tool_calls" if calls else "stop")


def test_passthrough(proxy):
    models = request(proxy, "GET", "/v1/models")
    assert models.status == 200 and json.loads(models.read())["data"][0]["id"] == MODEL
    error = request(
        proxy,
        "POST",
        "/v1/chat/completions",
        dict(chat_body(True, False), max_tokens=-1),
    )
    assert (
        error.status == 400
        and json.loads(error.read())["error"]["message"] == "bad max_tokens"
    )


def test_tool_choice_auto_and_none_kept():
    for choice in ("auto", "none"):
        assert adapter.prepare_request({"tool_choice": choice})["tool_choice"] == choice
    assert "tool_choice" not in adapter.prepare_request(
        {"tool_choice": {"type": "function", "function": {"name": "x"}}}
    )
    assert (
        adapter.prepare_request({"skip_special_tokens": True})["skip_special_tokens"]
        is False
    )


def test_thinking_switches():
    assert adapter.thinking_enabled({})
    assert not adapter.thinking_enabled(
        {"chat_template_kwargs": {"enable_thinking": False}}
    )
    assert not adapter.thinking_enabled(
        {"chat_template_args": {"enable_thinking": False}}
    )
    assert not adapter.thinking_enabled({"thinking": {"type": "disabled"}})


def test_broken_and_truncated_tool_calls_stay_text():
    parsed, called = adapter.parse_message(
        {"content": "r<ctrl2>a<ctrl3>{not json}<ctrl4>b"}, True
    )
    assert (parsed["reasoning_content"], parsed["content"], called) == (
        "r",
        "a{not json}b",
        False,
    )
    parsed, called = adapter.parse_message(
        {"content": 'r<ctrl2><ctrl3>{"name":"get_balance","argu'}, True
    )
    assert (parsed["content"], called) == ('{"name":"get_balance","argu', False)
    parsed, called = adapter.parse_message(
        {"content": 'r<ctrl3>{"name":"f","arguments":{}}<ctrl4>'}, True
    )
    assert (
        parsed["reasoning_content"],
        parsed["tool_calls"][0]["function"]["arguments"],
        called,
    ) == ("r", "{}", True)


def test_text_after_turn_end_and_lone_angle_brackets():
    parsed, _ = adapter.parse_message(
        {"content": "a < b <ctrl<ctrl2>x<y <ctrl100>junk<ctrl3>"}, True
    )
    assert (parsed["reasoning_content"], parsed["content"]) == ("a < b <ctrl", "x<y ")
    parser = adapter.ErgoOutputParser(True)
    assert parser.feed("think<ctr") == [("reasoning", "think")]
    assert parser.feed("l2>ans") == [("content", "ans")]


def test_running_serves_in_a_subprocess_until_exit():
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeFrontend)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    try:
        with adapter.running(f"http://127.0.0.1:{upstream.server_port}") as base_url:
            host, port = base_url.removeprefix("http://").split(":")
            assert host == "127.0.0.1"
            models = request(int(port), "GET", "/v1/models")
            assert (
                models.status == 200
                and json.loads(models.read())["data"][0]["id"] == MODEL
            )
        with pytest.raises(ConnectionRefusedError):
            request(int(port), "GET", "/v1/models")
    finally:
        upstream.shutdown()


def test_ergo_spec_opts_in():
    templates = load_templates_from_yaml(
        get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
    )
    ergo = [s for t in templates if t.weights == [MODEL] for s in t.expand_to_specs()]
    assert ergo and all(s.metadata.get("ergo_openai_adapter") is True for s in ergo)
