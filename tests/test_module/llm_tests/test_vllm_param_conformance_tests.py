# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

"""Tests for the vLLM parameter-conformance spec-test wrappers."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from test_fixtures.conftest import _with_payload_defaults
from test_module._test_common import TestConfig
from test_module.llm_tests import vllm_param_conformance_test
from test_module.llm_tests.vllm_param_conformance_test import (
    DEFAULT_MODEL_NAME,
    VLLMParamConformanceTest,
)
from test_module.test_categorization_system import TestFilter

THINKING_OFF = {"enable_thinking": False}


def _make_test(ctx) -> VLLMParamConformanceTest:
    return VLLMParamConformanceTest(TestConfig({}), {}, ctx=ctx)


def _fake_ctx(*, hf_model_repo=None, model_name=None):
    """Minimal ctx stub carrying only what BaseTest.__init__ touches."""
    model_spec = SimpleNamespace(hf_model_repo=hf_model_repo, model_name=model_name)
    return SimpleNamespace(
        model_spec=model_spec,
        service_port=8000,
        base_url="http://127.0.0.1:8000",
    )


def test_resolve_model_name_uses_hf_model_repo_not_short_name():
    """Regression for #4489: the suite must send the full served name.

    The local vLLM server registers the model under hf_model_repo, so
    returning the short model_name causes a 404 "model does not exist".
    """
    ctx = _fake_ctx(
        hf_model_repo="meta-llama/Llama-3.1-8B-Instruct",
        model_name="Llama-3.1-8B-Instruct",
    )
    test = _make_test(ctx)

    assert test._resolve_model_name() == "meta-llama/Llama-3.1-8B-Instruct"


def test_resolve_model_name_falls_back_to_config_without_ctx():
    test = VLLMParamConformanceTest(TestConfig({"model": "org/some-model"}), {})

    assert test._resolve_model_name() == "org/some-model"


def test_resolve_model_name_defaults_when_unresolved():
    ctx = _fake_ctx(hf_model_repo=None, model_name=None)
    test = _make_test(ctx)

    assert test._resolve_model_name() == DEFAULT_MODEL_NAME


def _suite_command(monkeypatch, tmp_path, targets) -> list[str]:
    """The child pytest command ``_run_pytest_suite`` builds for ``targets``."""
    commands = []

    class _FakeProcess:
        returncode = 0

        async def communicate(self):
            return b"", None

    async def _fake_exec(*command, **kwargs):
        commands.append(list(command))
        report = tmp_path / "parameter_report_vllm_chat_completions.json"
        report.write_text(json.dumps({"results": {}}))
        return _FakeProcess()

    monkeypatch.setattr(
        vllm_param_conformance_test.asyncio, "create_subprocess_exec", _fake_exec
    )
    test = VLLMParamConformanceTest(TestConfig({}), targets, ctx=_fake_ctx())
    asyncio.run(
        test._run_pytest_suite(
            str(tmp_path), "http://127.0.0.1:8000/v1/chat/completions", "org/model"
        )
    )
    return commands[0]


def test_chat_template_kwargs_target_reaches_the_suite(monkeypatch, tmp_path):
    command = _suite_command(
        monkeypatch, tmp_path, {"chat_template_kwargs": THINKING_OFF}
    )

    value = command[command.index("--chat-template-kwargs") + 1]
    assert json.loads(value) == THINKING_OFF


def test_suite_command_has_no_chat_template_kwargs_by_default(monkeypatch, tmp_path):
    command = _suite_command(monkeypatch, tmp_path, {"num_of_devices": 32})

    assert "--chat-template-kwargs" not in command


def test_payload_defaults_fill_only_what_the_test_left_out():
    defaults = {"model": "org/model", "chat_template_kwargs": THINKING_OFF}

    assert _with_payload_defaults({"max_tokens": 5}, defaults) == {
        "max_tokens": 5,
        "model": "org/model",
        "chat_template_kwargs": THINKING_OFF,
    }
    own = {"model": "other", "chat_template_kwargs": {"enable_thinking": True}}
    assert _with_payload_defaults(own, defaults) == own


def test_payload_defaults_skip_unset_options():
    defaults = {"model": None, "chat_template_kwargs": None}

    assert _with_payload_defaults({"max_tokens": 5}, defaults) == {"max_tokens": 5}


def test_payload_defaults_keep_falsy_values():
    defaults = {"stream": False, "n": 0, "chat_template_kwargs": {}}

    assert _with_payload_defaults({"max_tokens": 5}, defaults) == {
        "max_tokens": 5,
        **defaults,
    }


def test_qwen38_flash_next_runs_the_chat_suite_with_thinking_off():
    """The served model thinks by default and the suite reads message.content."""
    suites = (
        TestFilter()
        .filter_by_model("Qwen3.8-Flash-Next")
        .filter_by_device("blackhole_galaxy")
        .filter_prerequisites_by_engine("vLLM")
        .get_tests()
    )

    assert [suite["id"] for suite in suites] == ["qwen3.8-flash-next-blackhole_galaxy"]
    cases = {case["name"]: case for case in suites[0]["test_cases"]}
    # LLM suites run bare vllm serve, which has no /tt-liveness route.
    assert "DeviceLivenessTest" not in cases
    chat_suite = cases["VLLMParamConformanceTest"]
    assert chat_suite["enabled"]
    assert chat_suite["targets"]["chat_template_kwargs"] == THINKING_OFF
