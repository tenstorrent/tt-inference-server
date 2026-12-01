# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Standalone tt-tts numbers test: what it sends and its exit code."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from test_module.eval_tests.tts_correctness_test import TTSCorrectnessTest
from test_module.tts_tests import tts_numbers_test as numbers


@pytest.fixture
def stub(monkeypatch):
    """Stub the correctness run; record each test it is asked to run."""
    stub = SimpleNamespace(tests=[], success=True)

    async def fake_run(self):
        stub.tests.append(self)
        return {"success": stub.success, "pass_rate": 100.0 if stub.success else 50.0}

    monkeypatch.setattr(TTSCorrectnessTest, "_run_specific_test_async", fake_run)
    monkeypatch.setattr(TTSCorrectnessTest, "_assert_hardware_ready", lambda self: None)
    return stub


def test_sends_the_number_texts_with_defaults(stub, tmp_path):
    assert numbers.main(["--server-url", "tts-host", "--outdir", str(tmp_path)]) == 0
    (test,) = stub.tests
    assert test.base_url == "http://tts-host:8000"
    assert test.targets["texts"] == numbers.TEXTS
    assert test.targets["refs"] == numbers.DEFAULT_REFS
    assert test.targets["requests"] == numbers.DEFAULT_REQUESTS
    assert test.targets["outdir"] == str(tmp_path)


def test_a_failed_response_exits_1(stub):
    stub.success = False
    assert (
        numbers.main(["--server-url", "http://tts-host:9000", "--requests", "4"]) == 1
    )
    (test,) = stub.tests
    assert test.base_url == "http://tts-host:9000"
    assert test.targets["requests"] == 4


@pytest.mark.parametrize("arg", [["--requests", "0"], ["--refs", "-1"]])
def test_bad_counts_are_rejected(stub, arg):
    with pytest.raises(SystemExit):
        numbers.main(["--server-url", "tts-host", *arg])
    assert not stub.tests
