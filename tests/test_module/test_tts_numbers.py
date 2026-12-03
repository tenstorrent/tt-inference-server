# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Standalone tt-tts numbers test: what it sends and its exit code."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from test_module.eval_tests.tts_correctness_test import TTSCorrectnessTest
from test_module.tts_tests import tts_numbers_test as numbers


@pytest.fixture
def stub(monkeypatch):
    """Stub the correctness run; record each test, fail those whose text is in
    ``stub.failing``."""
    stub = SimpleNamespace(tests=[], failing=set())

    async def fake_run(self):
        stub.tests.append(self)
        return {"success": self.targets["text"] not in stub.failing}

    monkeypatch.setattr(TTSCorrectnessTest, "_run_specific_test_async", fake_run)
    monkeypatch.setattr(TTSCorrectnessTest, "_assert_hardware_ready", lambda self: None)
    return stub


def test_one_run_per_sentence(stub, tmp_path):
    assert numbers.main(["--server-url", "tts-host", "--outdir", str(tmp_path)]) == 0
    assert [t.targets["text"] for t in stub.tests] == list(numbers.TEXTS)
    assert [Path(t.targets["outdir"]).name for t in stub.tests] == [
        f"t{k}" for k in range(len(numbers.TEXTS))
    ]
    test = stub.tests[0]
    assert test.base_url == "http://tts-host:8000"
    assert test.targets["refs"] == numbers.DEFAULT_REFS
    assert test.targets["requests"] == numbers.DEFAULT_REQUESTS


def test_one_failed_sentence_exits_1_after_running_all(stub):
    stub.failing = {numbers.TEXTS[0]}
    args = ["--server-url", "http://tts-host:9000", "--requests", "4"]
    assert numbers.main(args) == 1
    assert len(stub.tests) == len(numbers.TEXTS)
    assert {t.base_url for t in stub.tests} == {"http://tts-host:9000"}
    assert {t.targets["requests"] for t in stub.tests} == {4}


@pytest.mark.parametrize("arg", [["--requests", "0"], ["--refs", "-1"]])
def test_bad_counts_are_rejected(stub, arg):
    with pytest.raises(SystemExit):
        numbers.main(["--server-url", "tts-host", *arg])
    assert not stub.tests
