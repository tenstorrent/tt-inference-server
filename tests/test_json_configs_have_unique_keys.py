# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Repo-keyed JSON configs keep one entry per key: json.load keeps the last of two equal keys silently,
so two PRs adding the same model (e.g. one per device) must merge into one object, never two."""

import json

import pytest

from workflows.utils import get_repo_root_path

CONFIGS = [
    ".github/workflows/models-ci-config.json",
    "reference_config/benchmarking/benchmark_targets/model_performance_reference.json",
    "test_module/server_tests_config.json",
    "test_module/test_suites/llm.json",
]


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    duplicates = sorted({k for k in keys if keys.count(k) > 1})
    assert not duplicates, f"duplicate keys: {duplicates}"
    return dict(pairs)


@pytest.mark.parametrize("path", CONFIGS)
def test_config_has_no_duplicate_keys(path):
    text = (get_repo_root_path() / path).read_text()
    json.loads(text, object_pairs_hook=_no_duplicates)


def test_the_check_catches_a_duplicate():
    with pytest.raises(AssertionError, match="Qwen/Qwen4-35B-A3B"):
        json.loads(
            '{"Qwen/Qwen4-35B-A3B": {"p300x2": []}, "Qwen/Qwen4-35B-A3B": {"p300": []}}',
            object_pairs_hook=_no_duplicates,
        )
