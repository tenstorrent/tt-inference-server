# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

import json

import pytest

from report_module.merge_release import MergeError, main, merge, parse_rc


def _part(tmp_path, part, rc="qwen4-rc1.1-local", image_id="sha256:aa", am="a" * 40, exit_code=0, body=None):
    d = tmp_path / f"x_{part}_{rc}"
    d.mkdir()
    (d / f"{part}.md").write_text(body or f"### {part} table\n\n| a |\n|---|\n| 1 |\n")
    (d / "run_meta.json").write_text(json.dumps({
        "rc": rc, "part": part, "host": "qb2-p05t06", "admission": "direct to vLLM (no gate)",
        "agentic_models": {"sha": am, "dirty_files": 0}, "tt_inference_server": {"sha": "b" * 40, "dirty_files": 0},
        "image": {"tag": "ghcr.io/t/vllm-server:x", "id": image_id, "repo_digests": []},
        "exit_code": exit_code, "started_utc": "20261210T200000Z", "reports": [],
    }))
    return d


def test_parse_rc_levels():
    assert parse_rc("qwen4-rc1") == {"family": "qwen4-rc1", "level": "qwen4-rc1", "local": False}
    assert parse_rc("qwen4-rc1.1-local")["level"] == "qwen4-rc1.1"
    with pytest.raises(MergeError):
        parse_rc("rc1")


def test_merge_orders_sections_and_lists_provenance(tmp_path):
    dirs = [_part(tmp_path, p) for p in ("tau3", "gpqa", "bench")]
    text = merge(dirs)
    assert text.index("## Benchmarks") < text.index("## GPQA Diamond") < text.index("## tau3-bench")
    assert "#### bench table" in text  # demoted one level
    assert "| tau3 | qwen4-rc1.1-local | qb2-p05t06 |" in text
    assert "Parts not in this report:" in text and "LongBench v2" in text


def test_mixed_fix_levels_are_noted_not_rejected(tmp_path):
    dirs = [_part(tmp_path, "gpqa", rc="qwen4-rc1"),
            _part(tmp_path, "tau3", rc="qwen4-rc1.1", image_id="sha256:bb", am="c" * 40)]
    assert "Mixed fix levels" in merge(dirs)


def test_rejects_other_family_image_mismatch_and_duplicates(tmp_path):
    with pytest.raises(MergeError, match="families"):
        merge([_part(tmp_path, "gpqa", rc="qwen4-rc1"), _part(tmp_path, "tau3", rc="qwen4-rc2")])
    with pytest.raises(MergeError, match="different images"):
        merge([_part(tmp_path, "lb2"), _part(tmp_path, "bench", image_id="sha256:zz")])
    with pytest.raises(MergeError, match="given twice"):
        merge([_part(tmp_path, "fuzz"), _part(tmp_path, "fuzz", rc="qwen4-rc1.1")])


def test_failed_part_is_flagged_and_cli_writes_output(tmp_path):
    d = _part(tmp_path, "agentx", exit_code=1)
    out = tmp_path / "release.md"
    assert main([str(d), "--output", str(out)]) == 0
    assert "Part agentx exit code 1" in out.read_text()
    assert main([str(tmp_path / "nope"), "--output", str(out)]) == 2
