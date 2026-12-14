# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

import json

import pytest

from report_module.merge_release import MergeError, main, merge, parse_rc


def _part(tmp_path, part, rc="qwen4-rc1.1-local", image_id="sha256:aa", am="a" * 40, exit_code=0, body=None, tti="b" * 40):
    d = tmp_path / f"x_{part}_{rc}"
    d.mkdir()
    (d / f"{part}.md").write_text(body or f"### {part} table\n\n| a |\n|---|\n| 1 |\n")
    (d / "run_meta.json").write_text(json.dumps({
        "rc": rc, "part": part, "host": "qb2-p05t06", "admission": "direct to vLLM (no gate)",
        "agentic_models": {"sha": am, "dirty_files": 0}, "tt_inference_server": {"sha": tti, "dirty_files": 0},
        "image": {"tag": "ghcr.io/t/vllm-server:x", "id": image_id, "repo_digests": []},
        "exit_code": exit_code, "started_utc": "20261210T200000Z", "reports": [],
    }))
    return d


def test_parse_rc_levels():
    assert parse_rc("qwen4-rc1") == {"family": "qwen4-rc1", "level": "qwen4-rc1", "local": False}
    assert parse_rc("qwen4-rc1.1-local")["level"] == "qwen4-rc1.1"
    with pytest.raises(MergeError):
        parse_rc("rc1")


def test_parse_rc_multi_level_fix():
    # RC2.2.1 (a fix on a fix): its CI merge failed with 'unrecognised rc label' before dotted levels were allowed
    assert parse_rc("qwen4-rc2.2.1") == {"family": "qwen4-rc2", "level": "qwen4-rc2.2.1", "local": False}
    assert parse_rc("qwen4-rc2.2.1-local")["level"] == "qwen4-rc2.2.1"
    assert parse_rc("qwen4-rc2.2.1-3k")["level"] == "qwen4-rc2.2.1-3k"
    # RC2.2.2 (CI 49495721068's merge-release exited 2 on this label)
    assert parse_rc("qwen4-rc2.2.2") == {"family": "qwen4-rc2", "level": "qwen4-rc2.2.2", "local": False}
    assert parse_rc("qwen4-rc2.2.2.1")["family"] == "qwen4-rc2"
    for bad in ("qwen4-rc2.", "qwen4-rc2..1", "qwen4-rc2.2."):
        with pytest.raises(MergeError):
            parse_rc(bad)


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


def test_shield_layout_with_ci_relative_reports(tmp_path):
    dirs = []
    for part in ("tau3-2", "release", "lb2", "tau3-1"):  # tau3-1/2: the optional shard legs
        d = tmp_path / f"art_{part}" / "release_part"
        rep = tmp_path / f"art_{part}" / "reports_output" / "evals"
        rep.mkdir(parents=True)
        (rep / "r.md").write_text(f"### {part} body\n")
        d.mkdir()
        (d / "run_meta.json").write_text(json.dumps({
            "rc": "qwen4-rc1.1", "part": part, "ci_run_id": "123/1", "admission": "direct to vLLM (no gate)",
            "agentic_models": {"sha": "a" * 40}, "tt_inference_server": {"sha": "b" * 40},
            "image": {"tag": "t", "id": "sha256:aa", "repo_digests": []}, "exit_code": 0,
            "after": "ci/release_toolcall.sh" if part == "release" else None,
            "after_exit_code": 2 if part == "release" else None,
            "reports": ["../reports_output/evals/r.md"]}))
        dirs.append(d)
    text = merge(dirs)
    assert text.index("## Release job") < text.index("## LongBench v2") < text.index("shard 1/2") < text.index("shard 2/2")
    assert "#### release body" in text and "CI run 123/1" in text
    assert "Parts not in this report" not in text
    assert "follow-up step ci/release_toolcall.sh exit 2" in text


def test_per_part_missing_list_counts_split_parts(tmp_path):
    dirs = [_part(tmp_path, p) for p in ("bench", "agentx-c4", "agentx-c2", "gpqa", "tau3", "lb2", "toolcall")]
    assert "Parts not in this report:" not in merge(dirs)
    other = tmp_path / "second"
    other.mkdir()
    text = merge([_part(other, p) for p in ("agentx-c4", "tau3-1")])
    line = next(l for l in text.splitlines() if l.startswith("Parts not in this report:"))
    for title in ("Benchmarks", "AgentX) c2", "tau3-bench (banking) shard 2/2", "GPQA", "LongBench v2", "Tool-call"):
        assert title in line
    assert "AgentX) c4" not in line


def test_merge_skips_nested_run_artefacts_and_matches_images_by_digest(tmp_path):
    # RC1.4 CI: run_meta listed 97 tau3 trial instruction.md files under reports_output/release/...; the local Id
    # differed by host (containerd vs overlay2) while the registry digest was the same
    a = _part(tmp_path, "release", image_id="sha256:aa")
    b = _part(tmp_path, "lb2-0", image_id="sha256:bb")
    for d in (a, b):
        m = json.loads((d / "run_meta.json").read_text())
        m["image"]["repo_digests"] = ["ghcr.io/t/vllm-server@sha256:ff"]
        (d / "run_meta.json").write_text(json.dumps(m))
    top = a / "reports_output" / "release"
    trial = top / "run" / "agentic" / "task-001" / "agent"
    trial.mkdir(parents=True)
    (top / "report.md").write_text("### release summary\n")
    (trial / "tau3-llm-agent.instruction.md").write_text("<policy>\n## Rho-Bank Customer Service Policy\n</policy>\n")
    m = json.loads((a / "run_meta.json").read_text())
    m["reports"] = ["reports_output/release/report.md",
                    "reports_output/release/run/agentic/task-001/agent/tau3-llm-agent.instruction.md"]
    (a / "run_meta.json").write_text(json.dumps(m))
    text = merge([a, b])
    assert "#### release summary" in text
    assert "<policy>" not in text


def test_rc_candidate_label_and_local(tmp_path):
    assert parse_rc("qwen4-rc2-3k") == {"family": "qwen4-rc2", "level": "qwen4-rc2-3k", "local": False}
    assert parse_rc("qwen4-rc2-3k2-local") == {"family": "qwen4-rc2", "level": "qwen4-rc2-3k2", "local": True}
    assert parse_rc("qwen4-rc2-local") == {"family": "qwen4-rc2", "level": "qwen4-rc2", "local": True}
    assert parse_rc("qwen4-rc2.1-local")["level"] == "qwen4-rc2.1"
    with pytest.raises(MergeError):
        parse_rc("qwen4-rc2-3k-x-local")


def test_mmmu_parts_are_known_and_optional(tmp_path):
    dirs = [_part(tmp_path, p) for p in ("release", "lb2", "mmmu", "mmmu_pro")]
    text = merge(dirs)
    assert "## MMMU val (final-answer extract)" in text and "## MMMU-Pro" in text
    assert "Parts not in this report:" not in text
    assert text.index("## LongBench v2") < text.index("## MMMU val") < text.index("## MMMU-Pro")


def test_unmerged_lb2_shard_pair_covers_lb2(tmp_path):
    parts = ("bench", "agentx-c4", "agentx-c2", "gpqa", "tau3", "lb2-0", "lb2-1", "toolcall")
    assert "Parts not in this report:" not in merge([_part(tmp_path, p) for p in parts])
    other = tmp_path / "one_shard"
    other.mkdir()
    line = next(l for l in merge([_part(other, p) for p in parts if p != "lb2-1"]).splitlines()
                if l.startswith("Parts not in this report:"))
    assert "LongBench v2" in line


def test_video_parts_are_known_and_optional(tmp_path):
    dirs = [_part(tmp_path, p) for p in ("release", "lb2", "mmmu", "mmmu_pro", "vgi", "videomme")]
    text = merge(dirs)
    assert text.index("## MMMU-Pro") < text.index("## VGI-Bench") < text.index("## Video-MME")
    assert "Parts not in this report:" not in text
    # a video-only run (e.g. a rerun of the two video legs) merges; the required parts are listed as missing
    (tmp_path / "v").mkdir()
    text = merge([_part(tmp_path / "v", p) for p in ("vgi", "videomme")])
    assert "## VGI-Bench" in text and "## Video-MME" in text and "Parts not in this report:" in text


def test_slice_parts_of_one_release(tmp_path):
    parts = ("agentx", "core", "tau3tc", "lb2mp", "media")
    text = merge([_part(tmp_path, p) for p in parts])
    assert "Parts not in this report:" not in text
    assert text.index("## Release core") < text.index("## tau3 banking 97") < text.index("## Agentic Trace Replay")
    (tmp_path / "s").mkdir()
    text = merge([_part(tmp_path / "s", p) for p in ("core", "media")])
    line = next(x for x in text.splitlines() if x.startswith("Parts not in this report:"))
    assert "AgentX" in line and "tau3 banking 97" in line and "LongBench v2 256K-1M" in line


def test_mixed_tti_commits_are_noted_not_refused(tmp_path):
    same = merge([_part(tmp_path, "core"), _part(tmp_path, "media")])
    assert "different tt-inference-server commits" not in same
    mixed = merge([_part(tmp_path, "tau3tc", tti="c" * 40), _part(tmp_path, "lb2mp")])
    assert "qwen4-rc1.1: parts ran on different tt-inference-server commits (lb2mp: bbbbbbbbbb; tau3tc: cccccccccc)" in mixed
