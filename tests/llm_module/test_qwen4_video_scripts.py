# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Qwen4 video script evals (llm_module/script_evals/qwen4_video): lists, result.json, shell syntax."""

import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

VIDEO_DIR = (
    Path(__file__).resolve().parents[2] / "llm_module" / "script_evals" / "qwen4_video"
)


def _report_module():
    spec = importlib.util.spec_from_file_location(
        "qwen4_video_report", VIDEO_DIR / "video_report.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha_list(name):
    lines = [
        line for line in (VIDEO_DIR / name).read_text().splitlines() if line.strip()
    ]
    pairs = [line.split(None, 1) for line in lines]
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h, _ in pairs)
    names = [n.strip() for _, n in pairs]
    assert len(set(names)) == len(names)
    return names


def test_sha256_lists_parse():
    vgi = _sha_list("vgi_public_v1.0.1_downscaled.sha256")
    vmme = _sha_list("videomme_short_chunks01-05.sha256")
    assert len(vgi) == 315 and len(vmme) == 78
    assert all(n.endswith(".mp4") for n in vgi + vmme)
    assert any(
        n.startswith("-") for n in vmme
    )  # why the scripts call sha256sum with --


def _run_report(tmp_path, argv):
    mod = _report_module()
    old = sys.argv
    sys.argv = ["video_report.py", *argv]
    try:
        with pytest.raises(SystemExit) as ex:
            mod.main()
    finally:
        sys.argv = old
    assert ex.value.code == 0
    res = json.loads((tmp_path / "result.json").read_text())
    assert tuple(res) == mod.RESULT_KEYS
    return mod, res


def test_videomme_result_json(tmp_path):
    recs = [
        dict(id=i, correct=i < 3, err=None, response="Answer: A", usage={})
        for i in range(4)
    ]
    (tmp_path / "vmme_short_card.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in recs)
    )
    summ = dict(
        n=4,
        acc=0.75,
        unparsed=0,
        errors=0,
        empty=0,
        truncated=0,
        prompt_tokens_mean=1000.0,
        prompt="cot_c",
        effort="high",
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        max_tokens=32768,
        conc=4,
        by_task={"x": [3, 4]},
    )
    (tmp_path / "vmme_short_card.jsonl.summary.json").write_text(json.dumps(summ))
    mod, res = _run_report(
        tmp_path,
        [
            "videomme",
            "--out",
            str(tmp_path),
            "--expected",
            "4",
            "--started-at",
            "2026-12-14T11:00:00Z",
        ],
    )
    assert (
        res["task"] == "videomme_short_card" and res["n"] == 4 and res["correct"] == 3
    )
    assert (
        res["accuracy"] == 0.75
        and res["errors"] == res["empty"] == res["truncated"] == res["http_5xx"] == 0
    )
    assert (
        res["started_at"] == "2026-12-14T11:00:00Z"
        and res["report_md"] == "videomme_report.md"
    )
    assert res["details"]["bar"] == mod.bar(4, 0.855, 0.05) == 3
    assert (
        (tmp_path / "videomme_report.md").read_text().startswith("## Video-MME short 4")
    )
    assert mod.bar(234, mod.VMME_REF, mod.VMME_TOL) == 190


def test_vgi_result_json(tmp_path):
    truth = [dict(question_id=i, correct_answer=1) for i in range(5)]
    (tmp_path / "public.jsonl").write_text("".join(json.dumps(t) + "\n" for t in truth))
    records = [
        dict(question_id=0, status="done", parsed_answer=1),
        dict(question_id=1, status="done", parsed_answer=2),
        dict(question_id=2, status="error", error="InternalServerError: boom"),
    ]
    (tmp_path / "vgi.json").write_text(json.dumps(dict(records=records)))
    extra = [
        dict(
            question_id=0,
            ttft_s=1.0,
            latency_s=5.0,
            error=None,
            finish_reason="stop",
            output_tokens=10,
            content_len=5,
        ),
        dict(
            question_id=1,
            ttft_s=1.2,
            latency_s=6.0,
            error=None,
            finish_reason="length",
            output_tokens=20,
            content_len=0,
        ),
        dict(
            question_id=2,
            ttft_s=None,
            latency_s=1.0,
            error="x",
            finish_reason=None,
            output_tokens=None,
            content_len=0,
        ),
    ]
    (tmp_path / "vgi.json.extra.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in extra)
    )
    mod, res = _run_report(
        tmp_path,
        [
            "vgi",
            "--out",
            str(tmp_path),
            "--data",
            str(tmp_path / "public.jsonl"),
            "--expected",
            "3",
        ],
    )
    assert res["task"] == "vgi_public" and res["n"] == 3 and res["correct"] == 1
    assert (
        res["errors"] == 1
        and res["http_5xx"] == 1
        and res["truncated"] == 1
        and res["empty"] == 1
    )
    assert (
        res["details"]["gated"] is False and res["details"]["script_verdict"] == "FAIL"
    )
    assert mod.bar(439, mod.VGI_REF, mod.VGI_TOL) == 171


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
@pytest.mark.parametrize("script", ["common.sh", "videomme.sh", "vgi.sh"])
def test_entry_scripts_parse(script):
    subprocess.run(["bash", "-n", str(VIDEO_DIR / script)], check=True)


def test_vgi_smoke_limit_is_evenly_spaced():
    # public.jsonl is grouped by question family; the first ids are one hard family (0/10 on the RC2.1 row)
    src = (VIDEO_DIR / "vgi_stream_run.py").read_text()
    assert "recs[: a.limit]" not in src and "(i + 0.5) * len(recs) / a.limit" in src


def test_vgi_report_reference_matches_the_tti_task():
    """The script's own report states the same reference as the tti vgi_public task (12-14: mean of 3 full runs)."""
    from reference_config.evals.eval_config import _QWEN4_VGI_TASK

    spec = importlib.util.spec_from_file_location(
        "video_report", VIDEO_DIR / "video_report.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert round(mod.VGI_REF * 100, 1) == _QWEN4_VGI_TASK.score.gpu_reference_score
    assert mod.VGI_REF_SOURCE in str(_QWEN4_VGI_TASK.score.gpu_reference_score_ref)
