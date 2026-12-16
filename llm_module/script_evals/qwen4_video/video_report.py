# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""Qwen4 video eval tasks: the markdown report and the result.json tt-inference-server grades.
usage: video_report.py vgi --out DIR --data public.jsonl --expected N [--wall S] [--client-rc N] [--venv-freeze F]
                          [--started-at ISO]
       video_report.py videomme --out DIR --expected N [--wall S] [--client-rc N] [--venv-freeze F] [--started-at ISO]
Rule, as tt-inference-server's eval rows: PASS if correct >= floor(n * ref * (1 - tolerance)) plus the hard rules
(errors / empty / truncated / server 5xx = 0, all n questions asked). n = the questions asked (--expected: the full set,
or LIMIT on a smoke run). The verdict in the markdown is informational: tt-inference-server grades result.json.
Both write OUT/result.json (keys: task n correct accuracy errors empty truncated http_5xx started_at finished_at report_md
details) and exit 0 when the report was written. vgi is report-only while VGI_GATED is False (the reference is
provisional until the TT full-439 baseline on the released row lands).
Ported from the agentic-models release CI (video_report.py at bb347492); the rule and references are unchanged."""

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone

VGI_N, VGI_MIN_ANSWERED_FRAC, VGI_MAX_BAD = 439, 0.90, 0.02
# reference: mean of 3 TT full-439 runs on the RC2.1 row (203/185/182)
VGI_REF, VGI_TOL, VGI_GATED = (
    0.433,
    0.10,
    False,
)  # tolerance 0.10 ~ 1.96 SE at n=439, until a repeat-run spread exists
VGI_REF_SOURCE = "TT measured: mean of 3 full-439 runs on the RC2.1 row 8c2f, 12-14 (local 0.4624, CI 0.4214, V2 gated 0.4146)"
VMME_N, VMME_REF, VMME_TOL = (
    234,
    0.855,
    0.05,
)  # TT-measured reference (V2); tolerance 0.05 ~ 1.96 SE at n=234
VMME_REF_SOURCE = "TT measured: RC2.1 gate 8c2f, 234 q card sampling, 12-13"
RESULT_KEYS = ("task", "n", "correct", "accuracy", "errors", "empty", "truncated", "http_5xx", "started_at",
               "finished_at", "report_md", "details")  # fmt: skip


def bar(n, ref, tol):
    """tt-inference-server's eval rule: the fewest correct answers that pass."""
    return math.floor(n * ref * (1 - tol))


def target_rows(name, correct, n, ref, tol, source):
    b = bar(n, ref, tol)
    acc = correct / n if n else 0.0
    return correct >= b, [
        "| eval | score | reference | reference source | ratio | tolerance | bar | result |",
        "|---|---|---|---|---|---|---|---|",
        f"| {name} | {acc:.4f} ({correct}/{n}) | {ref:.3f} | {source} | {acc / ref:.4f} | {tol:.2f} | "
        f"{b}/{n} = {(b / n) if n else 0:.4f} | {'PASS' if correct >= b else 'FAIL'} |",
    ]


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")


def is_5xx(err):
    return bool(err) and any(
        s in err
        for s in ("InternalServerError", "Error code: 5", "HTTP 5", "status_code=5")
    )


def freeze_note(path):
    if not path or not os.path.exists(path):
        return ""
    return f"client venv: pip freeze sha256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()[:12]}"


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_result(out, *, task, n, correct, errors, empty, truncated, http_5xx, started_at, report_md, details,
                 finished_at=None):  # fmt: skip
    """OUT/result.json, the record tt-inference-server's script-eval driver reads."""
    res = dict(task=task, n=int(n), correct=int(correct), accuracy=(correct / n) if n else 0.0, errors=int(errors),
               empty=int(empty), truncated=int(truncated), http_5xx=int(http_5xx), started_at=started_at or now_iso(),
               finished_at=finished_at or now_iso(), report_md=report_md, details=details)  # fmt: skip
    assert tuple(res) == RESULT_KEYS
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def vgi(a):
    d = json.load(open(os.path.join(a.out, "vgi.json")))
    x = [json.loads(line) for line in open(os.path.join(a.out, "vgi.json.extra.jsonl"))]
    truth = {json.loads(line)["question_id"]: json.loads(line) for line in open(a.data)}
    n = a.expected or VGI_N
    recs = d["records"]
    done = [r for r in recs if r["status"] == "done"]
    errors = [r for r in recs if r["status"] == "error"]
    unparsed = [r for r in done if r.get("parsed_answer") is None]
    correct = sum(
        r.get("parsed_answer") == truth[r["question_id"]]["correct_answer"]
        for r in recs
    )
    acc = correct / n if n else 0.0
    n5 = sum(is_5xx(r.get("error")) for r in recs)
    trunc = sum(e.get("finish_reason") == "length" for e in x)
    empty = sum(1 for e in x if not e.get("error") and e.get("content_len") == 0)
    ttft = [e["ttft_s"] for e in x if e.get("ttft_s")]
    lat = [e["latency_s"] for e in x]
    outt = [e["output_tokens"] for e in x if e.get("output_tokens")]
    min_answered = math.ceil(VGI_MIN_ANSWERED_FRAC * n)
    checks = [(f"questions asked = {n}", len(recs) == n, len(recs)),
              (f"answered >= {min_answered}", len(done) >= min_answered, len(done)),
              (f"errors + unparsed <= {VGI_MAX_BAD:.0%}", len(errors) + len(unparsed) <= VGI_MAX_BAD * n,
               len(errors) + len(unparsed)),
              ("0 server 5xx", n5 == 0, n5)]  # fmt: skip
    t_ok, rows = target_rows(
        "vgibench public (accuracy)", correct, n, VGI_REF, VGI_TOL, VGI_REF_SOURCE
    )
    ok = t_ok and all(c[1] for c in checks)
    score = ""
    sp = os.path.join(a.out, "vgi_score.txt")
    if os.path.exists(sp):
        score = open(sp).read().strip()[-1500:]
    lines = [
        f"## VGI-Bench public {n} (video input)",
        "",
        f"**accuracy {acc:.4f}** ({correct}/{n}; errors/unanswered/unparsed count as wrong). "
        + (f"**{'PASS' if ok else 'FAIL'}**." if VGI_GATED else
           f"**REPORT-ONLY** (reference provisional): **{'would PASS' if ok else 'would FAIL'}**."),
        "",
        *rows,
        "",
        "| check | result | value |", "|---|---|---|",
        *[f"| {c} | {'ok' if g else 'FAIL'} | {v} |" for c, g, v in checks],
        "",
        f"errors {len(errors)}, unparsed {len(unparsed)}, empty {empty}, finish=length {trunc}; "
        f"TTFT p50 {q(ttft, .5):.2f} s p90 {q(ttft, .9):.2f} s; latency p50 {q(lat, .5):.0f} s p90 {q(lat, .9):.0f} s max "
        f"{max(lat) if lat else 0:.0f} s; output tokens mean {sum(outt) / max(len(outt), 1):.0f} max {max(outt) if outt else 0}; "
        f"wall {a.wall / 60:.0f} min, client rc {a.client_rc}.",
        "",
        "Dataset Seldon-Technologies/VGIBench v1.0.1 (public.jsonl sha256 19be14e6), harness Seldon-Foundation/VGIBench "
        "c7b4dc35 (build_prompt/parse_answer; T 0, no max_tokens, no system prompt; streamed), downscaled video set "
        "(315 videos, sha256-checked), conc 4, videos from a local mirror. " + freeze_note(a.venv_freeze),
    ]  # fmt: skip
    if score:
        lines += [
            "",
            "<details><summary>vgibench score</summary>",
            "",
            "```",
            score,
            "```",
            "</details>",
        ]
    open(os.path.join(a.out, "vgi_report.md"), "w").write("\n".join(lines) + "\n")
    write_result(a.out, task="vgi_public", n=n, correct=correct, errors=len(errors), empty=empty, truncated=trunc,
                 http_5xx=n5, started_at=a.started_at, report_md="vgi_report.md",
                 details=dict(answered=len(done), unparsed=len(unparsed), reference=VGI_REF,
                              reference_source=VGI_REF_SOURCE, tolerance=VGI_TOL, bar=bar(n, VGI_REF, VGI_TOL),
                              script_verdict="PASS" if ok else "FAIL", gated=VGI_GATED,
                              dataset="Seldon-Technologies/VGIBench v1.0.1", harness="Seldon-Foundation/VGIBench c7b4dc35",
                              client_rc=a.client_rc, wall_s=a.wall))  # fmt: skip
    return 0


def videomme(a):
    s = json.load(open(os.path.join(a.out, "vmme_short_card.jsonl.summary.json")))
    recs = [
        json.loads(line) for line in open(os.path.join(a.out, "vmme_short_card.jsonl"))
    ]
    n = a.expected or VMME_N
    n5 = sum(is_5xx(r.get("err")) for r in recs)
    correct = sum(bool(r.get("correct")) for r in recs)
    t_ok, rows = target_rows(
        "videomme short (card)", correct, n, VMME_REF, VMME_TOL, VMME_REF_SOURCE
    )
    checks = [(f"questions asked = {n}", s["n"] == n, s["n"]),
              ("errors = 0", s["errors"] == 0, s["errors"]), ("empty = 0", s["empty"] == 0, s["empty"]),
              ("truncated = 0", s["truncated"] == 0, s["truncated"]), ("0 server 5xx", n5 == 0, n5)]  # fmt: skip
    ok = t_ok and all(c[1] for c in checks)
    t = s.get("ttft_s") or {}
    lines = [
        f"## Video-MME short {n}, card mode (video input)",
        "",
        f"**accuracy {(correct / n) if n else 0:.4f}** ({correct}/{n}). **{'PASS' if ok else 'FAIL'}** "
        f"(correct >= floor(n * ref * (1 - tolerance)) and errors = empty = truncated = 0, 0 5xx).",
        "",
        *rows,
        "",
        "| check | result | value |", "|---|---|---|",
        *[f"| {c} | {'ok' if g else 'FAIL'} | {v} |" for c, g, v in checks],
        "",
        f"unparsed {s['unparsed']}; prompt tokens mean {s['prompt_tokens_mean']:.0f}; "
        + (f"TTFT p50 {t['p50']:.1f} s p90 {t['p90']:.1f} s; " if t else "")
        + f"wall {a.wall / 60:.0f} min, client rc {a.client_rc}.",
        "",
        "By task: " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in s.get("by_task", {}).items()),
        "",
        "Dataset lmms-lab/Video-MME @ ead1408f, short duration, the 78 videos of chunks 01-05 (sha256-checked), "
        f"prompt {s['prompt']}, thinking effort {s['effort']}, T {s['temperature']}, top_p {s['top_p']}, top_k {s['top_k']}, "
        f"max_tokens {s['max_tokens']}, conc {s['conc']}, video inline (data URL). " + freeze_note(a.venv_freeze),
    ]  # fmt: skip
    open(os.path.join(a.out, "videomme_report.md"), "w").write("\n".join(lines) + "\n")
    write_result(a.out, task="videomme_short_card", n=n, correct=correct, errors=s["errors"], empty=s["empty"],
                 truncated=s["truncated"], http_5xx=n5, started_at=a.started_at, report_md="videomme_report.md",
                 details=dict(asked=s["n"], unparsed=s["unparsed"], reference=VMME_REF, reference_source=VMME_REF_SOURCE,
                              tolerance=VMME_TOL, bar=bar(n, VMME_REF, VMME_TOL),
                              script_verdict="PASS" if ok else "FAIL", gated=True,
                              dataset="lmms-lab/Video-MME @ ead1408f, short, chunks 01-05",
                              by_task=s.get("by_task", {}), client_rc=a.client_rc, wall_s=a.wall))  # fmt: skip
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["vgi", "videomme"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--data")
    ap.add_argument(
        "--expected", type=int, default=0, help="questions asked (0: the full set)"
    )
    ap.add_argument("--wall", type=float, default=0)
    ap.add_argument("--client-rc", type=int, default=0)
    ap.add_argument("--venv-freeze")
    ap.add_argument("--started-at", default=None)
    a = ap.parse_args()
    sys.exit(vgi(a) if a.part == "vgi" else videomme(a))


if __name__ == "__main__":
    main()
