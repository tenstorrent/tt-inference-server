#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC
"""OpenRouter tool-call harness results -> OUT_DIR/result.json for the qwen4_toolcall script eval.

The pass/fail verdict is the harness gate's own (OUT_DIR/openrouter_harness.md: "**PASS**" / "**FAIL**", gate exit
code): result.json carries it as n = 1, correct = 1 (PASS) or 0, graded with reference 100 % and tolerance 0, so the
release grades exactly what the gate decided. accuracy = cases answered correctly over all result files (the model's
wrong values do not fail the gate; shown for information). Counts per file go to details.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

FILES = ("smoke.json", "fuzz.json", "formats.json")


def file_counts(path):
    with open(path) as f:
        data = json.load(f)
    samples = data.get("sampleScores") or []
    values = [s.get("value") for s in samples]
    return {
        "benchmark": data.get("benchmark", "?"),
        "correct": int(data.get("correctAnswers", 0) or 0),
        "total": int(data.get("totalQuestions", 0) or 0),
        "samples": len(samples),
        "skipped": sum(v == "S" for v in values),
        "incorrect": sum(v not in ("C", "S") for v in values),
    }


def summarize(out_dir, gate_rc, started):
    res = os.path.join(out_dir, "openrouter_harness")
    per_file = {}
    for name in FILES:
        path = os.path.join(res, name)
        if os.path.isfile(path):
            try:
                per_file[name] = file_counts(path)
            except (OSError, ValueError) as e:
                per_file[name] = {"error": str(e)}
    md_path = os.path.join(out_dir, "openrouter_harness.md")
    md = open(md_path).read() if os.path.isfile(md_path) else ""
    if not per_file and not md:
        return None
    passed = "**PASS**" in md and gate_rc == 0
    correct = sum(v.get("correct", 0) for v in per_file.values())
    total = sum(v.get("total", 0) for v in per_file.values())
    return {
        "task": "qwen4_toolcall",
        "n": 1,
        "correct": 1 if passed else 0,
        "accuracy": (correct / total) if total else 0.0,
        "errors": 0,
        "empty": 0,
        "truncated": 0,
        "http_5xx": 0,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "report_md": "openrouter_harness.md",
        "details": {
            "gate": "PASS" if passed else "FAIL",
            "gate_exit_code": gate_rc,
            "files": per_file,
            "harness_ref": os.environ.get("OR_HARNESS_REF"),
            "epochs": os.environ.get("OR_EPOCHS"),
            "rule": "harness gate: no invalid_json / schema_violation / unknown_tool, <= OR_MAX_SKIPPED unscored per file",
        },
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate-rc", type=int, required=True)
    ap.add_argument("--started", default="")
    a = ap.parse_args(argv)
    result = summarize(a.out, a.gate_rc, a.started)
    if result is None:
        return 1
    with open(os.path.join(a.out, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(
        f"toolcall: gate {result['details']['gate']}, cases correct {result['accuracy']:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
