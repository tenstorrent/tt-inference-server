# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Summarize one run without exporting configurations, logs or signed URLs."""

import csv
import html
import json


def write_report(directory, scenario, status, elapsed):
    report = {"scenario": scenario, "status": status, "seconds": round(elapsed, 3)}
    for name in ("performance", "budget", "generation", "queues", "replay", "cleanup"):
        source = directory / (name + ".jsonl")
        if not source.exists():
            continue
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        if not rows:
            continue
        report[name] = rows
        if name in ("performance", "budget"):
            with (directory / (name + ".csv")).open(
                "w", encoding="utf-8-sig", newline=""
            ) as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
    data = json.dumps(report, indent=2)
    (directory / "summary.json").write_text(data)
    (directory / "summary.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Request Portal</title><h1>Request Portal</h1><pre>'
        + html.escape(data)
        + "</pre>"
    )
