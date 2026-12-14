# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Merge per-part release reports from separate runs into one release report.

A release is run as parts (benchmarks, AgentX, GPQA, tau3, LongBench2, tool-call
fuzz), each its own run.py invocation on its own host or CI job, all on one
release candidate. Each part directory holds a ``run_meta.json`` (written by
agentic-models ``ci/release_local.sh``, or by hand for a CI job: same keys) and
the part's markdown reports. This module checks that the parts belong to one
release-candidate family, writes a provenance table, and concatenates the
parts' report sections in a fixed order.

    python -m report_module.merge_release --output release.md PART_DIR [PART_DIR ...]

RC rules: every part must be on the same RC family (``qwen4-rc1`` for
``qwen4-rc1``, ``qwen4-rc1.1``, ``qwen4-rc1.1-local``). Different fix levels
inside the family (RC1 vs RC1.1) are allowed, because a fix reruns only the
parts it affects, and the report lists them. Parts on one RC level must share one
image (by id or digest); a mismatch is an error.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# Section order of the merged report (MiMo release-report layout).
PART_ORDER = ("release", "core", "tau3tc", "lb2mp", "media", "bench", "agentx", "agentx-c4", "agentx-c2", "gpqa", "lb2", "lb2-0", "lb2-1", "tau3",
              "tau3-1", "tau3-2", "mmmu", "mmmu_pro", "vgi", "videomme", "fuzz", "toolcall", "serve")
# The parts a complete Qwen4 release has (Shield layout: the release job + LongBench2 shards + tau3)
REQUIRED_PARTS = (("release",), ("lb2",))  # tau3 runs inside the release job
# Per-part runs (lab hosts, ci/release_local.sh): each alternative set covers one release part; the last names it.
PER_PART_REQUIRED = (("bench",), ("agentx-c4", "agentx-c2", "agentx"), ("gpqa",), ("lb2",), ("tau3-1", "tau3-2", "tau3"),
                     ("fuzz", "toolcall"))
# Slices of one tt-inference-server release (agentic-models ci/release_parts.json 'all'): together the whole set.
SLICE_REQUIRED = (("core",), ("agentx",), ("tau3tc",), ("lb2mp", "lb2"), ("media",))
PART_TITLES = {
    "release": "Release job: GPQA-198, benchmark grid, spec tests, tau3 banking, AgentX c4 + c2, tool-call test",
    "core": "Release core: GPQA-198, benchmarks, spec tests",
    "tau3tc": "tau3 banking 97 + tool-call test",
    "lb2mp": "LongBench v2 256K-1M + MMMU-Pro 120",
    "media": "MMMU val 900 + Video-MME short 234 + VGI-Bench 439 (report-only)",
    "agentx-c4": "Agentic Trace Replay (AgentX) c4",
    "agentx-c2": "Agentic Trace Replay (AgentX) c2",
    "lb2-0": "LongBench v2 shard 0/2 (unmerged)",
    "lb2-1": "LongBench v2 shard 1/2 (unmerged)",
    "tau3-1": "tau3-bench (banking) shard 1/2",
    "tau3-2": "tau3-bench (banking) shard 2/2",
    "toolcall": "Tool-call test (OpenRouter harness)",
    "bench": "Benchmarks",
    "agentx": "Agentic Trace Replay (AgentX)",
    "gpqa": "GPQA Diamond",
    "lb2": "LongBench v2",
    "tau3": "tau3-bench (banking)",
    "fuzz": "Tool-call fuzz (OpenRouter harness)",
    "serve": "Served endpoint",
    # optional legs (ci/release_parts.json; the vision checks), not required for a complete release
    "mmmu": "MMMU val (final-answer extract)",
    "mmmu_pro": "MMMU-Pro",
    # video legs run alone (agentic-models ci/release_parts.json vgi / videomme; inside mmmu / mmmu_pro they are after-steps)
    "vgi": "VGI-Bench public 439 (video input, report-only)",
    "videomme": "Video-MME short 234 (video input, card mode)",
}
# family, optional fix level (one or more dotted numbers: qwen4-rc2.2, qwen4-rc2.2.1), optional candidate label
# (qwen4-rc2-3k), optional -local
_RC_RE = re.compile(
    r"^(?P<family>[a-z0-9_]+-rc\d+)(?:\.(?P<fix>\d+(?:\.\d+)*))?(?:-(?!local$)(?P<cand>[a-z0-9]+))?(?P<local>-local)?$"
)


class MergeError(ValueError):
    pass


def parse_rc(rc: str) -> Dict[str, object]:
    m = _RC_RE.match(rc or "")
    if not m:
        raise MergeError(
            f"unrecognised rc label {rc!r} (want e.g. qwen4-rc1, qwen4-rc1.1, qwen4-rc2.2.1, qwen4-rc2-3k, qwen4-rc1.1-local)"
        )
    return {"family": m["family"],
            "level": f"{m['family']}{'.' + m['fix'] if m['fix'] else ''}{'-' + m['cand'] if m['cand'] else ''}",
            "local": bool(m["local"])}


def load_part(part_dir: Path) -> Dict[str, object]:
    meta_path = part_dir / "run_meta.json"
    if not meta_path.is_file():
        raise MergeError(f"{part_dir}: no run_meta.json")
    meta = json.loads(meta_path.read_text())
    if meta.get("part") not in PART_TITLES:
        raise MergeError(f"{part_dir}: unknown part {meta.get('part')!r}")
    # absolute (local runs) or relative to the run_meta.json directory (CI artifacts)
    reports = [Path(p) if Path(p).is_absolute() else part_dir / p for p in meta.get("reports") or []]
    # reports listed by absolute path on the host that ran the part; also accept copies next to run_meta.json
    local = sorted(part_dir.glob("**/*.md"))
    found = [p for p in reports if p.is_file() and p.suffix == ".md"] or local
    # part reports sit at reports_output/<kind>/*.md; deeper .md files are run artefacts (e.g. the 97 tau3 trial
    # agent/tau3-llm-agent.instruction.md policy texts that RC1.4's run_meta listed: ~6,000 lines of noise)
    found = [p for p in found if "reports_output" not in p.parts[:-3] or p.parent.parent.name == "reports_output"]
    meta["_dir"] = str(part_dir)
    meta["_reports"] = [str(p) for p in found]
    meta["_rc"] = parse_rc(str(meta.get("rc") or ""))
    return meta


def check_rc(parts: Sequence[Dict[str, object]]) -> List[str]:
    """Raise on a family or image mismatch; return notes on mixed fix levels."""
    families = {p["_rc"]["family"] for p in parts}
    if len(families) != 1:
        raise MergeError(f"parts span RC families {sorted(families)}: one release is one RC family")
    by_level: Dict[str, List[Dict[str, object]]] = {}
    for p in parts:
        by_level.setdefault(p["_rc"]["level"], []).append(p)
    for level, members in by_level.items():
        # the registry digest names the image; the local Id differs by host image store (containerd: manifest
        # digest, overlay2: config digest), as in RC1.4 CI 48741554389 (lb2-0 a24ccd33, release fb748f2f)
        images = {tuple(sorted((m.get("image") or {}).get("repo_digests") or ())) or (m.get("image") or {}).get("id")
                  for m in members}
        if len(images) > 1:
            raise MergeError(f"{level}: parts ran on different images {sorted(map(str, images))}")
        shas = {(m.get("agentic_models") or {}).get("sha") for m in members}
        if len(shas) > 1:
            raise MergeError(f"{level}: parts ran on different agentic-models commits {sorted(map(str, shas))}")
    notes = []
    # tti is the harness, not the model: a mixed tti commit is allowed (a grading-only fix) but shown
    for level, members in sorted(by_level.items()):
        if len({_short((m.get("tt_inference_server") or {}).get("sha")) for m in members}) > 1:
            notes.append(f"{level}: parts ran on different tt-inference-server commits (" + "; ".join(
                f"{m['part']}: {_short((m.get('tt_inference_server') or {}).get('sha'))}"
                for m in sorted(members, key=lambda m: str(m["part"]))) + ")")
    if len(by_level) > 1:
        notes.append("Mixed fix levels (a fix reran only the parts it affects): " + "; ".join(
            f"{lvl}: {', '.join(sorted(m['part'] for m in ms))}" for lvl, ms in sorted(by_level.items())))
    for p in parts:
        if p.get("exit_code") != 0:
            notes.append(f"Part {p['part']} exit code {p.get('exit_code')!r}: its section is reported as measured, "
                         "not as passing.")
    return notes


def _short(sha: Optional[str]) -> str:
    return (sha or "")[:10] or "?"


def provenance_table(parts: Sequence[Dict[str, object]]) -> str:
    rows = ["| Part | RC | Where | agentic-models | tt-inference-server | Image | Admission | Exit | Start (UTC) |",
            "|:--|:--|:--|:--|:--|:--|:--|--:|:--|"]
    for p in parts:
        img = p.get("image") or {}
        digest = (img.get("repo_digests") or [None])[0] or img.get("id") or "?"
        where = p.get("host") or "?"
        if p.get("ci_run_id"):
            where = f"CI run {p['ci_run_id']}"
        dirty = sum(int((p.get(k) or {}).get("dirty_files") or 0) for k in ("agentic_models", "tt_inference_server"))
        rows.append(
            f"| {p['part']} | {p.get('rc')} | {where} | {_short((p.get('agentic_models') or {}).get('sha'))} "
            f"| {_short((p.get('tt_inference_server') or {}).get('sha'))}{' (dirty)' if dirty else ''} "
            f"| `{img.get('tag', '?')}` `{str(digest)[-19:]}` | {p.get('admission', '?')} | {p.get('exit_code')} "
            f"| {p.get('started_utc') or '?'} |")
    return "\n".join(rows)


def merge(part_dirs: Sequence[Path], model: str = "Qwen4-35B-A3B") -> str:
    parts = [load_part(Path(d)) for d in part_dirs]
    seen: Dict[str, str] = {}
    for p in parts:
        if p["part"] in seen:
            raise MergeError(f"part {p['part']} given twice ({seen[p['part']]}, {p['_dir']}); pass the one to report")
        seen[p["part"]] = p["_dir"]
    notes = check_rc(parts)
    parts.sort(key=lambda p: PART_ORDER.index(p["part"]))
    family = parts[0]["_rc"]["family"]
    out = [f"# {model} release report ({family})", "",
           "Merged from per-part runs by `report_module.merge_release`; each part's provenance below.", "",
           "## Provenance", "", provenance_table(parts)]
    if notes:
        out += [""] + [f"- {n}" for n in notes]
    if "release" in seen:
        missing = sorted({alts[-1] for alts in REQUIRED_PARTS if not any(a in seen for a in alts)})
    elif set(seen) & {"core", "tau3tc", "lb2mp", "media"}:
        missing = [alts[0] for alts in SLICE_REQUIRED if not any(a in seen for a in alts)]
    else:
        missing = [alts[-1] for alts in PER_PART_REQUIRED if not any(a in seen for a in alts)]
        if "agentx" not in seen and ("agentx-c4" in seen) != ("agentx-c2" in seen):
            missing.append("agentx-c2" if "agentx-c4" in seen else "agentx-c4")
        if "tau3" not in seen and ("tau3-1" in seen) != ("tau3-2" in seen):
            missing.append("tau3-2" if "tau3-1" in seen else "tau3-1")
        # both LongBench2 shards given unmerged: the part is covered (shown per shard); one shard alone is not
        if "lb2" not in seen and "lb2-0" in seen and "lb2-1" in seen:
            missing.remove("lb2")
    if missing:
        out += ["", f"Parts not in this report: {', '.join(PART_TITLES[k] for k in missing)}."]
    for p in parts:
        if p.get("after_exit_code") not in (None, 0):
            out.append(f"- {p['part']}: follow-up step {p.get('after')} exit {p['after_exit_code']} "
                       "(2 = not configured).")
    for p in parts:
        out += ["", f"## {PART_TITLES[p['part']]}", ""]
        if not p["_reports"]:
            out.append("_No report file found for this part._")
        for path in p["_reports"]:
            text = Path(path).read_text().strip()
            # demote the part report's headings one level under the part heading
            out.append(re.sub(r"(?m)^(#{1,5}) ", lambda m: "#" + m.group(1) + " ", text))
    return "\n".join(out) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("part_dirs", nargs="+", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    a = ap.parse_args(argv)
    try:
        text = merge(a.part_dirs, a.model)
    except MergeError as e:
        print(f"merge_release: {e}", file=sys.stderr)
        return 2
    a.output.write_text(text)
    print(f"wrote {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
