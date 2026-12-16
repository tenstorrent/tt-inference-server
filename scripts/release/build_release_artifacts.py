#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
"""
build_release_artifacts.py
==========================

Build a ``<version>-release_artifacts.zip`` from a tenstorrent/tt-shield
"Release" GitHub Actions run, for a chosen set of models and the devices you
want for each model.

What it produces (matches the v0.14.0 / v0.15.0 release package layout):

    <version>-release_artifacts.zip
    └── <version>-release_artifacts/                     (a single top-level folder)
        ├── workflow_logs_release_<model>_<device>.zip   (one per model+device)
        ├── workflow_logs_release_<model>_<device>.zip
        └── ...

A model/device released with more than one impl (e.g. the default impl and
``llama31-8b-qb2`` on p300x2) keeps the plain name for its default impl and adds
``_<impl>`` for each explicit one: ``workflow_logs_release_<model>_<device>_<impl>.zip``.
Every other bundle keeps the plain name.

Each inner ``workflow_logs_release_<model>_<device>.zip`` is the full GitHub
artifact bundle for that job (ai_summaries/, docker_server/, benchmarks_output/,
evals_output/, reports_output/{benchmarks,benchmarks_aiperf,evals,release}/,
run_logs/, runtime_model_specs/, sometimes spec_tests_output/). The outer zip
stores its entries uncompressed (ZIP_STORED), exactly like the previous release.

The tricky bit — runner label vs. device name
----------------------------------------------
GitHub names the artifacts after the *runner label*, with a ``_default`` suffix:

    workflow_logs_release_speecht5_tts_tt-ubuntu-2204-p150b-stable_default   (p150)
    workflow_logs_release_speecht5_tts_bh-qb-ge_default                      (p300x2)

The release package, however, names the inner zips after the *device*
(``p150``, ``p300x2``, ``t3k``, ...). This script bridges the two:

  1. PRIMARY: it reads the run's job names (``run-release-<model>-<runner>-<device>``)
     to learn which runner ran which device. No hardcoded runner table, so it
     keeps working if runner labels change.
  2. VERIFY / FALLBACK: after download it confirms the requested device token
     actually appears inside the bundle's own file names (the ground truth). If
     the job-name mapping can't resolve a device, it falls back to classifying
     bundles purely by that internal token.

Requirements: Python 3.10+, the GitHub CLI ``gh`` installed and authenticated
(``gh auth status``) with ``repo`` scope.

Usage
-----
By default the model+device scope is read from the ``release`` entries in
``.github/workflows/models-ci-config.json`` (the same release list
promote_dev_spec_to_prod.py consumes), so a normal release run needs only the
run id and version:

    python3 build_release_artifacts.py \
        --run-id 26592936143 \
        --version v0.15.0 \
        --output-dir .

With ``--release-input scripts/release/release_input.yaml`` the scope is only the
release entries that file lists (the Release Automation always passes it): a release
candidate that is not listed needs no bundle, so a failed test of one does not stop
the release.

Override the scope with one or more --model flags (e.g. to rebuild a single
model, or to package models that are not in the release list):

    python3 build_release_artifacts.py \
        --run-id 26592936143 \
        --version v0.15.0 \
        --model speecht5_tts=p150,p300x2 \
        --model whisper-large-v3=p150,p300x2 \
        --output-dir .

Other flags: --repo, --ci-config, --release-input, --output-dir, --keep-temp, and --strict
(turn the internal device-token check from a warning into a hard error).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.release.model_spec_resolver import (  # noqa: E402
    load_dev_model_spec_sources,
    resolve_release_combos,
)
from scripts.release.release_input import (  # noqa: E402
    collect_release_scope,
    load_release_input,
)
from scripts.release.release_scope import extract_bundle_identity  # noqa: E402
from utils.model_naming import (  # noqa: E402
    device_from_ci_job_name,
    has_leaf_job_names,
    model_name_variants,
    slugify_model_id,
)

# Which tt-shield workflow ran a released entry's jobs. Deliberately duplicated
# in scripts/release/create_post_release_pr.py rather than shared, so each
# release script stays self-contained; keep the two copies in step.
RELEASE_KIND = "release"
TRAINING_KIND = "training_tests"


def workflow_kind(model_spec) -> str:
    """Which tt-shield workflow produced this entry's logs bundle and job.

    TRAINING models run under ``training_tests``; everything else under
    ``release``. Total and duck-typed: a missing, ``None`` or unrecognised
    ``model_type`` (and ``None`` itself) yields ``release``, so entries without
    the field behave exactly as before.
    """
    model_type = getattr(model_spec, "model_type", None)
    if model_type is None:
        return RELEASE_KIND
    name = getattr(model_type, "name", None) or str(model_type)
    is_training = str(name).rsplit(".", 1)[-1].strip().upper() == "TRAINING"
    return TRAINING_KIND if is_training else RELEASE_KIND


def artifact_prefix(kind: str = RELEASE_KIND) -> str:
    """``workflow_logs_<kind>_`` -- the prefix tt-shield gives a logs bundle."""
    return f"workflow_logs_{kind}_"


# The release prefix. Still used for the inner-zip filenames inside the produced
# bundle, which are a downstream contract: see bundle_name().
ARTIFACT_PREFIX = artifact_prefix()

#: impl selector for a manual --model scope: any impl's bundle for the device.
ANY_IMPL = object()
DEFAULT_REPO = "tenstorrent/tt-shield"
DEFAULT_CI_CONFIG = REPO_ROOT / ".github" / "workflows" / "models-ci-config.json"
DEFAULT_DEV_DIR = REPO_ROOT / "workflows" / "model_specs" / "dev"

# ---------------------------------------------------------------------------
# Defaults — override any of them on the command line.
# ---------------------------------------------------------------------------
DEFAULT_VERSION = "v0.15.0"
DEFAULT_RUN_ID = "26592936143"


def resolve_configured_scope(ci_config: dict, dev_dir: Path, release_input=None):
    """Release scope from the CI config's ``release`` entries.

    ``release_input`` (a ``ReleaseInput``) keeps only the entries it lists.

    Returns ``(targets, expected, kinds)``:

    * ``targets``  -- ``{(model, impl): [devices]}``; ``impl`` is the CI
      config's explicit impl (``None`` = default), so two impls of one
      model/device are two targets.
    * ``expected`` -- ``{(model, device, impl): identity}``, the exact runtime
      identity each bundle must carry.
    * ``kinds``    -- ``{model: [workflow kinds]}``.
    """
    # resolve_release_combos() rejects two selectors resolving to one identity.
    resolved = resolve_release_combos(
        collect_release_scope(ci_config, release_input),
        load_dev_model_spec_sources(dev_dir),
    )
    expected = {}
    targets: dict[tuple, list[str]] = {}
    kinds: dict[str, list[str]] = {}
    archive_owners = {}
    for item in resolved:
        model = item.identity[0]
        device = item.combo.device.name.lower()
        impl = item.combo.impl
        # The logs artifact carries model token, runner and impl -- not the
        # engine -- so two identities that differ only by engine (or whose
        # model ids escape to one token) cannot be told apart.
        archive_key = (slugify_model_id(model), device, impl)
        archive_owner = archive_owners.get(archive_key)
        if archive_owner is not None and archive_owner != item.identity:
            raise ValueError(
                f"Release identities {archive_owner!r} and {item.identity!r} "
                f"collide on artifact filename token {archive_key!r}"
            )
        archive_owners[archive_key] = item.identity
        key = (model, device, impl)
        if key in expected and expected[key] != item.identity:
            raise ValueError(
                f"Artifact names cannot distinguish exact identities "
                f"{expected[key]!r} and {item.identity!r}"
            )
        expected[key] = item.identity
        targets.setdefault((model, impl), [])
        if device not in targets[(model, impl)]:
            targets[(model, impl)].append(device)
        # The same HF model can be released under both a serving impl and a
        # TRAINING impl, which tt-shield runs in different workflows -- so the
        # kinds are collected per model, not assumed to be one.
        kind = workflow_kind(item.model_spec)
        kinds.setdefault(model, [])
        if kind not in kinds[model]:
            kinds[model].append(kind)
    return targets, expected, kinds


def bundle_name(
    model: str, device: str, impl: str | None = None, shared: bool = False
) -> str:
    """Inner zip name for one released bundle.

    ``workflow_logs_release_<model>_<device>.zip`` -- the name every release so
    far has used, which downstream readers rely on. Only when ``shared`` (the
    model/device ships more than one impl in this release) does an explicit
    impl add ``_<impl>``; the default impl keeps the plain name.
    """
    base = f"{ARTIFACT_PREFIX}{slugify_model_id(model)}_{device}"
    return f"{base}_{impl}.zip" if impl and shared else f"{base}.zip"


# ---------------------------------------------------------------------------
# gh helpers
# ---------------------------------------------------------------------------
def run_gh(args: list[str], binary: bool = False):
    """Run a `gh` command, exiting with its stderr on failure."""
    proc = subprocess.run(["gh", *args], capture_output=True)
    if proc.returncode != 0:
        sys.exit(
            f"ERROR: `gh {' '.join(args)}` failed (exit {proc.returncode}):\n"
            + proc.stderr.decode(errors="replace")
        )
    return proc.stdout if binary else proc.stdout.decode()


def gh_json_lines(endpoint: str, jq: str) -> list[dict]:
    """Page through a REST endpoint and parse one compact JSON object per line."""
    out = run_gh(["api", "--paginate", endpoint, "--jq", jq])
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def list_artifacts(repo: str, run_id: str) -> list[dict]:
    return gh_json_lines(
        f"repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100",
        ".artifacts[] | {id, name, size_in_bytes, expired, created_at}",
    )


def list_jobs(repo: str, run_id: str, attempts: str = "latest") -> list[dict]:
    # filter=latest: only the run's most recent attempt. A job that attempt did
    # not re-execute (it passed earlier) is listed with its original window, so
    # every job here is the latest execution of its leaf -- which is what
    # successful_uploader needs to tell re-run bundles apart. filter=all adds
    # every earlier attempt's jobs: a carried-over job gets a new id in the new
    # attempt, but its report artifact keeps the original one (report_fallback).
    return gh_json_lines(
        f"repos/{repo}/actions/runs/{run_id}/jobs?filter={attempts}&per_page=100",
        ".jobs[] | {id, name, conclusion, started_at, completed_at, run_attempt}",
    )


# ---------------------------------------------------------------------------
# runner / device resolution
# ---------------------------------------------------------------------------
def runner_of(artifact_name: str, model: str, kind: str = RELEASE_KIND) -> str:
    """workflow_logs_<kind>_<model>_<runner>_<suffix>  ->  <runner>.

    Assumes a single-token suffix (e.g. ``default``). `model` is matched
    exactly, so models that share a prefix (foo vs foo-turbo) are unambiguous
    because of the underscore boundary after the model name.
    """
    token = artifact_model_token(artifact_name, model, kind)
    if token is None:
        raise ValueError(f"Artifact {artifact_name!r} does not match model {model!r}")
    rest = artifact_name[len(artifact_prefix(kind)) + len(token) + 1 :]
    return rest.rsplit("_", 1)[0]


def artifact_model_token(
    artifact_name: str, model: str, kind: str = RELEASE_KIND
) -> str | None:
    prefix = artifact_prefix(kind)
    matches = [
        token
        for token in model_name_variants(model)
        if artifact_name.startswith(f"{prefix}{token}_")
    ]
    return max(matches, key=len) if matches else None


def impl_of(artifact_name: str) -> str | None:
    """workflow_logs_..._<impl-or-default>  ->  impl, or None for ``default``."""
    suffix = artifact_name.rsplit("_", 1)[-1]
    return None if suffix == "default" else suffix


def device_from_jobs(
    jobs: list[dict],
    model: str,
    runner: str,
    kind: str = RELEASE_KIND,
    impl: str | None = None,
) -> str | None:
    """Find the device a (model, runner[, impl]) leaf ran on, from its job name
    (:func:`utils.model_naming.device_from_ci_job_name`).

    A run from before tt-shield named jobs ``<model>@<impl>`` gave the impl's
    job the bare model token. The logs artifact already proves the impl ran and
    the runner label pins its job, so such a run falls back to that name.
    """
    names = [job.get("name", "") for job in jobs]
    for candidate in _leaf_job_impls(names, impl):
        for name in names:
            device = device_from_ci_job_name(name, kind, model, runner, candidate)
            if device:
                return device
    return None


def _leaf_job_impls(names: list[str], impl: str | None) -> list[str | None]:
    """Impl spellings to try for a leaf's job name: a run from before
    ``<model>@<impl>`` job names also gave an impl's job the bare model token."""
    if impl and not has_leaf_job_names(names):
        return [impl, None]
    return [impl]


def jobs_for_leaf(
    jobs: list[dict],
    model: str,
    runner: str,
    kind: str = RELEASE_KIND,
    impl: str | None = None,
) -> list[dict]:
    """The jobs whose name is this (model, runner[, impl]) leaf's job, matched
    exactly as :func:`device_from_jobs` matches them."""
    names = [job.get("name", "") for job in jobs]
    for candidate in _leaf_job_impls(names, impl):
        found = [
            job
            for job in jobs
            if device_from_ci_job_name(
                job.get("name", ""), kind, model, runner, candidate
            )
        ]
        if found:
            return found
    return []


def _parse_ts(value: str | None) -> datetime | None:
    """A GitHub API timestamp (``2026-10-06T17:07:59Z``) as an aware datetime."""
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def successful_uploader(
    artifact: dict, jobs: list[dict], model: str, kind: str = RELEASE_KIND
) -> dict | None:
    """The successful job that uploaded ``artifact``, or None.

    Re-running a tt-shield run keeps every attempt's artifacts under the one run
    id, and a re-run job re-uploads its bundle under the same name -- so the
    name cannot say which attempt (cancelled, failed, passed) a bundle is from.
    Its upload time can: it falls inside the run window of the job that
    uploaded it. The job is matched by name as well as time, because parallel
    jobs overlap and a failed attempt's bundle can land inside another leaf's
    window. ``jobs`` holds the run's latest attempt only (:func:`list_jobs`).
    """
    created = _parse_ts(artifact.get("created_at"))
    if created is None:
        return None
    runner = runner_of(artifact["name"], model, kind)
    for job in jobs_for_leaf(jobs, model, runner, kind, impl_of(artifact["name"])):
        start = _parse_ts(job.get("started_at"))
        end = _parse_ts(job.get("completed_at"))
        if (
            job.get("conclusion") == "success"
            and start is not None
            and end is not None
            and start <= created <= end
        ):
            return job
    return None


def prefer_latest_successful(
    bundles: list[dict], jobs: list[dict], model: str, kind_of: dict[str, str]
) -> list[dict]:
    """Narrow equally valid bundles of one leaf to the one a successful job of
    the run's latest attempt uploaded. ``bundles`` comes back unchanged when that
    does not single one out, so the caller's ambiguity check still fires."""
    uploaders = {
        b["id"]: successful_uploader(b, jobs, model, kind_of[b["name"]])
        for b in bundles
    }
    kept = [b for b in bundles if uploaders[b["id"]] is not None]
    if len(kept) != 1:
        return bundles
    job = uploaders[kept[0]["id"]]
    ignored = ", ".join(
        f"{b['id']} ({b.get('created_at')})" for b in bundles if b is not kept[0]
    )
    print(
        f"  ~ {len(bundles)} bundles for one leaf (tt-shield re-runs): using "
        f"{kept[0]['id']} ({kept[0].get('created_at')}) from successful job "
        f"{job['id']} (attempt {job.get('run_attempt')}); ignoring {ignored}"
    )
    return kept


def same_execution(a: dict, b: dict) -> bool:
    """True if two job records are one execution: the same id, or a job carried
    over into a later attempt (new id, the original's start and completion)."""
    if a.get("id") == b.get("id"):
        return True
    return bool(a.get("started_at")) and all(
        a.get(key) == b.get(key) for key in ("started_at", "completed_at")
    )


def report_fallback(
    model, device, artifacts, jobs, kinds, impl, all_jobs=None
) -> dict | None:
    """The leaf's ``report_<kind>_<model>_<runner>_<job id>`` artifact, for when
    the run has no usable logs bundle for it (the job passed but its logs upload
    failed). The report's job id must be a successful job of any attempt
    (``all_jobs``; a carried-over job keeps its first id in the report) of this
    (model, runner, impl) leaf on ``device``, and the leaf's job in the latest
    attempt (``jobs``) must be that same execution and have succeeded: the same
    id, or a carried-over copy, which keeps the start and completion times. A
    job that ran again in a later attempt has new times, so an earlier
    execution's report is never packed for it.
    """
    impl = None if impl is ANY_IMPL else impl
    successful = {
        j.get("id"): j
        for j in (jobs if all_jobs is None else all_jobs)
        if j.get("conclusion") == "success"
    }
    for artifact in artifacts:
        for kind in kinds:
            for token in model_name_variants(model):
                head = f"report_{kind}_{token}_"
                if not artifact["name"].startswith(head):
                    continue
                runner, _, job_id = artifact["name"][len(head) :].rpartition("_")
                job = successful.get(int(job_id)) if job_id.isdigit() else None
                latest = [
                    j
                    for j in jobs_for_leaf(jobs, model, runner, kind, impl)
                    if job is not None and j.get("name") == job.get("name")
                ]
                if not latest or not all(
                    j.get("conclusion") == "success" and same_execution(j, job)
                    for j in latest
                ):
                    continue
                if (
                    device_from_jobs([job], model, runner, kind, impl) or ""
                ).lower() == device.lower():
                    message = (
                        f"no workflow-logs bundle for model '{model}' device "
                        f"'{device}' in this run; packing report artifact "
                        f"'{artifact['name']}' of successful job {job['id']} "
                        f"(attempt {job.get('run_attempt')}) instead."
                    )
                    print(f"  WARNING: {message}")
                    if os.environ.get("GITHUB_ACTIONS") == "true":
                        print(f"::warning::{message}")
                    return artifact
    return None


def token_in_names(names: list[str], device: str) -> bool:
    """True if `device` appears as a standalone token in any path (so that
    ``p150`` does NOT match inside the runner label ``p150b``)."""
    pat = re.compile(r"(?<![0-9A-Za-z])" + re.escape(device) + r"(?![0-9A-Za-z])")
    return any(pat.search(n) for n in names)


def validate_bundle_identity(bundle: Path, expected_identity):
    actual_identity = extract_bundle_identity(bundle)
    if actual_identity != expected_identity:
        raise ValueError(
            f"Runtime identity {actual_identity!r} does not match configured "
            f"{expected_identity!r}"
        )
    return actual_identity


def validate_staged_identity_set(expected, validated) -> None:
    if validated != expected:
        raise ValueError(
            "Staged runtime identities do not match configured scope: "
            f"missing={sorted(expected - validated)!r}, "
            f"extra={sorted(validated - expected)!r}"
        )


# ---------------------------------------------------------------------------
# download + verification
# ---------------------------------------------------------------------------
def download_artifact(
    repo: str, artifact: dict, dest_dir: Path, cache: dict[int, Path]
) -> Path:
    """Download an artifact as its raw .zip (not extracted). Verifies the
    on-disk size against the API-reported size and the zip's integrity."""
    aid = artifact["id"]
    if aid in cache:
        return cache[aid]
    if artifact.get("expired"):
        sys.exit(
            f"ERROR: artifact '{artifact['name']}' (id {aid}) has expired and cannot be downloaded."
        )
    data = run_gh(["api", f"repos/{repo}/actions/artifacts/{aid}/zip"], binary=True)
    path = dest_dir / f"{aid}.zip"
    path.write_bytes(data)

    expected = artifact.get("size_in_bytes")
    actual = path.stat().st_size
    if expected and actual != expected:
        sys.exit(
            f"ERROR: size mismatch for '{artifact['name']}': downloaded {actual} bytes, expected {expected}."
        )
    try:
        with zipfile.ZipFile(path) as zf:
            bad = zf.testzip()
        if bad is not None:
            sys.exit(f"ERROR: corrupt entry '{bad}' in '{artifact['name']}'.")
    except zipfile.BadZipFile:
        sys.exit(f"ERROR: '{artifact['name']}' is not a valid zip file.")

    cache[aid] = path
    return path


def resolve_model(
    model: str,
    devices: list[str],
    artifacts: list[dict],
    jobs: list[dict],
    repo: str,
    tmp: Path,
    cache: dict[int, Path],
    expected_identities: dict[tuple, tuple] | None = None,
    kinds: list[str] | None = None,
    impl=ANY_IMPL,
    all_jobs: list[dict] | None = None,
) -> dict[str, dict]:
    """Return {device: artifact} for the requested devices of one (model, impl).

    ``impl`` is the CI config's explicit impl (``None`` = the default impl): only
    bundles whose artifact suffix names it are candidates, so two impls of one
    model/device each get their own bundle. ``ANY_IMPL`` (a manual --model
    scope) considers every bundle of the model.
    """
    expected_identities = expected_identities or {}
    kinds = list(kinds) if kinds else [RELEASE_KIND]
    # Remember which kind each candidate matched: the runner and job-name
    # lookups below need the same prefix the artifact was found under.
    kind_of: dict[str, str] = {}
    candidates = []
    for artifact in artifacts:
        if impl is not ANY_IMPL and impl_of(artifact["name"]) != impl:
            continue
        for kind in kinds:
            if artifact_model_token(artifact["name"], model, kind) is not None:
                kind_of[artifact["name"]] = kind
                candidates.append(artifact)
                break
    if not candidates:
        reports = {
            d: report_fallback(model, d, artifacts, jobs, kinds, impl, all_jobs)
            for d in devices
        }
        if all(reports.values()):
            return reports
        # Every token a producer may have used is tried, for every kind in play
        # (the canonical token is the '__' form -- GitHub forbids '/' in artifact
        # names), so a miss here is almost never a naming mismatch: it means the
        # run produced no logs bundle of that kind for this model. List what it
        # did produce so that is obvious.
        tried = ", ".join(
            f"{artifact_prefix(k)}{t}_*"
            for k in kinds
            for t in model_name_variants(model)
        )
        present = sorted(
            a["name"] for a in artifacts if a["name"].startswith("workflow_logs_")
        )
        listed = "\n".join(f"         - {n}" for n in present) or "         (none)"
        which = "" if impl is ANY_IMPL else f" impl '{impl or 'default'}'"
        sys.exit(
            f"ERROR: no {'/'.join(kinds)} workflow-logs artifact for model '{model}'{which}.\n"
            f"       Tried: {tried}\n"
            f"       workflow_logs_* artifacts present in this run:\n{listed}\n"
            f"       If those are all for another workflow kind, this run did not\n"
            f"       execute the {'/'.join(kinds)} jobs for this model - check that\n"
            f"       --run-id points at a tt-shield run whose jobs actually ran."
        )

    # Primary: map each candidate's runner -> device via the run's job names.
    by_device: dict[str, list[dict]] = {}
    for a in candidates:
        kind = kind_of[a["name"]]
        runner = runner_of(a["name"], model, kind)
        dev = device_from_jobs(jobs, model, runner, kind, impl_of(a["name"]))
        if dev:
            by_device.setdefault(dev, []).append(a)

    # Fallback: for any still-missing requested device, classify candidates by
    # the device token embedded in their own file names (ground truth).
    if any(d not in by_device for d in devices):
        for a in candidates:
            path = download_artifact(repo, a, tmp, cache)
            with zipfile.ZipFile(path) as zf:
                names = zf.namelist()
            for d in devices:
                if d not in by_device and token_in_names(names, d):
                    by_device.setdefault(d, []).append(a)

    chosen: dict[str, dict] = {}
    for d in devices:
        if d not in by_device:
            report = report_fallback(model, d, artifacts, jobs, kinds, impl, all_jobs)
            if report is not None:
                chosen[d] = report
                continue
            found = ", ".join(sorted(by_device)) or "none"
            runners = ", ".join(
                runner_of(a["name"], model, kind_of[a["name"]]) for a in candidates
            )
            sys.exit(
                f"ERROR: could not find an artifact for model '{model}' device '{d}'.\n"
                f"       Devices resolved for this model: {found}.\n"
                f"       Candidate runner labels seen: {runners}."
            )
        device_candidates = by_device[d]
        expected_identity = expected_identities.get(
            (model, d, None if impl is ANY_IMPL else impl)
        )
        if expected_identity is None:
            chosen[d] = device_candidates[0]
            continue

        matching = []
        rejected = []
        for artifact in device_candidates:
            path = download_artifact(repo, artifact, tmp, cache)
            try:
                validate_bundle_identity(path, expected_identity)
            except ValueError as exc:
                rejected.append(f"{artifact['name']!r}: {exc}")
            else:
                matching.append(artifact)
        if len(matching) > 1:
            matching = prefer_latest_successful(matching, jobs, model, kind_of)
        if not matching:
            # e.g. a failed earlier attempt's bundle with no runtime spec
            report = report_fallback(model, d, artifacts, jobs, kinds, impl, all_jobs)
            if report is not None:
                chosen[d] = report
                continue
        if len(matching) != 1:
            details = "; ".join(rejected) or "none"
            found = "".join(
                f"\n         - {a['id']} {a['name']} "
                f"(uploaded {a.get('created_at') or 'at an unknown time'})"
                for a in matching
            )
            hint = (
                "\n       None of them, or more than one, was uploaded by a "
                "successful job of the tt-shield run's latest attempt."
                if len(matching) > 1
                else ""
            )
            sys.exit(
                f"ERROR: expected one artifact for exact identity "
                f"{expected_identity!r}, found {len(matching)}. "
                f"Rejected candidates: {details}{found}{hint}"
            )
        chosen[d] = matching[0]
    return chosen


# ---------------------------------------------------------------------------
# packaging
# ---------------------------------------------------------------------------
def package(version: str, staged: dict[str, Path], out_dir: Path) -> Path:
    """Write <version>-release_artifacts.zip: a single top-level folder holding
    the inner zips, all stored uncompressed (matches the previous release)."""
    root = f"{version}-release_artifacts"
    out_path = out_dir / f"{root}.zip"
    now = time.localtime()[:6]

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_STORED) as zf:
        # explicit directory entry, like the previous release package
        dir_info = zipfile.ZipInfo(root + "/", date_time=now)
        dir_info.external_attr = (0o40755 << 16) | 0x10  # drwxr-xr-x + MS-DOS dir bit
        zf.writestr(dir_info, b"")

        for arcname in sorted(staged):
            src = staged[arcname]
            mtime = time.localtime(src.stat().st_mtime)[:6]
            info = zipfile.ZipInfo(f"{root}/{arcname}", date_time=mtime)
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_STORED
            zf.writestr(info, src.read_bytes())

    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_model_specs(specs: list[str]) -> dict[str, list[str]]:
    """Parse repeated --model MODEL=dev1,dev2 into {model: [devices]}."""
    out: dict[str, list[str]] = {}
    for spec in specs:
        if "=" not in spec:
            sys.exit(
                f"ERROR: bad --model spec '{spec}'. Use MODEL=device1,device2 (e.g. speecht5_tts=p150,p300x2)."
            )
        model, devs = spec.split("=", 1)
        model = model.strip()
        devices = [d.strip() for d in devs.split(",") if d.strip()]
        if not model or not devices:
            sys.exit(
                f"ERROR: bad --model spec '{spec}'. Need a model and at least one device."
            )
        out.setdefault(model, [])
        for d in devices:
            if d not in out[model]:
                out[model].append(d)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build <version>-release_artifacts.zip from a tt-shield Release Actions run.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--repo", default=DEFAULT_REPO, help=f"GitHub repo (default: {DEFAULT_REPO})"
    )
    ap.add_argument(
        "--ci-config",
        default=str(DEFAULT_CI_CONFIG),
        help="CI config JSON providing the default release model list "
        f"(default: {DEFAULT_CI_CONFIG}). Ignored when --model is given.",
    )
    ap.add_argument(
        "--release-input",
        default=None,
        help="release_input.yaml: package only the release entries it lists "
        "(default: every release entry of --ci-config). Ignored when --model is given.",
    )
    ap.add_argument(
        "--dev-dir",
        default=str(DEFAULT_DEV_DIR),
        help="Dev catalog used to resolve exact config identities",
    )
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID, help="Actions run ID")
    ap.add_argument(
        "--version", default=DEFAULT_VERSION, help="Release version, e.g. v0.15.0"
    )
    ap.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="MODEL=dev1,dev2",
        help="Model and its devices, e.g. Qwen3-32B=galaxy. Repeatable. If omitted, "
        "the scope is read from the 'release' entries in --ci-config.",
    )
    ap.add_argument(
        "--output-dir",
        "--destination",
        default=".",
        dest="output_dir",
        help="Where to write the final zip. Accepts absolute path, relative path, or '.' for cwd (default: cwd)",
    )
    ap.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep the temp download dir for inspection",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Treat a missing internal device token as a hard error (default: warn)",
    )
    args = ap.parse_args()

    if args.model:
        targets = {
            (model, ANY_IMPL): devices
            for model, devices in parse_model_specs(args.model).items()
        }
        expected_identities = {}
        model_kinds = {}
        print(
            "WARNING: manual --model scope does not perform final exact-identity "
            "verification.",
            file=sys.stderr,
        )
    else:
        ci_config_path = Path(args.ci_config).expanduser()
        try:
            ci_config = json.loads(ci_config_path.read_text())
        except FileNotFoundError:
            sys.exit(f"ERROR: CI config not found: {ci_config_path}")
        try:
            targets, expected_identities, model_kinds = resolve_configured_scope(
                ci_config,
                Path(args.dev_dir).expanduser(),
                release_input=(
                    load_release_input(Path(args.release_input).expanduser())
                    if args.release_input
                    else None
                ),
            )
        except ValueError as exc:
            sys.exit(f"ERROR: {exc}")
        if not targets:
            sys.exit(
                f"ERROR: no models are marked 'release' in {ci_config_path}.\n"
                f"       Add a ci.release entry, or pass --model MODEL=dev1,dev2 explicitly."
            )

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Repo:    {args.repo}")
    print(f"Run:     {args.run_id}")
    print(f"Version: {args.version}")
    print("Scope:")
    for (m, impl), devs in targets.items():
        kinds = model_kinds.get(m) or [RELEASE_KIND]
        suffix = "" if kinds == [RELEASE_KIND] else f"  [{'/'.join(kinds)}]"
        label = "" if impl is ANY_IMPL else f" [{impl or 'default'}]"
        print(f"  - {m}{label}: {', '.join(devs)}{suffix}")
    print()

    print("Fetching artifact and job listings ...")
    artifacts = list_artifacts(args.repo, args.run_id)
    jobs = list_jobs(args.repo, args.run_id, "latest")
    all_jobs = list_jobs(args.repo, args.run_id, "all")
    print(f"  {len(artifacts)} artifacts, {len(jobs)} jobs.\n")

    # A model/device shipping several impls names its explicit-impl bundles
    # apart (bundle_name); every other bundle keeps the plain name.
    per_device: dict[tuple[str, str], int] = {}
    for (model, _impl), devices in targets.items():
        for device in devices:
            per_device[(model, device)] = per_device.get((model, device), 0) + 1

    tmp_dir = Path(tempfile.mkdtemp(prefix="release_artifacts_"))
    cache: dict[int, Path] = {}
    staged: dict[str, Path] = {}  # inner-zip filename -> staged path
    validated_identities = set()

    try:
        for (model, impl), devices in targets.items():
            chosen = resolve_model(
                model,
                devices,
                artifacts,
                jobs,
                args.repo,
                tmp_dir,
                cache,
                expected_identities,
                model_kinds.get(model),
                impl=impl,
                all_jobs=all_jobs,
            )
            config_impl = None if impl is ANY_IMPL else impl
            for device in devices:
                artifact = chosen[device]
                src = download_artifact(args.repo, artifact, tmp_dir, cache)
                # A report fallback holds no runtime spec or logs; its job id
                # already pinned it to this leaf (report_fallback).
                is_report = artifact["name"].startswith("report_")

                expected_identity = expected_identities.get(
                    (model, device, config_impl)
                )
                if expected_identity is not None and is_report:
                    validated_identities.add(expected_identity)
                elif expected_identity is not None:
                    try:
                        validated_identities.add(
                            validate_bundle_identity(src, expected_identity)
                        )
                    except ValueError as exc:
                        sys.exit(
                            f"ERROR: bundle '{artifact['name']}' has invalid "
                            f"runtime-spec evidence: {exc}"
                        )

                # ground-truth check: the device must appear as a token inside the bundle
                with zipfile.ZipFile(src) as zf:
                    names = zf.namelist()
                if not is_report and not token_in_names(names, device):
                    msg = (
                        f"device token '{device}' not found inside bundle "
                        f"'{artifact['name']}' (resolved from runner "
                        f"'{runner_of(artifact['name'], model)}')."
                    )
                    if args.strict:
                        sys.exit(f"ERROR: {msg}")
                    print(f"  WARNING: {msg}")

                inner_name = bundle_name(
                    model, device, config_impl, per_device[(model, device)] > 1
                )
                if is_report:
                    inner_name = inner_name.replace(
                        ARTIFACT_PREFIX, "report_release_", 1
                    )
                staged_path = tmp_dir / inner_name
                staged_path.write_bytes(src.read_bytes())
                staged[inner_name] = staged_path
                print(
                    f"  + {inner_name:55s}  <- {artifact['name']}  "
                    f"({artifact.get('size_in_bytes', '?')} bytes)"
                )

        expected_identity_set = set(expected_identities.values())
        if expected_identity_set:
            try:
                validate_staged_identity_set(
                    expected_identity_set,
                    validated_identities,
                )
            except ValueError as exc:
                sys.exit(f"ERROR: {exc}")

        print(f"\nPackaging {len(staged)} bundles ...")
        out_path = package(args.version, staged, out_dir)
        print(f"\nDone: {out_path}  ({out_path.stat().st_size} bytes)")
    finally:
        if args.keep_temp:
            print(f"\n(temp dir kept: {tmp_dir})")
        else:
            import shutil

            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
