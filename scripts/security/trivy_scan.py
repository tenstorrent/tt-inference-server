# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Trivy scan of container images: choose the images, turn the report into findings, apply the gate.

The workflow .github/workflows/trivy-image-scan.yml calls three commands:

  plan    which images to scan: the ones given, or the newest image of each package that
          release_model_spec.json sends users to. In a public repository only images that
          anyone can pull are accepted, because the log, the summary and the artifacts of
          a run are public too.
  report  Trivy's JSON report -> summary.md, findings.csv, a redacted copy of the report
          and verdict.json (counts and the gate).
  gate    exit 2 when verdict.json says the gate failed.

Standard library only: the workflow runs it on the runner's own Python.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

REGISTRY = "ghcr.io"
OWNER_PREFIX = f"{REGISTRY}/tenstorrent/"
EXIT_GATE_FAILED = 2

# --------------------------------------------------------------------------------------
# plan: which images, and may this run show their findings
# --------------------------------------------------------------------------------------


class PlanError(Exception):
    """The run cannot start. The message lists every problem, one per line."""


_NAME = r"[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*"
_IMAGE_RE = re.compile(
    rf"^{re.escape(OWNER_PREFIX)}(?P<path>{_NAME}(?:/{_NAME})*)"
    r"(?::(?P<tag>[A-Za-z0-9_][A-Za-z0-9._-]{0,127}))?"
    r"(?:@(?P<digest>sha256:[0-9a-f]{64}))?$"
)
_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)")
_MANIFEST_ACCEPT = ", ".join(
    [
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    ]
)


@dataclass(frozen=True)
class ImageRef:
    text: str
    repository: str  # tenstorrent/<package>, the name the registry uses
    reference: str  # the digest when there is one, else the tag


@dataclass(frozen=True)
class PlannedImage:
    image: str
    name: str  # safe in an artifact name, and different for every image
    label: str  # short, for the job title
    access: str  # what the plan found out about who can pull the image


def parse_image(text: str) -> ImageRef:
    """An image of ghcr.io/tenstorrent with a tag or a digest. Any other registry is refused:
    the workflow logs in to ghcr.io only, and Trivy would send those credentials to the
    registry an image names."""
    match = _IMAGE_RE.match(text)
    if match is None:
        raise ValueError(f"{text}: not an image of {OWNER_PREFIX}<package>:<tag>")
    tag, digest = match["tag"], match["digest"]
    if tag is None and digest is None:
        raise ValueError(f"{text}: give a tag or a digest")
    return ImageRef(text, "tenstorrent/" + match["path"], digest or tag)


def parse_image_list(text: str) -> List[str]:
    """Images separated by spaces, commas or new lines; '#' starts a comment."""
    entries: List[str] = []
    for line in text.splitlines():
        entries += [part for part in re.split(r"[\s,]+", line.split("#", 1)[0]) if part]
    return list(dict.fromkeys(entries))


def _docker_images(node) -> List[str]:
    found: List[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "docker_image" and isinstance(value, str):
                found.append(value)
            else:
                found += _docker_images(value)
    elif isinstance(node, list):
        for item in node:
            found += _docker_images(item)
    return found


def newest_release_images(catalogue: dict) -> List[str]:
    """The newest image of each package the release catalogue sends users to. Newest means
    the highest version at the start of the tag (0.26.1-<tt-metal>-<vllm>)."""
    newest: Dict[str, Tuple[Tuple[int, ...], str]] = {}
    for image in _docker_images(catalogue):
        repository, _, tag = image.rpartition(":")
        match = _VERSION_RE.match(tag)
        if not repository.startswith(OWNER_PREFIX) or match is None:
            continue
        key = (tuple(int(part) for part in match.groups()), tag)
        if repository not in newest or key > newest[repository][0]:
            newest[repository] = (key, image)
    return sorted(image for _, image in newest.values())


def anonymous_access(
    image: ImageRef,
    urlopen: Callable = urllib.request.urlopen,
    attempts: int = 3,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Ask the registry for the image's manifest without credentials.

    public       the manifest came back
    missing-tag  the package is public, this tag is not in it
    not-public   the registry refused, or does not show the package to everybody
    """
    token_url = f"https://{REGISTRY}/token?service={REGISTRY}&scope=repository:{image.repository}:pull"
    manifest_url = (
        f"https://{REGISTRY}/v2/{image.repository}/manifests/{image.reference}"
    )
    last_error = "no answer"
    for attempt in range(1, attempts + 1):
        try:
            with urlopen(urllib.request.Request(token_url), timeout=30) as response:
                token = json.load(response)["token"]
            request = urllib.request.Request(
                manifest_url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": _MANIFEST_ACCEPT,
                },
            )
            with urlopen(request, timeout=30):
                return "public"
        except urllib.error.HTTPError as error:
            if error.code in (401, 403):
                return "not-public"
            if error.code == 404:
                try:
                    code = json.load(error)["errors"][0]["code"]
                except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                    code = ""  # no readable error body
                return "missing-tag" if code == "MANIFEST_UNKNOWN" else "not-public"
            last_error = f"HTTP {error.code}"
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            ValueError,
            KeyError,
        ) as error:
            last_error = str(error)
        if attempt < attempts:
            sleep(3.0 * attempt)
    raise PlanError(
        f"{image.text}: {REGISTRY} did not answer ({last_error}); start the run again"
    )


def artifact_name(image: str) -> str:
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", image[len(OWNER_PREFIX) :]).strip("-")
    return f"{base[:70]}-{hashlib.sha256(image.encode()).hexdigest()[:8]}"


def _label(ref: ImageRef) -> str:
    """package:tag for the job title; package@sha256:<12 digits> for an image given by digest."""
    package = ref.repository.split("/", 1)[1]
    tag = ref.text.partition("@")[0].rsplit("/", 1)[-1].partition(":")[2]
    return f"{package}:{tag[:24]}" if tag else f"{package}@{ref.reference[:19]}"


def plan(
    images_text: str,
    catalogue: Optional[dict],
    repository_visibility: str,
    allow_non_public: bool,
    probe: Callable[[ImageRef], str] = anonymous_access,
) -> Tuple[List[PlannedImage], List[str]]:
    """The images to scan and the warnings to show. Raises PlanError with every problem.

    In a public repository an image that is not public is refused, and skipped when it
    comes from the default list. allow_non_public accepts it: the person who starts the
    run then knows that its log, summary and artifacts are visible to everyone."""
    errors: List[str] = []
    refs: List[ImageRef] = []
    for text in parse_image_list(images_text):
        try:
            refs.append(parse_image(text))
        except ValueError as error:
            errors.append(str(error))
    if errors:
        raise PlanError("\n".join(errors))

    from_default_list = not refs
    if from_default_list:
        if catalogue is None:
            raise PlanError(
                "no image given, and no release catalogue to take the default images from"
            )
        refs = [parse_image(text) for text in newest_release_images(catalogue)]
        if not refs:
            raise PlanError("the release catalogue names no image of " + OWNER_PREFIX)

    checked = repository_visibility not in ("private", "internal")
    planned: List[PlannedImage] = []
    warnings: List[str] = []
    for ref in refs:
        access = "not checked, the repository is not public"
        if checked:
            seen = probe(ref)
            if seen == "missing-tag":
                message = (
                    f"{ref.text}: the package is public, but this tag is not in it"
                )
                if from_default_list:
                    warnings.append(message + "; skipped")
                else:
                    errors.append(message)
                continue
            if seen == "not-public":
                if not allow_non_public:
                    if from_default_list:
                        warnings.append(f"{ref.text} is not public; skipped")
                    else:
                        errors.append(
                            f"{ref.text} is not public. This repository is public, so the log, the summary "
                            "and the artifacts of this run would show its findings to everyone. Scan it "
                            "on a laptop or from a private repository (scripts/security/README.md), or "
                            "start the run with allow-non-public if that is acceptable."
                        )
                    continue
                access = "not public, scanned because allow-non-public was set"
            else:
                access = "public"
        planned.append(
            PlannedImage(ref.text, artifact_name(ref.text), _label(ref), access)
        )
    if errors:
        raise PlanError("\n".join(errors))
    if not planned:
        raise PlanError("no image is left to scan")
    return planned, warnings


# --------------------------------------------------------------------------------------
# report: Trivy's JSON -> findings
# --------------------------------------------------------------------------------------

SEVERITIES = ("CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN")
_RANK = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1, "UNKNOWN": 0}
FAIL_ON = {"none": None, "critical": "CRITICAL", "high": "HIGH"}
_PROGRAMS = ("gobinary", "rustbinary")


@dataclass(frozen=True)
class Policy:
    not_executed: Dict[str, str]  # package -> why its findings are not counted
    secret_false_positives: Tuple[
        Tuple[str, str, str], ...
    ]  # (rule, path fragment, reason)


@dataclass
class Finding:
    id: str
    severity: str
    package: str
    installed: str
    fixed: str  # what Trivy says; empty when no fix exists yet
    group: str
    location: str
    copies: int
    title: str
    url: str
    not_counted: str  # why the gate ignores it; empty when it counts

    @property
    def fixable(self) -> bool:
        return bool(self.fixed)


@dataclass(frozen=True)
class Secret:
    rule: str
    severity: str
    title: str
    path: str
    lines: str
    false_positive: str  # the reason; empty when somebody has to look at it
    cleared_in: str = ""  # the part of the path the policy entry names


def load_policy(path: Path) -> Policy:
    data = json.loads(Path(path).read_text())
    return Policy(
        {
            item["package"]: item["reason"]
            for item in data.get("not_executed_packages", [])
        },
        tuple(
            (item["rule"], item["path_contains"], item["reason"])
            for item in data.get("secret_false_positives", [])
        ),
    )


def _severity(item: dict) -> str:
    value = str(item.get("Severity", "UNKNOWN")).upper()
    return value if value in _RANK else "UNKNOWN"


def environment(path: str) -> str:
    """The folder a package belongs to: the environment around its site-packages or
    node_modules, else the folder of the file."""
    path = path.lstrip("/")
    for pattern in (
        r"(?:^|/)lib(?:64)?/python[0-9.]+/(?:site|dist)-packages(?:/|$)",
        r"(?:^|/)node_modules(?:/|$)",
    ):
        match = re.search(pattern, path)
        if match:
            return path[: match.start()] or "/"
    return path.rsplit("/", 1)[0] if "/" in path else path


def _os_label(report: dict) -> str:
    info = (report.get("Metadata") or {}).get("OS") or {}
    family = info.get("Family")
    return (
        f"{str(family).capitalize()} {info.get('Name', '')}".strip()
        if family
        else "Operating system"
    )


def _group(result: dict, vuln: dict, os_label: str, policy: Policy) -> Tuple[str, str]:
    """(where the finding is, why it is not counted: empty when it is)"""
    if result.get("Class") == "os-pkgs":
        reason = policy.not_executed.get(vuln.get("PkgName", ""), "")
        if reason:
            return f"Not executed in a container: {vuln['PkgName']}", reason
        return f"{os_label} system packages", ""
    if result.get("Type") in _PROGRAMS:
        return f"Program /{str(result.get('Target', '')).lstrip('/')}", ""
    path = vuln.get("PkgPath") or ""
    if path:
        return f"Packages in /{environment(path).lstrip('/')}", ""
    return (
        f"{result.get('Target') or result.get('Type') or 'Other'} packages without a file path",
        "",
    )


def read_findings(report: dict, policy: Policy) -> List[Finding]:
    """One finding per vulnerability, package and installed version, however many copies of
    the package the image holds."""
    os_label = _os_label(report)
    unique: Dict[Tuple[str, str, str], Finding] = {}
    places: Dict[Tuple[str, str, str], Set[str]] = {}
    for result in report.get("Results") or []:
        for vuln in result.get("Vulnerabilities") or []:
            key = (
                vuln["VulnerabilityID"],
                vuln["PkgName"],
                vuln.get("InstalledVersion", ""),
            )
            location = vuln.get("PkgPath") or result.get("Target", "")
            if key in unique:
                places[key].add(location)
                continue
            group, reason = _group(result, vuln, os_label, policy)
            unique[key] = Finding(
                id=key[0],
                severity=_severity(vuln),
                package=key[1],
                installed=key[2],
                fixed=vuln.get("FixedVersion", "") or "",
                group=group,
                location=location,
                copies=1,
                title=vuln.get("Title") or (vuln.get("Description") or "")[:120],
                url=vuln.get("PrimaryURL", ""),
                not_counted=reason,
            )
            places[key] = {location}
    for key, finding in unique.items():
        finding.copies = len(places[key])
    return list(unique.values())


def read_secrets(report: dict, policy: Policy) -> List[Secret]:
    found: List[Secret] = []
    for result in report.get("Results") or []:
        for item in result.get("Secrets") or []:
            path = str(result.get("Target", ""))
            rule = str(item.get("RuleID", ""))
            fragment, reason = next(
                (
                    (fragment, why)
                    for r, fragment, why in policy.secret_false_positives
                    if r == rule and fragment in path
                ),
                ("", ""),
            )
            start, end = item.get("StartLine"), item.get("EndLine")
            lines = (
                ""
                if start is None
                else str(start)
                if end in (None, start)
                else f"{start}-{end}"
            )
            found.append(
                Secret(
                    rule,
                    _severity(item),
                    str(item.get("Title", "")),
                    path,
                    lines,
                    reason,
                    fragment,
                )
            )
    return found


def _version_key(version: str) -> List[int]:
    return [int(part) for part in re.findall(r"\d+", version)]


def _lowest_fix(installed: str, fixed: str) -> str:
    """Of the versions that fix one finding, the lowest one above the installed version."""
    options = [part.strip() for part in fixed.split(",") if part.strip()]
    above = [
        option for option in options if _version_key(option) > _version_key(installed)
    ]
    return min(above or options, key=_version_key)


def gate_result(
    findings: Sequence[Finding], secrets: Sequence[Secret], fail_on: str
) -> dict:
    """The gate fails on a fixable vulnerability or a secret nobody has cleared, at or above
    the chosen severity. Findings in packages the policy marks as not executed do not count."""
    threshold = FAIL_ON[fail_on]
    if threshold is None:
        return {"fail_on": "none", "failed": False, "vulnerabilities": 0, "secrets": 0}
    minimum = _RANK[threshold]
    vulnerabilities = sum(
        1
        for f in findings
        if not f.not_counted and f.fixable and _RANK[f.severity] >= minimum
    )
    leaked = sum(
        1 for s in secrets if not s.false_positive and _RANK[s.severity] >= minimum
    )
    return {
        "fail_on": fail_on,
        "failed": bool(vulnerabilities or leaked),
        "vulnerabilities": vulnerabilities,
        "secrets": leaked,
    }


# -- the written report ----------------------------------------------------------------


def _cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def _table(
    header: Sequence[str], rows: Sequence[Sequence], right: Sequence[int] = ()
) -> List[str]:
    divider = ["---:" if index in right else "---" for index in range(len(header))]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(divider) + " |"]
    lines += ["| " + " | ".join(_cell(value) for value in row) + " |" for row in rows]
    return lines


def _n(value: int) -> str:
    return f"{value:,}"


def severity_counts(findings: Sequence[Finding]) -> Dict[str, Dict[str, int]]:
    table = {
        s: {"total": 0, "fixable": 0, "no_fix": 0, "not_counted": 0} for s in SEVERITIES
    }
    for f in findings:
        row = table[f.severity]
        row["total"] += 1
        if f.not_counted:
            row["not_counted"] += 1
        elif f.fixable:
            row["fixable"] += 1
        else:
            row["no_fix"] += 1
    return table


def _update_rows(findings: Sequence[Finding], limit: int) -> Tuple[List[List], int]:
    packages: Dict[Tuple[str, str, str], dict] = {}
    for f in findings:
        if f.not_counted or not f.fixable or f.severity not in ("CRITICAL", "HIGH"):
            continue
        entry = packages.setdefault(
            (f.group, f.package, f.installed),
            {"CRITICAL": 0, "HIGH": 0, "fix": f.installed},
        )
        entry[f.severity] += 1
        fix = _lowest_fix(f.installed, f.fixed)
        if _version_key(fix) > _version_key(entry["fix"]):
            entry["fix"] = fix
    ordered = sorted(
        packages.items(),
        key=lambda item: (-item[1]["CRITICAL"], -item[1]["HIGH"], item[0]),
    )
    rows = [
        [
            _package_label(group, package),
            installed,
            entry["fix"],
            entry["CRITICAL"],
            entry["HIGH"],
            group,
        ]
        for (group, package, installed), entry in ordered[:limit]
    ]
    return rows, max(len(ordered) - limit, 0)


def _package_label(group: str, package: str) -> str:
    """Trivy calls the Go runtime inside a program 'stdlib'; the fix is a rebuild with a newer Go."""
    if group.startswith("Program ") and package == "stdlib":
        return "Go standard library (rebuild with a newer Go)"
    return package


def render_summary(
    image: str,
    report: dict,
    findings: Sequence[Finding],
    secrets: Sequence[Secret],
    gate: dict,
    trivy_version: str,
) -> str:
    metadata = report.get("Metadata") or {}
    digest = next(
        (d.split("@", 1)[1] for d in metadata.get("RepoDigests") or [] if "@" in d), ""
    )
    built = str((metadata.get("ImageConfig") or {}).get("created", ""))[:10]
    facts = [
        f"`{digest}`" if digest else "",
        _os_label(report),
        f"built {built}" if built else "",
    ]
    facts += [
        f"scanned {str(report.get('CreatedAt', ''))[:10]}",
        f"Trivy {trivy_version}" if trivy_version else "",
    ]
    lines = [
        f"## Trivy scan: `{image}`",
        "",
        " · ".join(fact for fact in facts if fact.strip("` ")),
        "",
    ]

    if gate["fail_on"] == "none":
        lines += ["**Gate:** off, this run only reports.", ""]
    elif gate["failed"]:
        lines += [
            f"**Gate failed** (fail on {gate['fail_on']} or worse): {_n(gate['vulnerabilities'])} fixable "
            f"vulnerabilities and {_n(gate['secrets'])} secrets nobody has cleared.",
            "",
        ]
    else:
        lines += [f"**Gate passed** (fail on {gate['fail_on']} or worse).", ""]

    counts = severity_counts(findings)
    lines += ["### Vulnerabilities", ""]
    if not findings:
        lines += ["None found.", ""]
    else:
        rows = [
            [
                s.capitalize(),
                _n(c["total"]),
                _n(c["fixable"]),
                _n(c["no_fix"]),
                _n(c["not_counted"]),
            ]
            for s, c in counts.items()
            if c["total"]
        ]
        lines += _table(
            ["Severity", "Findings", "Fixable", "No fix yet", "Not counted"],
            rows,
            right=(1, 2, 3, 4),
        )
        lines += [
            "",
            "A finding is one vulnerability in one package version, however many copies of the package "
            "the image holds. Fixable means a fixed version exists. Not counted means the policy file "
            "marks the package as not executed in a container (below).",
            "",
        ]

        groups: Dict[str, Dict[str, int]] = {}
        for f in findings:
            if f.not_counted:
                continue
            row = groups.setdefault(
                f.group, {**{s: 0 for s in SEVERITIES}, "fixable_high": 0}
            )
            row[f.severity] += 1
            if f.fixable and f.severity in ("CRITICAL", "HIGH"):
                row["fixable_high"] += 1
        if groups:
            ordered = sorted(
                groups.items(),
                key=lambda item: (
                    -item[1]["fixable_high"],
                    -item[1]["CRITICAL"],
                    item[0],
                ),
            )
            lines += ["### Where they are", ""]
            lines += _table(
                [
                    "Where",
                    "Critical",
                    "High",
                    "Medium",
                    "Low",
                    "Fixable critical + high",
                ],
                [
                    [
                        name,
                        _n(r["CRITICAL"]),
                        _n(r["HIGH"]),
                        _n(r["MEDIUM"]),
                        _n(r["LOW"]),
                        _n(r["fixable_high"]),
                    ]
                    for name, r in ordered[:15]
                ],
                right=(1, 2, 3, 4, 5),
            )
            if len(ordered) > 15:
                lines += ["", f"{len(ordered) - 15} more places are in findings.csv."]
            lines += [""]

        update_rows, more = _update_rows(findings, limit=25)
        if update_rows:
            lines += [
                "### What to update",
                "",
                "Fixable critical and high findings, by package. Update to the version shown or a later one.",
                "",
            ]
            lines += _table(
                ["Package", "Installed", "Update to", "Critical", "High", "Where"],
                update_rows,
                right=(3, 4),
            )
            if more:
                lines += ["", f"{_n(more)} more packages are in findings.csv."]
            lines += [""]

        skipped: Dict[str, Dict[str, int]] = {}
        reasons: Dict[str, str] = {}
        for f in findings:
            if f.not_counted:
                skipped.setdefault(f.group, {s: 0 for s in SEVERITIES})[f.severity] += 1
                reasons[f.group] = f.not_counted
        if skipped:
            lines += ["### Not counted", ""]
            for name, row in skipped.items():
                parts = ", ".join(
                    f"{_n(row[s])} {s.lower()}" for s in SEVERITIES if row[s]
                )
                lines += [f"- **{name}**: {parts}. {reasons[name]}"]
            lines += [""]

    review = sorted(
        (s for s in secrets if not s.false_positive),
        key=lambda s: (-_RANK[s.severity], s.path, s.rule),
    )
    cleared = [s for s in secrets if s.false_positive]
    lines += ["### Secrets", ""]
    if not secrets:
        lines += ["None found in the files or in the image settings.", ""]
    else:
        lines += [
            f"{_n(len(secrets))} possible secrets: {_n(len(review))} need a look, "
            f"{_n(len(cleared))} are known false alarms. Values are never shown.",
            "",
        ]
        if review:
            lines += _table(
                ["Severity", "Rule", "File", "Lines"],
                [
                    [s.severity.capitalize(), s.rule, f"`{s.path}`", s.lines]
                    for s in review[:40]
                ],
            )
            if len(review) > 40:
                lines += ["", f"{len(review) - 40} more are in findings.csv."]
            lines += [""]
        if cleared:
            lines += [
                f"Known false alarms ({_n(len(cleared))}, from the policy file):",
                "",
            ]
            by_entry: Dict[Tuple[str, str, str], List[Secret]] = {}
            for s in cleared:
                by_entry.setdefault(
                    (s.rule, s.cleared_in, s.false_positive), []
                ).append(s)
            for (rule, fragment, reason), hits in sorted(by_entry.items()):
                files = len({s.path for s in hits})
                lines += [
                    f"- `{rule}` in `{fragment}`, {_n(len(hits))} hits in {_n(files)} files. {reason}"
                ]
            lines += [""]

    lines += [
        "The artifact of this run holds findings.csv (every finding), trivy-report.json (the report "
        "without the image settings and secret values), sbom.cdx.json and verdict.json.",
        "",
    ]
    return "\n".join(lines)


def _csv_cell(value) -> str:
    text = str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def write_csv(
    path: Path, findings: Sequence[Finding], secrets: Sequence[Secret]
) -> None:
    header = [
        "kind", "severity", "id", "group", "package", "installed_version", "fixed_version",
        "fixable", "copies", "location", "title", "url", "counted", "note",
    ]  # fmt: skip
    ordered = sorted(
        findings, key=lambda f: (-_RANK[f.severity], f.group, f.package, f.id)
    )
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for f in ordered:
            writer.writerow(
                [_csv_cell(v) for v in (
                    "vulnerability", f.severity, f.id, f.group, f.package, f.installed, f.fixed,
                    "yes" if f.fixable else "no", f.copies, f.location, f.title, f.url,
                    "no" if f.not_counted else "yes", f.not_counted,
                )]
            )  # fmt: skip
        for s in sorted(secrets, key=lambda s: (-_RANK[s.severity], s.path, s.rule)):
            writer.writerow(
                [_csv_cell(v) for v in (
                    "secret", s.severity, s.rule, "", "", "", "", "", 1,
                    f"{s.path}:{s.lines}" if s.lines else s.path, s.title, "",
                    "no" if s.false_positive else "yes",
                    f"false alarm: {s.false_positive}" if s.false_positive else "needs a look",
                )]
            )  # fmt: skip


def redact(report: dict) -> dict:
    """The report without what must not be published: the image settings (they can hold
    environment variables and build commands), and the text around a found secret."""
    clean = copy.deepcopy(report)
    (clean.get("Metadata") or {}).pop("ImageConfig", None)

    def strip(node) -> None:
        if isinstance(node, dict):
            for key in ("Match", "Code"):
                node.pop(key, None)
            layer = node.get("Layer")
            if isinstance(layer, dict):
                layer.pop("CreatedBy", None)
            for value in node.values():
                strip(value)
        elif isinstance(node, list):
            for item in node:
                strip(item)

    for result in clean.get("Results") or []:
        strip(result)
    return clean


def build_report(
    raw_report: Path,
    policy_path: Path,
    out_dir: Path,
    image: str,
    fail_on: str,
    trivy_version: str,
) -> Tuple[dict, str]:
    report = json.loads(Path(raw_report).read_text())
    policy = load_policy(policy_path)
    findings = read_findings(report, policy)
    secrets = read_secrets(report, policy)
    gate = gate_result(findings, secrets, fail_on)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = render_summary(image, report, findings, secrets, gate, trivy_version)
    (out_dir / "summary.md").write_text(summary, encoding="utf-8")
    write_csv(out_dir / "findings.csv", findings, secrets)
    (out_dir / "trivy-report.json").write_text(
        json.dumps(redact(report)), encoding="utf-8"
    )
    verdict = {
        "image": image,
        "trivy_version": trivy_version,
        "vulnerabilities": severity_counts(findings),
        "secrets": {
            "needs_a_look": sum(1 for s in secrets if not s.false_positive),
            "false_alarms": sum(1 for s in secrets if s.false_positive),
        },
        "gate": gate,
    }
    (out_dir / "verdict.json").write_text(
        json.dumps(verdict, indent=2) + "\n", encoding="utf-8"
    )
    return verdict, summary


# --------------------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------------------


def _append(path: Optional[str], text: str) -> None:
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text)


def _plan_command(args: argparse.Namespace) -> int:
    catalogue = None
    if args.catalogue and Path(args.catalogue).is_file():
        catalogue = json.loads(Path(args.catalogue).read_text())
    try:
        planned, warnings = plan(
            args.images,
            catalogue,
            args.repository_visibility,
            args.allow_non_public.strip().lower() == "true",
        )
    except PlanError as error:
        for line in str(error).splitlines():
            print(f"::error::{line}")
        return 1
    for warning in warnings:
        print(f"::warning::{warning}")
    matrix = {
        "include": [
            {"image": p.image, "name": p.name, "label": p.label} for p in planned
        ]
    }
    _append(args.github_output, f"matrix={json.dumps(matrix)}\ncount={len(planned)}\n")
    rows = [[f"`{p.image}`", p.access] for p in planned]
    _append(
        args.step_summary,
        "\n".join(
            ["## Images to scan", "", *_table(["Image", "Who can pull it"], rows), ""]
            + [f"- Skipped: {w}" for w in warnings]
        )
        + "\n",
    )
    for p in planned:
        print(f"scan {p.image} ({p.access})")
    return 0


def _report_command(args: argparse.Namespace) -> int:
    verdict, summary = build_report(
        Path(args.input),
        Path(args.policy),
        Path(args.out_dir),
        args.image,
        args.fail_on,
        args.trivy_version,
    )
    _append(args.step_summary, summary + "\n")
    counts = verdict["vulnerabilities"]
    print(
        "vulnerabilities: "
        + ", ".join(
            f"{counts[s]['total']} {s.lower()}"
            for s in SEVERITIES
            if counts[s]["total"]
        )
        + f"; secrets: {verdict['secrets']['needs_a_look']} need a look, {verdict['secrets']['false_alarms']} false alarms"
    )
    return 0


def _gate_command(args: argparse.Namespace) -> int:
    gate = json.loads(Path(args.verdict).read_text())["gate"]
    if gate["fail_on"] == "none":
        print("gate: off, report only")
        return 0
    if gate["failed"]:
        print(
            f"::error::Gate failed (fail on {gate['fail_on']} or worse): {gate['vulnerabilities']} fixable "
            f"vulnerabilities and {gate['secrets']} secrets nobody has cleared. The findings are in the job summary."
        )
        return EXIT_GATE_FAILED
    print(f"gate passed (fail on {gate['fail_on']} or worse)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    plan_parser = commands.add_parser("plan", help="choose the images to scan")
    plan_parser.add_argument(
        "--images", default="", help="images separated by spaces, commas or new lines"
    )
    plan_parser.add_argument("--catalogue", default="release_model_spec.json")
    plan_parser.add_argument(
        "--repository-visibility", required=True, help="public, private or internal"
    )
    plan_parser.add_argument("--allow-non-public", default="false")
    plan_parser.add_argument("--github-output")
    plan_parser.add_argument("--step-summary")
    plan_parser.set_defaults(run=_plan_command)

    report_parser = commands.add_parser(
        "report", help="write the findings of a Trivy JSON report"
    )
    report_parser.add_argument(
        "--input", required=True, help="trivy image --format json output"
    )
    report_parser.add_argument("--image", required=True)
    report_parser.add_argument(
        "--policy", default=str(Path(__file__).with_name("trivy_policy.json"))
    )
    report_parser.add_argument("--out-dir", required=True)
    report_parser.add_argument("--fail-on", choices=sorted(FAIL_ON), default="none")
    report_parser.add_argument("--trivy-version", default="")
    report_parser.add_argument("--step-summary")
    report_parser.set_defaults(run=_report_command)

    gate_parser = commands.add_parser(
        "gate", help="fail when the gate in verdict.json failed"
    )
    gate_parser.add_argument("--verdict", required=True)
    gate_parser.set_defaults(run=_gate_command)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
