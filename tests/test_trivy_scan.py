# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Trivy image scan: scripts/security/trivy_scan.py and .github/workflows/trivy-image-scan.yml.

The report tests use a small made-up Trivy report with known answers. The plan tests use a
fake registry: nothing here reaches the network.
"""

import csv
import io
import json
import re
import shutil
import subprocess
import urllib.error
from pathlib import Path

import pytest

from scripts.security import trivy_scan as ts

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "trivy-image-scan.yml"
POLICY_FILE = REPO_ROOT / "scripts" / "security" / "trivy_policy.json"

PUBLIC = "ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.26.1-aaaaaaa-bbbbbbb"
INTERNAL = "ghcr.io/tenstorrent/agentic-models/vllm-server:0.26.1-3717862-f6fe76b-266522477843083"

POLICY = ts.Policy(
    not_executed={"linux-libc-dev": "Kernel headers, never executed."},
    secret_false_positives=(
        ("gcp-service-account", "/site-packages/anthropic/", "Help text, no key."),
    ),
)

# -- a made-up Trivy report ----------------------------------------------------------------

PILLOW_PATH = (
    "home/app/env/lib/python3.12/site-packages/pillow-12.3.0.dist-info/METADATA"
)
JAR_PATH = "opt/venv/lib/python3.10/site-packages/pycocoevalcap/tokenizer/stanford-corenlp-3.4.1.jar"


def vuln(vuln_id, package, installed, severity, fixed="", path="", title="A title"):
    item = {
        "VulnerabilityID": vuln_id,
        "PkgName": package,
        "InstalledVersion": installed,
        "Severity": severity,
        "Title": title,
        "PrimaryURL": f"https://avd.aquasec.com/nvd/{vuln_id.lower()}",
    }
    if fixed:
        item["FixedVersion"] = fixed
    if path:
        item["PkgPath"] = path
    return item


def make_report():
    return {
        "CreatedAt": "2026-12-08T14:54:15+01:00",
        "Metadata": {
            "OS": {"Family": "ubuntu", "Name": "22.04"},
            "RepoDigests": ["ghcr.io/tenstorrent/x/y@sha256:" + "a" * 64],
            "ImageConfig": {
                "created": "2026-12-01T10:00:00Z",
                "config": {"Env": ["HF_TOKEN=hf_ENVVALUE"]},
                "history": [{"created_by": "RUN echo BUILDARGVALUE"}],
            },
        },
        "Results": [
            {
                "Target": "ubuntu 22.04 (ubuntu 22.04)",
                "Class": "os-pkgs",
                "Type": "ubuntu",
                "Vulnerabilities": [
                    vuln(
                        "CVE-1",
                        "linux-libc-dev",
                        "5.15.0-198.208",
                        "CRITICAL",
                        fixed="5.15.0-202.212",
                    ),
                    vuln("CVE-2", "linux-libc-dev", "5.15.0-198.208", "HIGH"),
                    vuln(
                        "CVE-3",
                        "libbrotli1",
                        "1.0.9-2build6",
                        "HIGH",
                        fixed="1.0.9-2ubuntu0.1",
                    ),
                    vuln("CVE-4", "apt", "2.4.14", "MEDIUM"),
                ],
            },
            {
                "Target": "Python",
                "Class": "lang-pkgs",
                "Type": "python-pkg",
                "Vulnerabilities": [
                    vuln(
                        "CVE-10",
                        "pillow",
                        "12.3.0",
                        "CRITICAL",
                        fixed="13.0.0",
                        path=PILLOW_PATH,
                    ),
                    vuln(
                        "CVE-11",
                        "pillow",
                        "12.3.0",
                        "HIGH",
                        fixed="12.4.0, 13.0.0",
                        path=PILLOW_PATH,
                    ),
                    # The same finding in a second copy of pillow.
                    vuln(
                        "CVE-10",
                        "pillow",
                        "12.3.0",
                        "CRITICAL",
                        fixed="13.0.0",
                        path="opt/venv/lib/python3.10/site-packages/pillow-12.3.0.dist-info/METADATA",
                    ),
                ],
            },
            {
                "Target": "usr/local/bin/yq",
                "Class": "lang-pkgs",
                "Type": "gobinary",
                "Vulnerabilities": [
                    vuln(
                        "CVE-20", "stdlib", "v1.23.4", "HIGH", fixed="1.24.13, 1.25.7"
                    ),
                    vuln("CVE-21", "stdlib", "v1.23.4", "HIGH", fixed="1.26.10"),
                ],
            },
            {
                "Target": JAR_PATH,
                "Class": "lang-pkgs",
                "Type": "jar",
                "Vulnerabilities": [
                    vuln(
                        "CVE-30",
                        "edu.stanford.nlp:stanford-corenlp",
                        "3.4.1",
                        "CRITICAL",
                        fixed="4.4.0",
                        path=JAR_PATH,
                    )
                ],
            },
            {
                "Target": "/etc/ssh/ssh_host_rsa_key",
                "Class": "secret",
                "Secrets": [
                    {
                        "RuleID": "private-key",
                        "Severity": "HIGH",
                        "Title": "Asymmetric Private Key",
                        "StartLine": 2,
                        "EndLine": 5,
                        "Match": "MATCHTEXT",
                        "Code": {"Lines": [{"Content": "CODELINE"}]},
                        "Layer": {
                            "DiffID": "sha256:x",
                            "CreatedBy": "RUN echo LAYERCOMMAND",
                        },
                    }
                ],
            },
            {
                "Target": "/home/app/env/lib/python3.12/site-packages/anthropic/types/x.py",
                "Class": "secret",
                "Secrets": [
                    {
                        "RuleID": "gcp-service-account",
                        "Severity": "CRITICAL",
                        "Title": "Google (GCP) Service-account",
                        "StartLine": 7,
                        "EndLine": 7,
                        "Match": "MATCHTEXT",
                    }
                ],
            },
        ],
    }


@pytest.fixture
def findings():
    return ts.read_findings(make_report(), POLICY)


@pytest.fixture
def secrets():
    return ts.read_secrets(make_report(), POLICY)


# -- image names ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, repository, reference",
    [
        (
            PUBLIC,
            "tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64",
            "0.26.1-aaaaaaa-bbbbbbb",
        ),
        (
            INTERNAL,
            "tenstorrent/agentic-models/vllm-server",
            "0.26.1-3717862-f6fe76b-266522477843083",
        ),
        (
            "ghcr.io/tenstorrent/tt-media-inference-server:0.4.0",
            "tenstorrent/tt-media-inference-server",
            "0.4.0",
        ),
        (
            f"ghcr.io/tenstorrent/x/y@sha256:{'c' * 64}",
            "tenstorrent/x/y",
            f"sha256:{'c' * 64}",
        ),
    ],
)
def test_image_names_that_are_accepted(text, repository, reference):
    ref = ts.parse_image(text)
    assert (ref.repository, ref.reference) == (repository, reference)


@pytest.mark.parametrize(
    "text",
    [
        "docker.io/tenstorrent/x:1",  # another registry would get the ghcr.io login
        "evil.example.com/ghcr.io/tenstorrent/x:1",
        "ghcr.io/someone-else/x:1",
        "ghcr.io/tenstorrent/x",  # neither tag nor digest
        "ghcr.io/tenstorrent/X:1",  # upper case is not a registry name
        "ghcr.io/tenstorrent/x:1;rm -rf /",
        "ghcr.io/tenstorrent/x:1 --foo",
    ],
)
def test_image_names_that_are_refused(text):
    with pytest.raises(ValueError):
        ts.parse_image(text)


def test_image_list_takes_spaces_commas_new_lines_and_comments():
    text = (
        f"{PUBLIC}, {INTERNAL}\n# not this one: ghcr.io/tenstorrent/z:1\n  {PUBLIC}  "
    )
    assert ts.parse_image_list(text) == [PUBLIC, INTERNAL]
    assert ts.parse_image_list("  \n") == []


def test_artifact_names_differ_and_are_safe():
    first = ts.artifact_name(PUBLIC)
    assert first != ts.artifact_name(PUBLIC.replace("0.26.1", "0.26.0"))
    assert re.fullmatch(r"[A-Za-z0-9._-]+", first) and len(first) < 90
    assert re.fullmatch(
        r"[A-Za-z0-9._-]+", ts.artifact_name(f"ghcr.io/tenstorrent/x/{'y' * 200}:1")
    )


def test_job_labels_show_the_tag_or_the_start_of_the_digest():
    assert ts._label(ts.parse_image(PUBLIC)) == (
        "tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.26.1-aaaaaaa-bbbbbbb"
    )
    long_tag = ts._label(ts.parse_image(INTERNAL))  # the tag is cut at 24 characters
    assert long_tag == "agentic-models/vllm-server:0.26.1-3717862-f6fe76b-2"
    by_digest = ts._label(ts.parse_image(f"ghcr.io/tenstorrent/x/y@sha256:{'c' * 64}"))
    assert by_digest == "x/y@sha256:cccccccccccc"
    both = ts._label(ts.parse_image(f"ghcr.io/tenstorrent/x/y:1.0@sha256:{'c' * 64}"))
    assert both == "x/y:1.0"


def test_the_newest_image_of_each_package_is_the_default():
    def spec(image):
        return {"docker_image": image}

    base = "ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64"
    catalogue = {
        "model_specs": {
            "a": {"P300X2": {"vLLM": {"x": spec(f"{base}:0.9.0-65718bb-409b1cd")}}},
            "b": {"P300X2": {"vLLM": {"x": spec(f"{base}:0.26.1-aaaaaaa-bbbbbbb")}}},
            "c": {"P300X2": {"vLLM": {"x": spec(f"{base}:0.26.0-ccccccc-ddddddd")}}},
            "d": {
                "N150": {
                    "MEDIA": {
                        "x": spec(
                            "ghcr.io/tenstorrent/tt-media-inference-server:0.4.0-e95ffa5"
                        )
                    }
                }
            },
            "e": {
                "N150": {
                    "FORGE": {
                        "x": spec(
                            "ghcr.io/tenstorrent/tt-media-inference-server-forge:0.26.0-09accc"
                        )
                    }
                }
            },
            "other registry": spec("docker.io/library/ubuntu:22.04"),
            "no version": spec("ghcr.io/tenstorrent/tt-inference-server/foo:latest"),
        }
    }
    assert ts.newest_release_images(catalogue) == [
        "ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.26.1-aaaaaaa-bbbbbbb",
        "ghcr.io/tenstorrent/tt-media-inference-server-forge:0.26.0-09accc",
        "ghcr.io/tenstorrent/tt-media-inference-server:0.4.0-e95ffa5",
    ]


def test_the_real_catalogue_gives_one_image_per_package():
    catalogue = json.loads((REPO_ROOT / "release_model_spec.json").read_text())
    images = ts.newest_release_images(catalogue)
    assert images and all(ts.parse_image(image) for image in images)
    repositories = [image.rpartition(":")[0] for image in images]
    assert len(repositories) == len(set(repositories))


# -- who can pull an image -----------------------------------------------------------------


class FakeResponse:
    def __init__(self, body=b"{}"):
        self._body = body

    def read(self, *_):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def registry(manifest):
    """A urlopen that serves an anonymous token, then answers the manifest request with
    `manifest`: an exception to raise, or the body to return."""
    calls = []

    def urlopen(request, timeout=None):
        calls.append(request.full_url)
        if "/token" in request.full_url:
            return FakeResponse(b'{"token": "anonymous"}')
        if isinstance(manifest, BaseException):
            raise manifest
        return FakeResponse(manifest)

    urlopen.calls = calls
    return urlopen


def http_error(code, error_code=None):
    body = (
        json.dumps({"errors": [{"code": error_code}]}).encode() if error_code else b""
    )
    return urllib.error.HTTPError(
        "https://ghcr.io/v2/x", code, "msg", {}, io.BytesIO(body)
    )


@pytest.mark.parametrize(
    "manifest, expected",
    [
        (b"{}", "public"),
        (http_error(401, "UNAUTHORIZED"), "not-public"),
        (http_error(403, "DENIED"), "not-public"),
        (http_error(404, "NAME_UNKNOWN"), "not-public"),
        (http_error(404, "MANIFEST_UNKNOWN"), "missing-tag"),
        (http_error(404), "not-public"),
    ],
)
def test_anonymous_access_tells_public_from_not_public(manifest, expected):
    opener = registry(manifest)
    assert (
        ts.anonymous_access(
            ts.parse_image(PUBLIC), urlopen=opener, sleep=lambda _: None
        )
        == expected
    )
    assert (
        opener.calls[0].startswith("https://ghcr.io/token?")
        and "tenstorrent/tt-inference-server" in opener.calls[0]
    )
    assert opener.calls[1].endswith("/manifests/0.26.1-aaaaaaa-bbbbbbb")


def test_anonymous_access_tries_again_and_then_stops_the_run():
    opener = registry(http_error(503))
    naps = []
    with pytest.raises(ts.PlanError, match="did not answer"):
        ts.anonymous_access(
            ts.parse_image(PUBLIC), urlopen=opener, attempts=3, sleep=naps.append
        )
    assert len(naps) == 2
    assert len([c for c in opener.calls if "/manifests/" in c]) == 3


# -- the plan ------------------------------------------------------------------------------


def probe_with(answers):
    return lambda ref: answers[ref.text]


def test_a_public_image_is_planned():
    planned, warnings = ts.plan(
        PUBLIC, None, "public", False, probe_with({PUBLIC: "public"})
    )
    assert [(p.image, p.access) for p in planned] == [(PUBLIC, "public")]
    assert warnings == []


def test_a_public_repository_refuses_an_image_that_is_not_public():
    with pytest.raises(ts.PlanError) as error:
        ts.plan(
            f"{PUBLIC} {INTERNAL}",
            None,
            "public",
            False,
            probe_with({PUBLIC: "public", INTERNAL: "not-public"}),
        )
    message = str(error.value)
    assert INTERNAL in message and "not public" in message and "to everyone" in message
    assert PUBLIC not in message


def test_allow_non_public_is_the_way_to_accept_it():
    planned, _ = ts.plan(
        INTERNAL, None, "public", True, probe_with({INTERNAL: "not-public"})
    )
    assert planned[0].access == "not public, scanned because allow-non-public was set"


def test_the_default_list_skips_what_is_not_public_and_says_so():
    catalogue = {"docker_image": INTERNAL, "other": {"docker_image": PUBLIC}}
    planned, warnings = ts.plan(
        "",
        catalogue,
        "public",
        False,
        probe_with({PUBLIC: "public", INTERNAL: "not-public"}),
    )
    assert [p.image for p in planned] == [PUBLIC]
    assert len(warnings) == 1 and INTERNAL in warnings[0] and "skipped" in warnings[0]


def test_nothing_left_to_scan_stops_the_run():
    with pytest.raises(ts.PlanError, match="no image is left"):
        ts.plan(
            "",
            {"docker_image": INTERNAL},
            "public",
            False,
            probe_with({INTERNAL: "not-public"}),
        )


def test_a_tag_that_is_not_there_is_an_error_for_a_named_image_and_a_warning_for_the_default_list():
    with pytest.raises(ts.PlanError, match="no such tag|not in it"):
        ts.plan(PUBLIC, None, "public", False, probe_with({PUBLIC: "missing-tag"}))
    other = PUBLIC.replace("0.26.1", "0.25.0")
    planned, warnings = ts.plan(
        "",
        {
            "a": {"docker_image": PUBLIC},
            "b": {
                "docker_image": "ghcr.io/tenstorrent/tt-media-inference-server:0.4.0-abc"
            },
        },
        "public",
        False,
        probe_with(
            {
                PUBLIC: "missing-tag",
                "ghcr.io/tenstorrent/tt-media-inference-server:0.4.0-abc": "public",
            }
        ),
    )
    assert len(planned) == 1 and len(warnings) == 1 and other not in warnings[0]


@pytest.mark.parametrize("visibility", ["private", "internal"])
def test_a_private_repository_does_not_check_and_scans_any_image(visibility):
    def probe(_):
        raise AssertionError("must not ask the registry")

    planned, _ = ts.plan(INTERNAL, None, visibility, False, probe)
    assert planned[0].access.startswith("not checked")


@pytest.mark.parametrize("visibility", ["public", "", "unknown"])
def test_anything_but_private_or_internal_counts_as_public(visibility):
    with pytest.raises(ts.PlanError):
        ts.plan(INTERNAL, None, visibility, False, probe_with({INTERNAL: "not-public"}))


def test_every_bad_name_is_listed_at_once():
    with pytest.raises(ts.PlanError) as error:
        ts.plan(
            "docker.io/x:1 ghcr.io/tenstorrent/y", None, "public", False, probe_with({})
        )
    assert len(str(error.value).splitlines()) == 2


def test_no_image_and_no_catalogue_is_an_error():
    with pytest.raises(ts.PlanError, match="no release catalogue"):
        ts.plan("", None, "public", False, probe_with({}))


# -- reading the report --------------------------------------------------------------------


def test_one_finding_per_vulnerability_package_and_version(findings):
    ids = sorted(f.id for f in findings)
    assert ids == [
        "CVE-1",
        "CVE-10",
        "CVE-11",
        "CVE-2",
        "CVE-20",
        "CVE-21",
        "CVE-3",
        "CVE-30",
        "CVE-4",
    ]
    pillow = next(f for f in findings if f.id == "CVE-10")
    assert pillow.copies == 2 and pillow.location == PILLOW_PATH


@pytest.mark.parametrize(
    "path, expected",
    [
        (
            "opt/venv/lib/python3.10/site-packages/brotli-1.2.0.dist-info/METADATA",
            "opt/venv",
        ),
        (
            "home/u/tt-metal/python_env/lib/python3.12/site-packages/pillow/x.py",
            "home/u/tt-metal/python_env",
        ),
        (
            "usr/local/share/uv/cpython-3.10.22/lib/python3.10/site-packages/pip/x.py",
            "usr/local/share/uv/cpython-3.10.22",
        ),
        ("usr/lib/python3/dist-packages/x/y.py", "usr"),  # the system Python
        ("app/node_modules/left-pad/package.json", "app"),
        ("srv/libs/some.jar", "srv/libs"),
        ("/opt/venv/lib64/python3.9/site-packages/a.py", "opt/venv"),
    ],
)
def test_environment_is_the_folder_around_site_packages(path, expected):
    assert ts.environment(path) == expected


def test_findings_are_grouped_by_where_they_are(findings):
    groups = {f.id: f.group for f in findings}
    assert groups["CVE-3"] == groups["CVE-4"] == "Ubuntu 22.04 system packages"
    assert (
        groups["CVE-1"]
        == groups["CVE-2"]
        == "Not executed in a container: linux-libc-dev"
    )
    assert groups["CVE-10"] == groups["CVE-11"] == "Packages in /home/app/env"
    assert groups["CVE-30"] == "Packages in /opt/venv"
    assert groups["CVE-20"] == groups["CVE-21"] == "Program /usr/local/bin/yq"


def test_only_the_policy_packages_are_not_counted(findings):
    assert sorted(f.id for f in findings if f.not_counted) == ["CVE-1", "CVE-2"]


def test_counts_by_severity(findings):
    counts = ts.severity_counts(findings)
    assert counts["CRITICAL"] == {
        "total": 3,
        "fixable": 2,
        "no_fix": 0,
        "not_counted": 1,
    }
    assert counts["HIGH"] == {"total": 5, "fixable": 4, "no_fix": 0, "not_counted": 1}
    assert counts["MEDIUM"] == {"total": 1, "fixable": 0, "no_fix": 1, "not_counted": 0}


def test_secrets_are_cleared_only_by_a_policy_entry(secrets):
    by_rule = {s.rule: s for s in secrets}
    assert (
        by_rule["private-key"].false_positive == ""
        and by_rule["private-key"].lines == "2-5"
    )
    cleared = by_rule["gcp-service-account"]
    assert (
        cleared.false_positive == "Help text, no key."
        and cleared.cleared_in == "/site-packages/anthropic/"
    )
    assert cleared.lines == "7"


def test_the_same_rule_in_another_file_is_not_cleared():
    report = make_report()
    report["Results"][-1]["Target"] = "/srv/app/config/credentials.json"
    assert [
        s.false_positive
        for s in ts.read_secrets(report, POLICY)
        if s.rule == "gcp-service-account"
    ] == [""]


def test_an_empty_report_is_fine():
    assert (
        ts.read_findings({}, POLICY) == []
        and ts.read_secrets({"Results": None}, POLICY) == []
    )


def test_a_finding_without_a_title_or_description_is_still_read():
    report = make_report()
    del report["Results"][0]["Vulnerabilities"][2]["Title"]
    report["Results"][0]["Vulnerabilities"][2]["Description"] = None
    found = {f.id: f for f in ts.read_findings(report, POLICY)}
    assert found["CVE-3"].title == ""


# -- the gate ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fail_on, vulnerabilities, leaked, failed",
    [
        ("none", 0, 0, False),
        (
            "critical",
            2,
            0,
            True,
        ),  # CVE-10 and CVE-30; CVE-1 is kernel headers; the GCP hit is cleared
        ("high", 6, 1, True),  # plus CVE-3, CVE-11, CVE-20, CVE-21 and the private key
    ],
)
def test_gate(findings, secrets, fail_on, vulnerabilities, leaked, failed):
    gate = ts.gate_result(findings, secrets, fail_on)
    assert (gate["vulnerabilities"], gate["secrets"], gate["failed"]) == (
        vulnerabilities,
        leaked,
        failed,
    )


def test_gate_ignores_what_cannot_be_fixed():
    findings = [ts.Finding("CVE-9", "CRITICAL", "p", "1", "", "g", "x", 1, "t", "", "")]
    assert ts.gate_result(findings, [], "critical")["failed"] is False


# -- what is written -----------------------------------------------------------------------


@pytest.fixture
def written(tmp_path):
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps(make_report()))
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "not_executed_packages": [
                    {
                        "package": "linux-libc-dev",
                        "reason": "Kernel headers, never executed.",
                    }
                ],
                "secret_false_positives": [
                    {
                        "rule": "gcp-service-account",
                        "path_contains": "/site-packages/anthropic/",
                        "reason": "Help text, no key.",
                    }
                ],
            }
        )
    )
    out = tmp_path / "out"
    verdict, summary = ts.build_report(raw, policy, out, PUBLIC, "high", "0.77.0")
    return out, verdict, summary


def test_the_files_are_written(written):
    out, verdict, _ = written
    assert sorted(p.name for p in out.iterdir()) == [
        "findings.csv",
        "summary.md",
        "trivy-report.json",
        "verdict.json",
    ]
    assert verdict["gate"]["failed"] and verdict["secrets"] == {
        "needs_a_look": 1,
        "false_alarms": 1,
    }


def test_the_summary_says_what_matters(written):
    _, _, summary = written
    for text in [
        f"## Trivy scan: `{PUBLIC}`",
        "`sha256:" + "a" * 64 + "`",
        "Ubuntu 22.04 · built 2026-12-01 · scanned 2026-12-08 · Trivy 0.77.0",
        "**Gate failed** (fail on high or worse): 6 fixable vulnerabilities and 1 secrets",
        "| Critical | 3 | 2 | 0 | 1 |",
        "| Packages in /home/app/env | 1 | 1 | 0 | 0 | 2 |",
        "- **Not executed in a container: linux-libc-dev**: 1 critical, 1 high. Kernel headers, never executed.",
        "| `/etc/ssh/ssh_host_rsa_key` | 2-5 |",
        "- `gcp-service-account` in `/site-packages/anthropic/`, 1 hits in 1 files. Help text, no key.",
    ]:
        assert text in summary, text


def test_the_update_table_names_the_version_to_move_to(written):
    _, _, summary = written
    assert "| pillow | 12.3.0 | 13.0.0 | 1 | 1 | Packages in /home/app/env |" in summary
    assert (
        "| Go standard library (rebuild with a newer Go) | v1.23.4 | 1.26.10 | 0 | 2 | Program /usr/local/bin/yq |"
        in summary
    )
    assert (
        "| edu.stanford.nlp:stanford-corenlp | 3.4.1 | 4.4.0 | 1 | 0 | Packages in /opt/venv |"
        in summary
    )
    # Findings that are not counted do not ask for an update.
    assert "linux-libc-dev | 5.15" not in summary


def test_nothing_secret_leaves_the_runner(written):
    out, _, summary = written
    published = summary + "".join(p.read_text() for p in out.iterdir())
    for private in [
        "MATCHTEXT",
        "CODELINE",
        "LAYERCOMMAND",
        "hf_ENVVALUE",
        "BUILDARGVALUE",
        "HF_TOKEN",
    ]:
        assert private not in published, private
    report = json.loads((out / "trivy-report.json").read_text())
    assert (
        "ImageConfig" not in report["Metadata"]
        and report["Metadata"]["OS"]["Family"] == "ubuntu"
    )
    assert len(report["Results"]) == 6  # the findings themselves stay


def test_the_report_keeps_what_it_is_given(written):
    # redact works on a copy
    report = make_report()
    ts.redact(report)
    assert (
        "ImageConfig" in report["Metadata"]
        and report["Results"][4]["Secrets"][0]["Match"] == "MATCHTEXT"
    )


def test_the_csv_lists_every_finding_and_secret(written):
    out, _, _ = written
    rows = list(csv.DictReader((out / "findings.csv").open(encoding="utf-8")))
    assert len(rows) == 9 + 2
    first = rows[0]
    assert (first["kind"], first["severity"]) == ("vulnerability", "CRITICAL")
    by_id = {r["id"]: r for r in rows}
    assert (
        by_id["CVE-1"]["counted"] == "no" and "Kernel headers" in by_id["CVE-1"]["note"]
    )
    assert (
        by_id["CVE-10"]["fixable"],
        by_id["CVE-10"]["copies"],
        by_id["CVE-10"]["fixed_version"],
    ) == ("yes", "2", "13.0.0")
    assert by_id["CVE-10"]["url"] == "https://avd.aquasec.com/nvd/cve-10"
    assert by_id["private-key"]["location"] == "/etc/ssh/ssh_host_rsa_key:2-5"
    assert by_id["private-key"]["url"] == ""
    assert by_id["gcp-service-account"]["counted"] == "no"


def test_a_cell_that_a_spreadsheet_could_run_as_a_formula_is_quoted(tmp_path):
    finding = ts.Finding(
        "CVE-9", "LOW", "p", "1", "", "g", "x", 1, '=HYPERLINK("http://x")', "", ""
    )
    ts.write_csv(tmp_path / "f.csv", [finding], [])
    assert "'=HYPERLINK" in (tmp_path / "f.csv").read_text()


def test_a_report_with_nothing_in_it_says_so(tmp_path):
    raw = tmp_path / "raw.json"
    raw.write_text(
        json.dumps(
            {"Metadata": {"OS": {"Family": "ubuntu", "Name": "22.04"}}, "Results": []}
        )
    )
    verdict, summary = ts.build_report(
        raw, POLICY_FILE, tmp_path / "out", PUBLIC, "critical", "0.77.0"
    )
    assert (
        "None found." in summary
        and "None found in the files or in the image settings." in summary
    )
    assert "**Gate passed**" in summary and verdict["gate"]["failed"] is False


def test_table_cells_cannot_break_the_table():
    assert ts._cell("a|b\nc") == "a\\|b c"


# -- the policy file -----------------------------------------------------------------------


def test_every_policy_entry_has_a_reason_a_reader_can_check():
    data = json.loads(POLICY_FILE.read_text())
    entries = data["not_executed_packages"] + data["secret_false_positives"]
    assert entries and all(len(entry["reason"]) > 30 for entry in entries)
    policy = ts.load_policy(POLICY_FILE)
    assert "linux-libc-dev" in policy.not_executed
    assert {rule for rule, _, _ in policy.secret_false_positives} == {
        "gcp-service-account",
        "jwt-token",
    }


# -- the command line ----------------------------------------------------------------------


def test_plan_command_writes_the_matrix(tmp_path, capsys):
    output, summary = tmp_path / "out.txt", tmp_path / "summary.md"
    code = ts.main(
        ["plan", "--images", f"{PUBLIC} {INTERNAL}", "--repository-visibility", "private",
         "--github-output", str(output), "--step-summary", str(summary)]
    )  # fmt: skip
    assert code == 0
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    matrix = json.loads(values["matrix"])
    assert values["count"] == "2" and [row["image"] for row in matrix["include"]] == [
        PUBLIC,
        INTERNAL,
    ]
    assert all(set(row) == {"image", "name", "label"} for row in matrix["include"])
    assert "## Images to scan" in summary.read_text()


def test_plan_command_takes_the_default_images_from_the_catalogue(tmp_path):
    catalogue = tmp_path / "catalogue.json"
    catalogue.write_text(json.dumps({"x": {"docker_image": PUBLIC}}))
    output = tmp_path / "out.txt"
    code = ts.main(
        [
            "plan",
            "--catalogue",
            str(catalogue),
            "--repository-visibility",
            "internal",
            "--github-output",
            str(output),
        ]
    )
    assert code == 0 and PUBLIC in output.read_text()


def test_plan_command_reports_each_problem_as_an_error_line(capsys):
    code = ts.main(
        [
            "plan",
            "--images",
            "docker.io/x:1 ghcr.io/tenstorrent/y",
            "--repository-visibility",
            "public",
        ]
    )
    lines = [
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("::error::")
    ]
    assert code == 1 and len(lines) == 2


def test_report_and_gate_commands(tmp_path, capsys):
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps(make_report()))
    step_summary = tmp_path / "step.md"
    out = tmp_path / "out"
    args = [
        "report",
        "--input",
        str(raw),
        "--image",
        PUBLIC,
        "--out-dir",
        str(out),
        "--trivy-version",
        "0.77.0",
    ]
    assert (
        ts.main([*args, "--fail-on", "critical", "--step-summary", str(step_summary)])
        == 0
    )
    assert step_summary.read_text().startswith("## Trivy scan")
    assert (
        ts.main(["gate", "--verdict", str(out / "verdict.json")]) == ts.EXIT_GATE_FAILED
    )
    assert (
        "::error::Gate failed (fail on critical or worse): 2 fixable vulnerabilities"
        in capsys.readouterr().out
    )
    assert ts.main([*args, "--fail-on", "none"]) == 0
    assert ts.main(["gate", "--verdict", str(out / "verdict.json")]) == 0


# -- the workflow --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def workflow():
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(WORKFLOW.read_text())


def test_workflow_runs_on_request_and_weekly(workflow):
    triggers = workflow.get("on") or workflow.get(True)
    assert set(triggers) == {"workflow_dispatch", "schedule"}
    assert (
        triggers["workflow_dispatch"]["inputs"]["allow-non-public"]["default"] is False
    )
    assert triggers["workflow_dispatch"]["inputs"]["fail-on"]["default"] == "none"


def test_workflow_has_the_least_permissions_it_needs(workflow):
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["jobs"]["plan"].get("permissions") is None
    assert workflow["jobs"]["scan"]["permissions"] == {
        "contents": "read",
        "packages": "read",
    }


def test_no_free_text_is_pasted_into_a_script(workflow):
    # Inputs, matrix values and the actor come in through env: variables.
    for name, job in workflow["jobs"].items():
        for step in job["steps"]:
            script = step.get("run", "")
            assert not re.search(
                r"\$\{\{\s*(inputs|github\.event|matrix|github\.actor|github\.head_ref)",
                script,
            ), (
                name,
                step.get("name"),
            )


def test_trivy_is_pinned_and_checked_against_its_checksum(workflow):
    assert re.fullmatch(r"\d+\.\d+\.\d+", workflow["env"]["TRIVY_VERSION"])
    assert re.fullmatch(r"[0-9a-f]{64}", workflow["env"]["TRIVY_SHA256"])
    install = next(
        s
        for s in workflow["jobs"]["scan"]["steps"]
        if s.get("name", "").startswith("Install Trivy")
    )
    assert "sha256sum --check --strict" in install["run"]


def test_the_registry_login_is_for_ghcr_only(workflow):
    # TRIVY_USERNAME and TRIVY_PASSWORD would reach every registry Trivy talks to. Checked on
    # what the workflow does (comments are not in the parsed file), not on its text.
    steps = json.dumps(workflow["jobs"])
    assert "TRIVY_PASSWORD" not in steps and "TRIVY_USERNAME" not in steps
    login = next(
        s
        for s in workflow["jobs"]["scan"]["steps"]
        if s.get("name") == "Log in to ghcr.io"
    )
    assert '{"auths":{"ghcr.io":' in login["run"] and "::add-mask::" in login["run"]


def test_the_scan_reads_secrets_and_vulnerabilities_without_a_docker_daemon(workflow):
    scan = next(
        s
        for s in workflow["jobs"]["scan"]["steps"]
        if s.get("name") == "Scan the image"
    )["run"]
    for flag in [
        "--image-src remote",
        "--scanners vuln,secret",
        "--image-config-scanners secret",
        "--list-all-pkgs",
    ]:
        assert flag in scan


def test_the_sbom_is_made_from_the_packages_alone(workflow):
    scan = next(
        s
        for s in workflow["jobs"]["scan"]["steps"]
        if s.get("name") == "Scan the image"
    )["run"]
    # trivy convert reads the inventory, never the raw report with the findings.
    assert 'trivy-inventory.json"' in scan.split("trivy convert", 1)[1]
    assert "trivy-raw.json" not in scan.split("trivy convert", 1)[1]

    jq = shutil.which("jq")
    if jq is None:
        pytest.skip("jq is not installed")
    filter_text = re.search(r"jq '([^']+)'", scan).group(1)
    report = make_report()
    report["Results"][1]["Packages"] = [{"Name": "pillow", "Version": "12.3.0"}]

    def run(document):
        done = subprocess.run(
            [jq, filter_text], input=document, capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    inventory = run(json.dumps(report))
    assert "ImageConfig" not in inventory["Metadata"]
    assert all(
        "Vulnerabilities" not in r and "Secrets" not in r for r in inventory["Results"]
    )
    assert inventory["Results"][1]["Packages"] == [
        {"Name": "pillow", "Version": "12.3.0"}
    ]
    assert len(inventory["Results"]) == len(report["Results"])
    assert run("{}") == {}  # an image without any result is fine


def test_the_raw_report_is_not_uploaded_and_the_gate_comes_after_the_upload(workflow):
    steps = workflow["jobs"]["scan"]["steps"]
    names = [s.get("name", "") for s in steps]
    upload = steps[names.index("Upload the findings")]
    assert upload["if"] == "always()" and upload["with"]["path"].endswith("/trivy-out/")
    assert "trivy-raw" not in json.dumps(upload)
    assert (
        names.index("Gate")
        > names.index("Upload the findings")
        > names.index("Write the findings")
    )


def test_the_plan_asks_github_for_the_visibility(workflow):
    step = next(s for s in workflow["jobs"]["plan"]["steps"] if s.get("id") == "plan")
    assert (
        'gh api "repos/${GITHUB_REPOSITORY}"' in step["run"]
        and "--jq .visibility" in step["run"]
    )
    assert step["env"]["ALLOW_NON_PUBLIC"] == "${{ inputs.allow-non-public }}"
