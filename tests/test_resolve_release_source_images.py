# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The source images of a release, read from the tt-shield run that tested them.

tt-shield builds the vLLM, media and forge images in the run. The image of the
entries served from tenstorrent/agentic-models is not built there: its job
``resolve-agentic-models-image`` records the pinned tag and the digest it tested.
"""

import json
import sys

import pytest

from scripts.release import resolve_release_source_images as rsi

TT_METAL = "37178622051a06321789c9962d1c4b9b753a8131"
VLLM_DEV = (
    "ghcr.io/tenstorrent/tt-shield/vllm-tt-metal-src-dev-ubuntu-22.04-amd64:"
    f"0.26.1-{TT_METAL}-f6fe76b-143483689072"
)
AGENTIC = (
    "ghcr.io/tenstorrent/agentic-models/vllm-server:"
    f"0.26.1-{TT_METAL}-f6fe76b-266522477843083"
)
OTHER_AGENTIC = (
    "ghcr.io/tenstorrent/agentic-models/vllm-server:"
    f"0.26.1-{TT_METAL}-f6fe76b-142751421822447"
)
DIGEST = "sha256:b9e69338441124b38321a6b81639c031ac1b66c1bd0a8c9f1b5a0e93c2287c29"
# The tt-inference-server commit whose vllm-tt-metal/src and utils the image carries.
SERVER_CODE_COMMIT = "5d0a2cd433a8ec6bdea5ebc7e74ab10a5b2df425"
# The agentic-models commit the image was built from: the code of its models.
AGENTIC_MODELS_COMMIT = "4a7b956f71de4390acbbdd2e31aacf0fb67d85e4"

# What tt-shield's save-build-results step prints in the two kinds of job.
BUILD_LOG = f"""
2026-12-02T13:00:00Z tt-metal-commit={TT_METAL}
2026-12-02T13:00:00Z tt-inference-server-dev-image-tag={VLLM_DEV}
"""
AGENTIC_LOG = f"""
2026-12-02T13:00:00Z image={AGENTIC}
2026-12-02T13:00:01Z \x1b[36;1magentic-models-dev-image-tag={AGENTIC}\x1b[0m
2026-12-02T13:00:01Z agentic-models-image-digest={DIGEST}
2026-12-02T13:00:01Z agentic-models-commit={AGENTIC_MODELS_COMMIT}
2026-12-02T13:00:01Z agentic-models-tt-metal-commit={TT_METAL}
2026-12-02T13:00:01Z agentic-models-vllm-commit=f6fe76b
2026-12-02T13:00:01Z agentic-models-tt-inference-server-commit={SERVER_CODE_COMMIT}
"""

BUILD_JOB = {
    "id": 1,
    "name": "_ / build-tt-inference-server / build-inference-server",
    "conclusion": "success",
}
AGENTIC_JOB = {
    "id": 2,
    "name": "_ / resolve-agentic-models-image",
    "conclusion": "success",
}
TEST_JOB = {
    "id": 3,
    "name": "_ / vLLM agentic-models / run-release-google__gemma-4-12B-it@gemma4-12b-qb2@-bh-qb-ge-p300x2",
    "conclusion": "success",
}


@pytest.fixture
def run(monkeypatch):
    """Fake one tt-shield run: its jobs and their logs."""

    def install(jobs, logs):
        monkeypatch.setattr(rsi, "list_jobs", lambda repo, run_id: jobs)
        monkeypatch.setattr(rsi, "job_log", lambda repo, job_id: logs[job_id])

    return install


def test_agentic_models_image_is_read_from_the_resolve_job(run):
    run(
        [BUILD_JOB, AGENTIC_JOB, TEST_JOB],
        {1: (BUILD_LOG, None), 2: (AGENTIC_LOG, None)},
    )

    result = rsi.resolve_source_images("tenstorrent/tt-shield", "1")

    assert result["vllm"]["image"] == VLLM_DEV
    assert result["agentic"]["image"] == AGENTIC
    assert result["agentic"]["digest"] == DIGEST
    assert result["agentic"]["job_id"] == 2
    assert result["agentic"]["agentic_models_commit"] == AGENTIC_MODELS_COMMIT
    assert result["media"]["image"] is None and result["forge"]["image"] is None


def test_code_commit_of_the_image_is_not_taken_from_its_other_commits(run):
    """The job prints four commits of the image; only one is the agentic-models one.

    An image without that label gives none, and the release then keeps the revision
    the catalogue names for the implementation.
    """
    without = "\n".join(
        line
        for line in AGENTIC_LOG.splitlines()
        if "agentic-models-commit=" not in line
    )
    run([AGENTIC_JOB], {2: (without, None)})

    result = rsi.resolve_source_images("tenstorrent/tt-shield", "1")

    assert result["agentic"]["image"] == AGENTIC
    assert result["agentic"]["tt_inference_server_commit"] == SERVER_CODE_COMMIT
    assert result["agentic"]["agentic_models_commit"] is None


def test_test_jobs_of_the_agentic_models_rows_are_not_the_resolve_job():
    assert rsi.job_family(TEST_JOB["name"]) is None
    assert rsi.job_family(AGENTIC_JOB["name"]) == "agentic"
    assert rsi.job_family(BUILD_JOB["name"]) == "vllm"


def test_run_without_agentic_models_rows_has_no_agentic_image(run):
    run([BUILD_JOB], {1: (BUILD_LOG, None)})
    result = rsi.resolve_source_images("tenstorrent/tt-shield", "1")
    assert result["agentic"] == {
        "image": None,
        "build_job": None,
        "job_id": None,
        "conclusion": None,
        "log_fetch_error": None,
        "digest": None,
        "tt_inference_server_commit": None,
        "agentic_models_commit": None,
    }


def test_failed_resolve_job_gives_no_image(run):
    """A job that did not resolve the image tested nothing on it, whatever its log holds."""
    failed = {**AGENTIC_JOB, "conclusion": "failure"}
    run([BUILD_JOB, failed], {1: (BUILD_LOG, None), 2: (AGENTIC_LOG, None)})
    result = rsi.resolve_source_images("tenstorrent/tt-shield", "1")
    assert result["agentic"]["image"] is None
    assert result["agentic"]["conclusion"] == "failure"


def _resolved(**agentic):
    result = {
        fam: {
            "image": None,
            "build_job": None,
            "job_id": None,
            "conclusion": None,
            "log_fetch_error": None,
        }
        for fam in rsi.FAMILIES
    }
    result["agentic"] = {
        "image": AGENTIC,
        "build_job": AGENTIC_JOB["name"],
        "job_id": 2,
        "conclusion": "success",
        "log_fetch_error": None,
        "digest": DIGEST,
        "tt_inference_server_commit": SERVER_CODE_COMMIT,
        **agentic,
    }
    return result


def test_tested_image_that_equals_the_pinned_one_passes():
    assert rsi.validate_agentic_image(_resolved(), AGENTIC) == []


def test_another_tested_image_stops_the_release_and_names_both():
    errors = rsi.validate_agentic_image(_resolved(), OTHER_AGENTIC)
    assert len(errors) == 1
    assert AGENTIC in errors[0] and OTHER_AGENTIC in errors[0]
    assert "new tt-shield" in errors[0]


def test_another_tested_image_names_both_ways_to_go_on():
    """Two things lead here: the line changed after the run, or the run was
    started on another image (tt-shield release.yml, input agentic-models-image).
    The first asks for a new run, the second usually for a new line."""
    [error] = rsi.validate_agentic_image(_resolved(), OTHER_AGENTIC)
    assert "agentic-models-image" in error
    # Release what the run tested: the line has to name it.
    assert f"set agentic_image to {AGENTIC}" in error
    # Release what the line names: a run has to test it.
    assert "new tt-shield Release run" in error and "use its ID" in error


def test_run_that_tested_no_agentic_models_image_stops_the_release():
    errors = rsi.validate_agentic_image(
        _resolved(
            image=None, job_id=None, build_job=None, conclusion=None, digest=None
        ),
        AGENTIC,
    )
    assert len(errors) == 1
    assert "resolve-agentic-models-image" in errors[0]


def test_failed_resolve_job_stops_the_release():
    errors = rsi.validate_agentic_image(
        _resolved(image=None, conclusion="failure", digest=None), AGENTIC
    )
    assert len(errors) == 1
    assert "failure" in errors[0]


def test_tested_image_without_a_recorded_digest_stops_the_release():
    errors = rsi.validate_agentic_image(_resolved(digest=None), AGENTIC)
    assert len(errors) == 1
    assert "digest" in errors[0]


def test_typed_tt_metal_commit_is_not_compared_with_the_agentic_models_image():
    """The typed commits pin the built images; the agentic image has its own, in its tag."""
    result = _resolved()
    result["vllm"]["image"] = VLLM_DEV.replace(TT_METAL, "a" * 40)
    errors = rsi.validate_expected(result, {"ttm": "a" * 12})
    assert errors == []


def _main(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["resolve_release_source_images.py", *args])
    code = 0
    try:
        rsi.main()
    except SystemExit as exc:
        code = exc.code
    return code, capsys.readouterr()


def test_json_report_carries_the_agentic_models_image_and_digest(
    run, monkeypatch, capsys
):
    run([BUILD_JOB, AGENTIC_JOB], {1: (BUILD_LOG, None), 2: (AGENTIC_LOG, None)})
    code, captured = _main(monkeypatch, capsys, "--run-id", "1", "--json")
    assert code == 0
    report = json.loads(captured.out)
    assert report["images"] == {
        "vllm": VLLM_DEV,
        "media": None,
        "forge": None,
        "agentic": AGENTIC,
    }
    assert report["detail"]["agentic"]["digest"] == DIGEST
    assert report["detail"]["agentic"]["agentic_models_commit"] == AGENTIC_MODELS_COMMIT


def test_expect_mode_can_hand_on_what_it_read(run, monkeypatch, capsys, tmp_path):
    """The check of a release runs before the promotion, and the promotion needs the
    code commit of the tested image. One read of the run serves both."""
    run([BUILD_JOB, AGENTIC_JOB], {1: (BUILD_LOG, None), 2: (AGENTIC_LOG, None)})
    report = tmp_path / "tested_images.json"

    code, captured = _main(
        monkeypatch,
        capsys,
        "--run-id",
        "1",
        "--expect",
        "ttm=,vllm=",
        "--expect-agentic-image",
        AGENTIC,
        "--json-out",
        str(report),
    )

    assert code == 0
    assert "OK" in captured.out
    detail = json.loads(report.read_text())["detail"]["agentic"]
    assert detail["image"] == AGENTIC
    assert detail["agentic_models_commit"] == AGENTIC_MODELS_COMMIT


def test_failed_check_hands_nothing_on(run, monkeypatch, capsys, tmp_path):
    run([AGENTIC_JOB], {2: (AGENTIC_LOG, None)})
    report = tmp_path / "tested_images.json"

    code, _ = _main(
        monkeypatch,
        capsys,
        "--run-id",
        "1",
        "--expect",
        "ttm=,vllm=",
        "--expect-agentic-image",
        OTHER_AGENTIC,
        "--json-out",
        str(report),
    )

    assert code not in (0, None)
    assert not report.exists()


def test_expect_mode_checks_the_agentic_models_image(run, monkeypatch, capsys):
    run([BUILD_JOB, AGENTIC_JOB], {1: (BUILD_LOG, None), 2: (AGENTIC_LOG, None)})

    code, captured = _main(
        monkeypatch,
        capsys,
        "--run-id",
        "1",
        "--expect",
        f"ttm={TT_METAL[:12]},vllm=f6fe76b",
        "--expect-agentic-image",
        AGENTIC,
    )
    assert code == 0
    assert AGENTIC in captured.out

    code, captured = _main(
        monkeypatch,
        capsys,
        "--run-id",
        "1",
        "--expect",
        "ttm=,vllm=",
        "--expect-agentic-image",
        OTHER_AGENTIC,
    )
    assert code not in (0, None)
    assert "::error::" in captured.err
    assert AGENTIC in captured.err and OTHER_AGENTIC in captured.err


def test_agentic_only_release_types_no_commits(run, monkeypatch, capsys):
    """Empty typed commits are ignored, as before; only the image is compared."""
    run([AGENTIC_JOB], {2: (AGENTIC_LOG, None)})
    code, _ = _main(
        monkeypatch,
        capsys,
        "--run-id",
        "1",
        "--expect",
        "ttm=,vllm=",
        "--expect-agentic-image",
        AGENTIC,
    )
    assert code == 0


def test_report_only_warns_when_the_agentic_models_job_names_no_image(
    run, monkeypatch, capsys
):
    """The report does not know what the release lists.

    A release of built models only must not stop for an image it does not
    publish. A release that lists an agentic-models entry stops on
    --expect-agentic-image and on the workflow's publish plan.
    """
    run([BUILD_JOB, AGENTIC_JOB], {1: (BUILD_LOG, None), 2: (None, "HTTP 502")})
    code, captured = _main(monkeypatch, capsys, "--run-id", "1", "--json")
    assert code == 0
    assert "::warning::agentic" in captured.err and "HTTP 502" in captured.err
    report = json.loads(captured.out)
    assert report["images"]["vllm"] == VLLM_DEV
    assert report["images"]["agentic"] is None


def test_report_still_fails_loudly_for_an_image_the_run_built(run, monkeypatch, capsys):
    run([BUILD_JOB, AGENTIC_JOB], {1: (None, "HTTP 502"), 2: (AGENTIC_LOG, None)})
    code, captured = _main(monkeypatch, capsys, "--run-id", "1", "--json")
    assert code == 1
    assert "vllm" in captured.err and "HTTP 502" in captured.err


@pytest.mark.parametrize(
    "resolved, why",
    [
        ({"log_fetch_error": "HTTP 502"}, "could not be downloaded"),
        ({}, "names no image"),
    ],
)
def test_job_log_that_gives_no_image_is_not_called_a_mismatch(resolved, why):
    """The job is fine and its log was not readable: say that, not "the line changed"."""
    errors = rsi.validate_agentic_image(
        _resolved(image=None, digest=None, **resolved), AGENTIC
    )
    assert len(errors) == 1
    assert why in errors[0] and "mismatch" not in errors[0]
    assert "Start the Release Automation again" in errors[0]


def test_unreadable_job_log_stops_a_release_that_lists_an_agentic_models_entry(
    run, monkeypatch, capsys
):
    run([AGENTIC_JOB], {2: (None, "HTTP 502")})
    code, captured = _main(
        monkeypatch,
        capsys,
        "--run-id",
        "1",
        "--expect",
        "ttm=,vllm=",
        "--expect-agentic-image",
        AGENTIC,
    )
    assert code not in (0, None)
    assert "could not be downloaded" in captured.err and "HTTP 502" in captured.err


# --- the server code inside the image ---------------------------------------------------
# tt-shield tests the image as it is: run.py starts it with --no-source-mounts, so the
# server code a test runs is the image's own copy, the one a release publishes. Nothing
# is compared with the checkout the run tested with. The run records which
# tt-inference-server commit that copy was taken from, and a release repeats it.


def _expect_the_pinned_image(monkeypatch, capsys):
    return _main(
        monkeypatch,
        capsys,
        "--run-id",
        "1",
        "--expect",
        "ttm=,vllm=",
        "--expect-agentic-image",
        AGENTIC,
    )


def test_server_code_commit_of_the_image_is_read_from_the_resolve_job(run):
    run([AGENTIC_JOB], {2: (AGENTIC_LOG, None)})
    result = rsi.resolve_source_images("tenstorrent/tt-shield", "1")
    assert result["agentic"]["tt_inference_server_commit"] == SERVER_CODE_COMMIT


def test_release_says_which_server_code_the_image_carries(run, monkeypatch, capsys):
    run([AGENTIC_JOB], {2: (AGENTIC_LOG, None)})
    code, captured = _expect_the_pinned_image(monkeypatch, capsys)
    assert code == 0
    assert f"tt-inference-server {SERVER_CODE_COMMIT}" in captured.out
    assert "::warning::" not in captured.err and "::error::" not in captured.err


def test_json_report_carries_the_server_code_commit(run, monkeypatch, capsys):
    run([AGENTIC_JOB], {2: (AGENTIC_LOG, None)})
    code, captured = _main(monkeypatch, capsys, "--run-id", "1", "--json")
    assert code == 0
    detail = json.loads(captured.out)["detail"]["agentic"]
    assert detail["tt_inference_server_commit"] == SERVER_CODE_COMMIT


def test_image_that_names_no_server_code_commit_is_released_all_the_same(
    run, monkeypatch, capsys
):
    """The commit is a record, not a condition: tt-shield writes an empty value
    for an image without the label."""
    run([AGENTIC_JOB], {2: (AGENTIC_LOG.replace(SERVER_CODE_COMMIT, ""), None)})
    result = rsi.resolve_source_images("tenstorrent/tt-shield", "1")
    assert result["agentic"]["tt_inference_server_commit"] is None

    code, captured = _expect_the_pinned_image(monkeypatch, capsys)
    assert code == 0
    assert "names no tt-inference-server commit" in captured.out
    assert "::error::" not in captured.err


def test_server_code_of_another_commit_than_the_release_is_no_condition():
    """Nothing in a release depends on which commit the image's server code is from."""
    for commit in (SERVER_CODE_COMMIT, "a" * 40, None):
        result = _resolved(tt_inference_server_commit=commit)
        assert rsi.validate_agentic_image(result, AGENTIC) == []
