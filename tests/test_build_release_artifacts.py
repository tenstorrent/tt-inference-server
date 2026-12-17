# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

import io
import json
import zipfile

import pytest

from scripts.release.build_release_artifacts import (
    artifact_model_token,
    bundle_name,
    device_from_jobs,
    resolve_model,
    resolve_configured_scope,
    runner_of,
    successful_uploader,
    validate_bundle_identity,
    validate_staged_identity_set,
)
from workflows.model_spec import MODEL_SPEC_CATALOG_FILES


IDENTITY = ("Qwen/Qwen3-32B", "GALAXY", "vLLM", "qwen3_32b_galaxy")


def _write_dev(tmp_path):
    dev = tmp_path / "dev"
    dev.mkdir()
    for filename in MODEL_SPEC_CATALOG_FILES:
        (dev / filename).write_text("templates: []\n")
    (dev / "llm.yaml").write_text(
        """
templates:
- weights: [Qwen/Qwen3-32B]
  impl: qwen3_32b_galaxy
  inference_engine: VLLM
  device_model_specs:
    - {device: GALAXY, max_concurrency: 32, max_context: 131072, default_impl: true}
""".lstrip()
    )
    return dev


def _bundle(tmp_path, identity=IDENTITY, name="bundle.zip"):
    path = tmp_path / name
    document = {
        "runtime_model_spec": {
            "hf_model_repo": identity[0],
            "device_type": identity[1],
            "inference_engine": identity[2],
            "impl": {"impl_id": identity[3]},
        }
    }
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("runtime_model_specs/spec.json", json.dumps(document))
    return path


def test_config_scope_resolves_exact_artifact_identity(tmp_path):
    config = {
        "models": {
            "Qwen3-32B": {
                "inference_engine": "vLLM",
                "ci": {"release": {"devices": ["GALAXY"]}},
            }
        }
    }

    targets, expected, kinds = resolve_configured_scope(config, _write_dev(tmp_path))

    assert targets == {("Qwen/Qwen3-32B", None): ["galaxy"]}
    assert expected == {("Qwen/Qwen3-32B", "galaxy", None): IDENTITY}
    assert kinds == {"Qwen/Qwen3-32B": ["release"]}


def test_artifact_and_job_matching_support_full_name_variants():
    artifact = "workflow_logs_release_Qwen__Qwen3-32B_runner_default"
    assert artifact_model_token(artifact, "Qwen/Qwen3-32B") == "Qwen__Qwen3-32B"
    assert runner_of(artifact, "Qwen/Qwen3-32B") == "runner"

    jobs = [{"name": "run-tests / run-release-Qwen/Qwen3-32B-runner-GALAXY"}]
    assert device_from_jobs(jobs, "Qwen/Qwen3-32B", "runner") == "GALAXY"


def test_bundle_runtime_identity_must_match_config(tmp_path):
    bundle = _bundle(tmp_path)
    assert validate_bundle_identity(bundle, IDENTITY) == IDENTITY

    with pytest.raises(ValueError, match="does not match"):
        validate_bundle_identity(
            bundle,
            ("Qwen/Qwen3-32B", "N150", "vLLM", "qwen3_32b_galaxy"),
        )


def test_artifact_resolution_selects_unique_exact_identity(tmp_path, monkeypatch):
    wrong = _bundle(
        tmp_path,
        ("Qwen/Qwen3-32B", "N150", "vLLM", "qwen3_32b_galaxy"),
        "wrong.zip",
    )
    correct = _bundle(tmp_path, name="correct.zip")
    artifacts = [
        {
            "id": 1,
            "name": "workflow_logs_release_Qwen__Qwen3-32B_old_default",
        },
        {
            "id": 2,
            "name": "workflow_logs_release_Qwen__Qwen3-32B_new_default",
        },
    ]
    jobs = [
        {"name": "run-release-Qwen/Qwen3-32B-old-galaxy"},
        {"name": "run-release-Qwen/Qwen3-32B-new-galaxy"},
    ]
    paths = {1: wrong, 2: correct}
    monkeypatch.setattr(
        "scripts.release.build_release_artifacts.download_artifact",
        lambda repo, artifact, tmp, cache: paths[artifact["id"]],
    )

    chosen = resolve_model(
        "Qwen/Qwen3-32B",
        ["galaxy"],
        artifacts,
        jobs,
        "org/repo",
        tmp_path,
        {},
        {("Qwen/Qwen3-32B", "galaxy", None): IDENTITY},
        impl=None,
    )

    assert chosen == {"galaxy": artifacts[1]}

    paths[1] = correct
    with pytest.raises(SystemExit, match="found 2"):
        resolve_model(
            "Qwen/Qwen3-32B",
            ["galaxy"],
            artifacts,
            jobs,
            "org/repo",
            tmp_path,
            {},
            {("Qwen/Qwen3-32B", "galaxy", None): IDENTITY},
            impl=None,
        )


def test_bundle_validator_rejects_missing_runtime_spec(tmp_path):
    path = tmp_path / "empty.zip"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("run_logs/log.txt", "nothing")
    path.write_bytes(buffer.getvalue())

    with pytest.raises(ValueError, match="no runtime model spec"):
        validate_bundle_identity(path, IDENTITY)


def test_staged_runtime_identities_must_equal_configured_scope():
    other = ("org/other", "N150", "vLLM", "tt_transformers")

    validate_staged_identity_set({IDENTITY}, {IDENTITY})

    with pytest.raises(ValueError, match="missing=.*Qwen/Qwen3-32B"):
        validate_staged_identity_set({IDENTITY}, set())
    with pytest.raises(ValueError, match="extra=.*org/other"):
        validate_staged_identity_set({IDENTITY}, {IDENTITY, other})


def test_config_scope_rejects_model_device_engine_collision(tmp_path):
    dev = _write_dev(tmp_path)
    with (dev / "llm.yaml").open("a") as file:
        file.write(
            """
- weights: [Qwen/Qwen3-32B]
  impl: forge_vllm_plugin
  inference_engine: FORGE
  device_model_specs:
    - {device: GALAXY, max_concurrency: 1, max_context: 1024, default_impl: true}
"""
        )
    config = {
        "models": {
            "Qwen3-32B": {
                "implementations": [
                    {
                        "inference_engine": "vLLM",
                        "ci": {"release": {"devices": ["GALAXY"]}},
                    },
                    {
                        "inference_engine": "FORGE",
                        "ci": {"release": {"devices": ["GALAXY"]}},
                    },
                ]
            }
        }
    }

    with pytest.raises(ValueError, match="collide on artifact filename"):
        resolve_configured_scope(config, dev)


def test_config_scope_rejects_short_and_full_selector_aliases(tmp_path):
    config = {
        "models": {
            "Qwen3-32B": {
                "inference_engine": "vLLM",
                "ci": {"release": {"devices": ["GALAXY"]}},
            },
            "Qwen/Qwen3-32B": {
                "inference_engine": "vLLM",
                "ci": {"release": {"devices": ["GALAXY"]}},
            },
        }
    }

    with pytest.raises(ValueError, match="duplicate identity"):
        resolve_configured_scope(config, _write_dev(tmp_path))


def test_config_scope_rejects_non_injective_artifact_slugs(tmp_path):
    dev = tmp_path / "dev"
    dev.mkdir()
    for filename in MODEL_SPEC_CATALOG_FILES:
        (dev / filename).write_text("templates: []\n")
    (dev / "llm.yaml").write_text(
        """
templates:
- weights: [org/model]
  impl: tt_transformers
  inference_engine: VLLM
  device_model_specs:
    - {device: N150, max_concurrency: 1, max_context: 1024, default_impl: true}
- weights: [org__model]
  impl: qwen3_32b_galaxy
  inference_engine: VLLM
  device_model_specs:
    - {device: N150, max_concurrency: 1, max_context: 1024, default_impl: true}
""".lstrip()
    )
    config = {
        "models": {
            "org/model": {
                "inference_engine": "vLLM",
                "ci": {"release": {"devices": ["N150"]}},
            },
            "org__model": {
                "inference_engine": "vLLM",
                "ci": {"release": {"devices": ["N150"]}},
            },
        }
    }

    with pytest.raises(ValueError, match="collide on artifact filename"):
        resolve_configured_scope(config, dev)


def test_job_matching_uses_the_impl_from_the_logs_artifact(tmp_path, monkeypatch):
    """tt-shield names a non-default impl's job ``run-release-<model>@<impl>-...``;
    the impl comes from the logs artifact's ``_<impl-or-default>`` suffix."""
    artifacts = [
        {
            "id": 1,
            "name": "workflow_logs_release_meta-llama__Llama-3.1-8B-Instruct_bh-qb-ge_llama31-8b-qb2",
        },
    ]
    jobs = [
        {
            "name": "_ / vLLM / run-release-meta-llama__Llama-3.1-8B-Instruct@llama31-8b-qb2@-bh-qb-ge-p300x2"
        },
    ]

    def no_download(*_args):
        raise AssertionError("device should come from the job name, not the bundle")

    monkeypatch.setattr(
        "scripts.release.build_release_artifacts.download_artifact", no_download
    )
    chosen = resolve_model(
        "meta-llama/Llama-3.1-8B-Instruct",
        ["p300x2"],
        artifacts,
        jobs,
        "org/repo",
        tmp_path,
        {},
    )
    assert chosen == {"p300x2": artifacts[0]}


def test_device_from_jobs_keeps_default_and_impl_jobs_apart():
    model = "meta-llama/Llama-3.1-8B-Instruct"
    jobs = [
        {
            "name": "run-release-meta-llama__Llama-3.1-8B-Instruct@llama31-8b-qb2@-bh-qb-ge-p300x2"
        },
        {"name": "run-release-meta-llama__Llama-3.1-8B-Instruct-bh-qb-ge-p300"},
    ]
    assert device_from_jobs(jobs, model, "bh-qb-ge", impl="llama31-8b-qb2") == "p300x2"
    assert device_from_jobs(jobs, model, "bh-qb-ge") == "p300"


def test_device_from_jobs_reads_runs_from_before_leaf_job_names():
    """Before tt-shield named jobs ``<model>@<impl>``, an impl's job carried the
    bare model. The logs artifact already proves which impl ran, and the runner
    label pins its job, so such a run still resolves."""
    model = "meta-llama/Llama-3.1-8B-Instruct"
    legacy = [
        {
            "name": "_ / vLLM / run-training_tests-meta-llama__Llama-3.1-8B-Instruct-bh-qb-ge-p300x2"
        }
    ]
    assert (
        device_from_jobs(
            legacy, model, "bh-qb-ge", "training_tests", impl="trainer-training-lora"
        )
        == "p300x2"
    )
    # A run that already uses leaf names never falls back to the bare-model job.
    current = legacy + [
        {"name": "run-release-meta-llama__Llama-3.1-8B-Instruct@other@-bh-qb-ge-p300"}
    ]
    assert (
        device_from_jobs(
            current, model, "bh-qb-ge", "training_tests", impl="trainer-training-lora"
        )
        is None
    )


TT = ("Qwen/Qwen3-32B", "GALAXY", "vLLM", "tt_transformers")


def _two_impl_dev(tmp_path):
    dev = _write_dev(tmp_path)
    with (dev / "llm.yaml").open("a") as file:
        file.write(
            """- weights: [Qwen/Qwen3-32B]
  impl: tt_transformers
  inference_engine: VLLM
  device_model_specs:
    - {device: GALAXY, max_concurrency: 1, max_context: 32768}
"""
        )
    return dev


TWO_IMPL_CONFIG = {
    "models": {
        "Qwen3-32B": {
            "implementations": [
                {
                    "inference_engine": "vLLM",
                    "ci": {"release": {"devices": ["GALAXY"]}},
                },
                {
                    "inference_engine": "vLLM",
                    "impl": "tt-transformers",
                    "ci": {"release": {"devices": ["GALAXY"]}},
                },
            ]
        }
    }
}


def test_config_scope_releases_two_impls_of_one_model_device(tmp_path):
    targets, expected, _kinds = resolve_configured_scope(
        TWO_IMPL_CONFIG, _two_impl_dev(tmp_path)
    )
    assert targets == {
        ("Qwen/Qwen3-32B", None): ["galaxy"],
        ("Qwen/Qwen3-32B", "tt-transformers"): ["galaxy"],
    }
    assert expected == {
        ("Qwen/Qwen3-32B", "galaxy", None): IDENTITY,
        ("Qwen/Qwen3-32B", "galaxy", "tt-transformers"): TT,
    }


def test_each_impl_resolves_its_own_bundle(tmp_path, monkeypatch):
    """Both impls ran; each release entry takes the bundle whose artifact suffix
    names its impl (``_default`` for the default) and whose identity matches."""
    artifacts = [
        {"id": 1, "name": "workflow_logs_release_Qwen__Qwen3-32B_6u_default"},
        {"id": 2, "name": "workflow_logs_release_Qwen__Qwen3-32B_6u_tt-transformers"},
    ]
    jobs = [
        {"name": "_ / vLLM / run-release-Qwen__Qwen3-32B-6u-galaxy"},
        {"name": "_ / vLLM / run-release-Qwen__Qwen3-32B@tt-transformers@-6u-galaxy"},
    ]
    paths = {1: _bundle(tmp_path, IDENTITY, "d.zip"), 2: _bundle(tmp_path, TT, "t.zip")}
    monkeypatch.setattr(
        "scripts.release.build_release_artifacts.download_artifact",
        lambda repo, artifact, tmp, cache: paths[artifact["id"]],
    )
    _targets, expected, _kinds = resolve_configured_scope(
        TWO_IMPL_CONFIG, _two_impl_dev(tmp_path)
    )
    for impl, artifact in [(None, artifacts[0]), ("tt-transformers", artifacts[1])]:
        chosen = resolve_model(
            "Qwen/Qwen3-32B",
            ["galaxy"],
            artifacts,
            jobs,
            "org/repo",
            tmp_path,
            {},
            expected,
            impl=impl,
        )
        assert chosen == {"galaxy": artifact}


def test_bundle_names_change_only_where_a_device_ships_two_impls():
    model = "meta-llama/Llama-3.1-8B-Instruct"
    base = "workflow_logs_release_meta-llama__Llama-3.1-8B-Instruct"
    assert bundle_name(model, "p150", "trainer-training-lora") == f"{base}_p150.zip"
    assert bundle_name(model, "p300x2", None, shared=True) == f"{base}_p300x2.zip"
    assert (
        bundle_name(model, "p300x2", "llama31-8b-qb2", shared=True)
        == f"{base}_p300x2_llama31-8b-qb2.zip"
    )


# tt-shield run 37448294253 (the v0.24.0 release run) was re-run twice. Each
# attempt re-uploaded the gemma bundle under the same name; only attempt 3
# passed. Llama passed in attempt 2, so attempt 3 carried that job over with
# its original window instead of re-running it.
RERUN_GEMMA = "google/gemma-4-12B-it"
RERUN_GEMMA_IDENTITY = (RERUN_GEMMA, "P300X2", "vLLM", "tt_transformers")
RERUN_GEMMA_BUNDLE = "workflow_logs_release_google__gemma-4-12B-it_bh-qb-ge_default"
RERUN_LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
RERUN_LLAMA_BUNDLE = (
    "workflow_logs_release_meta-llama__Llama-3.1-8B-Instruct_bh-qb-ge_llama31-8b-qb2"
)
RERUN_GEMMA_ARTIFACTS = [
    {
        "id": 11409517547,
        "name": RERUN_GEMMA_BUNDLE,
        "created_at": "2026-10-06T11:20:41Z",
    },
    {
        "id": 11409763936,
        "name": RERUN_GEMMA_BUNDLE,
        "created_at": "2026-10-06T11:28:52Z",
    },
    {
        "id": 11428819739,
        "name": RERUN_GEMMA_BUNDLE,
        "created_at": "2026-10-06T17:07:59Z",
    },
]
RERUN_LLAMA_ARTIFACT = {
    "id": 11418755614,
    "name": RERUN_LLAMA_BUNDLE,
    "created_at": "2026-10-06T13:51:09Z",
}


def _rerun_latest_jobs(gemma_conclusion="success"):
    """The run's jobs as list_jobs returns them: the latest attempt only."""
    return [
        {
            "id": 112308063884,
            "name": "_ / vLLM / run-release-google__gemma-4-12B-it-bh-qb-ge-p300x2",
            "conclusion": gemma_conclusion,
            "started_at": "2026-10-06T13:58:05Z",
            "completed_at": "2026-10-06T17:08:13Z",
            "run_attempt": 3,
        },
        {
            "id": 112308065616,
            "name": "_ / vLLM / run-release-meta-llama__Llama-3.1-8B-Instruct"
            "@llama31-8b-qb2@-bh-qb-ge-p300x2",
            "conclusion": "success",
            "started_at": "2026-10-06T11:22:09Z",
            "completed_at": "2026-10-06T13:51:20Z",
            "run_attempt": 3,
        },
    ]


def _resolve_rerun_gemma(tmp_path, monkeypatch, jobs):
    # Every attempt's bundle carries the same, correct identity.
    bundle = _bundle(tmp_path, RERUN_GEMMA_IDENTITY, "gemma.zip")
    monkeypatch.setattr(
        "scripts.release.build_release_artifacts.download_artifact",
        lambda repo, artifact, tmp, cache: bundle,
    )
    return resolve_model(
        RERUN_GEMMA,
        ["p300x2"],
        RERUN_GEMMA_ARTIFACTS + [RERUN_LLAMA_ARTIFACT],
        jobs,
        "org/repo",
        tmp_path,
        {},
        {(RERUN_GEMMA, "p300x2", None): RERUN_GEMMA_IDENTITY},
        impl=None,
    )


def test_rerun_bundles_resolve_to_the_latest_successful_attempt(
    tmp_path, monkeypatch, capsys
):
    chosen = _resolve_rerun_gemma(tmp_path, monkeypatch, _rerun_latest_jobs())

    assert chosen == {"p300x2": RERUN_GEMMA_ARTIFACTS[2]}
    note = capsys.readouterr().out
    assert "using 11428819739" in note and "job 112308063884 (attempt 3)" in note
    assert "11409517547" in note and "11409763936" in note


def test_uploader_is_matched_by_job_name_not_just_time():
    jobs = _rerun_latest_jobs()
    cancelled, failed, passed = RERUN_GEMMA_ARTIFACTS

    assert successful_uploader(passed, jobs, RERUN_GEMMA)["id"] == 112308063884
    assert successful_uploader(cancelled, jobs, RERUN_GEMMA) is None
    # The failed attempt's bundle (11:28:52) lies inside the carried-over Llama
    # job's window; it must not be credited to that job.
    assert successful_uploader(failed, jobs, RERUN_GEMMA) is None
    llama_job = successful_uploader(RERUN_LLAMA_ARTIFACT, jobs, RERUN_LLAMA)
    assert llama_job["id"] == 112308065616


def test_rerun_bundles_stay_ambiguous_without_a_successful_latest_attempt(
    tmp_path, monkeypatch
):
    with pytest.raises(SystemExit, match="found 3") as exc:
        _resolve_rerun_gemma(
            tmp_path, monkeypatch, _rerun_latest_jobs(gemma_conclusion="failure")
        )
    message = str(exc.value)
    assert all(str(a["id"]) in message for a in RERUN_GEMMA_ARTIFACTS)
    assert "latest attempt" in message


# v0.25.0: a job passed but its "Upload workflow logs" step timed out, so the
# run had no logs bundle for that leaf -- only the job's own report artifact,
# whose name carries the job id.
REPORT = {"id": 7, "name": "report_release_Qwen__Qwen3-32B_6u_115957786197"}
LATEST_JOB = {
    "id": 115957786197,
    "name": "_ / vLLM / run-release-Qwen__Qwen3-32B-6u-galaxy",
    "conclusion": "success",
    "run_attempt": 2,
}


def test_missing_bundle_packs_the_latest_successful_jobs_report(
    tmp_path, monkeypatch, capsys
):
    import scripts.release.build_release_artifacts as bra

    config = tmp_path / "ci.json"
    config.write_text(
        json.dumps(
            {
                "models": {
                    "Qwen3-32B": {
                        "inference_engine": "vLLM",
                        "ci": {"release": {"devices": ["GALAXY"]}},
                    }
                }
            }
        )
    )
    report = tmp_path / "report.zip"
    with zipfile.ZipFile(report, "w") as archive:
        archive.writestr("report_115957786197.json", "{}")
    monkeypatch.setattr(bra, "list_artifacts", lambda repo, run_id: [REPORT])
    monkeypatch.setattr(bra, "list_jobs", lambda repo, run_id, attempts: [LATEST_JOB])
    monkeypatch.setattr(bra, "download_artifact", lambda *_args: report)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(
        "sys.argv",
        ["build_release_artifacts.py", "--run-id", "1", "--version", "v0.0.0"]
        + ["--ci-config", str(config), "--dev-dir", str(_write_dev(tmp_path))]
        + ["--output-dir", str(tmp_path / "out")],
    )

    bra.main()

    with zipfile.ZipFile(tmp_path / "out" / "v0.0.0-release_artifacts.zip") as zf:
        packed = zf.read(
            "v0.0.0-release_artifacts/report_release_Qwen__Qwen3-32B_galaxy.zip"
        )
    assert packed == report.read_bytes()
    out = capsys.readouterr().out
    assert "WARNING" in out and REPORT["name"] in out
    assert "::warning" in out


def test_present_bundle_is_packed_and_the_report_ignored(tmp_path, monkeypatch, capsys):
    bundle = {"id": 8, "name": "workflow_logs_release_Qwen__Qwen3-32B_6u_default"}
    monkeypatch.setattr(
        "scripts.release.build_release_artifacts.download_artifact",
        lambda *_args: _bundle(tmp_path),
    )
    chosen = resolve_model(
        "Qwen/Qwen3-32B",
        ["galaxy"],
        [REPORT, bundle],
        [LATEST_JOB],
        "org/repo",
        tmp_path,
        {},
        {("Qwen/Qwen3-32B", "galaxy", None): IDENTITY},
        impl=None,
    )
    assert chosen == {"galaxy": bundle}
    assert "WARNING" not in capsys.readouterr().out


def test_no_bundle_and_no_report_of_a_successful_latest_job_fails_as_today(
    tmp_path,
):
    failed_rerun = dict(LATEST_JOB, id=1, conclusion="failure")
    cases = {
        "no report": ([], [LATEST_JOB], [LATEST_JOB]),
        "job failed": ([REPORT], [dict(LATEST_JOB, conclusion="failure")], None),
        # The report's job passed in an earlier attempt, but the leaf's job in
        # the latest attempt failed: that is not what shipped.
        "earlier attempt": (
            [REPORT],
            [failed_rerun],
            [dict(LATEST_JOB, run_attempt=1), failed_rerun],
        ),
    }
    for artifacts, jobs, all_jobs in cases.values():
        with pytest.raises(SystemExit, match="no release workflow-logs artifact"):
            resolve_model(
                "Qwen/Qwen3-32B",
                ["galaxy"],
                artifacts,
                jobs,
                "org/repo",
                tmp_path,
                {},
                {("Qwen/Qwen3-32B", "galaxy", None): IDENTITY},
                impl=None,
                all_jobs=all_jobs,
            )


def test_carried_over_job_keeps_its_report(tmp_path, monkeypatch, capsys):
    """v0.25.0, tt-shield run 38572819455 (re-run, attempt 2): the passing gemma
    job was copied into attempt 2 under a new id; its report keeps the old one."""
    model = "google/gemma-4-31B-it"
    report = {
        "id": 9,
        "name": "report_release_google__gemma-4-31B-it_bh-qb-ge_115957786197",
    }
    first = {
        "id": 115957786197,
        "name": "_ / vLLM / run-release-google__gemma-4-31B-it-bh-qb-ge-p300x2",
        "conclusion": "success",
        "started_at": "2026-10-14T13:20:00Z",
        "completed_at": "2026-10-14T16:20:00Z",
        "run_attempt": 1,
    }
    carried = dict(first, id=116193610748, run_attempt=2)

    chosen = resolve_model(
        model,
        ["p300x2"],
        [report],
        [carried],
        "org/repo",
        tmp_path,
        {},
        impl=None,
        all_jobs=[first, carried],
    )

    assert chosen == {"p300x2": report}
    out = capsys.readouterr().out
    assert "WARNING" in out and report["name"] in out


def test_bundle_without_runtime_spec_does_not_block_the_report(tmp_path, monkeypatch):
    """A failed earlier attempt left a logs bundle with no runtime model spec;
    it fails identity validation, and the valid report is packed instead."""
    stale = {"id": 8, "name": "workflow_logs_release_Qwen__Qwen3-32B_6u_default"}
    empty = tmp_path / "stale.zip"
    with zipfile.ZipFile(empty, "w") as archive:
        archive.writestr("run_logs/run.log", "attempt 1 failed")
    monkeypatch.setattr(
        "scripts.release.build_release_artifacts.download_artifact",
        lambda repo, artifact, tmp, cache: empty,
    )

    chosen = resolve_model(
        "Qwen/Qwen3-32B",
        ["galaxy"],
        [stale, REPORT],
        [LATEST_JOB],
        "org/repo",
        tmp_path,
        {},
        {("Qwen/Qwen3-32B", "galaxy", None): IDENTITY},
        impl=None,
    )

    assert chosen == {"galaxy": REPORT}
