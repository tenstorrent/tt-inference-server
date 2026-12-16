# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The Wan2.2 I2V VBench gate's checks, verdict and config."""

from __future__ import annotations

import copy

import pytest

from test_module._test_common import vbench_gate as gate
from test_module._test_common.report_types import ReportCheckTypes

R1, R2 = "refs/r1", "refs/r2/tt"
CLIPS = [
    {
        "file": f"{i:02d}_vbi2v_{i:04d}_832x480.mp4",
        "video_id": f"vbi2v_{i:04d}_832x480",
        "width": 832,
        "height": 480,
    }
    for i in range(3)
]
CONFIG = {
    "models": ["Wan-AI/Wan2.2-I2V-A14B-Diffusers"],
    "gated_dimensions": ["i2v_subject", "imaging_quality"],
    "reported_dimensions": ["dynamic_degree"],
    "tolerance_pct": {"drift": 1.0, "budget": 2.0},
    "output": {
        "480p": {
            "max_clip_lpips": 0.5,
            "mean_margin": {"psnr": 1.5, "ssim": 0.05, "lpips": 0.05},
            "calibration": {
                run: {
                    c["video_id"]: {"psnr": 22.0, "ssim": 0.7, "lpips": 0.2}
                    for c in CLIPS
                }
                for run in (R1, R2)
            },
        },
        "720p": None,
    },
}


def comparison(
    run,
    *,
    subject=(0.98, 0.98),
    imaging=(0.70, 0.70),
    dynamic=(0.5, 1.0),
    psnr=22.0,
    ssim=0.7,
    lpips=0.2,
):
    def dim(tt, gpu):
        return {
            "tt": tt,
            "gpu": gpu,
            "delta": tt - gpu,
            "clips": len(CLIPS),
            "per_clip": {c["file"]: tt - gpu for c in CLIPS},
        }

    return {
        "reference": f"Tenstorrent/wan2.2-i2v-vbench-refs-internal/{run}",
        "dimensions": {
            "i2v_subject": dim(*subject),
            "imaging_quality": dim(*imaging),
            "dynamic_degree": dim(*dynamic),
        },
        "psnr": {c["file"]: {"mean": psnr} for c in CLIPS},
        "ssim": {c["file"]: {"mean": ssim} for c in CLIPS},
        "lpips": {c["file"]: {"mean": lpips} for c in CLIPS},
    }


def grade(*references, runs=None, config=CONFIG):
    runs = runs or gate.reference_runs(False)
    return gate.grade(
        {"clips": CLIPS, "gpu_references": list(references)}, runs, config
    )


def statuses(result):
    return {(c["reference"], c["check"]): c["status"] for c in result["checks"]}


def test_a_cached_run_is_compared_for_drift_with_r2_and_for_budget_with_r1():
    assert gate.reference_runs(True) == [(R2, "drift"), (R1, "budget")]
    assert gate.reference_runs(False) == [(R1, "drift")]
    assert gate.reference_runs(None) == [(R1, "drift")]


def test_matching_the_gpu_passes():
    result = grade(comparison(R1))
    assert result["accuracy_check"] == ReportCheckTypes.PASS


@pytest.mark.parametrize(
    "tt, verdict", [(0.6931, ReportCheckTypes.PASS), (0.692, ReportCheckTypes.FAIL)]
)
def test_a_drift_dimension_may_drop_one_percent(tt, verdict):
    # 0.6931 is 0.99% below 0.70; 0.692 is 1.14% below.
    result = grade(comparison(R1, imaging=(tt, 0.70)))
    assert result["accuracy_check"] == verdict


def test_scoring_higher_than_the_gpu_never_fails():
    result = grade(comparison(R1, imaging=(0.80, 0.70)))
    assert result["accuracy_check"] == ReportCheckTypes.PASS


def test_the_budget_comparison_allows_two_percent():
    # 1.5% below R1: within the 2% budget, though it would fail drift's 1%.
    runs = gate.reference_runs(True)
    result = grade(comparison(R2), comparison(R1, imaging=(0.6895, 0.70)), runs=runs)
    assert statuses(result)[(R1, "imaging_quality")] == "PASS"
    assert result["accuracy_check"] == ReportCheckTypes.PASS
    result = grade(comparison(R2, imaging=(0.6895, 0.70)), comparison(R1), runs=runs)
    assert statuses(result)[(R2, "imaging_quality")] == "FAIL"


def test_motion_dimensions_are_reported_not_gated():
    result = grade(comparison(R1, dynamic=(0.0, 1.0)))
    assert statuses(result)[(R1, "dynamic_degree")] == "REPORTED"
    assert result["accuracy_check"] == ReportCheckTypes.PASS


def test_a_clip_over_the_lpips_cap_fails():
    reference = comparison(R1)
    reference["lpips"][CLIPS[1]["file"]]["mean"] = 0.6
    result = grade(reference)
    (check,) = [c for c in result["checks"] if c["check"] == "clip_lpips"]
    assert check["status"] == "FAIL"
    assert CLIPS[1]["video_id"] in check["detail"]


@pytest.mark.parametrize(
    "shift, failing",
    [
        ({"psnr": 20.6}, "mean_psnr"),  # 1.4 dB down: within 1.5
        ({"psnr": 20.4}, "mean_psnr"),  # 1.6 dB down
        ({"ssim": 0.64}, "mean_ssim"),
        ({"lpips": 0.26}, "mean_lpips"),
    ],
)
def test_the_run_means_may_move_only_a_margin_from_the_calibration(shift, failing):
    result = grade(comparison(R1, **shift))
    expected = "PASS" if shift == {"psnr": 20.6} else "FAIL"
    assert statuses(result)[(R1, failing)] == expected


def test_output_is_not_gated_where_there_is_no_calibration():
    config = copy.deepcopy(CONFIG)
    config["output"]["480p"]["calibration"] = {}
    result = grade(comparison(R1), config=config)
    assert statuses(result)[(R1, "mean_shift")] == "NA"
    assert statuses(result)[(R1, "clip_lpips")] == "PASS"
    assert result["accuracy_check"] == ReportCheckTypes.PASS
    config["output"]["480p"] = None
    result = grade(comparison(R1), config=config)
    assert statuses(result)[(R1, "output")] == "NA"
    assert result["accuracy_check"] == ReportCheckTypes.PASS
    assert result["missing"] == []


def missing(result):
    return [(c["reference"], c["check"]) for c in result["missing"]]


def test_a_comparison_that_could_not_be_made_fails_the_gate():
    result = grade()
    assert result["accuracy_check"] == ReportCheckTypes.FAIL
    assert missing(result) == [(R1, "comparison")]
    errored = {"reference": f"x/{R1}", "error": "no HF_TOKEN"}
    result = grade(errored)
    assert result["accuracy_check"] == ReportCheckTypes.FAIL
    assert result["checks"][0]["status"] == "NA"
    assert result["checks"][0]["detail"] == "no HF_TOKEN"


def test_a_cached_run_without_its_budget_comparison_fails():
    # Drift against refs/r2/tt passes; refs/r1 was never compared.
    result = grade(comparison(R2), runs=gate.reference_runs(True))
    assert statuses(result)[(R2, "imaging_quality")] == "PASS"
    assert missing(result) == [(R1, "comparison")]
    assert result["accuracy_check"] == ReportCheckTypes.FAIL


def test_a_gated_dimension_that_was_not_scored_fails():
    reference = comparison(R1)
    del reference["dimensions"]["imaging_quality"]
    result = grade(reference)
    assert missing(result) == [(R1, "imaging_quality")]
    assert result["accuracy_check"] == ReportCheckTypes.FAIL


def test_a_reported_dimension_that_was_not_scored_is_not_required():
    reference = comparison(R1)
    del reference["dimensions"]["dynamic_degree"]
    result = grade(reference)
    assert statuses(result)[(R1, "dynamic_degree")] == "NA"
    assert result["accuracy_check"] == ReportCheckTypes.PASS


def test_a_calibrated_resolution_with_no_clip_compared_fails():
    reference = comparison(R1)
    reference["lpips"] = {}
    result = grade(reference)
    assert missing(result) == [(R1, "output")]
    assert result["accuracy_check"] == ReportCheckTypes.FAIL


def test_with_no_reference_to_compare_with_the_gate_is_na():
    assert gate.grade({}, [], CONFIG)["accuracy_check"] == ReportCheckTypes.NA


def test_the_config_calibrates_480p_for_both_references_and_720p_for_cached():
    config = gate.load_config()
    assert config["tolerance_pct"] == {"drift": 1.0, "budget": 2.0}
    assert set(config["gated_dimensions"]).isdisjoint(config["reported_dimensions"])
    calibration = config["output"]["480p"]["calibration"]
    # R1 from the uncached ci run's 10 landscape clips; R2 from cached full runs'
    # 40 landscape and 10 portrait.
    assert {run: len(clips) for run, clips in calibration.items()} == {R1: 10, R2: 50}
    assert set(calibration[R1]) < set(calibration[R2])
    assert all(v.endswith("_832x480") for v in calibration[R1])
    assert sum(v.endswith("_480x832") for v in calibration[R2]) == 10
    # 720p: R2 only, from the cached full run's 15 clips.
    calibration_720p = config["output"]["720p"]["calibration"]
    assert {run: len(clips) for run, clips in calibration_720p.items()} == {R2: 15}
    assert all(v.endswith(("_1280x720", "_720x1280")) for v in calibration_720p[R2])
    for res, by_run in (("480p", calibration), ("720p", calibration_720p)):
        for clips in by_run.values():
            assert (
                max(c["lpips"] for c in clips.values())
                < config["output"][res]["max_clip_lpips"]
            )
