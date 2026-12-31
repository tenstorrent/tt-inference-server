# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Validate SDXL matrix expansion in v2's image.json and video.json."""

from __future__ import annotations

import pytest

from test_module.test_categorization_system.suite_loader import (
    load_server_tests_config,
    load_suite_files_by_category,
)


def test_diffusiongemma_llm_suite_uses_model_specific_conformance_test():
    suites = load_suite_files_by_category("llm")
    suite = next(
        suite for suite in suites if suite["id"] == "diffusiongemma-26b-a4b-it-p300x2"
    )

    assert suite["weights"] == ["google/diffusiongemma-26B-A4B-it"]
    assert suite["device"] == "p300x2"
    assert [case["template"] for case in suite["test_cases"]] == [
        "VLLMDiffusionGemmaParamConformanceTest"
    ]

    templates = load_server_tests_config()["test_templates"]
    template = templates["VLLMDiffusionGemmaParamConformanceTest"]
    assert template["module"] == "test_module.llm_tests.vllm_param_conformance_test"
    assert {"param", "e2e", "slow", "heavy"} <= set(template["markers"])


@pytest.mark.parametrize(
    "impl, suite_id",
    [
        # Upstream impls run the generic matrix (llama_3_2_1b model config) ...
        ("tt_transformers", "llama-3.2-1b-p300x2"),
        # ... which excludes quetzal; the quetzal row runs its own generated,
        # quetzal-scoped matrix instead (exactly one per impl either way).
        ("quetzal", "meta-llama--Llama-3.2-1B-Instruct-p300x2"),
    ],
)
def test_llama_3_2_1b_p300x2_uses_vllm_param_conformance_suite(impl, suite_id):
    from test_module.test_categorization_system.test_filter import (
        TestFilter as SuiteTestFilter,  # aliased so pytest does not collect it
    )

    suites = load_suite_files_by_category("llm")
    llama = [s for s in suites if s["weights"] == ["meta-llama/Llama-3.2-1B-Instruct"]]
    # The impl filter decides which suite this impl runs ...
    selected = (
        SuiteTestFilter(llama)
        .filter_by_device("p300x2")
        .filter_by_impl(impl)
        .get_tests()
    )
    assert [(suite["id"], suite["device"]) for suite in selected] == [
        (suite_id, "p300x2")
    ]
    # ... and that suite's own matrix carries exactly the conformance case (the
    # filter adds suite-wide common tests on top, so read the raw suite).
    raw = next(s for s in llama if s["id"] == suite_id)
    assert [case["template"] for case in raw["test_cases"]] == [
        "VLLMParamConformanceTest"
    ]


class TestImageMatrixExpansionSDXL:
    SDXL_SUITE_IDS = {
        "sdxl-n150",
        "sdxl-t3k",
        "sdxl-galaxy",
        "sdxl-n300",
        "sdxl-p150x8",
        "sdxl-p300x2",
        "sdxl-img2img-n150",
        "sdxl-img2img-t3k",
        "sdxl-img2img-galaxy",
        "sdxl-inpaint-n150",
        "sdxl-inpaint-t3k",
        "sdxl-inpaint-galaxy",
    }

    def test_sdxl_suite_ids_present(self):
        suites = load_suite_files_by_category("image")
        ids = {s["id"] for s in suites}
        missing = self.SDXL_SUITE_IDS - ids
        assert not missing, f"SDXL suites missing from v2 image.json: {missing}"

    def test_sdxl_full_lora_suites(self):
        """n150, t3k, galaxy should have 7 test cases including LoRA tests."""
        suites = load_suite_files_by_category("image")
        suite_map = {s["id"]: s for s in suites}

        for suite_id in ["sdxl-n150", "sdxl-t3k", "sdxl-galaxy"]:
            suite = suite_map[suite_id]
            assert len(suite["test_cases"]) == 7, f"{suite_id}: expected 7 test cases"
            templates = [tc["template"] for tc in suite["test_cases"]]
            assert "ImageGenerationEvalsTest" in templates
            assert "ImageGenerationLoraLoadTest" in templates
            assert "ImageGenerationLoraRollbackTest" in templates

    def test_sdxl_rollback_test_has_lora_target(self):
        """The rollback test raises without targets.lora, so it must be configured."""
        suites = load_suite_files_by_category("image")
        suite_map = {s["id"]: s for s in suites}

        for suite_id in ["sdxl-n150", "sdxl-t3k", "sdxl-galaxy"]:
            case = next(
                tc
                for tc in suite_map[suite_id]["test_cases"]
                if tc["template"] == "ImageGenerationLoraRollbackTest"
            )
            lora = case["targets"]["lora"]
            assert lora["lora_path"] == "artificialguybr/ColoringBookRedmond-V2"
            assert lora["lora_scale"] == 1

    def test_sdxl_galaxy_timing_differs(self):
        """Per-device LoadTest timing: galaxy 20/28/45, n150 12/16/23 (Forge
        path ~11-15s/img), t3k 10/14/23."""
        suites = load_suite_files_by_category("image")
        suite_map = {s["id"]: s for s in suites}

        galaxy = suite_map["sdxl-galaxy"]
        load_tests = [
            tc
            for tc in galaxy["test_cases"]
            if tc["template"] == "ImageGenerationLoadTest"
        ]
        times = [lt["targets"]["image_generation_time"] for lt in load_tests]
        assert times == [20, 28, 45]

        n150 = suite_map["sdxl-n150"]
        load_tests = [
            tc
            for tc in n150["test_cases"]
            if tc["template"] == "ImageGenerationLoadTest"
        ]
        times = [lt["targets"]["image_generation_time"] for lt in load_tests]
        assert times == [12, 16, 23]

        t3k = suite_map["sdxl-t3k"]
        load_tests = [
            tc
            for tc in t3k["test_cases"]
            if tc["template"] == "ImageGenerationLoadTest"
        ]
        times = [lt["targets"]["image_generation_time"] for lt in load_tests]
        assert times == [10, 14, 23]

    def test_sdxl_reduced_suites(self):
        """n300, p150x8, p300x2 should have 4 test cases (no LoRA)."""
        suites = load_suite_files_by_category("image")
        suite_map = {s["id"]: s for s in suites}

        for suite_id in ["sdxl-n300", "sdxl-p150x8", "sdxl-p300x2"]:
            suite = suite_map[suite_id]
            assert len(suite["test_cases"]) == 4, f"{suite_id}: expected 4 test cases"

    def test_sdxl_reduced_num_devices(self):
        suites = load_suite_files_by_category("image")
        suite_map = {s["id"]: s for s in suites}

        assert suite_map["sdxl-n300"]["num_of_devices"] == 1
        assert suite_map["sdxl-p150x8"]["num_of_devices"] == 4
        assert suite_map["sdxl-p300x2"]["num_of_devices"] == 2

    def test_sdxl_img2img_suites_present(self):
        suites = load_suite_files_by_category("image")
        suite_map = {s["id"]: s for s in suites}

        for suite_id in [
            "sdxl-img2img-n150",
            "sdxl-img2img-t3k",
            "sdxl-img2img-galaxy",
        ]:
            suite = suite_map[suite_id]
            templates = [tc["template"] for tc in suite["test_cases"]]
            assert templates == ["Img2ImgGenerationParamTest"]

    def test_sdxl_inpaint_suites_present(self):
        suites = load_suite_files_by_category("image")
        suite_map = {s["id"]: s for s in suites}

        for suite_id in [
            "sdxl-inpaint-n150",
            "sdxl-inpaint-t3k",
            "sdxl-inpaint-galaxy",
        ]:
            suite = suite_map[suite_id]
            templates = [tc["template"] for tc in suite["test_cases"]]
            assert templates == ["InpaintingGenerationParamTest"]


class TestVideoMatrixExpansion:
    """Regression coverage for video.json matrix expansion + per-device targets.

    VIDEO is served exclusively by v2 (routed via workflows/workflow_dispatch), so this
    suite is the only expansion/target guard for live video config — the v1
    server_tests video.json and its TestVideoMatrixExpansion were removed.
    """

    # Expected expanded per-device suite ids (one per model x device).
    EXPECTED_SUITE_IDS = {
        "wan-t3k",
        "wan-galaxy",
        "wan-p150x4",
        "wan-p150x8",
        "wan-p300x2",
        "wan-blackhole_galaxy",
        "wan-i2v-blackhole_galaxy",
        "wan-i2v-lightning-blackhole_galaxy",
        "wan-i2v-lora-blackhole_galaxy",
        "wan-i2v-distill-blackhole_galaxy",
        "wan-i2v-anisora-blackhole_galaxy",
        "wan-quad_galaxy",
        "wan-i2v-quad_galaxy",
        "wan-i2v-lightning-quad_galaxy",
        "wan-i2v-lora-quad_galaxy",
        "wan-i2v-distill-quad_galaxy",
        "wan-i2v-anisora-quad_galaxy",
        "mochi-t3k",
        "mochi-galaxy",
        "mochi-p150x4",
        "mochi-p150x8",
        "mochi-p300x2",
        "mochi-blackhole_galaxy",
        "ltx-distilled-blackhole_galaxy",
        "minimax-h3-fl2va-blackhole_galaxy",
        "minimax-h3-ref2va-blackhole_galaxy",
        "minimax-h3-fl2va-lightx2v-blackhole_galaxy",
        "minimax-h3-ref2va-lightx2v-blackhole_galaxy",
        "minimax-h3-fl2va-hyperflow-blackhole_galaxy",
        "minimax-h3-ref2va-hyperflow-blackhole_galaxy",
        "minimax-h3-t2va-fasth3-blackhole_galaxy",
        "minimax-h3-ref2va-fasth3-omni-blackhole_galaxy",
        "minimax-h3-fl2va-quad_galaxy",
        "minimax-h3-ref2va-quad_galaxy",
        "minimax-h3-fl2va-lightx2v-quad_galaxy",
        "minimax-h3-ref2va-lightx2v-quad_galaxy",
    }
    # The video models with sound run the generation API's video spec tests.
    SOUND_VIDEO_SUITE_IDS = (
        "ltx-distilled-blackhole_galaxy",
        "minimax-h3-fl2va-blackhole_galaxy",
        "minimax-h3-ref2va-blackhole_galaxy",
        "minimax-h3-fl2va-lightx2v-blackhole_galaxy",
        "minimax-h3-ref2va-lightx2v-blackhole_galaxy",
        "minimax-h3-fl2va-hyperflow-blackhole_galaxy",
        "minimax-h3-ref2va-hyperflow-blackhole_galaxy",
        "minimax-h3-t2va-fasth3-blackhole_galaxy",
        "minimax-h3-ref2va-fasth3-omni-blackhole_galaxy",
        "minimax-h3-fl2va-quad_galaxy",
        "minimax-h3-ref2va-quad_galaxy",
        "minimax-h3-fl2va-lightx2v-quad_galaxy",
        "minimax-h3-ref2va-lightx2v-quad_galaxy",
    )

    # Expected VideoGenerationLoadTest targets per expanded suite: the base
    # template targets merged with per-device model_targets overrides. p150x4
    # has no override, so it keeps the bare base target (no poll_timeout).
    WAN_LOAD_TARGETS = {
        "wan-t3k": {"video_generation_target_time": 1200, "poll_timeout": 1500},
        "wan-galaxy": {"video_generation_target_time": 250, "poll_timeout": 550},
        "wan-p150x4": {"video_generation_target_time": 370},
        "wan-p150x8": {"video_generation_target_time": 600, "poll_timeout": 900},
        "wan-p300x2": {"video_generation_target_time": 500, "poll_timeout": 800},
        "wan-blackhole_galaxy": {
            "video_generation_target_time": 250,
            "poll_timeout": 550,
        },
    }
    # The I2V variants run one load test each, on the video API's I2V route.
    WAN_I2V_VARIANT_LOAD_TARGETS = {
        "wan-i2v-lightning-blackhole_galaxy": {
            "video_generation_target_time": 40,
            "poll_timeout": 600,
        },
        "wan-i2v-lora-blackhole_galaxy": {
            "video_generation_target_time": 60,
            "poll_timeout": 600,
        },
        "wan-i2v-distill-blackhole_galaxy": {
            "video_generation_target_time": 60,
            "poll_timeout": 600,
        },
        "wan-i2v-anisora-blackhole_galaxy": {
            "video_generation_target_time": 90,
            "poll_timeout": 600,
        },
    }
    MOCHI_LOAD_TARGETS = {
        "mochi-p150x4": {
            "video_generation_target_time": 480,
            "num_inference_steps": 50,
        },
        "mochi-p300x2": {
            "video_generation_target_time": 900,
            "num_inference_steps": 50,
            "poll_timeout": 1100,
        },
        "mochi-t3k": {
            "video_generation_target_time": 600,
            "num_inference_steps": 50,
            "poll_timeout": 900,
        },
        "mochi-galaxy": {
            "video_generation_target_time": 650,
            "num_inference_steps": 50,
            "poll_timeout": 800,
        },
        "mochi-p150x8": {
            "video_generation_target_time": 900,
            "num_inference_steps": 50,
            "poll_timeout": 1000,
        },
        "mochi-blackhole_galaxy": {
            "video_generation_target_time": 750,
            "num_inference_steps": 50,
            "poll_timeout": 1000,
        },
    }
    # Expected VideoGenerationI2VTest targets per expanded suite. Wan2.2 I2V's
    # spec tests run on BH Galaxy only for now.
    WAN_I2V_TARGETS = {
        "wan-i2v-blackhole_galaxy": {
            "poll_timeout": 1200,
            "poll_interval": 5,
        },
    }

    @staticmethod
    def _suite_map():
        suites = load_suite_files_by_category("video")
        return {s["id"]: s for s in suites}

    def _case_targets(self, suite_id, template):
        cases = [
            tc
            for tc in self._suite_map()[suite_id]["test_cases"]
            if tc["template"] == template
        ]
        assert len(cases) == 1, f"{suite_id}: expected exactly one {template}"
        return cases[0]["targets"]

    def test_video_suite_ids_match(self):
        assert set(self._suite_map()) == self.EXPECTED_SUITE_IDS

    def test_t2v_suites_have_load_and_param_cases(self):
        suite_map = self._suite_map()
        for suite_id in ["wan-t3k", "wan-p150x4", "mochi-t3k", "mochi-p300x2"]:
            templates = [tc["template"] for tc in suite_map[suite_id]["test_cases"]]
            assert templates == [
                "VideoGenerationLoadTest",
                "VideoGenerationParamTest",
            ], f"{suite_id}: unexpected templates {templates}"

    def test_i2v_suites_include_i2v_param_test(self):
        # The I2V param sweep is a live test case; guard that every I2V suite
        # still carries the create contract, the lifecycle and the param sweep
        # after expansion.
        suite_map = self._suite_map()
        for suite_id in self.WAN_I2V_TARGETS:
            templates = [tc["template"] for tc in suite_map[suite_id]["test_cases"]]
            assert templates == [
                "WanI2VCreateContractTest",
                "VideoGenerationI2VTest",
                "VideoGenerationI2VParamTest",
            ], f"{suite_id}: unexpected templates {templates}"

    def test_sound_video_suites_run_the_generation_api_tests(self):
        suite_map = self._suite_map()
        for suite_id in self.SOUND_VIDEO_SUITE_IDS:
            templates = [tc["template"] for tc in suite_map[suite_id]["test_cases"]]
            assert templates == [
                "VideoGenerationAPIContractTest",
                "VideoGenerationAPITest",
                "VideoGenerationAPIParamTest",
            ], f"{suite_id}: unexpected templates {templates}"
            # A shape the boot warmup did not cover compiles in its first job.
            for template in templates[1:]:
                assert self._case_targets(suite_id, template) == {
                    "poll_timeout": 1800,
                    "poll_interval": 1,
                }

    def test_all_video_suites_single_device(self):
        for suite in self._suite_map().values():
            assert suite["num_of_devices"] == 1

    def test_wan_load_targets_merge_per_device(self):
        for suite_id, expected in self.WAN_LOAD_TARGETS.items():
            assert (
                self._case_targets(suite_id, "VideoGenerationLoadTest") == expected
            ), suite_id

    def test_wan_i2v_variants_run_only_the_load_test(self):
        suite_map = self._suite_map()
        for suite_id, expected in self.WAN_I2V_VARIANT_LOAD_TARGETS.items():
            templates = [tc["template"] for tc in suite_map[suite_id]["test_cases"]]
            assert templates == ["VideoGenerationLoadTest"], suite_id
            assert (
                self._case_targets(suite_id, "VideoGenerationLoadTest") == expected
            ), suite_id

    def test_mochi_load_targets_merge_per_device(self):
        for suite_id, expected in self.MOCHI_LOAD_TARGETS.items():
            assert (
                self._case_targets(suite_id, "VideoGenerationLoadTest") == expected
            ), suite_id

    def test_wan_i2v_targets_merge_per_device(self):
        for suite_id, expected in self.WAN_I2V_TARGETS.items():
            assert self._case_targets(suite_id, "VideoGenerationI2VTest") == expected, (
                suite_id
            )
