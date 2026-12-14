#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""tencent/Hy4 resolves where tencent/Hy4-preview does: the Blackhole Galaxy entry of the
dev catalog, its evals, its AgentX replay and its tool-call suite."""

from pathlib import Path

from reference_config.agentic_traces.agentic_traces_config import (
    AGENTIC_TRACES_CONFIGS,
)
from reference_config.evals import eval_config as ec
from test_module.test_categorization_system.test_filter import (
    TestFilter as SuiteTestFilter,  # aliased so pytest does not collect it
)
from workflows.model_spec import load_templates_from_yaml, resolve_model_spec
from workflows.workflow_types import DeviceTypes

DEV_LLM_SPECS_PATH = (
    Path(__file__).resolve().parent.parent / "workflows/model_specs/dev/llm.yaml"
)


def _all_specs():
    return [
        spec
        for template in load_templates_from_yaml(DEV_LLM_SPECS_PATH)
        for spec in template.expand_to_specs()
    ]


def _galaxy_spec():
    return resolve_model_spec(
        _all_specs(), model="tencent/Hy4", device="blackhole_galaxy"
    )


def test_the_galaxy_entry_resolves_by_repository_and_by_name():
    spec = _galaxy_spec()
    assert spec.hf_model_repo == "tencent/Hy4"
    assert spec.model_name == "Hy4"
    assert spec.impl.impl_id == "hy4"
    assert spec.model_id == "id_hy4_Hy4_blackhole_galaxy"
    assert spec.device_type == DeviceTypes.BLACKHOLE_GALAXY
    by_name = resolve_model_spec(_all_specs(), model="Hy4", device="blackhole_galaxy")
    assert by_name.model_id == spec.model_id


def test_the_preview_still_resolves_to_its_own_entry():
    preview = resolve_model_spec(
        _all_specs(), model="tencent/Hy4-preview", device="blackhole_galaxy"
    )
    assert preview.impl.impl_id == "hy4_preview"
    assert preview.model_id == "id_hy4-preview_Hy4-preview_blackhole_galaxy"


def test_the_galaxy_entry_keeps_the_previews_start_and_stop_rules():
    device_spec = _galaxy_spec().device_model_spec
    assert device_spec.hold_stop_until_ready is True
    assert device_spec.docker_stop_timeout == 11760
    assert str(device_spec.env_vars["HY4_PREPARE_ON_IMPORT"]) == "1"


def test_a_gpu_entry_exists_for_the_reference_runs():
    gpu = resolve_model_spec(_all_specs(), model="tencent/Hy4", device="gpu")
    assert gpu.hf_model_repo == "tencent/Hy4"


def test_the_five_evals_and_only_the_published_reference():
    config = ec.ALL_EVAL_CONFIGS["tencent/Hy4"]
    tasks = {t.task_name: t for t in config.tasks}
    assert list(tasks) == [
        "r1_gpqa_diamond",
        "longbench2_generate",
        "terminal_bench_2_1",
        "tau3_bench_banking",
        "deepswe",
    ]
    published = {name: t.score.published_score for name, t in tasks.items()}
    assert published == {
        "r1_gpqa_diamond": None,
        "longbench2_generate": None,
        "terminal_bench_2_1": None,
        "tau3_bench_banking": None,
        "deepswe": 74.9,
    }
    # No GPU run of tencent/Hy4 yet: no reference of any kind is borrowed from the preview.
    for task in tasks.values():
        assert task.score.gpu_reference_score is None
        assert not task.score.mode_reference_scores
    tau3 = tasks["tau3_bench_banking"].agentic_eval_config
    assert tau3.environment_env["TAU2_USER_MODEL"] == "openai/tencent/Hy4"
    assert tau3.verifier_env["TAU2_NL_ASSERTIONS_MODEL"] == "openai/tencent/Hy4"
    longbench = tasks["longbench2_generate"]
    assert longbench.custom_dataset_kwargs["pretrained"] == "tencent/Hy4"


def test_the_agentx_replay_is_configured_for_the_entry():
    spec = _galaxy_spec()
    config = AGENTIC_TRACES_CONFIGS[spec.model_id]
    (run,) = config.runs
    assert run.concurrency is not None


def test_the_tool_call_suite_is_selected_and_non_blocking():
    (suite,) = (
        SuiteTestFilter()
        .filter_by_model("tencent/Hy4")
        .filter_by_device("blackhole_galaxy")
        .get_tests()
    )
    tool_calls = [
        c["test_config"]
        for c in suite["test_cases"]
        if "tool_choice" in c.get("test_config", {})
    ]
    assert sorted(c["tool_choice"] for c in tool_calls) == ["auto", "required"]
    # No GPU reference pass rate for tencent/Hy4 yet: both runs are reported, never blocking.
    assert all(c["non_blocking"] is True for c in tool_calls)
