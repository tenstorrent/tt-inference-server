#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""tencent/Hy4 resolves where tencent/Hy4-preview does: the Blackhole Galaxy entry of the
dev catalog, its evals, its AgentX replay and its tool-call suite."""

import json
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


def test_the_galaxy_entry_is_the_dfly2_launch():
    """The values of the 2026-12-14 launch (serve_hy4_vllm.sh, FORM=dfly2, hy4.env)."""
    spec = _galaxy_spec()
    device_spec = spec.device_model_spec
    env = {k: str(v) for k, v in device_spec.env_vars.items()}
    assert env["TT_MODEL_CLASS_OVERRIDES"] == (
        "TTHYV4VLForConditionalGeneration="
        "models.experimental.hy4_preview.fused.serve.generator_vllm_board:HYV4BoardEngine"
    )
    assert env["HY4_FAMILY"] == "hy4"
    model_args = json.loads(env["HY4_VLLM_MODEL_ARGS"])
    assert model_args["dfly2"] == "bf16" and model_args["block_max"] == 7
    assert model_args["shared_layers"] == list(range(1, 46))
    assert "draft_steps" not in model_args
    serve = json.loads(env["HY4_VLLM_SERVE"])
    assert serve["dfly2"] is True and serve["accept"] == "hy4_s4"
    # Hy4 has no MTP layer: none of the preview's MTP-form settings is carried.
    for name in (
        "HY4_MTP_SHARED_STREAMS",
        "HY4_MTP_TABLE_DIR",
        "HY4_MTP_STREAMS",
        "HY4_PROMPT_ENTRIES",
        "HY4_DRAFT_HEAD_BFP8",
        "HY4_MLP2_PRE",
        "HY4_MLP2_ROOT_PRE",
        "HY4_SITE_SPLIT",
        "HY4_RING_EXTRA",
    ):
        assert name not in env, name
    metadata = spec.metadata
    # Every directory is written by the start: the expert files and the drafter's conversion by its
    # prepare step (prepare_on_start), the caches by the engine. Nothing is made ahead.
    assert metadata["tt_cache_dir_envs"] == {
        "HY4_MOE_STREAMS": "weights/moe",
        "HY4_SHARED_STREAMS": "weights/moe_shared",
        "HY4_DFLY2_WEIGHTS": "weights/dfly2",
        "TT_METAL_CACHE": "kernel-cache",
        "PREFILL_TTNN_CACHE": "prefill-cache",
    }
    assert not metadata.get("tt_cache_path_envs")
    assert device_spec.override_tt_config["trace_region_size"] == 150994944
    assert device_spec.max_tokens_all_users_override == 337 * 8192
    assert device_spec.max_context == 1048576


def test_the_switches_are_hy4_env():
    """The 20 switches of tt-metal fused/serve/agentx/hy4.env (hy4/dev eac46f5416d)."""
    hy4_env = {
        "HY4_PREFILL_SHORT": "1024",
        "HY4_SHORT_SCRATCH": "shared",
        "HY4_SHORT_WORK_MB": "350",
        "HY4_PF_FUSE": "ihc,coef",
        "HY4_SHARED_TRIMS": "out,skip,xg,unit",
        "HY4_LINK2": "4",
        "HY4_MLP_LINK2": "2",
        "HY4_ATTN_LIVE": "1",
        "HY4_TOPK_HUB2": "2",
        "HY4_SM_CONVERTERS": "2",
        "HY4_SM_K_RELAY": "1",
        "HY4_SEL_ONE": "1",
        "HY4_P1_QA2": "1",
        "HY4_MLP_RELAY_PAUSE": "1",
        "HY4_P1_XA1": "1",
        "HY4_MLP2_XSTREAM": "1",
        "HY4_SITE_OS": "np",
        "HY4_SITE_PAD_P1": "3072",
        "HY4_SITE_PAD_MLP": "2960",
        "HY4_SITE_PAD_P2": "23616",
    }
    env = {k: str(v) for k, v in _galaxy_spec().device_model_spec.env_vars.items()}
    assert {k: env.get(k) for k in hy4_env} == hy4_env
    site_pads = {k for k in env if k.startswith("HY4_SITE_PAD_")}
    assert site_pads == {"HY4_SITE_PAD_P1", "HY4_SITE_PAD_MLP", "HY4_SITE_PAD_P2"}


def test_a_gpu_entry_exists_for_the_reference_runs():
    gpu = resolve_model_spec(_all_specs(), model="tencent/Hy4", device="gpu")
    assert gpu.hf_model_repo == "tencent/Hy4"


def test_chartqapro_runs_on_the_gpu_entry_only():
    # The eval runner skips an image task on a spec that does not serve images.
    gpu = resolve_model_spec(_all_specs(), model="tencent/Hy4", device="gpu")
    galaxy = resolve_model_spec(
        _all_specs(), model="tencent/Hy4", device="blackhole_galaxy"
    )
    assert "image" in gpu.supported_modalities
    assert "image" not in galaxy.supported_modalities


def test_the_five_evals_and_only_the_published_reference():
    config = ec.ALL_EVAL_CONFIGS["tencent/Hy4"]
    tasks = {t.task_name: t for t in config.tasks}
    assert list(tasks) == [
        "r1_gpqa_diamond",
        "longbench2_generate",
        "chartqapro",
        "terminal_bench_2_1",
        "tau3_bench_banking",
        "deepswe",
    ]
    published = {name: t.score.published_score for name, t in tasks.items()}
    assert published == {
        "r1_gpqa_diamond": None,
        "longbench2_generate": None,
        "chartqapro": None,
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
    # The simulated customer runs with no_think, passed to it by the overlay.
    user_args = json.loads(tau3.environment_env["TAU2_USER_LLM_ARGS_JSON"])
    assert user_args["extra_body"]["chat_template_kwargs"] == {
        "reasoning_effort": "no_think"
    }
    assert tau3.extra_docker_compose == [ec.TAU3_USER_LLM_ARGS_COMPOSE]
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
