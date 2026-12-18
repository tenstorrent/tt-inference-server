# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""Qwen4-35B-A3B or1m release: CI entry, perf targets, AgentX entry, eval tasks."""

import json
from types import SimpleNamespace

from llm_module.drivers.agentic import resolve_n_tasks, resolve_task_names
from reference_config.agentic_traces.agentic_traces_config import (
    AGENTIC_TRACES_CONFIGS,
)
from reference_config.benchmarking.benchmark_config import build_benchmark_config
from reference_config.evals.eval_config import ALL_EVAL_CONFIGS, resolve_eval_config
from workflows.model_spec import load_templates_from_yaml
from workflows.utils import get_repo_root_path
from workflows.workflow_types import EvalLimitMode

REPO = "Qwen/Qwen4-35B-A3B"
OR1M_ID = "id_qwen4-35b-a3b-qb2-or1m_Qwen4-35B-A3B_p300x2"


def _or1m_spec():
    templates = load_templates_from_yaml(
        get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
    )
    specs = [s for t in templates for s in t.expand_to_specs()]
    return next(s for s in specs if s.model_id == OR1M_ID)


def test_the_or1m_profile_lists_the_video_it_serves():
    """The or1m row serves video (QWEN4_VIDEO=1, one video per prompt), so it lists the video modality: tasks that
    check a profile's modalities (the lmms-eval path) otherwise skip the video evals."""
    spec = _or1m_spec()
    assert spec.device_model_spec.env_vars.get("QWEN4_VIDEO") == "1"
    assert "video" in spec.supported_modalities


def test_ci_config_releases_or1m_from_the_agentic_models_image():
    cfg = json.loads(
        (
            get_repo_root_path() / ".github" / "workflows" / "models-ci-config.json"
        ).read_text()
    )
    entry = cfg["models"][REPO]
    assert entry["impl"] == "qwen4-35b-a3b-qb2-or1m"
    assert entry["image_source"] == "agentic-models"
    assert set(entry["ci"]) == {"release"}
    assert entry["ci"]["release"]["devices"] == ["P300X2"]


def test_perf_targets_are_the_six_release_points():
    targets = build_benchmark_config(_or1m_spec()).tasks[0]
    points = {
        (p.isl, p.osl, p.max_concurrency)
        for params in targets.param_map.values()
        for p in params
    }
    assert points == {
        (4096, 1024, 1),
        (4096, 1024, 2),
        (4096, 1024, 4),
        (32768, 1024, 1),
        (129920, 1024, 1),
        (1047424, 1024, 1),
    }
    assert max(isl + osl for isl, osl, _ in points) <= 1048576


def test_agentx_runs_c4_and_c2():
    cfg = AGENTIC_TRACES_CONFIGS[OR1M_ID]
    assert [r.concurrency for r in cfg.runs] == [4, 2]
    assert {r.public_dataset for r in cfg.runs} == {
        "semianalysis_cc_traces_weka_062126"
    }
    assert {p["concurrency"] for r in cfg.runs for p in r.expected_sweep} == {2, 4}


def test_agentx_errors_zero_and_cache_hit_floor():
    """Errors = 0 (failed_request_threshold 0.0) and measured prefix-cache hit >= 90 % at c2 and c4 are tti fields."""
    from llm_module.agentic_traces.sweep_export import grade_sweep_point

    cfg = AGENTIC_TRACES_CONFIGS[OR1M_ID]
    assert {r.failed_request_threshold for r in cfg.runs} == {0.0}
    for run in cfg.runs:
        assert {
            p["concurrency"]: p["kvCacheHitRatePct"] for p in run.expected_sweep
        } == {2: 90.0, 4: 90.0}
    c4 = next(p for p in cfg.runs[0].expected_sweep if p["concurrency"] == 4)
    ok = {
        "concurrency": 4,
        "ttftMeanMs": 3000.0,
        "tpotMeanMs": 14.0,
        "kvCacheHitRatePct": 92.9,
    }
    assert grade_sweep_point(ok, c4).passed is True
    assert grade_sweep_point({**ok, "kvCacheHitRatePct": 89.9}, c4).passed is False


def test_release_evals_run_full_sets_under_ci_mode():
    """tt-shield's Release runs --ci-mode: GPQA-198, all 97 tau3 tasks, all of MMMU and the script evals
    (Video-MME, VGI, tool-call gate) still run; MMMU-Pro keeps its 120-question CI subset on purpose."""
    nightly = SimpleNamespace(limit_samples_mode="ci-nightly")
    tasks = {
        t.task_name: t
        for t in resolve_eval_config(REPO, _or1m_spec(), ALL_EVAL_CONFIGS).tasks
    }
    assert set(tasks) == {
        "r1_gpqa_diamond",
        "tau3_bench_banking",
        "longbench2_generate",
        "mmmu_val_extract",
        "mmmu_pro_standard_cot_shuffled",
        "videomme_short_card",
        "vgi_public",
        "qwen4_toolcall",
    }
    for name, t in tasks.items():
        if name == "qwen4_toolcall":  # the harness gate has no sample cap
            assert not t.limit_samples_map
            continue
        assert t.limit_samples_map.get(
            EvalLimitMode.SMOKE_TEST
        )  # smoke-test keeps its cap
        if name != "mmmu_pro_standard_cot_shuffled":
            assert EvalLimitMode.CI_NIGHTLY not in t.limit_samples_map
    assert (
        tasks["mmmu_pro_standard_cot_shuffled"].limit_samples_map[
            EvalLimitMode.CI_NIGHTLY
        ]
        == 120
    )
    tau3 = tasks["tau3_bench_banking"]
    assert resolve_task_names(tau3, nightly) == [
        "sierra-research/tau3-bench__tau3-banking_knowledge-*"
    ]
    assert resolve_n_tasks(tau3, nightly) == 97
    gpqa = tasks["r1_gpqa_diamond"]
    assert gpqa.max_concurrent == 4 and gpqa.model_kwargs["timeout"] == 4 * 60 * 60
    lb2 = tasks["longbench2_generate"]
    assert (
        lb2.custom_dataset_kwargs["maximum_isl"] + lb2.gen_kwargs["max_gen_toks"]
        < 1048576
    )
