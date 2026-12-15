# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""Qwen4-35B-A3B or1m release row: benchmark grid with N/A cells, AgentX entry."""

from llm_module.benchmark_configs import get_llm_configs
from reference_config.agentic_traces.agentic_traces_config import (
    AGENTIC_TRACES_CONFIGS,
)
from reference_config.benchmarking.benchmark_config import benchmark_grid_cells
from report_module.renderers import get_renderer
from test_module.llm_tests.llm_benchmark_tests import benchmark_grid_block
from workflows.model_spec import load_templates_from_yaml
from workflows.utils import get_repo_root_path

OR1M_ID = "id_qwen4-35b-a3b-qb2-or1m_Qwen4-35B-A3B_p300x2"
# The whole release set: tt-shield's Release job runs all of it; CI parts are slices (--eval-tasks / --eval-shard).
RELEASE_TASKS = (
    "r1_gpqa_diamond", "tau3_bench_banking", "longbench2_generate", "mmmu_val_extract", "mmmu_pro_standard_cot_shuffled",
    "videomme_short_card", "vgi_public", "qwen4_toolcall", "qwen4_preempt",
)


def _or1m_spec():
    templates = load_templates_from_yaml(
        get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
    )
    specs = [s for t in templates for s in t.expand_to_specs()]
    return next(s for s in specs if s.model_id == OR1M_ID)


def test_or1m_grid_has_15_runnable_cells_and_3_na():
    cells = benchmark_grid_cells(_or1m_spec())
    assert len(cells) == 18
    na = {(c["isl"], c["concurrency"]) for c in cells if not c["fits"]}
    assert na == {(523136, 4), (1047424, 2), (1047424, 4)}
    assert all(c["reason"] for c in cells if not c["fits"])
    assert all(c["osl"] == 1024 for c in cells)
    assert max(c["isl"] + c["osl"] for c in cells if c["fits"]) <= 1048576


def test_or1m_sweep_runs_only_fitting_grid_cells():
    spec = _or1m_spec()
    run = {
        (cfg.isl, cfg.osl, cfg.max_concurrency)
        for cfg in get_llm_configs(spec, spec.device_type)
    }
    fits = {
        (c["isl"], c["osl"], c["concurrency"])
        for c in benchmark_grid_cells(spec)
        if c["fits"]
    }
    assert fits <= run
    assert (1047424, 1024, 4) not in run


def test_or1m_grid_block_renders_na_rows():
    block = benchmark_grid_block(_or1m_spec())
    assert block is not None and block.kind == "benchmark_grid"
    statuses = [r["status"] for r in block.data["records"]]
    assert statuses.count("N/A") == 3 and statuses.count("run") == 15
    text = get_renderer(block.kind)(block, {})
    assert "N/A" in text and "1047424" in text


def test_or1m_agentx_runs_c4_and_c2():
    cfg = AGENTIC_TRACES_CONFIGS[OR1M_ID]
    assert [r.concurrency for r in cfg.runs] == [4, 2]
    assert {r.public_dataset for r in cfg.runs} == {"semianalysis_cc_traces_weka_062126"}


def test_or1m_agentx_release_rules_are_tti_fields():
    """RC2.2: errors = 0 (aiperf cancels above failed_request_threshold 0.0) and measured prefix-cache hit >= 90 %
    at c2 and c4 (RC2.1: 94.9 / 92.9), graded by tti; agentic-models no longer has its own AgentX gate."""
    from llm_module.agentic_traces.sweep_export import grade_sweep_point

    cfg = AGENTIC_TRACES_CONFIGS[OR1M_ID]
    assert {r.failed_request_threshold for r in cfg.runs} == {0.0}
    for run in cfg.runs:
        assert {p["concurrency"]: p["kvCacheHitRatePct"] for p in run.expected_sweep} == {2: 90.0, 4: 90.0}
    c4 = next(p for p in cfg.runs[0].expected_sweep if p["concurrency"] == 4)
    ok = {"concurrency": 4, "ttftMeanMs": 3000.0, "tpotMeanMs": 14.0, "kvCacheHitRatePct": 92.9}
    assert grade_sweep_point(ok, c4).passed is True
    assert grade_sweep_point({**ok, "kvCacheHitRatePct": 89.9}, c4).passed is False


def test_release_variant_runs_full_sets_under_shield_ci_mode():
    """tt-shield's Release runs --ci-mode (ci-nightly); the or1m release variant still runs GPQA-198 and all tau3."""
    from types import SimpleNamespace

    from llm_module.drivers.agentic import resolve_n_tasks, resolve_task_names
    from reference_config.evals.eval_config import _eval_config_map, resolve_eval_config
    from workflows.workflow_types import EvalLimitMode

    nightly = SimpleNamespace(limit_samples_mode="ci-nightly")
    cfg = resolve_eval_config("Qwen/Qwen4-35B-A3B", _or1m_spec())
    tasks = {t.task_name: t for t in cfg.tasks}
    assert set(tasks) == set(RELEASE_TASKS)
    for name, t in tasks.items():
        if name == "mmmu_pro_standard_cot_shuffled":  # its CI subset (120) is the release's sanity set
            assert t.limit_samples_map[EvalLimitMode.CI_NIGHTLY] == 120
            continue
        assert EvalLimitMode.CI_NIGHTLY not in t.limit_samples_map
        if name != "qwen4_toolcall":  # the harness has no subset knob
            assert t.limit_samples_map.get(EvalLimitMode.SMOKE_TEST)  # smoke-test keeps its cap
    assert cfg.tasks[-1].task_name == "qwen4_preempt"  # it can kill a broken engine: always last
    pre = tasks["qwen4_preempt"].agentic_eval_config
    assert {"engine_dead", "no_preemption", "http_5xx"} <= set(pre.zero_counters)
    tau3 = tasks["tau3_bench_banking"]
    assert resolve_task_names(tau3, nightly) == ["sierra-research/tau3-bench__tau3-banking_knowledge-*"]
    assert resolve_n_tasks(tau3, nightly) == tau3.agentic_eval_config.n_tasks
    # the shared Qwen4 entry (other profiles' nightly) keeps its 4-task subset
    shared = next(t for t in _eval_config_map["Qwen/Qwen4-35B-A3B"].tasks if t.task_name == "tau3_bench_banking")
    assert len(resolve_task_names(shared, nightly)) == 4


def test_release_row_runs_the_whole_set_in_shield():
    """The models-ci-config row passes no --eval-tasks: Shield's Release job runs every release task."""
    import json

    cfg = json.loads((get_repo_root_path() / ".github" / "workflows" / "models-ci-config.json").read_text())
    args = cfg["models"]["Qwen/Qwen4-35B-A3B"]["ci"]["release"]["device-args"]["P300X2"]["additional-args"]
    assert "--eval-tasks" not in args and "--agentic-traces" in args


def test_release_script_evals_and_bars():
    from llm_module.parsers.script_eval import count_bar
    from reference_config.evals.eval_config import ScriptEvalConfig, resolve_eval_config

    tasks = {t.task_name: t for t in resolve_eval_config("Qwen/Qwen4-35B-A3B", _or1m_spec()).tasks}
    vmme, vgi, tc = tasks["videomme_short_card"], tasks["vgi_public"], tasks["qwen4_toolcall"]
    for t in (vmme, vgi, tc):
        assert isinstance(t.agentic_eval_config, ScriptEvalConfig)
        assert (get_repo_root_path() / t.agentic_eval_config.entry).is_file()
    assert count_bar(234, vmme.score.gpu_reference_score, vmme.score.tolerance) == 190
    assert count_bar(439, vgi.score.gpu_reference_score, vgi.score.tolerance) == 171
    assert not vmme.agentic_eval_config.report_only and vgi.agentic_eval_config.report_only
    assert not tc.agentic_eval_config.not_run_ok and not vmme.agentic_eval_config.not_run_ok


def test_or1m_rc22_row_levers_and_cache_budget():
    """RC2.2 row: SDPA vision tower, x3 video pixels, GDN rpb 4 (its GDN layers are built once by ensure_caches under
    QWEN4_BUILD_CACHES, so the first-boot budget covers ~115 GB + ~30 GB)."""
    spec = _or1m_spec()
    env = spec.env_vars
    assert env["QWEN4_VENC_ATT_SDPA"] == "1"
    assert env["QMK_RPB_GDN"] == "4" and env["QMK_MV_OUT_ALIGN"] == "1"
    assert env["QWEN4_BUILD_CACHES"] == "1" and env["QWEN4_CACHE_IN_TT_CACHE_PATH"] == "1"
    assert spec.device_model_spec.tensor_cache_timeout >= 14400
    assert '"videos_kwargs": {"max_pixels": 25165824}' in spec.device_model_spec.vllm_args["mm-processor-kwargs"]
