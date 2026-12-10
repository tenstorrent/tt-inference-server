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


def test_release_variant_runs_full_sets_under_shield_ci_mode():
    """tt-shield's Release runs --ci-mode (ci-nightly); the or1m release variant still runs GPQA-198 and all tau3."""
    from types import SimpleNamespace

    from llm_module.drivers.agentic import resolve_n_tasks, resolve_task_names
    from reference_config.evals.eval_config import _eval_config_map, resolve_eval_config
    from workflows.workflow_types import EvalLimitMode

    nightly = SimpleNamespace(limit_samples_mode="ci-nightly")
    cfg = resolve_eval_config("Qwen/Qwen4-35B-A3B", _or1m_spec())
    tasks = {t.task_name: t for t in cfg.tasks}
    assert set(tasks) == {"r1_gpqa_diamond", "tau3_bench_banking", "longbench2_generate"}
    for t in tasks.values():
        assert EvalLimitMode.CI_NIGHTLY not in t.limit_samples_map
        assert t.limit_samples_map.get(EvalLimitMode.SMOKE_TEST)  # smoke-test keeps its cap
    tau3 = tasks["tau3_bench_banking"]
    assert resolve_task_names(tau3, nightly) == ["sierra-research/tau3-bench__tau3-banking_knowledge-*"]
    assert resolve_n_tasks(tau3, nightly) == tau3.agentic_eval_config.n_tasks
    # the shared Qwen4 entry (other profiles' nightly) keeps its 4-task subset
    shared = next(t for t in _eval_config_map["Qwen/Qwen4-35B-A3B"].tasks if t.task_name == "tau3_bench_banking")
    assert len(resolve_task_names(shared, nightly)) == 4
