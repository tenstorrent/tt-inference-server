# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""Qwen4-35B-A3B or1m release: CI entry, perf targets, AgentX entry, eval tasks."""

import json
from types import SimpleNamespace

import pytest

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
SPEC_ID = "id_qwen4-35b-a3b-qb2-or1m-spec_Qwen4-35B-A3B_p300x2"
OFF_ID = "id_qwen4-35b-a3b-qb2-or1m-spec-off_Qwen4-35B-A3B_p300x2"
ROW_IDS = (OR1M_ID, SPEC_ID, OFF_ID)


def _row(model_id=OR1M_ID):
    templates = load_templates_from_yaml(
        get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
    )
    specs = [s for t in templates for s in t.expand_to_specs()]
    return next(s for s in specs if s.model_id == model_id)


def _or1m_spec():
    return _row(OR1M_ID)


def test_ci_config_releases_the_spec_row_from_the_agentic_models_image():
    cfg = json.loads(
        (
            get_repo_root_path() / ".github" / "workflows" / "models-ci-config.json"
        ).read_text()
    )
    entry = cfg["models"][REPO]
    assert entry["impl"] == "qwen4-35b-a3b-qb2-or1m-spec"
    assert entry["image_source"] == "agentic-models"
    assert set(entry["ci"]) == {"release"}
    assert entry["ci"]["release"]["devices"] == ["P300X2"]


@pytest.mark.parametrize("model_id", ROW_IDS)
def test_perf_targets_are_the_six_release_points(model_id):
    targets = build_benchmark_config(_row(model_id)).tasks[0]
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


@pytest.mark.parametrize("model_id", ROW_IDS)
def test_agentx_runs_c4_and_c2(model_id):
    cfg = AGENTIC_TRACES_CONFIGS[model_id]
    assert [r.concurrency for r in cfg.runs] == [4, 2]
    assert {r.public_dataset for r in cfg.runs} == {
        "semianalysis_cc_traces_weka_062126"
    }
    assert {p["concurrency"] for r in cfg.runs for p in r.expected_sweep} == {2, 4}


@pytest.mark.parametrize("model_id", ROW_IDS)
def test_agentx_errors_zero_and_cache_hit_floor(model_id):
    """Errors = 0 (failed_request_threshold 0.0) and measured prefix-cache hit >= 90 % at c2 and c4 are tti fields."""
    from llm_module.agentic_traces.sweep_export import grade_sweep_point

    cfg = AGENTIC_TRACES_CONFIGS[model_id]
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


@pytest.mark.parametrize("model_id", ROW_IDS)
def test_release_evals_run_full_sets_under_ci_mode(model_id):
    """tt-shield's Release runs --ci-mode: GPQA-198, all 97 tau3 tasks, all of MMMU and the script evals
    (Video-MME, VGI, tool-call gate) still run; MMMU-Pro keeps its 120-question CI subset on purpose."""
    nightly = SimpleNamespace(limit_samples_mode="ci-nightly")
    tasks = {
        t.task_name: t
        for t in resolve_eval_config(REPO, _row(model_id), ALL_EVAL_CONFIGS).tasks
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


SPEC_ENV = {
    "QWEN4_KV_POOL_TOKENS": "1223680",
    "QWEN4_SPEC": "mtp",
    "QWEN4_SPEC_K": "2",
    "QWEN4_MTP_DEV": "1",
    "QWEN4_SPEC_ASYNC": "1",
    "QWEN4_SPEC_CHAIN": "1",
    "QWEN4_FUSE_MK": "1",
    "QWEN4_SPEC_INVARIANT": "0",
    "QWEN4_SPEC_USERS": "1,2",
    "QWEN4_SPEC_ADAPT": "1",
    "QWEN4_GUARD": "1",
    "QWEN4_IMG_SEAL": "0",
    "QWEN4_NONFINITE": "1",
    "QMK_GDN_CHAIN_SPLIT": "1",
    "QWEN4_SPEC_HOLD": "32",
    "QWEN4_SPEC_PF_SKIP": "0",
    "QWEN4_DRAM_PEAK": "0",
    "QWEN4_DEVICE_GRAMMAR": "1",
    "QWEN4_SPEC_GRAMMAR_PLAIN": "1",
    "QWEN4_SPEC_MASK": "0",
}
E45 = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"


def test_spec_row_is_or1m_plus_speculative_decoding_and_the_default():
    """The spec row = the or1m row + the package variant qwen4-35b-a3b-qb2-or1m-spec's settings, and it is the
    P300X2 default (or1m stays selectable with --impl)."""
    or1m, spec = _row(OR1M_ID).device_model_spec, _row(SPEC_ID).device_model_spec
    assert spec.default_impl is True and or1m.default_impl is False
    assert spec.max_tokens_all_users_override == 1223680
    assert spec.env_vars == {**or1m.env_vars, **SPEC_ENV}
    assert spec.vllm_args == {
        **or1m.vllm_args,
        "revision": E45,
        "tokenizer_revision": E45,
        "tool-strict-level": "parameter",
        "middleware": "agentic_models.models.qwen4_35b_a3b.vllm.serve_middleware.Qwen4SpecServeMiddleware",
        "speculative-config": '{"method":"custom_class","model":"vllm_tt_plugin.model_owned_drafter",'
        '"num_speculative_tokens":2}',
    }
    assert spec.override_tt_config == or1m.override_tt_config

# The spec-only env: what turns the MTP drafter on (or tunes it); everything else on the spec row is kept by its twin.
SPEC_ONLY_ENV = {
    "QWEN4_SPEC", "QWEN4_SPEC_K", "QWEN4_MTP_DEV", "QWEN4_SPEC_ASYNC", "QWEN4_SPEC_CHAIN", "QWEN4_FUSE_MK",
    "QWEN4_SPEC_INVARIANT", "QWEN4_SPEC_USERS", "QWEN4_SPEC_ADAPT", "QWEN4_SPEC_HOLD", "QWEN4_SPEC_PF_SKIP",
    "QWEN4_SPEC_GRAMMAR_PLAIN", "QWEN4_SPEC_MASK",
}


def test_spec_off_row_is_the_spec_row_without_speculative_decoding():
    """The spec-off twin (test profile) = the spec row minus speculative-config and the spec-only env, with the
    spec-off pool; weights, guards, device grammar, middleware and TT config as the spec row; not the default."""
    spec, off = _row(SPEC_ID), _row(OFF_ID)
    s, o = spec.device_model_spec, off.device_model_spec
    assert off.impl.impl_id == "qwen4_35b_a3b_qb2_or1m_spec_off" and off.impl.code_revision == spec.impl.code_revision
    assert o.default_impl is False and s.default_impl is True
    assert o.max_tokens_all_users_override == 1546240
    assert SPEC_ONLY_ENV <= set(s.env_vars)
    assert o.env_vars == {
        **{k: v for k, v in s.env_vars.items() if k not in SPEC_ONLY_ENV},
        "QWEN4_KV_POOL_TOKENS": "1546240",
    }
    assert o.vllm_args == {k: v for k, v in s.vllm_args.items() if k != "speculative-config"}
    assert o.override_tt_config == s.override_tt_config
    for key in ("max_concurrency", "max_context", "device", "tensor_cache_timeout"):
        assert getattr(o, key) == getattr(s, key)
