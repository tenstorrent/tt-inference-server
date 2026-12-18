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


def test_agentx_runs_c4_only():
    cfg = AGENTIC_TRACES_CONFIGS[OR1M_ID]
    assert [r.concurrency for r in cfg.runs] == [4]
    assert {r.public_dataset for r in cfg.runs} == {
        "semianalysis_cc_traces_weka_062126"
    }
    assert {p["concurrency"] for r in cfg.runs for p in r.expected_sweep} == {4}
    # errors = 0 and a measured prefix-cache hit >= 90 %
    assert {r.failed_request_threshold for r in cfg.runs} == {0.0}
    assert {p["kvCacheHitRatePct"] for r in cfg.runs for p in r.expected_sweep} == {
        90.0
    }


def test_release_evals_run_full_sets_under_ci_mode():
    """The release job runs --ci-mode: GPQA-198, all 97 tau3 tasks, the LongBench v2 1M set, VGI 439 and MMMU-Pro's
    120-question CI subset."""
    nightly = SimpleNamespace(limit_samples_mode="ci-nightly")
    tasks = {
        t.task_name: t
        for t in resolve_eval_config(REPO, _or1m_spec(), ALL_EVAL_CONFIGS).tasks
    }
    assert set(tasks) == {
        "r1_gpqa_diamond",
        "tau3_bench_banking",
        "longbench2_generate",
        "mmmu_pro_standard_cot_shuffled",
        "vgi_public",
    }
    assert (
        tasks["mmmu_pro_standard_cot_shuffled"].limit_samples_map[
            EvalLimitMode.CI_NIGHTLY
        ]
        == 120
    )
    for t in (t for n, t in tasks.items() if n != "mmmu_pro_standard_cot_shuffled"):
        assert t.limit_samples_map.get(EvalLimitMode.SMOKE_TEST)
        assert EvalLimitMode.CI_NIGHTLY not in t.limit_samples_map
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


def test_the_or1m_profile_serves_video_so_vgi_is_not_filtered(monkeypatch):
    """The or1m row serves video (QWEN4_VIDEO=1, one video per prompt), so it must list the video modality: the
    standard eval path drops a task whose modalities the profile does not list, and VGI is video-only."""
    from llm_module.eval_configs import get_llm_eval_tasks
    from reference_config.evals import eval_config

    # The run's lookup (EVAL_CONFIGS) is gated on this env's catalog; the row is in the dev catalog CI serves.
    monkeypatch.setattr(eval_config, "EVAL_CONFIGS", ALL_EVAL_CONFIGS)
    spec = _or1m_spec()
    assert spec.device_model_spec.env_vars.get("QWEN4_VIDEO") == "1"
    assert "video" in spec.supported_modalities
    names = [t.task_name for t in get_llm_eval_tasks(spec)]
    assert "vgi_public" in names
    assert "mmmu_pro_standard_cot_shuffled" in names


def _agentx_runs(config, model_id):
    from llm_module.agentic_traces import build_runs
    from reference_config.agentic_traces.agentic_traces_config import (
        AgenticTracesMode,
    )

    spec = SimpleNamespace(
        model_id=model_id,
        model_name=model_id,
        hf_model_repo="org/model",
        device_model_spec=SimpleNamespace(max_context=1048576),
        metadata={"tokenizer_trust_remote_code": True},
    )
    return build_runs(config, spec, mode=AgenticTracesMode.CI)


def test_agentx_loads_a_no_remote_code_tokenizer_for_qwen4_only():
    """Qwen4's AIPerf tokenizer is the Qwen3.6 one (no xgrammar / torch in the shared venv); every other model's
    aiperf command is byte-identical to the one built from main's expression."""
    from pathlib import Path

    from llm_module.config import ServerConnection
    from llm_module.drivers.aiperf_agentic_traces import (
        aiperf_tokenizer,
        build_aiperf_cmd,
    )

    server = ServerConnection(
        base_url="http://h", service_port=8000, model="org/model", tokenizer="org/model"
    )
    for model_id, config in AGENTIC_TRACES_CONFIGS.items():
        if config.runs[0].trace_source.name != "INFERENCEX_AGENTX":
            continue
        for run in _agentx_runs(config, model_id):

            def cmd(tokenizer):
                return build_aiperf_cmd(
                    run=run,
                    venv_python=Path("/venv/bin/python"),
                    model_name=server.model,
                    tokenizer=tokenizer,
                    url=server.url_with_port,
                    artifact_dir=Path("/tmp/a"),
                )

            if model_id == OR1M_ID:
                assert aiperf_tokenizer(run, server, REPO) == "Qwen/Qwen3.6-35B-A3B"
                assert "--tokenizer-trust-remote-code" not in cmd("x")
                assert run.use_server_token_count
            else:
                assert run.tokenizer is None
                main_expr = server.tokenizer or REPO or server.model
                assert cmd(aiperf_tokenizer(run, server, REPO)) == cmd(main_expr)


def test_mmmu_pro_and_vgi_settings():
    from reference_config.evals.eval_config import score_vgi_public

    tasks = {
        t.task_name: t
        for t in resolve_eval_config(REPO, _or1m_spec(), ALL_EVAL_CONFIGS).tasks
    }
    pro = tasks["mmmu_pro_standard_cot_shuffled"]
    assert pro.max_concurrent == 4 and pro.gen_kwargs["max_new_tokens"] == "16384"
    assert pro.request_body["chat_template_kwargs"] == {"reasoning_effort": "high"}
    assert pro.score.gpu_reference_score == 75.8
    vgi = tasks["vgi_public"]
    assert vgi.model_kwargs["video_url"] == "true" and vgi.modalities == ["video"]
    assert vgi.gen_kwargs == {"temperature": "0", "max_new_tokens": "32768"}
    assert vgi.score.gpu_reference_score == 43.3  # measured basis: mean of 3 runs
    ok = {"vgi_public": {"vgi_accuracy,none": 0.554, "vgi_empty,none": 0.02}}
    assert round(score_vgi_public(ok, "vgi_public", {}), 6) == 55.4
    too_many_empty = {"vgi_public": {"vgi_accuracy,none": 0.6, "vgi_empty,none": 0.05}}
    assert score_vgi_public(too_many_empty, "vgi_public", {}) == 0.0


def test_vgi_parser_matches_the_harness():
    import importlib.util

    path = (
        get_repo_root_path()
        / "llm_module/lmms_plugins/tt_lmms_plugins/tasks/vgi/utils.py"
    )
    spec = importlib.util.spec_from_file_location("vgi_utils", path)
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    doc = {
        "question": "Q?",
        "answers": ["x", "y", "z"],
        "correct_answer": 1,
        "video_url": "https://h/v.mp4",
    }
    assert utils.vgi_doc_to_visual(doc) == ["https://h/v.mp4"]
    assert "a) x\nb) y\nc) z" in utils.vgi_doc_to_text(doc)
    assert utils.vgi_process_results(doc, ["Answer: (B)"]) == {
        "vgi_accuracy": 1.0,
        "vgi_empty": 0.0,
    }
    assert utils.vgi_process_results(doc, ["the answer is c"]) == {
        "vgi_accuracy": 0.0,
        "vgi_empty": 0.0,
    }
    assert utils.vgi_process_results(doc, [""]) == {
        "vgi_accuracy": 0.0,
        "vgi_empty": 1.0,
    }
