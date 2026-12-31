# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Per-profile eval config variants (catalog metadata ``eval_config_variant``)."""

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_module.eval_configs import get_llm_eval_tasks
from llm_module.parsers.agentic import compute_accuracy_check
from reference_config.evals import eval_config as ec
from reference_config.evals.eval_config import (
    ALL_EVAL_CONFIGS,
    EVAL_CONFIG_VARIANTS,
    EvalConfig,
    EvalLimitMode,
    EvalTask,
    resolve_eval_config,
    resolve_eval_reference,
)
from report_module import merge_eval_shards
from test_module.llm_tests.agentic_eval_tests import _select_agentic_tasks
from workflow_module import command_factory
from workflow_module import target_pack
from workflows import validate_setup, workflow_dispatch
from workflows.eval_shard import ShardError
from workflows.model_spec import load_templates_from_yaml
from workflows.target_pack_provider import TenstorrentTargetPack
from workflows.workflow_types import DeviceTypes, WorkflowVenvType

GEMMA = "google/gemma-4-12B-it"
QWEN27 = "Qwen/Qwen3.6-27B"
QWEN35 = "Qwen/Qwen3.6-35B-A3B"
QWEN4 = "Qwen/Qwen4-35B-A3B"
SPECS_ROOT = Path(__file__).resolve().parents[2] / "workflows" / "model_specs"
DEV_LLM_SPECS_PATH = SPECS_ROOT / "dev" / "llm.yaml"

# QB2 agentic-models profiles whose HF repo other profiles also use: each runs its own
# variant, so the shared config stays the other profiles'.
QB2_VARIANTS = {
    "gemma4_12b_qb2": (GEMMA, "gemma4-12b-qb2"),
    "qwen36_27b_qb2": (QWEN27, "qwen36-27b-qb2"),
    "qwen36_35b_a3b_qb2": (QWEN35, "qwen36-35b-a3b-qb2"),
    # One p300 card (P300, agentic-models gemma_4_12b_it_p300), not QB2; same rule.
    "gemma4_12b_p300": (GEMMA, "gemma4-12b-p300"),
    # One p300 card (P300, agentic-models qwen4_35b_a3b_p300), not QB2; same rule.
    "qwen4_35b_a3b_p300": (QWEN4, "qwen4-35b-a3b-p300"),
    # The single-chip (P150) gemma-4-12B-it agentic-models profile.
    "gemma4_12b_p150": (GEMMA, "gemma4-12b-p150"),
}
# QB2 agentic-models repos no other profile uses: their QB2 config is the shared one.
QB2_ONLY_REPOS = {
    "IFM/K2-Horizon-MoVA-36B-A4B": "k2_horizon_mova_qb2",
    "ornith-ai/Ornith-1.5-9B": "ornith15_9b_qb2",
    "ornith-ai/Ornith-1.5-35B-A3B": "ornith15_35b_a3b_qb2",
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "nemotron35_lightning_qb2",
    "tencent/Hy4.1-flash": "hy41_flash_qb2",
    "thinkingmachines/Inkling-2-Mini": "inkling2_mini_qb2",
    "mistralai/NemoChonk-Nano-95B-A7B-Preview": "nemochonk_nano_qb2",
    "meta-models/Muse-Glimmer-1.5-30B": "muse_glimmer15_30b_qb2",
}


def _spec(metadata, repo=GEMMA):
    return SimpleNamespace(hf_model_repo=repo, metadata=metadata, model_name="test")


def _names(tasks):
    return [t.task_name for t in tasks]


def _agentic(cfg):
    return [
        t.task_name
        for t in cfg.tasks
        if t.workflow_venv_type == WorkflowVenvType.EVALS_AGENTIC
    ]


def _lm_eval(cfg):
    return [
        t for t in cfg.tasks if t.workflow_venv_type != WorkflowVenvType.EVALS_AGENTIC
    ]


def _all_templates():
    return [
        template
        for path in sorted(SPECS_ROOT.glob("*/*.yaml"))
        for template in load_templates_from_yaml(path)
    ]


def _dev_spec(impl_id, repo, device=DeviceTypes.P300X2):
    return next(
        spec
        for template in load_templates_from_yaml(DEV_LLM_SPECS_PATH)
        if template.impl.impl_id == impl_id and repo in template.weights
        for spec in template.expand_to_specs()
        if spec.hf_model_repo == repo and spec.device_type == device
    )


@pytest.fixture
def tt_pack(monkeypatch):
    pack = TenstorrentTargetPack()
    monkeypatch.setattr(target_pack, "_target_pack", pack)
    return pack


def test_gemma_qb2_variant_swaps_only_the_agentic_tasks():
    shared = ALL_EVAL_CONFIGS[GEMMA]
    variant = EVAL_CONFIG_VARIANTS["gemma4-12b-qb2"]
    assert _agentic(shared) == ["terminal_bench_2"]
    assert _agentic(variant) == ["terminal_bench_2_1", "swe_bench_verified"]
    # The lm-eval tasks are the shared objects, so the shared gates and
    # profile overrides apply to them unchanged.
    assert _lm_eval(variant) == _lm_eval(shared)


@pytest.mark.parametrize("variant", sorted(v for _, v in QB2_VARIANTS.values()))
@pytest.mark.parametrize("task_name", ["terminal_bench_2_1", "swe_bench_verified"])
def test_qb2_agentic_gate_is_one_of_five(variant, task_name):
    task = next(
        t for t in EVAL_CONFIG_VARIANTS[variant].tasks if t.task_name == task_name
    )
    cfg = task.agentic_eval_config
    assert cfg.task_names_map[EvalLimitMode.CI_NIGHTLY] == cfg.task_names
    assert len(cfg.task_names) == 5
    check = lambda k: compute_accuracy_check(  # noqa: E731
        {"accuracy": k / 5, "n_trials": 5}, task.score, EvalLimitMode.CI_NIGHTLY
    )
    assert check(0) == 3  # FAIL
    assert check(1) == 2  # PASS


@pytest.mark.parametrize("repo", [QWEN27, QWEN35])
def test_shared_qwen36_configs_keep_their_full_terminal_bench_2_run(repo):
    """The qwen36_blackhole / quetzal profiles keep the full 89-task Terminal-Bench 2
    run (5-task CI subset with its own tasks), and SWE-bench stays disabled; the QB2
    subsets and gates live only in the QB2 profiles' variants."""
    (task,) = ALL_EVAL_CONFIGS[repo].tasks
    assert task.task_name == "terminal_bench_2"
    cfg = task.agentic_eval_config
    assert cfg.dataset == "terminal-bench/terminal-bench-2"
    assert cfg.n_tasks == 89 and not cfg.task_names
    assert (cfg.override_cpus, cfg.override_memory_mb) == (16, 48 * 1024)
    assert task.score.published_score is not None
    assert not task.score.mode_reference_scores
    assert "terminal-bench/qemu-startup" in cfg.task_names_map[EvalLimitMode.CI_NIGHTLY]


def test_qb2_variants_replace_the_shared_qwen36_configs():
    for impl_id in ("qwen36_27b_qb2", "qwen36_35b_a3b_qb2"):
        repo, name = QB2_VARIANTS[impl_id]
        variant = EVAL_CONFIG_VARIANTS[name]
        assert variant.hf_model_repo == repo
        assert _names(variant.tasks) == [
            "r1_gpqa_diamond",
            "terminal_bench_2_1",
            "swe_bench_verified",
        ]
        gpqa = variant.tasks[0]
        assert (
            gpqa.score.mode_reference_scores[EvalLimitMode.CI_NIGHTLY].tolerance == 0.10
        )
    limits = {
        name: EVAL_CONFIG_VARIANTS[name]
        .tasks[0]
        .limit_samples_map[EvalLimitMode.CI_NIGHTLY]
        for name in ("qwen36-27b-qb2", "qwen36-35b-a3b-qb2")
    }
    assert limits == {"qwen36-27b-qb2": 80, "qwen36-35b-a3b-qb2": 40}


def test_gemma_p300_variant_grades_the_full_gpqa_set_against_the_a100_reference():
    shared = next(
        t for t in ALL_EVAL_CONFIGS[GEMMA].tasks if t.task_name == "r1_gpqa_diamond"
    )
    variant = EVAL_CONFIG_VARIANTS["gemma4-12b-p300"]
    assert _names(variant.tasks) == [
        "r1_gpqa_diamond",
        "terminal_bench_2_1",
        "swe_bench_verified",
    ]
    gpqa = variant.tasks[0]
    # The shared task itself: same protocol, no ci-nightly subset or subset bar, so a
    # ci-nightly run scores all 198 questions against the A100 reference.
    assert gpqa is shared
    assert EvalLimitMode.CI_NIGHTLY not in gpqa.limit_samples_map
    assert EvalLimitMode.CI_NIGHTLY not in (gpqa.score.mode_reference_scores or {})
    ref = resolve_eval_reference(gpqa.score, EvalLimitMode.CI_NIGHTLY)
    assert ref["reference_score"] == 74.24 and not ref["is_subset_reference"]


def test_qwen4_p300_variant_grades_the_first_40_gpqa_questions_against_the_bring_up():
    variant = EVAL_CONFIG_VARIANTS["qwen4-35b-a3b-p300"]
    assert variant.hf_model_repo == QWEN4
    assert _names(variant.tasks) == [
        "r1_gpqa_diamond",
        "terminal_bench_2_1",
        "swe_bench_verified",
    ]
    gpqa = variant.tasks[0]
    bar = gpqa.score.mode_reference_scores[EvalLimitMode.CI_NIGHTLY]
    assert gpqa.limit_samples_map[EvalLimitMode.CI_NIGHTLY] == 40
    assert (bar.score, bar.tolerance) == (92.5, 0.10)  # 37/40
    assert "needs 33/40" in bar.ref
    # The bring-up's request settings: card sampling, thinking at the server default
    # (no chat_template_kwargs), no output cap short of the 262144 context.
    assert gpqa.thinking is None and not gpqa.request_body
    assert (
        gpqa.gen_kwargs["temperature"],
        gpqa.gen_kwargs["top_p"],
        gpqa.gen_kwargs["top_k"],
    ) == (1.0, 0.95, 20)
    assert gpqa.model_kwargs["max_length"] == 262144
    assert gpqa.gen_kwargs["max_gen_toks"] <= 262144 - 2048
    assert gpqa.tokenizer_backend == "None"
    assert gpqa.score.published_score == 86.9
    assert gpqa.score.gpu_reference_score is None


def test_resolve_eval_config_uses_variant_only_when_named():
    assert resolve_eval_config(GEMMA, _spec({})) is ALL_EVAL_CONFIGS[GEMMA]
    assert resolve_eval_config(GEMMA, None) is ALL_EVAL_CONFIGS[GEMMA]
    assert (
        resolve_eval_config(GEMMA, _spec({"eval_config_variant": "gemma4-12b-qb2"}))
        is EVAL_CONFIG_VARIANTS["gemma4-12b-qb2"]
    )


def test_resolve_eval_config_rejects_unknown_or_mismatched_variant():
    with pytest.raises(ValueError, match="not in EVAL_CONFIG_VARIANTS"):
        resolve_eval_config(GEMMA, _spec({"eval_config_variant": "nope"}))
    with pytest.raises(ValueError, match="is for google/gemma-4-12B-it"):
        resolve_eval_config(
            QWEN27,
            _spec({"eval_config_variant": "gemma4-12b-qb2"}, repo=QWEN27),
        )


# Variants of a repo's shared config for a group of its profiles (not QB2): the
# profiles that name each one.
GROUP_VARIANTS = {
    # GLM-5.3-Flash: MMMU on top of the shared tasks for the profiles that take images
    "glm53-flash-mm": {
        ("glm53_flash_1m", "zai-org/GLM-5.3-Flash"),
        ("glm53_flash_128k_mm", "zai-org/GLM-5.3-Flash"),
    },
    # GLM-5.3-Flash: the GPU reference spec and the super_cluster spec that runs its tasks
    "glm53-flash-gpu": {
        ("tt_transformers", "zai-org/GLM-5.3-Flash"),
        ("blaze", "zai-org/GLM-5.3-Flash"),
    },
}


def test_catalogs_point_exactly_the_qb2_profiles_at_their_variants():
    """Every QB2 variant is named by its QB2 profile, and by no other profile, in
    every catalog (dev and prod, every model type); a group variant by exactly its
    group's profiles."""
    named = {}
    for template in _all_templates():
        for repo in template.weights:
            variant = (template.metadata or {}).get(repo, {}).get("eval_config_variant")
            if variant:
                named.setdefault(variant, set()).add((template.impl.impl_id, repo))
    assert named == {
        **{
            variant: {(impl_id, repo)}
            for impl_id, (repo, variant) in QB2_VARIANTS.items()
        },
        **GROUP_VARIANTS,
    }
    assert set(named) == set(EVAL_CONFIG_VARIANTS)


def test_qb2_only_repos_have_no_other_profile():
    """A QB2 agentic-models repo keeps its config in the shared map only while no
    other profile, in any catalog, uses that repo."""
    impls = {}
    for template in _all_templates():
        for repo in template.weights:
            if repo in QB2_ONLY_REPOS:
                impls.setdefault(repo, set()).add(template.impl.impl_id)
    assert impls == {repo: {impl_id} for repo, impl_id in QB2_ONLY_REPOS.items()}
    assert {repo: _agentic(ALL_EVAL_CONFIGS[repo]) for repo in QB2_ONLY_REPOS} == {
        "IFM/K2-Horizon-MoVA-36B-A4B": ["terminal_bench_2_1"],
        "ornith-ai/Ornith-1.5-9B": ["terminal_bench_2_1", "swe_bench_verified"],
        "ornith-ai/Ornith-1.5-35B-A3B": ["terminal_bench_2_1", "swe_bench_verified"],
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": [
            "terminal_bench_2_1",
            "swe_bench_verified",
        ],
        "tencent/Hy4.1-flash": ["terminal_bench_2_1", "swe_bench_pro"],
        "thinkingmachines/Inkling-2-Mini": ["terminal_bench_2_1", "swe_bench_verified"],
        "mistralai/NemoChonk-Nano-95B-A7B-Preview": [
            "terminal_bench_2_1",
            "swe_bench_verified",
        ],
        "meta-models/Muse-Glimmer-1.5-30B": ["terminal_bench_2_1", "deepswe"],
    }


def test_run_paths_resolve_the_variant(tt_pack):
    spec = _spec({"eval_config_variant": "gemma4-12b-qb2"})
    variant = EVAL_CONFIG_VARIANTS["gemma4-12b-qb2"]
    assert target_pack.eval_config_for_spec(spec) is variant
    assert command_factory._resolve_eval_config(spec) is variant
    assert workflow_dispatch._eval_config_for(spec) is variant
    assert validate_setup._has_eval_config(spec)


def test_packs_without_the_hook_resolve_by_repo(monkeypatch):
    seen = []
    pack = SimpleNamespace(eval_config=lambda repo: seen.append(repo) or "shared")
    monkeypatch.setattr(target_pack, "_target_pack", pack)
    spec = _spec({"eval_config_variant": "gemma4-12b-qb2"})
    assert command_factory._resolve_eval_config(spec) == "shared"
    assert workflow_dispatch._eval_config_for(spec) == "shared"
    assert target_pack.eval_config_for_spec(spec) == "shared"
    assert seen == [GEMMA, GEMMA, GEMMA]


def _run_view(spec, mode=None):
    """What each path of one run sees for ``spec``: the context's eval config, the
    standard eval venvs provisioned, the lm-eval tasks executed, whether the agentic
    venv is provisioned and the agentic tasks executed."""
    runtime_config = SimpleNamespace(
        limit_samples_mode=mode, eval_tasks=None, eval_samples=None
    )
    context_cfg = command_factory._resolve_eval_config(spec)
    ctx = SimpleNamespace(all_params=context_cfg, runtime_config=None)
    return {
        "context": context_cfg,
        "provisioned_venvs": workflow_dispatch._llm_eval_venv_types(
            spec, runtime_config
        ),
        "executed_lm_eval": _names(
            get_llm_eval_tasks(spec, runtime_config, device=spec.device_type)
        ),
        "provisions_agentic": workflow_dispatch._llm_release_includes_agentic(spec),
        "executed_agentic": _names(_select_agentic_tasks(ctx)),
    }


def test_provisioning_and_execution_see_a_variants_own_lm_eval_tasks(
    tt_pack, monkeypatch
):
    """A variant whose lm-eval tasks differ from the shared config: the context,
    venv provisioning, the standard lm-eval path and the agentic path all take the
    variant's tasks, and the other profiles of the repo keep the shared ones."""
    shared = ALL_EVAL_CONFIGS[GEMMA]
    variant_lm_eval = EvalTask(
        task_name="variant_only_lm_eval_task",
        workflow_venv_type=WorkflowVenvType.EVALS_META,
    )
    variant_agentic = dataclasses.replace(
        EVAL_CONFIG_VARIANTS["gemma4-12b-qb2"].tasks[-1], task_name="variant_agentic"
    )
    monkeypatch.setitem(
        ec.EVAL_CONFIG_VARIANTS,
        "test-lm-eval-differs",
        EvalConfig(hf_model_repo=GEMMA, tasks=[variant_lm_eval, variant_agentic]),
    )
    qb2 = _dev_spec("gemma4_12b_qb2", GEMMA)
    qb2 = dataclasses.replace(
        qb2, metadata={**qb2.metadata, "eval_config_variant": "test-lm-eval-differs"}
    )
    other = _dev_spec("tt_transformers", GEMMA)
    shared_venvs = {t.workflow_venv_type for t in _lm_eval(shared)}
    assert WorkflowVenvType.EVALS_META not in shared_venvs

    for mode in (None, "ci_nightly"):
        seen = _run_view(qb2, mode)
        assert seen["context"] is ec.EVAL_CONFIG_VARIANTS["test-lm-eval-differs"]
        assert seen["provisioned_venvs"] == [WorkflowVenvType.EVALS_META]
        assert seen["executed_lm_eval"] == ["variant_only_lm_eval_task"]
        assert seen["provisions_agentic"] is True
        assert seen["executed_agentic"] == ["variant_agentic"]

        kept = _run_view(other, mode)
        assert kept["context"] is shared
        assert WorkflowVenvType.EVALS_COMMON in kept["provisioned_venvs"]
        assert set(kept["provisioned_venvs"]) <= shared_venvs
        assert "r1_gpqa_diamond" in kept["executed_lm_eval"]
        assert "variant_only_lm_eval_task" not in kept["executed_lm_eval"]
        assert kept["executed_agentic"] == ["terminal_bench_2"]


def test_qwen36_27b_profiles_provision_and_execute_their_own_tasks(tt_pack):
    """The real case: GPQA Diamond exists only in qwen36-27b-qb2's variant."""
    qb2 = _run_view(_dev_spec("qwen36_27b_qb2", QWEN27), "ci_nightly")
    assert qb2["provisioned_venvs"] == [WorkflowVenvType.EVALS_COMMON]
    assert qb2["executed_lm_eval"] == ["r1_gpqa_diamond"]
    assert qb2["executed_agentic"] == ["terminal_bench_2_1", "swe_bench_verified"]

    blackhole = _run_view(_dev_spec("qwen36_blackhole", QWEN27), "ci_nightly")
    assert blackhole["provisioned_venvs"] == []
    assert blackhole["executed_lm_eval"] == []
    assert blackhole["executed_agentic"] == ["terminal_bench_2"]


def _write_shard_spec(root, variant):
    metadata = {"eval_config_variant": variant} if variant else {}
    path = root / "runtime_model_specs" / "runtime_model_spec_x.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "runtime_model_spec": {"hf_model_repo": QWEN27, "metadata": metadata},
                "runtime_config": {},
            }
        )
    )


def test_merge_eval_shards_grades_a_variant_task_as_the_shards_ran_it(tmp_path):
    with pytest.raises(ShardError, match="has no EvalConfig task r1_gpqa_diamond"):
        merge_eval_shards.eval_task(QWEN27, "r1_gpqa_diamond")
    task = merge_eval_shards.eval_task(QWEN27, "r1_gpqa_diamond", "qwen36-27b-qb2")
    assert task is EVAL_CONFIG_VARIANTS["qwen36-27b-qb2"].tasks[0]
    with pytest.raises(ShardError, match="not in EVAL_CONFIG_VARIANTS"):
        merge_eval_shards.eval_task(QWEN27, "r1_gpqa_diamond", "nope")

    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    _write_shard_spec(a, "qwen36-27b-qb2")
    _write_shard_spec(b, "qwen36-27b-qb2")
    _write_shard_spec(c, None)
    assert merge_eval_shards.shard_eval_config_variant([a, b]) == "qwen36-27b-qb2"
    assert merge_eval_shards.shard_eval_config_variant([c]) is None
    assert merge_eval_shards.shard_eval_config_variant([tmp_path / "none"]) is None
    with pytest.raises(ShardError, match="different eval config variants"):
        merge_eval_shards.shard_eval_config_variant([a, c])
