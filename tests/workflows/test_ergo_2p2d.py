# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Amazon-FMR/Ergo (the MXFP4 checkpoint) as tt-shield's exabox 2P2D release serves it.

The release (tt-orchestration values.ergo.yaml) serves the checkpoint under its own name, Amazon-FMR/Ergo, to six
users of 1,044,480 tokens, three on each of two decode galaxies. lm-eval sends the EvalConfig's hf_model_repo as the
request's model, so the catalog needs a SUPER_CLUSTER entry and an EvalConfig under that name. The GPQA task is
Ergo-bf16's: its H200 reference ran these same MXFP4 weights under the name Amazon-FMR/Ergo-bf16 (issue #5686). Only
the client concurrency differs, raised to the release's six users.
"""

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from reference_config.evals.eval_config import ALL_EVAL_CONFIGS
from workflows.model_spec import load_templates_from_yaml, resolve_model_spec
from workflows.utils import get_repo_root_path
from workflows.workflow_types import DeviceTypes

ERGO = "Amazon-FMR/Ergo"
ERGO_BF16 = "Amazon-FMR/Ergo-bf16"
GPQA = "gpqa_diamond_cot_zeroshot"


def _specs(repo):
    templates = load_templates_from_yaml(
        get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
    )
    return [
        spec
        for template in templates
        if template.weights == [repo]
        for spec in template.expand_to_specs()
    ]


def test_ergo_has_one_super_cluster_entry_sized_for_the_2p2d_release():
    specs = _specs(ERGO)
    (spec,) = [s for s in specs if s.device_type == DeviceTypes.SUPER_CLUSTER]
    assert spec.impl.impl_id == "blaze"
    assert spec.device_model_spec.default_impl
    # three users on each of the two decode galaxies
    assert spec.device_model_spec.max_concurrency == 6
    # the context_window the release's /v1/models reports
    assert spec.device_model_spec.max_context == 1_044_480
    resolved = resolve_model_spec(
        specs, model=ERGO, device="super_cluster", catalog_name="dev"
    )
    assert resolved.model_id == spec.model_id
    assert resolved.hf_model_repo == ERGO


def test_ergo_eval_config_is_ergo_bf16s_gpqa_task_at_six_users():
    (task,) = ALL_EVAL_CONFIGS[ERGO].tasks
    (bf16_task,) = [t for t in ALL_EVAL_CONFIGS[ERGO_BF16].tasks if t.task_name == GPQA]
    assert task.task_name == GPQA
    assert task.max_concurrent == 6
    # everything else, the H200 reference included, is Ergo-bf16's task unchanged
    assert replace(task, max_concurrent=bf16_task.max_concurrent) == bf16_task
    assert task.score.gpu_reference_score == 90.91
    # the d-gen frontend refuses an empty stop list; Ergo ends its turn with <ctrl100>
    assert task.gen_kwargs["until"] == ["<ctrl100>"]
    assert task.use_chat_api


def test_a_dev_mode_run_on_super_cluster_finds_the_spec_and_the_gpqa_task():
    # run.py --dev-mode sets MODEL_SPECS_ENV=dev before the catalog loads, and EVAL_CONFIGS (what a run
    # dispatches from) is spec-gated on that catalog, so check it the way a run imports it.
    script = textwrap.dedent(
        f"""
        import json
        from workflows.model_spec import get_runtime_model_spec
        from reference_config.evals.eval_config import EVAL_CONFIGS, resolve_eval_config
        spec, _, _ = get_runtime_model_spec(model={ERGO!r}, device="super_cluster")
        config = resolve_eval_config(spec.hf_model_repo, spec)
        print(json.dumps({{"repo": spec.hf_model_repo, "in_eval_configs": {ERGO!r} in EVAL_CONFIGS,
                          "tasks": [t.task_name for t in config.tasks]}}))
        """
    )
    env = {**os.environ, "MODEL_SPECS_ENV": "dev", "PYTHONDONTWRITEBYTECODE": "1"}
    output = subprocess.check_output(
        [sys.executable, "-c", script], cwd=get_repo_root_path(), env=env, text=True
    )
    assert json.loads(output.strip().splitlines()[-1]) == {
        "repo": ERGO,
        "in_eval_configs": True,
        "tasks": [GPQA],
    }
