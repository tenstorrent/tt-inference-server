# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""A row served with ``tokenizer_mode: mistral`` gets no request-level chat_template_kwargs.

vLLM's Mistral tokenizer refuses every chat request that carries
``chat_template`` or ``chat_template_kwargs`` (HTTP 400, "chat_template is not
supported for Mistral tokenizers"), so a VLLMParamConformanceTest case that
sets ``chat_template_kwargs`` fails all of its cases before the model runs.
Such a row turns thinking off with the serving entry's
``default_chat_template_kwargs`` instead. Selection goes through the same
TestFilter chain that dispatch.py uses.
"""

from __future__ import annotations

import yaml

from test_module.test_categorization_system.suite_loader import load_suite_files
from test_module.test_categorization_system.test_filter import (
    TestFilter as SuiteTestFilter,  # aliased so pytest does not collect it
)

TEMPLATE = "VLLMParamConformanceTest"
CATALOG = "workflows/model_specs/dev/llm.yaml"


def _mistral_tokenizer_rows():
    """(weights, device, impl_id, vllm_args) for each dev row served with the Mistral tokenizer."""
    with open(CATALOG) as handle:
        templates = yaml.safe_load(handle)["templates"]
    rows = []
    for template in templates:
        for spec in template.get("device_model_specs") or []:
            vllm_args = spec.get("vllm_args") or {}
            if str(vllm_args.get("tokenizer_mode", "")).lower() != "mistral":
                continue
            for weights in template.get("weights") or []:
                rows.append(
                    (
                        weights,
                        str(spec["device"]).lower(),
                        template.get("impl"),
                        vllm_args,
                    )
                )
    return rows


def _conformance_cases(suites, weights, device, impl):
    selected = (
        SuiteTestFilter(suites)
        .filter_by_model(weights)
        .filter_by_device(device)
        .filter_by_impl(impl)
        .get_tests()
    )
    return [
        (suite["id"], case)
        for suite in selected
        for case in suite["test_cases"]
        if case.get("name") == TEMPLATE and case.get("enabled", True)
    ]


def test_the_catalog_has_mistral_tokenizer_rows():
    impls = {impl for _, _, impl, _ in _mistral_tokenizer_rows()}
    assert "nemochonk_nano_qb2" in impls


def test_mistral_tokenizer_rows_send_no_chat_template_kwargs():
    suites = load_suite_files()
    offending = {}
    for weights, device, impl, _ in _mistral_tokenizer_rows():
        for suite_id, case in _conformance_cases(suites, weights, device, impl):
            kwargs = (case.get("test_config") or {}).get("chat_template_kwargs")
            if kwargs not in (None, "", {}):
                offending[(weights, device, impl)] = (suite_id, kwargs)
    assert not offending, (
        "Mistral-tokenizer rows must not get request-level chat_template_kwargs "
        f"(vLLM answers 400); use the serving default instead: {offending}"
    )


def test_nemochonk_gets_one_conformance_run_with_thinking_off_by_default():
    suites = load_suite_files()
    rows = [r for r in _mistral_tokenizer_rows() if r[2] == "nemochonk_nano_qb2"]
    assert rows
    for weights, device, impl, vllm_args in rows:
        assert len(_conformance_cases(suites, weights, device, impl)) == 1
        defaults = vllm_args.get("default_chat_template_kwargs")
        if isinstance(defaults, str):
            defaults = yaml.safe_load(defaults)
        assert defaults.get("enable_thinking") is False


def _keys_anywhere(value, wanted, path=""):
    """Paths of every mapping key in ``wanted`` inside a nested dict/list value."""
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            here = f"{path}.{key}" if path else str(key)
            if key in wanted and item not in (None, "", {}):
                found.append(here)
            found.extend(_keys_anywhere(item, wanted, here))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found.extend(_keys_anywhere(item, wanted, f"{path}[{index}]"))
    return found


def _nemochonk_eval_tasks():
    from dataclasses import asdict

    from reference_config.evals.eval_config import ALL_EVAL_CONFIGS

    weights = {
        w for w, _, impl, _ in _mistral_tokenizer_rows() if impl == "nemochonk_nano_qb2"
    }
    assert weights
    tasks = []
    for repo in sorted(weights):
        assert repo in ALL_EVAL_CONFIGS, repo
        tasks.extend(asdict(task) for task in ALL_EVAL_CONFIGS[repo].tasks)
    return tasks


def test_nemochonk_evals_send_no_chat_template_kwargs():
    """Release run 51008042448: every TB 2.1 and SWE-V trial got the Mistral-tokenizer 400."""
    offending = {}
    for task in _nemochonk_eval_tasks():
        paths = _keys_anywhere(task, {"chat_template", "chat_template_kwargs"})
        if task.get("thinking") is not None:
            paths.append("thinking")
        if paths:
            offending[task["task_name"]] = paths
    assert not offending, offending


def test_nemochonk_evals_ask_for_max_reasoning():
    efforts = {}
    for task in _nemochonk_eval_tasks():
        config = task.get("agentic_eval_config") or {}
        agent = config.get("agent_kwargs") or {}
        if task["task_name"] == "terminal_bench_2_1":
            effort = agent["llm_kwargs"]["extra_body"]["reasoning_effort"]
        elif task["task_name"] == "swe_bench_verified":
            effort = agent["config"]["model"]["model_kwargs"]["extra_body"][
                "reasoning_effort"
            ]
        else:
            effort = task["gen_kwargs"]["reasoning_effort"]
        efforts[task["task_name"]] = effort
    assert efforts == {
        "r1_gpqa_diamond": "max",
        "terminal_bench_2_1": "max",
        "swe_bench_verified": "max",
    }
