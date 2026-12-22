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
