"""The QB2 specs served from tenstorrent/agentic-models: default impls and source links."""

from pathlib import Path

import pytest

from workflows.model_spec import (
    _IMPL_REGISTRY,
    AGENTIC_MODELS_INKLING_REVISION,
    AGENTIC_MODELS_QB2_REVISION,
    DeviceModelSpec,
    ImplSpec,
    ProdModelSpecTemplate,
    generate_code_link,
    load_templates_from_yaml,
    resolve_model_spec,
)
from workflows.workflow_types import DeviceTypes, InferenceEngine

DEV_LLM_SPECS_PATH = (
    Path(__file__).resolve().parents[2]
    / "workflows"
    / "model_specs"
    / "dev"
    / "llm.yaml"
)
AGENTIC_MODELS_URL = "https://github.com/tenstorrent/agentic-models"

# impl_id -> (HF repo, default on P300X2). An impl that would take the P300X2 default
# from an existing implementation of its model is selectable with --impl only; one that
# is its model's only P300X2 implementation is the default.
QB2_IMPLS = {
    "gemma4_12b_qb2": ("google/gemma-4-12B-it", False),
    "qwen36_27b_qb2": ("Qwen/Qwen3.6-27B", False),
    "qwen36_35b_a3b_qb2": ("Qwen/Qwen3.6-35B-A3B", True),
    "ornith15_9b_qb2": ("ornith-ai/Ornith-1.5-9B", True),
    "ornith15_35b_a3b_qb2": ("ornith-ai/Ornith-1.5-35B-A3B", True),
    "nemotron35_lightning_qb2": (
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        True,
    ),
    "k2_horizon_mova_qb2": ("IFM/K2-Horizon-MoVA-36B-A4B", True),
    "inkling2_mini_qb2": ("thinkingmachines/Inkling-2-Mini", True),
}
# Packages merged after AGENTIC_MODELS_QB2_REVISION link at their own revision.
OWN_REVISION = {"inkling2_mini_qb2": AGENTIC_MODELS_INKLING_REVISION}


def _p300x2_specs():
    return [
        spec
        for template in load_templates_from_yaml(DEV_LLM_SPECS_PATH)
        for spec in template.expand_to_specs()
        if spec.device_type == DeviceTypes.P300X2
        and spec.inference_engine == InferenceEngine.VLLM.value
    ]


@pytest.mark.parametrize("impl_id", sorted(QB2_IMPLS))
def test_qb2_impl_is_default_only_where_it_is_the_only_impl(impl_id):
    repo, default = QB2_IMPLS[impl_id]
    specs = [s for s in _p300x2_specs() if s.hf_model_repo == repo]
    qb2 = next(s for s in specs if s.impl.impl_id == impl_id)
    others = [s for s in specs if s.impl.impl_id != impl_id]
    assert qb2.device_model_spec.default_impl is default
    assert default is (not others)
    # The model's default leaf is unchanged and the QB2 impl stays selectable.
    resolved = resolve_model_spec(specs, model=repo, device="p300x2")
    assert resolved.impl.impl_id == (impl_id if default else others[0].impl.impl_id)
    explicit = resolve_model_spec(
        specs, model=repo, device="p300x2", impl=qb2.impl.impl_name
    )
    assert explicit.impl.impl_id == impl_id


def test_p300x2_defaults_of_shared_models_are_the_existing_impls():
    defaults = {
        s.hf_model_repo: s.impl.impl_id
        for s in _p300x2_specs()
        if s.device_model_spec.default_impl
        and s.hf_model_repo in ("google/gemma-4-12B-it", "Qwen/Qwen3.6-27B")
    }
    assert defaults == {
        "google/gemma-4-12B-it": "tt_transformers",
        "Qwen/Qwen3.6-27B": "qwen36_blackhole",
    }


def test_agentic_models_impls_link_at_their_own_revision():
    agentic = {
        impl_id: impl
        for impl_id, impl in _IMPL_REGISTRY.items()
        if impl.repo_url == AGENTIC_MODELS_URL
    }
    assert set(agentic) == set(QB2_IMPLS)
    for impl_id, impl in agentic.items():
        assert impl.code_revision == OWN_REVISION.get(
            impl_id, AGENTIC_MODELS_QB2_REVISION
        )
    tt_metal = [
        impl
        for impl in _IMPL_REGISTRY.values()
        if impl.repo_url == "https://github.com/tenstorrent/tt-metal"
    ]
    assert tt_metal and all(impl.code_revision is None for impl in tt_metal)


def _spec(impl, tt_metal_commit):
    template = ProdModelSpecTemplate(
        impl=impl,
        version="0.0.0",
        tt_metal_commit=tt_metal_commit,
        vllm_commit="abc123",
        inference_engine=InferenceEngine.VLLM.value,
        device_model_specs=[
            DeviceModelSpec(
                device=DeviceTypes.P300X2,
                max_concurrency=32,
                max_context=131072,
                default_impl=True,
            )
        ],
        weights=["test/model-7B"],
        status="testing",
    )
    return template.expand_to_specs()[0]


def test_code_link_uses_the_impl_revision_else_tt_metal_commit():
    agentic = _IMPL_REGISTRY["qwen36_27b_qb2"]
    spec = _spec(agentic, tt_metal_commit="1234567890ab")
    assert spec.code_link == (
        f"{AGENTIC_MODELS_URL}/tree/{AGENTIC_MODELS_QB2_REVISION}/"
        "src/agentic_models/models/qwen3_6_27b/vllm"
    )
    tt_metal_impl = ImplSpec(
        impl_id="t",
        impl_name="t",
        repo_url="https://github.com/tenstorrent/tt-metal",
        code_path="models/demos/t",
    )
    assert _spec(tt_metal_impl, "1234567890ab").code_link == (
        "https://github.com/tenstorrent/tt-metal/tree/1234567890ab/models/demos/t"
    )
    assert tt_metal_impl.source_revision(None) is None
    assert agentic.source_revision("1234567890ab") == AGENTIC_MODELS_QB2_REVISION
    with pytest.raises(ValueError, match="revision is None"):
        generate_code_link("https://example.com/r", None, "p")
