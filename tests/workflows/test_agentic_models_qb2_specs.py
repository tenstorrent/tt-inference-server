"""The QB2 specs served from tenstorrent/agentic-models: default impls and source links."""

from pathlib import Path

import pytest

from workflows.model_spec import (
    _IMPL_REGISTRY,
    _build_template,
    AGENTIC_MODELS_HY41_FLASH_REVISION,
    AGENTIC_MODELS_INKLING_REVISION,
    AGENTIC_MODELS_MUSE_GLIMMER15_REVISION,
    AGENTIC_MODELS_QB2_REVISION,
    AGENTIC_MODELS_RELEASE_IMAGE,
    AGENTIC_MODELS_REPO_URL,
    DeviceModelSpec,
    ImplSpec,
    ProdModelSpecTemplate,
    generate_code_link,
    generate_default_docker_link,
    is_agentic_models_impl,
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
    # Hy4.1-flash links at its own agentic-models revision (its package lands after the shared one).
    "hy41_flash_qb2": ("tencent/Hy4.1-flash", True),
    # Nanbeige links at its own agentic-models revision (its package lands after the shared one).
    "nanbeige43_33b_qb2": ("Nanbeige/Nanbeige4.3-33B", True),
    # Inkling-2-Mini links at its own agentic-models revision (its package lands after the shared one).
    "inkling2_mini_qb2": ("thinkingmachines/Inkling-2-Mini", True),
    # NemoChonk links at its own agentic-models revision (its package is on tt-metal 57d4ca8d).
    "nemochonk_nano_qb2": ("mistralai/NemoChonk-Nano-95B-A7B-Preview", True),
    # Muse-Glimmer-1.5-30B links at its own agentic-models revision (its package lands after the shared one).
    "muse_glimmer15_30b_qb2": ("meta-models/Muse-Glimmer-1.5-30B", True),
}

# Single-card agentic-models impls: impl_id -> (HF repo, device, default on that device). Each links at
# its own agentic-models revision.
SINGLE_CARD_IMPLS = {
    "qwen4_35b_a3b_p300": ("Qwen/Qwen4-35B-A3B", DeviceTypes.P300, True),
    "gemma4_12b_p300": ("google/gemma-4-12B-it", DeviceTypes.P300, True),
    "gemma4_12b_p150": ("google/gemma-4-12B-it", DeviceTypes.P150, True),
}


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
    assert set(agentic) == set(QB2_IMPLS) | set(SINGLE_CARD_IMPLS)
    assert {
        impl.code_revision
        for impl_id, impl in agentic.items()
        if impl_id
        not in (
            "nanbeige43_33b_qb2",
            "inkling2_mini_qb2",
            "nemochonk_nano_qb2",
            "muse_glimmer15_30b_qb2",
        )
        and impl_id not in SINGLE_CARD_IMPLS
        and impl_id != "hy41_flash_qb2"
    } == {AGENTIC_MODELS_QB2_REVISION}
    assert agentic["hy41_flash_qb2"].code_revision == AGENTIC_MODELS_HY41_FLASH_REVISION
    assert agentic["inkling2_mini_qb2"].code_revision == AGENTIC_MODELS_INKLING_REVISION
    assert (
        agentic["muse_glimmer15_30b_qb2"].code_revision
        == AGENTIC_MODELS_MUSE_GLIMMER15_REVISION
    )
    tt_metal = [
        impl
        for impl in _IMPL_REGISTRY.values()
        if impl.repo_url == "https://github.com/tenstorrent/tt-metal"
    ]
    assert tt_metal and all(impl.code_revision is None for impl in tt_metal)


@pytest.mark.parametrize("impl_id", sorted(SINGLE_CARD_IMPLS))
def test_single_card_impl_is_default_only_where_it_is_the_only_impl(impl_id):
    repo, device, default = SINGLE_CARD_IMPLS[impl_id]
    specs = [
        spec
        for template in load_templates_from_yaml(DEV_LLM_SPECS_PATH)
        for spec in template.expand_to_specs()
        if spec.device_type == device
        and spec.inference_engine == InferenceEngine.VLLM.value
        and spec.hf_model_repo == repo
    ]
    ours = next(s for s in specs if s.impl.impl_id == impl_id)
    others = [s for s in specs if s.impl.impl_id != impl_id]
    assert ours.device_model_spec.default_impl is default
    assert default is (not others)
    resolved = resolve_model_spec(specs, model=repo, device=device.name.lower())
    assert resolved.impl.impl_id == impl_id
    assert is_agentic_models_impl(ours.impl)
    assert ours.impl.repo_url == AGENTIC_MODELS_URL
    assert (
        ours.impl.code_revision
        and ours.impl.code_revision != AGENTIC_MODELS_QB2_REVISION
    )


def _spec(impl, tt_metal_commit, **pins):
    template = ProdModelSpecTemplate(
        impl=impl,
        version="0.0.0",
        tt_metal_commit=tt_metal_commit,
        vllm_commit="abc123",
        **pins,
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


# --- the code commit of a released entry -----------------------------------------------
# The image is built from a newer agentic-models commit than the one the implementation
# names (tt-shield run 47450322398: image 4a7b956f, catalogue 3d720025, 15 commits
# apart; the gap grows with every new image). A release writes the image's commit
# into the entry, and the entry's link uses it.

IMAGE_CODE_COMMIT = "4a7b956f71de4390acbbdd2e31aacf0fb67d85e4"


def test_released_entry_links_the_code_its_image_was_built_from():
    agentic = _IMPL_REGISTRY["qwen36_27b_qb2"]

    released = _spec(
        agentic, tt_metal_commit="1234567890ab", code_revision=IMAGE_CODE_COMMIT
    )

    assert released.code_link == (
        f"{AGENTIC_MODELS_URL}/tree/{IMAGE_CODE_COMMIT}/"
        "src/agentic_models/models/qwen3_6_27b/vllm"
    )
    assert agentic.source_revision("1234567890ab", IMAGE_CODE_COMMIT) == (
        IMAGE_CODE_COMMIT
    )


def test_entry_without_its_own_code_commit_links_as_before():
    agentic = _IMPL_REGISTRY["qwen36_27b_qb2"]
    assert _spec(agentic, tt_metal_commit="1234567890ab").code_link == (
        f"{AGENTIC_MODELS_URL}/tree/{AGENTIC_MODELS_QB2_REVISION}/"
        "src/agentic_models/models/qwen3_6_27b/vllm"
    )
    assert agentic.source_revision("1234567890ab", None) == AGENTIC_MODELS_QB2_REVISION


_ENTRY = {
    "weights": ["Qwen/Qwen3.6-27B"],
    "impl": "qwen36_27b_qb2",
    "inference_engine": "VLLM",
    "device_model_specs": [
        {
            "device": "P300X2",
            "max_concurrency": 32,
            "max_context": 262144,
            "default_impl": True,
        }
    ],
}
_PINS = {
    "version": "0.28.0",
    "tt_metal_commit": "1234567890ab",
    "vllm_commit": "abc123",
}


def test_code_commit_is_read_from_a_released_catalogue_entry():
    template = _build_template(
        {**_ENTRY, **_PINS, "code_revision": IMAGE_CODE_COMMIT}, env="prod"
    )
    [spec] = template.expand_to_specs()
    assert f"/tree/{IMAGE_CODE_COMMIT}/" in spec.code_link


def test_code_commit_is_a_release_pin_a_dev_entry_cannot_set():
    """Like version and tt_metal_commit: a release writes it, nobody types it."""
    with pytest.raises(ValueError, match="code_revision"):
        _build_template({**_ENTRY, "code_revision": IMAGE_CODE_COMMIT}, env="dev")


# --- the release image name ---------------------------------------------------------
# An agentic-models implementation is released on the agentic-models image under its own
# package, never mixed with the vLLM image built from this repository.

AGENTIC_RELEASE_REPOSITORY = (
    "ghcr.io/tenstorrent/tt-inference-server/agentic-models-vllm-server"
)
VLLM_RELEASE_REPOSITORY = "ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64"
IMAGE_TT_METAL = "37178622051a06321789c9962d1c4b9b753a8131"


def test_agentic_models_impl_is_recognised_by_its_repository():
    assert AGENTIC_MODELS_REPO_URL == AGENTIC_MODELS_URL
    assert {
        impl_id
        for impl_id, impl in _IMPL_REGISTRY.items()
        if is_agentic_models_impl(impl)
    } == set(QB2_IMPLS) | set(SINGLE_CARD_IMPLS)
    assert not is_agentic_models_impl(None)


def test_agentic_models_impl_gets_the_agentic_release_image():
    agentic = _IMPL_REGISTRY["gemma4_12b_qb2"]
    link = generate_default_docker_link(
        "0.28.0",
        IMAGE_TT_METAL,
        "f6fe76b",
        inference_engine=InferenceEngine.VLLM.value,
        impl=agentic,
    )
    assert link == f"{AGENTIC_RELEASE_REPOSITORY}:0.28.0-37178622051a-f6fe76b"
    assert link.startswith(f"{AGENTIC_MODELS_RELEASE_IMAGE}:")


def test_other_impls_keep_their_release_image():
    tt_metal_impl = _IMPL_REGISTRY["tt_transformers"]
    expected = f"{VLLM_RELEASE_REPOSITORY}:0.28.0-37178622051a-f6fe76b"
    for kwargs in ({}, {"impl": None}, {"impl": tt_metal_impl}):
        assert (
            generate_default_docker_link(
                "0.28.0",
                IMAGE_TT_METAL,
                "f6fe76b",
                inference_engine=InferenceEngine.VLLM.value,
                **kwargs,
            )
            == expected
        )


def test_agentic_release_image_needs_a_vllm_commit():
    with pytest.raises(ValueError, match="vllm_commit"):
        generate_default_docker_link(
            "0.28.0", IMAGE_TT_METAL, None, impl=_IMPL_REGISTRY["gemma4_12b_qb2"]
        )


def test_prod_leaf_of_an_agentic_models_impl_names_the_agentic_release_image():
    agentic = _spec(_IMPL_REGISTRY["qwen36_27b_qb2"], tt_metal_commit=IMAGE_TT_METAL)
    assert (
        agentic.docker_image
        == f"{AGENTIC_RELEASE_REPOSITORY}:0.0.0-37178622051a-abc123"
    )
    built = _spec(_IMPL_REGISTRY["tt_transformers"], tt_metal_commit=IMAGE_TT_METAL)
    assert built.docker_image == f"{VLLM_RELEASE_REPOSITORY}:0.0.0-37178622051a-abc123"


# Environment the NemoChonk package reads without a default (os.environ[...] in agentic-models
# nemochonk_nano_95b_a7b_preview/vllm: serving/adapter.py, serving/burst*.py, tt/model.py). A missing one
# stops the engine at model load. NEMO_CACHE_DIR stands in for tt/model.py's $HF_HOME default: vLLM
# containers get no HF_HOME (spec_tests run 50900616681 stopped on KeyError: 'HF_HOME').
NEMOCHONK_REQUIRED_ENV = (
    "NEMO_BATCH_PROJECTION",
    "NEMO_KV_TOKENS",
    "NEMO_PREFILL_CHUNK",
    "NEMO_PACK_PREFILL",
    "NEMO_COALESCE_MS",
    "NEMO_BURST_HINT",
    "NEMO_CACHE_DIR",
)


def test_nemochonk_env_has_what_the_package_reads_without_a_default():
    template = next(
        t
        for t in load_templates_from_yaml(DEV_LLM_SPECS_PATH)
        if t.impl.impl_id == "nemochonk_nano_qb2"
    )
    env = template.expand_to_specs()[0].env_vars
    assert [name for name in NEMOCHONK_REQUIRED_ENV if not env.get(name)] == []
    # The packed experts (~90 GiB) live on the persistent cache_root volume, keyed by the pinned revision.
    assert env["NEMO_CACHE_DIR"] == (
        "/home/container_app_user/cache_root/tt-nemochonk/"
        "734979ee6f2e51b194a223139ce58b00f7a6dde2"
    )
