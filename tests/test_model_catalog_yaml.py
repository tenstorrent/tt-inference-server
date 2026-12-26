# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

import json
from dataclasses import replace

from workflows.utils import get_repo_root_path
from workflows.model_spec import (
    DeviceModelSpec,
    KnownIssue,
    ModelSpecTemplate,
    SystemRequirements,
    VersionRequirement,
    _IMPL_REGISTRY,
    _build_device_model_spec,
    _build_system_requirements,
    _build_template,
    blaze_impl,
    get_model_spec_map,
    load_templates_from_yaml,
    quetzal_impl,
    tt_transformers_impl,
)
from workflows.workflow_types import (
    DeviceTypes,
    InferenceEngine,
    ModelStatusTypes,
    ModelType,
    VersionMode,
    WorkflowType,
)


def test_impl_registry_is_populated():
    """Every ImplSpec instance defined at module scope must be in _IMPL_REGISTRY."""
    assert _IMPL_REGISTRY["tt_transformers"] is tt_transformers_impl
    assert _IMPL_REGISTRY["quetzal"] is quetzal_impl
    assert _IMPL_REGISTRY["blaze"] is blaze_impl
    # impl_id of each registry entry must match its key
    for impl_id, impl in _IMPL_REGISTRY.items():
        assert impl.impl_id == impl_id


def test_build_system_requirements_full():
    out = _build_system_requirements(
        {
            "firmware": {"specifier": ">=19.2.0", "mode": "STRICT"},
            "kmd": {"specifier": ">=2.5.0", "mode": "SUGGESTED"},
        }
    )
    assert isinstance(out, SystemRequirements)
    assert out.firmware == VersionRequirement(
        specifier=">=19.2.0", mode=VersionMode.STRICT
    )
    assert out.kmd == VersionRequirement(
        specifier=">=2.5.0", mode=VersionMode.SUGGESTED
    )


def test_build_system_requirements_none_returns_none():
    assert _build_system_requirements(None) is None


def test_build_device_model_spec_with_known_issues_and_overrides():
    spec = _build_device_model_spec(
        {
            "device": "T3K",
            "max_concurrency": 32,
            "max_context": 32768,
            "default_impl": True,
            "vllm_args": {
                "data_parallel_size": 4,
                "limit-mm-per-prompt": '{"image": 1}',
            },
            "override_tt_config": {"trace_region_size": 90000000},
            "env_vars": {
                "TT_MM_THROTTLE_PERF": 5,
                "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
            },
            "known_issues": [
                {
                    "workflow_type": "EVALS",
                    "reason": "broken on this device",
                    "task_name": "ifeval",
                },
            ],
        }
    )
    assert isinstance(spec, DeviceModelSpec)
    assert spec.device == DeviceTypes.T3K
    assert spec.vllm_args["data_parallel_size"] == 4
    assert spec.override_tt_config["trace_region_size"] == 90000000
    assert spec.known_issues == [
        KnownIssue(
            workflow_type=WorkflowType.EVALS,
            reason="broken on this device",
            task_name="ifeval",
        ),
    ]


def test_catalog_device_spec_accepts_perf_targets_map():
    """The tiers are settable per device; the reference numbers are not.

    `perf_targets_map` says what fraction of theoretical counts as passing, which
    is a property of the stack on that board. `perf_reference` is the theoretical
    number itself, a property of the model and the hardware, so it is derived and
    rejected here. Keeping both readable in one place because the pair is easy to
    confuse.
    """
    spec = _build_device_model_spec(
        {
            "device": "P300X2",
            "max_concurrency": 16,
            "max_context": 1024,
            "perf_targets_map": {"complete": 0.30},
        }
    )
    assert spec.perf_targets_map == {"complete": 0.30}


def test_catalog_device_spec_rejects_explicit_performance_reference():
    with pytest.raises(ValueError, match="must not define perf_reference"):
        _build_device_model_spec(
            {
                "device": "N150",
                "max_concurrency": 1,
                "max_context": 1024,
                "perf_reference": [],
            }
        )


def test_expansion_carries_every_catalog_device_field_but_perf_reference():
    """Expansion may substitute the derived field and nothing else.

    ``image_benchmark_num_batches`` was configurable in the catalog for a month
    without reaching the runtime spec, because expansion rebuilt the device spec
    from a hand-written field list. Compare against the whole catalog spec so a
    field added later cannot be dropped the same way.
    """
    template = _build_template(
        {
            "weights": ["Qwen/Qwen3-8B"],
            "impl": "tt_transformers",
            "inference_engine": "VLLM",
            "device_model_specs": [
                {
                    "device": "N150",
                    "max_concurrency": 32,
                    "max_context": 32768,
                    "default_impl": True,
                    "image_benchmark_num_batches": 7,
                    "eval_max_retries": 1,
                    "tensor_cache_timeout": 60.0,
                },
            ],
        },
        "dev",
    )
    catalog_spec = template.device_model_specs[0]

    runtime_spec = template.expand_to_specs()[0].device_model_spec

    assert runtime_spec.image_benchmark_num_batches == 7
    # ModelSpec.__post_init__ adds the weight to the runtime spec's vllm_args,
    # so check that one separately. Blanking it on both sides lets __post_init__
    # rebuild the same derived args and leaves every other field comparable.
    assert runtime_spec.vllm_args == {
        **catalog_spec.vllm_args,
        "model": "Qwen/Qwen3-8B",
    }
    assert replace(runtime_spec, vllm_args={}, perf_reference=[]) == replace(
        catalog_spec, vllm_args={}, perf_reference=[]
    )


def test_build_template_resolves_all_enum_and_impl_references():
    template = _build_template(
        {
            "weights": ["Qwen/Qwen3-8B"],
            "impl": "tt_transformers",
            "version": "0.10.0",
            "tt_metal_commit": "abc1234",
            "vllm_commit": "def5678",
            "inference_engine": "VLLM",
            "device_model_specs": [
                {
                    "device": "N150",
                    "max_concurrency": 32,
                    "max_context": 32768,
                    "default_impl": True,
                },
            ],
            "status": "FUNCTIONAL",
            "model_type": "LLM",
            "supported_modalities": ["text"],
            "env_vars": {"VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1"},
            "metadata": {"Qwen/Qwen3-8B": {"reasoning_parser_name": "qwen3"}},
        }
    )
    assert isinstance(template, ModelSpecTemplate)
    assert template.impl is _IMPL_REGISTRY["tt_transformers"]
    assert template.inference_engine == InferenceEngine.VLLM.value
    assert template.status == ModelStatusTypes.FUNCTIONAL
    assert template.model_type == ModelType.LLM
    assert template.device_model_specs[0].device == DeviceTypes.N150


def test_load_templates_from_yaml_roundtrip(tmp_path):
    # prod/ dir so the pins below are accepted (env selects ProdModelSpecTemplate)
    prod_dir = tmp_path / "prod"
    prod_dir.mkdir()
    yaml_path = prod_dir / "tiny.yaml"
    yaml_path.write_text(
        """
templates:
  - weights: [Qwen/Qwen3-8B]
    impl: tt_transformers
    version: "0.10.0"
    tt_metal_commit: abc1234
    vllm_commit: def5678
    inference_engine: VLLM
    device_model_specs:
      - device: N150
        max_concurrency: 32
        max_context: 32768
        default_impl: true
    status: FUNCTIONAL
""".strip()
    )
    templates = load_templates_from_yaml(yaml_path)
    assert len(templates) == 1
    assert templates[0].weights == ["Qwen/Qwen3-8B"]
    assert templates[0].impl is _IMPL_REGISTRY["tt_transformers"]


import pytest


def _write_catalog(tmp_path, env, extra_fields):
    """Write a one-template catalog under tmp_path/<env>/x.yaml.

    extra_fields is rendered as additional 4-space-indented template keys.
    """
    d = tmp_path / env
    d.mkdir(parents=True)
    p = d / "x.yaml"
    lines = "".join(f"    {k}: {v}\n" for k, v in extra_fields.items())
    p.write_text(
        "templates:\n"
        "  - weights: [Qwen/Qwen3-8B]\n"
        "    impl: tt_transformers\n"
        "    inference_engine: VLLM\n"
        f"{lines}"
        "    device_model_specs:\n"
        "      - {device: N150, max_concurrency: 1, max_context: 1024, default_impl: true}\n"
    )
    return p


def test_prod_catalog_requires_tt_metal_commit_and_version(tmp_path):
    # Missing both -> ProdModelSpecTemplate construction fails for both.
    p = _write_catalog(tmp_path, "prod", {})
    with pytest.raises(ValueError, match=r"tt_metal_commit.*version"):
        load_templates_from_yaml(p)
    # Both present -> loads.
    p2 = _write_catalog(
        tmp_path / "ok", "prod", {"tt_metal_commit": "abc1234", "version": '"0.10.0"'}
    )
    assert len(load_templates_from_yaml(p2)) == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("tt_metal_commit", "abc1234"),
        ("vllm_commit", "def5678"),
        ("version", '"0.10.0"'),
    ],
)
def test_dev_catalog_forbids_pinning_fields(tmp_path, field, value):
    # The dev base template has no pin fields, so setting one is an unexpected kwarg.
    p = _write_catalog(tmp_path, "dev", {field: value})
    with pytest.raises(ValueError, match=rf"unexpected keyword argument '{field}'"):
        load_templates_from_yaml(p)


@pytest.mark.parametrize(
    "value",
    [
        '"ghcr.io/x/y:latest"',
        '"ghcr.io/x/y@sha256:not-a-digest"',
        '"ghcr.io/x/y@sha256:' + "a" * 63 + '"',
    ],
)
def test_dev_catalog_rejects_mutable_or_malformed_docker_image(tmp_path, value):
    p = _write_catalog(tmp_path, "dev", {"docker_image": value})
    with pytest.raises(ValueError, match="immutable OCI repo@sha256 digest"):
        load_templates_from_yaml(p)


def test_dev_catalog_accepts_immutable_docker_image(tmp_path):
    image = "ghcr.io/x/y@sha256:" + "a" * 64
    p = _write_catalog(tmp_path, "dev", {"docker_image": f'"{image}"'})
    template = load_templates_from_yaml(p)[0]
    assert template.docker_image == image
    assert template.image_pinned is True
    assert template.expand_to_specs()[0].docker_image == image


def test_dev_catalog_without_pinning_fields_loads(tmp_path):
    p = _write_catalog(tmp_path, "dev", {})
    templates = load_templates_from_yaml(p)
    assert len(templates) == 1
    # dev (base) template carries no source/build release pins.
    assert not hasattr(templates[0], "tt_metal_commit")
    assert not hasattr(templates[0], "version")
    assert templates[0].docker_image is None
    # expanded spec has them as None and skips docker/code-link synthesis.
    spec = templates[0].expand_to_specs()[0]
    assert spec.tt_metal_commit is None
    assert spec.version is None
    assert spec.docker_image is None
    assert spec.code_link is None


MODEL_SPECS_DIR = get_repo_root_path() / "workflows" / "model_specs"
EXPECTED_CATALOG_ENVS = ("prod", "dev")
EXPECTED_CATALOG_FILES = (
    "llm.yaml",
    "vlm.yaml",
    "video.yaml",
    "image.yaml",
    "audio_tts.yaml",
    "embedding.yaml",
    "cnn.yaml",
)


@pytest.mark.parametrize("env", EXPECTED_CATALOG_ENVS)
def test_all_expected_catalog_files_exist(env):
    found = {p.name for p in (MODEL_SPECS_DIR / env).glob("*.yaml")}
    missing = set(EXPECTED_CATALOG_FILES) - found
    assert not missing, f"Missing catalog YAML files in {env}/: {missing}"


@pytest.mark.parametrize(
    "env,yaml_name",
    [(env, name) for env in EXPECTED_CATALOG_ENVS for name in EXPECTED_CATALOG_FILES],
)
def test_catalog_yaml_loads_and_every_template_expands(env, yaml_name):
    """Each per-category catalog YAML (in each env) must load and every
    template must expand to >=1 spec. Surfaces typos and missing-field errors
    with a per-env, per-file, per-template assertion message instead of one
    opaque import-time exception.
    """
    templates = load_templates_from_yaml(MODEL_SPECS_DIR / env / yaml_name)
    assert templates, f"{env}/{yaml_name} produced zero templates"
    for t in templates:
        specs = t.expand_to_specs()
        assert specs, f"{env}/{yaml_name}: template {t.weights} expanded to zero specs"


def test_multiweight_dev_templates_define_stable_display_name():
    for yaml_name in EXPECTED_CATALOG_FILES:
        templates = load_templates_from_yaml(MODEL_SPECS_DIR / "dev" / yaml_name)
        for template in templates:
            if len(template.weights) > 1:
                expected = template.weights[0].split("/")[-1]
                assert template.model_display_name == expected, (
                    f"dev/{yaml_name}: multiweight template {template.weights!r} "
                    f"must define model_display_name={expected!r}"
                )


@pytest.mark.parametrize("env", EXPECTED_CATALOG_ENVS)
def test_catalog_environment_has_unambiguous_expanded_identities(env):
    """Validate identities across category-file boundaries within one environment."""
    templates = [
        template
        for yaml_name in EXPECTED_CATALOG_FILES
        for template in load_templates_from_yaml(MODEL_SPECS_DIR / env / yaml_name)
    ]
    expanded_count = sum(len(template.expand_to_specs()) for template in templates)

    assert len(get_model_spec_map(templates)) == expanded_count


def test_diffusiongemma_dev_spec_matches_validated_256k_contract():
    templates = load_templates_from_yaml(MODEL_SPECS_DIR / "dev" / "llm.yaml")
    template = next(
        t for t in templates if t.weights == ["google/diffusiongemma-26B-A4B-it"]
    )
    spec = template.expand_to_specs()[0]
    device_spec = spec.device_model_spec

    assert device_spec.max_context == 262144
    assert device_spec.max_concurrency == 1
    assert device_spec.vllm_args["block_size"] == "64"
    assert device_spec.vllm_args["max_model_len"] == "262144"
    assert device_spec.vllm_args["max_num_batched_tokens"] == "262144"
    assert device_spec.vllm_args["max_num_seqs"] == "1"
    assert (
        device_spec.vllm_args["default-chat-template-kwargs"]
        == '{"enable_thinking": true}'
    )
    # vLLM 0.24 makes the DiffusionGemma parser effective, but lm-eval only
    # scores message.content. Keep scored serving parser-off so a final boxed
    # answer cannot be moved exclusively into message.reasoning.
    assert "reasoning-parser" not in device_spec.vllm_args
    assert "reasoning_parser_name" not in spec.metadata
    assert spec.metadata["output_block_size"] == 256
    assert (
        spec.metadata["max_effective_input_tokens"]
        == device_spec.max_context - spec.metadata["output_block_size"]
    )
    assert spec.has_builtin_warmup is True

    env = device_spec.env_vars
    assert env["DG_UPFRONT_CAPTURE"] == "1"
    assert env["DG_MODEL_OWNED_HYBRID_KV"] == "1"
    assert env["DG_UPFRONT_COARSE_PREFILL_BUCKETS"] == "1"
    assert env["DG_UPFRONT_LAZY_PREFILL_RECAPTURE"] == "1"
    assert env["DG_PREFILL_FIXED_CHUNKS"] == "1"
    assert env["DG_PREFILL_CHUNK_SIZE"] == "4096"
    assert env["DG_PREFILL_RAGGED_CHUNK"] == "1024"
    assert env["DG_DENOISE_REVEAL_PMAX"] == "262144"
    assert env["DG_UPFRONT_PREFILL_WARMUP_LENS"] == "32,64,96"
    assert env["DISABLE_METAL_OP_TIMEOUT"] == "1"
    assert int(env["DG_TRACE_REGION_SIZE"]) == 3758096384
    additional_config = json.loads(device_spec.vllm_args["additional_config"])
    assert additional_config == {
        "tt": {
            "sample_on_device_mode": "all",
            "enable_model_warmup": True,
            "trace_mode": "all",
            "trace_region_size": 3758096384,
        }
    }
    assert (
        int(env["DG_TRACE_REGION_SIZE"]) == additional_config["tt"]["trace_region_size"]
    )


def test_super_cluster_dev_llm_templates_use_blaze_impl():
    templates = load_templates_from_yaml(MODEL_SPECS_DIR / "dev" / "llm.yaml")
    super_cluster = [
        t
        for t in templates
        if any(d.device == DeviceTypes.SUPER_CLUSTER for d in t.device_model_specs)
    ]
    assert super_cluster, "expected SUPER_CLUSTER templates in dev/llm.yaml"
    for template in super_cluster:
        assert template.impl is blaze_impl, (
            f"{template.weights} on SUPER_CLUSTER must use impl blaze, "
            f"got {template.impl.impl_id}"
        )


def test_llama_qb2_catalog_preserves_default_and_shared_pool():
    specs = get_model_spec_map(
        load_templates_from_yaml(
            get_repo_root_path() / "workflows/model_specs/dev/llm.yaml"
        )
    )
    choices = [
        s
        for s in specs.values()
        if s.hf_model_repo == "meta-llama/Llama-3.1-8B-Instruct"
        and s.device_type == DeviceTypes.P300X2
        and s.inference_engine == InferenceEngine.VLLM.value
    ]
    assert [s.impl.impl_id for s in choices if s.device_model_spec.default_impl] == [
        "tt_transformers"
    ]
    spec = next(s for s in choices if s.impl.impl_id == "llama31_8b_qb2")
    assert spec.impl.impl_name == "llama31-8b-qb2"
    assert spec.impl.code_path == "models/demos/llama31_8b_qb2"
    device = spec.device_model_spec
    assert device.max_concurrency == 32
    assert device.max_context == device.max_tokens_all_users == 131072
    assert device.env_vars["MESH_DEVICE"] == "P300x2"
    assert device.known_issues == []
    assert spec.has_builtin_warmup


def test_qwen38_mtp_dev_spec_keeps_k_and_verify_rows_consistent():
    specs = get_model_spec_map(
        load_templates_from_yaml(MODEL_SPECS_DIR / "dev" / "llm.yaml")
    )
    mtp = {
        s.device_type: s
        for s in specs.values()
        if s.impl.impl_id == "qwen36_blackhole_mtp"
    }
    assert set(mtp) == {DeviceTypes.P150X8, DeviceTypes.BLACKHOLE_GALAXY}
    for spec in mtp.values():
        args = spec.device_model_spec.vllm_args
        k = json.loads(args["speculative_config"])["num_speculative_tokens"]
        # Qwen36MTPContractForCausalLM takes K from QWEN36_SPEC_K, verifies at most
        # 32 rows of max_num_seqs x (K + 1), chains verifies under asynchronous
        # scheduling on P150X8 (synchronous with DP), serves one image and one video
        # per request up to the warmed vision size, and samples on the device.
        assert int(spec.env_vars["QWEN36_SPEC_K"]) == k
        assert int(args["max_num_seqs"]) * (k + 1) <= 32
        if spec.device_type == DeviceTypes.P150X8:
            assert (
                args["async-scheduling"] is True and "no-async-scheduling" not in args
            )
        else:
            assert (
                args["no-async-scheduling"] is True and "async-scheduling" not in args
            )
        assert "language-model-only" not in args
        assert json.loads(args["limit-mm-per-prompt"]) == {"image": 1, "video": 1}
        assert json.loads(args["mm-processor-kwargs"]) == {"max_pixels": 1048576}
        assert spec.supported_modalities == ["text", "image", "video"]
        tt_config = json.loads(args["additional_config"])["tt"]
        assert tt_config["sample_on_device_mode"] == "decode_only"
    p150x8 = mtp[DeviceTypes.P150X8]
    assert p150x8.device_model_spec.max_tokens_all_users == int(
        p150x8.env_vars["QWEN36_MAX_TOKENS_ALL_USERS"]
    )
    galaxy = mtp[DeviceTypes.BLACKHOLE_GALAXY].device_model_spec
    assert galaxy.vllm_args["data_parallel_size"] == 4
    assert galaxy.max_tokens_all_users == 4 * int(
        mtp[DeviceTypes.BLACKHOLE_GALAXY].env_vars["QWEN36_MAX_TOKENS_ALL_USERS"]
    )


def test_performance_references_are_scoped_to_implementation(monkeypatch):
    from workflows import model_spec

    common = {"isl": 128, "osl": 128, "max_concurrency": 1, "num_prompts": 8}
    monkeypatch.setattr(
        model_spec,
        "model_performance_reference",
        {
            "test/model": {
                "p300x2": [
                    {**common, "targets": {"measured": {"tput_user": 10.0}}},
                    {
                        **common,
                        "impl": "llama31_8b_qb2",
                        "targets": {
                            "measured": {"tput_user": 130.0, "tolerance": 0.05}
                        },
                    },
                ]
            }
        },
    )

    def rates(impl):
        refs = model_spec.get_perf_reference_map("test/model", {}, impl_id=impl)
        return [r.targets["target"].tput_user for r in refs[DeviceTypes.P300X2]]

    assert rates("tt_transformers") == [10.0]
    assert rates(None) == [10.0]
    assert rates("llama31_8b_qb2") == [10.0, 130.0]


@pytest.mark.parametrize(
    "weights, runner, adapter_repo, adapter_file, served, skipped",
    [
        (
            "MiniMaxAI/MiniMax-H3-FL2VA-LightX2V",
            "tt-minimax-h3-fl2va-lightx2v",
            "lightx2v/Minimax-h3-Turbo",
            "minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors",
            "transformer",
            "transformer_ref",
        ),
        (
            "MiniMaxAI/MiniMax-H3-Ref2VA-LightX2V",
            "tt-minimax-h3-ref2va-lightx2v",
            "lightx2v/Minimax-h3-Turbo",
            "minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors",
            "transformer_ref",
            "transformer",
        ),
        (
            "MiniMaxAI/MiniMax-H3-FL2VA-HyperFlow",
            "tt-minimax-h3-fl2va-hyperflow",
            "VideoRebirthAI/hyperflow",
            "minimax_h3_hyperflow_8step_v1.0.safetensors",
            "transformer",
            "transformer_ref",
        ),
        (
            "MiniMaxAI/MiniMax-H3-Ref2VA-HyperFlow",
            "tt-minimax-h3-ref2va-hyperflow",
            "VideoRebirthAI/hyperflow",
            "minimax_h3_hyperflow_8step_v1.0.safetensors",
            "transformer_ref",
            "transformer",
        ),
    ],
)
def test_minimax_h3_adapter_dev_spec_serves_its_runner(
    weights, runner, adapter_repo, adapter_file, served, skipped
):
    templates = load_templates_from_yaml(MODEL_SPECS_DIR / "dev" / "video.yaml")
    template = next(t for t in templates if t.weights == [weights])
    (spec,) = (
        s
        for s in template.expand_to_specs()
        if s.device_type == DeviceTypes.BLACKHOLE_GALAXY
    )

    # MODEL in the container is the weights basename; each runner accepts only its own name.
    assert spec.model_name == weights.split("/")[1]
    assert spec.hf_weights_repo == "MiniMaxAI/MiniMax-H3"
    assert spec.device_model_spec.max_concurrency == 1

    env = spec.env_vars
    assert env["MODEL_RUNNER"] == runner
    assert "MODEL_WEIGHTS_DIR" not in env
    weights_dir = f"/home/container_app_user/cache_root/weights/{spec.model_name}"
    assert env["MINIMAX_H3_MODEL_PATH"] == weights_dir

    # The adapter path the runner reads is where setup_host puts the extra file.
    (adapter,) = spec.metadata["hf_extra_files"]
    assert adapter["repo"] == adapter_repo
    assert adapter["filename"] == adapter_file
    assert env["MINIMAX_H3_LORA_PATH"] == (
        f"{weights_dir}/{adapter['local_subdir']}/{adapter['filename']}"
    )
    # Under --host-hf-cache run.py mounts the file from its own cache entry and sets the
    # variable the entry names, which is the one the runner reads.
    assert adapter["env_var"] == "MINIMAX_H3_LORA_PATH"
    # The pipeline defaults steps and shifts to the adapter; an env override would desync them.
    for pinned in (
        "MINIMAX_H3_NUM_INFERENCE_STEPS",
        "MINIMAX_H3_VIDEO_SHIFT",
        "MINIMAX_H3_AUDIO_SHIFT",
        "MINIMAX_H3_LORA_STRENGTH",
    ):
        assert pinned not in env

    # Each task loads one 66 GB transformer partition and never reads the other.
    excludes = spec.metadata["hf_download_excludes"]
    assert {"FL2VA/*", "Ref2VA/*", f"{skipped}/*"} <= set(excludes)
    assert f"{served}/*" not in excludes
    assert f"{served}/config.json" in spec.metadata["hf_required_globs"]

    # A start with converted weights reads the config of the served transformer only, and
    # the kernel variables the spec names are ones it sets.
    prebuilt = spec.metadata["prebuilt_artifacts"]
    assert f"{served}/config.json" in prebuilt["original_files"]
    assert not any(skipped in path.split("/") for path in prebuilt["original_files"])
    assert prebuilt["original_folders"][0] == served
    assert skipped not in prebuilt["original_folders"]
    assert set(prebuilt["kernel_build_env"]) <= set(env)


def _endpoint_template(endpoint):
    return _build_template(
        {
            "weights": ["openai/gpt-oss-20b"],
            "impl": "gpt_oss",
            "inference_engine": "VLLM",
            "device_model_specs": [
                {
                    "device": "P300X2",
                    "max_concurrency": 1,
                    "max_context": 131072,
                    "default_impl": True,
                    "benchmark_endpoint": endpoint,
                },
            ],
        },
        "dev",
    )


def test_benchmark_endpoint_reaches_the_runtime_spec():
    runtime_spec = _endpoint_template("completions").expand_to_specs()[0]
    assert runtime_spec.device_model_spec.benchmark_endpoint == "completions"


def test_benchmark_endpoint_rejects_unknown_values():
    with pytest.raises(ValueError, match="benchmark_endpoint"):
        _endpoint_template("responses")


def _minimax_h3_fasth3_dev_spec(weights):
    templates = load_templates_from_yaml(MODEL_SPECS_DIR / "dev" / "video.yaml")
    template = next(t for t in templates if t.weights == [weights])
    (spec,) = template.expand_to_specs()
    assert spec.device_type == DeviceTypes.BLACKHOLE_GALAXY
    assert spec.model_name == weights.split("/")[1]
    assert spec.hf_weights_repo == "MiniMaxAI/MiniMax-H3"
    assert "MODEL_WEIGHTS_DIR" not in spec.env_vars
    weights_dir = f"/home/container_app_user/cache_root/weights/{spec.model_name}"
    assert spec.env_vars["MINIMAX_H3_MODEL_PATH"] == weights_dir
    return spec, weights_dir


def test_minimax_h3_t2va_fasth3_dev_spec_names_its_adapter_file():
    spec, weights_dir = _minimax_h3_fasth3_dev_spec("MiniMaxAI/MiniMax-H3-T2VA-FastH3")
    env = spec.env_vars
    assert env["MODEL_RUNNER"] == "tt-minimax-h3-t2va-fasth3"
    # The adapter path the runner reads is where setup_host puts the extra file.
    (adapter,) = spec.metadata["hf_extra_files"]
    assert adapter["repo"] == "FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA"
    assert env["MINIMAX_H3_LORA_PATH"] == (
        f"{weights_dir}/{adapter['local_subdir']}/{adapter['filename']}"
    )
    assert "transformer_ref/*" in spec.metadata["hf_download_excludes"]
    assert "transformer/config.json" in spec.metadata["hf_required_globs"]


def test_minimax_h3_fasth3_omni_dev_spec_names_its_export_directory():
    spec, weights_dir = _minimax_h3_fasth3_dev_spec(
        "MiniMaxAI/MiniMax-H3-Ref2VA-FastH3-Omni"
    )
    env = spec.env_vars
    assert env["MODEL_RUNNER"] == "tt-minimax-h3-ref2va-fasth3-omni"
    assert "MINIMAX_H3_LORA_PATH" not in env
    # Every file of the export lands under the directory the runner reads.
    extras = spec.metadata["hf_extra_files"]
    assert {e["repo"] for e in extras} == {"FastVideo/FastVideo-FastH3-Omni-8-Step-V1"}
    (subdir,) = {e["local_subdir"] for e in extras}
    assert env["MINIMAX_H3_PDD_EXPORT"] == f"{weights_dir}/{subdir}"
    names = {e["filename"] for e in extras}
    assert {
        "fastvideo_inference.json",
        "transformer_ref/config.json",
        "transformer_ref/diffusion_pytorch_model.safetensors.index.json",
    } <= names
    assert sum(name.endswith(".safetensors") for name in names) == 14
    # The export replaces both transformers of the base repo.
    excludes = spec.metadata["hf_download_excludes"]
    assert {"transformer/*", "transformer_ref/*"} <= set(excludes)
    assert not any(
        glob.startswith("transformer") for glob in spec.metadata["hf_required_globs"]
    )


def test_device_profile_can_narrow_the_template_modalities():
    """``supported_modalities`` is template-wide; a device block that serves the
    text model only narrows it for that profile, the others keep the template's."""
    template = _build_template(
        {
            "weights": ["google/gemma-4-31B-it"],
            "impl": "tt_transformers",
            "inference_engine": "VLLM",
            "supported_modalities": ["text", "image", "video"],
            "device_model_specs": [
                {
                    "device": "N150",
                    "max_concurrency": 32,
                    "max_context": 32768,
                    "supported_modalities": ["text"],
                },
                {"device": "N300", "max_concurrency": 32, "max_context": 32768},
            ],
        },
        "dev",
    )
    specs = {s.device_type: s for s in template.expand_to_specs()}
    assert specs[DeviceTypes.N150].supported_modalities == ["text"]
    assert specs[DeviceTypes.N300].supported_modalities == ["text", "image", "video"]
    # The narrowing survives the JSON round trip the runtime reads the spec from.
    assert specs[DeviceTypes.N150].get_serialized_dict()["supported_modalities"] == [
        "text"
    ]
