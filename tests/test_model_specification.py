#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import json
import re

import pytest

from workflows.model_spec import (
    MODEL_SPECS,
    MODEL_SPECS_SCHEMA_VERSION,
    VERSION,
    DeviceModelSpec,
    ImplSpec,
    KnownIssue,
    ModelSpec,
    ModelSpecTemplate,
    ProdModelSpecTemplate,
    VersionRequirement,
    export_model_specs_json,
    get_model_spec_map,
    resolve_model_spec,
    spec_templates,
    SystemRequirements,
)
from workflows.workflow_types import (
    DeviceTypes,
    InferenceEngine,
    ModelStatusTypes,
    VersionMode,
    WorkflowType,
)


@pytest.fixture
def sample_impl():
    """Sample implementation spec for testing."""
    return ImplSpec(
        impl_id="test-impl",
        impl_name="test-impl",
        repo_url="https://github.com/test/repo",
        code_path="models/test",
    )


@pytest.fixture
def sample_device_model_spec():
    """Sample device model spec for testing."""
    return DeviceModelSpec(
        device=DeviceTypes.N150,
        max_concurrency=16,
        max_context=64 * 1024,
        default_impl=True,
        tensor_cache_timeout=2400.0,
    )


class TestModelSpecTemplateSystem:
    """Tests for the ModelSpecTemplate system."""

    def test_template_creation_and_expansion(self, sample_impl):
        """Test template creation and expansion."""
        template = ProdModelSpecTemplate(
            impl=sample_impl,
            version="0.0.0",
            tt_metal_commit="v1.0.0",
            vllm_commit="abc123",
            inference_engine=InferenceEngine.VLLM.value,
            device_model_specs=[
                DeviceModelSpec(
                    device=DeviceTypes.N150,
                    max_concurrency=16,
                    max_context=64 * 1024,
                    default_impl=True,
                    tensor_cache_timeout=1800.0,
                ),
                DeviceModelSpec(
                    device=DeviceTypes.N300,
                    max_concurrency=32,
                    max_context=128 * 1024,
                    default_impl=False,
                    tensor_cache_timeout=3600.0,
                ),
            ],
            weights=["test/model-7B", "test/model-7B-Instruct"],
            status="testing",
        )

        # Verify template properties
        assert template.impl.impl_name == "test-impl"
        assert template.tt_metal_commit == "v1.0.0"
        assert len(template.weights) == 2
        assert template.status == "testing"

        # Test template expansion
        specs = template.expand_to_specs()
        assert len(specs) == 4  # 2 weights × 2 devices

        # Verify all specs are ModelSpec instances
        for spec in specs:
            assert isinstance(spec, ModelSpec)
            assert spec.impl == template.impl
            assert spec.status == "testing"
            expected_timeout = (
                1800.0 if spec.device_type == DeviceTypes.N150 else 3600.0
            )
            assert spec.device_model_spec.tensor_cache_timeout == expected_timeout

    def test_expand_to_specs_propagates_known_issues(self, sample_impl):
        known_issues = [
            KnownIssue(
                workflow_type=WorkflowType.BENCHMARKS,
                reason="GH#2600 - OOM on N150",
                task_name="isl-128_osl-1024_con-32",
            ),
            KnownIssue(
                workflow_type=WorkflowType.EVALS,
                reason="GH#2550 - eval harness crash",
            ),
        ]
        template = ProdModelSpecTemplate(
            impl=sample_impl,
            version="0.0.0",
            tt_metal_commit="v1.0.0",
            vllm_commit="abc123",
            inference_engine=InferenceEngine.VLLM.value,
            device_model_specs=[
                DeviceModelSpec(
                    device=DeviceTypes.N150,
                    max_concurrency=16,
                    max_context=8192,
                    known_issues=known_issues,
                ),
            ],
            weights=["test/model-7B"],
        )
        specs = template.expand_to_specs()
        assert len(specs) == 1
        expanded_issues = specs[0].device_model_spec.known_issues
        assert len(expanded_issues) == 2
        assert expanded_issues[0].workflow_type is WorkflowType.BENCHMARKS
        assert expanded_issues[0].task_name == "isl-128_osl-1024_con-32"
        assert expanded_issues[1].workflow_type is WorkflowType.EVALS
        assert expanded_issues[1].task_name is None

    def test_template_defaults(self, sample_impl):
        """The dev base template carries no release pins at all."""
        template = ModelSpecTemplate(
            impl=sample_impl,
            inference_engine=InferenceEngine.VLLM.value,
            device_model_specs=[
                DeviceModelSpec(
                    device=DeviceTypes.N150,
                    max_concurrency=32,
                    max_context=128 * 1024,
                )
            ],
            weights=["test/model"],
        )
        assert template.repacked == 0
        assert template.status == ModelStatusTypes.EXPERIMENTAL
        # Source/build release pins remain prod-only. Dev may carry a reviewed
        # immutable image digest, but has no image by default.
        assert not hasattr(template, "version")
        assert not hasattr(template, "tt_metal_commit")
        assert template.docker_image is None
        # Directly-constructed templates default to pinned so they are never
        # dropped from IMAGE_PINNED_MODEL_SPECS.
        assert template.image_pinned is True

    def test_prod_template_requires_version_and_tt_metal_commit(self, sample_impl):
        """ProdModelSpecTemplate enforces the release pins at construction."""
        kwargs = dict(
            impl=sample_impl,
            inference_engine=InferenceEngine.VLLM.value,
            device_model_specs=[
                DeviceModelSpec(
                    device=DeviceTypes.N150, max_concurrency=1, max_context=1024
                )
            ],
            weights=["test/model"],
        )
        with pytest.raises(TypeError):
            ProdModelSpecTemplate(**kwargs)  # missing version + tt_metal_commit
        prod = ProdModelSpecTemplate(version="0.1.0", tt_metal_commit="abc", **kwargs)
        assert prod.version == "0.1.0"
        assert prod.tt_metal_commit == "abc"
        assert prod.vllm_commit is None  # optional

    def test_build_template_sets_image_pinned_from_yaml_keys(self):
        """image_pinned reflects whether the entry sets `version` or `docker_image`:
        prod templates (which require version) are pinned; dev templates are not."""
        from workflows.model_spec import _IMPL_REGISTRY, _build_template

        base = {
            "weights": ["acme/Foo-7B"],
            "impl": next(iter(_IMPL_REGISTRY)),
            "inference_engine": "VLLM",
            "device_model_specs": [
                {"device": "N150", "max_concurrency": 16, "max_context": 8192}
            ],
        }

        # dev: no pins → not image-pinned
        assert _build_template(dict(base), env="dev").image_pinned is False
        dev_image = {
            **base,
            "docker_image": "ghcr.io/x/y@sha256:" + "a" * 64,
        }
        built_dev_image = _build_template(dev_image, env="dev")
        assert built_dev_image.image_pinned is True
        assert built_dev_image.docker_image == dev_image["docker_image"]
        # prod: version is required and present → image-pinned
        prod = {**base, "version": "0.10.0", "tt_metal_commit": "abc1234"}
        assert _build_template(prod, env="prod").image_pinned is True
        assert (
            _build_template(
                {**prod, "docker_image": "ghcr.io/x/y:1.0"}, env="prod"
            ).image_pinned
            is True
        )

    def test_system_requirement_template_level(self, sample_impl):
        """Test that SystemRequirements propagate correctly from templates and device specs."""
        template1 = ProdModelSpecTemplate(
            impl=sample_impl,
            version="0.0.0",
            tt_metal_commit="v1.0.0",
            vllm_commit="abc123",
            inference_engine=InferenceEngine.VLLM.value,
            system_requirements=SystemRequirements(
                firmware=VersionRequirement(
                    specifier=">=18.6.0",
                    mode=VersionMode.STRICT,
                ),
                kmd=VersionRequirement(
                    specifier=">=2.1.0",
                    mode=VersionMode.STRICT,
                ),
            ),
            device_model_specs=[
                DeviceModelSpec(
                    device=DeviceTypes.N150,
                    max_concurrency=32,
                    max_context=128 * 1024,
                )
            ],
            weights=["test/model-1"],
        )

        specs1 = template1.expand_to_specs()
        assert len(specs1) == 1
        assert specs1[0].system_requirements is not None
        assert specs1[0].system_requirements.firmware.specifier == ">=18.6.0"
        assert specs1[0].system_requirements.firmware.mode == VersionMode.STRICT
        assert specs1[0].system_requirements.kmd.specifier == ">=2.1.0"
        assert specs1[0].system_requirements.kmd.mode == VersionMode.STRICT

    def test_system_requirements_device_model_spec_level(self, sample_impl):
        template2 = ProdModelSpecTemplate(
            impl=sample_impl,
            version="0.0.0",
            tt_metal_commit="v1.1.0",
            vllm_commit="abc123",
            inference_engine=InferenceEngine.VLLM.value,
            device_model_specs=[
                DeviceModelSpec(
                    device=DeviceTypes.N150,
                    max_concurrency=32,
                    max_context=128 * 1024,
                    system_requirements=SystemRequirements(
                        firmware=VersionRequirement(
                            specifier=">=18.8.0",
                            mode=VersionMode.SUGGESTED,
                        ),
                        kmd=VersionRequirement(
                            specifier=">=2.2.0",
                            mode=VersionMode.SUGGESTED,
                        ),
                    ),
                ),
            ],
            weights=["test/model-2"],
        )

        specs2 = template2.expand_to_specs()
        assert len(specs2) == 1
        assert specs2[0].system_requirements is not None
        assert specs2[0].system_requirements.firmware.specifier == ">=18.8.0"
        assert specs2[0].system_requirements.firmware.mode == VersionMode.SUGGESTED
        assert specs2[0].system_requirements.kmd.specifier == ">=2.2.0"
        assert specs2[0].system_requirements.kmd.mode == VersionMode.SUGGESTED

    def test_system_requirements_both_levels(self, sample_impl):
        template3 = ProdModelSpecTemplate(
            impl=sample_impl,
            version="0.0.0",
            tt_metal_commit="v1.2.0",
            vllm_commit="abc123",
            inference_engine=InferenceEngine.VLLM.value,
            system_requirements=SystemRequirements(
                firmware=VersionRequirement(
                    specifier=">=18.0.0",
                    mode=VersionMode.STRICT,
                ),
                kmd=VersionRequirement(
                    specifier=">=2.0.0",
                    mode=VersionMode.STRICT,
                ),
            ),
            device_model_specs=[
                DeviceModelSpec(
                    device=DeviceTypes.N150,
                    max_concurrency=32,
                    max_context=128 * 1024,
                    system_requirements=SystemRequirements(
                        firmware=VersionRequirement(
                            specifier=">=18.12.0",
                            mode=VersionMode.SUGGESTED,
                        ),
                        kmd=VersionRequirement(
                            specifier=">=2.4.1",
                            mode=VersionMode.SUGGESTED,
                        ),
                    ),
                ),
            ],
            weights=["test/model-3"],
        )

        specs3 = template3.expand_to_specs()
        assert len(specs3) == 1
        assert specs3[0].system_requirements is not None
        assert specs3[0].system_requirements.firmware.specifier == ">=18.12.0"
        assert specs3[0].system_requirements.firmware.mode == VersionMode.SUGGESTED
        assert specs3[0].system_requirements.kmd.specifier == ">=2.4.1"
        assert specs3[0].system_requirements.kmd.mode == VersionMode.SUGGESTED

    def test_metadata_per_weight(self, sample_impl):
        """Test that metadata is correctly assigned per weight during expansion."""
        template = ProdModelSpecTemplate(
            impl=sample_impl,
            version="0.0.0",
            tt_metal_commit="v1.0.0",
            vllm_commit="abc123",
            inference_engine=InferenceEngine.VLLM.value,
            device_model_specs=[
                DeviceModelSpec(
                    device=DeviceTypes.N150,
                    max_concurrency=16,
                    max_context=64 * 1024,
                    default_impl=True,
                ),
            ],
            weights=["test/model-A", "test/model-B"],
            metadata={
                "test/model-A": {"license": "apache-2.0", "custom_key": 42},
                "test/model-B": {"license": "mit"},
            },
        )

        specs = template.expand_to_specs()
        assert len(specs) == 2

        spec_a = [s for s in specs if s.hf_model_repo == "test/model-A"][0]
        spec_b = [s for s in specs if s.hf_model_repo == "test/model-B"][0]

        assert spec_a.metadata == {"license": "apache-2.0", "custom_key": 42}
        assert spec_b.metadata == {"license": "mit"}

    def test_metadata_defaults_empty(self, sample_impl):
        """Test that metadata defaults to empty dict when not provided."""
        template = ProdModelSpecTemplate(
            impl=sample_impl,
            version="0.0.0",
            tt_metal_commit="v1.0.0",
            vllm_commit="abc123",
            inference_engine=InferenceEngine.VLLM.value,
            device_model_specs=[
                DeviceModelSpec(
                    device=DeviceTypes.N150,
                    max_concurrency=16,
                    max_context=64 * 1024,
                ),
            ],
            weights=["test/model"],
        )

        assert template.metadata == {}
        specs = template.expand_to_specs()
        assert specs[0].metadata == {}

    def test_metadata_partial_weights(self, sample_impl):
        """Test that weights without metadata entries get empty dict."""
        template = ProdModelSpecTemplate(
            impl=sample_impl,
            version="0.0.0",
            tt_metal_commit="v1.0.0",
            vllm_commit="abc123",
            inference_engine=InferenceEngine.VLLM.value,
            device_model_specs=[
                DeviceModelSpec(
                    device=DeviceTypes.N150,
                    max_concurrency=16,
                    max_context=64 * 1024,
                ),
            ],
            weights=["test/model-A", "test/model-B"],
            metadata={
                "test/model-A": {"some": "data"},
            },
        )

        specs = template.expand_to_specs()
        spec_a = [s for s in specs if s.hf_model_repo == "test/model-A"][0]
        spec_b = [s for s in specs if s.hf_model_repo == "test/model-B"][0]

        assert spec_a.metadata == {"some": "data"}
        assert spec_b.metadata == {}

    def test_metadata_invalid_key_raises(self, sample_impl):
        """Test that metadata with keys not in weights raises an error."""
        with pytest.raises(AssertionError, match="These keys do not exist as weights"):
            ProdModelSpecTemplate(
                impl=sample_impl,
                version="0.0.0",
                tt_metal_commit="v1.0.0",
                vllm_commit="abc123",
                inference_engine=InferenceEngine.VLLM.value,
                device_model_specs=[
                    DeviceModelSpec(
                        device=DeviceTypes.N150,
                        max_concurrency=16,
                        max_context=64 * 1024,
                    ),
                ],
                weights=["test/model-A"],
                metadata={
                    "test/model-A": {"ok": True},
                    "test/nonexistent-model": {"bad": True},
                },
            )


class TestModelSpecSystem:
    """Tests for the ModelSpec system."""

    def test_model_spec_creation(self, sample_impl, sample_device_model_spec):
        """Test ModelSpec creation and basic properties."""
        spec = ModelSpec(
            device_type=DeviceTypes.N150,
            impl=sample_impl,
            hf_model_repo="test/TestModel-7B",
            model_id="id_test-impl_TestModel-7B_n150",
            model_name="TestModel-7B",
            tt_metal_commit="v1.0.0",
            vllm_commit="abc123",
            version="0.10.0",
            inference_engine=InferenceEngine.VLLM.value,
            device_model_spec=sample_device_model_spec,
        )

        # Verify basic properties
        assert spec.device_type == DeviceTypes.N150
        assert spec.model_name == "TestModel-7B"
        assert spec.param_count == 7  # Inferred from model name
        assert spec.docker_image is not None

    def test_model_spec_validation(self, sample_impl, sample_device_model_spec):
        """Test ModelSpec validation."""
        # Test validation success
        spec = ModelSpec(
            device_type=DeviceTypes.N150,
            impl=sample_impl,
            hf_model_repo="test/model",
            model_id="test_id",
            model_name="model",
            tt_metal_commit="v1.0.0",
            vllm_commit="abc123",
            inference_engine=InferenceEngine.VLLM.value,
            device_model_spec=sample_device_model_spec,
        )
        spec._validate_data()  # Should not raise

        # Test validation failures
        with pytest.raises(AssertionError, match="hf_model_repo must be set"):
            ModelSpec(
                device_type=DeviceTypes.N150,
                impl=sample_impl,
                hf_model_repo="",
                model_id="test_id",
                model_name="model",
                tt_metal_commit="v1.0.0",
                vllm_commit="abc123",
                inference_engine=InferenceEngine.VLLM.value,
                device_model_spec=sample_device_model_spec,
            )

        with pytest.raises(
            AssertionError,
            match=re.escape(
                f"inference_engine must be one of {[e.value for e in InferenceEngine]}"
            ),
        ):
            ModelSpec(
                device_type=DeviceTypes.N150,
                impl=sample_impl,
                hf_model_repo="test/model",
                model_id="test_id",
                model_name="model",
                tt_metal_commit="v1.0.0",
                vllm_commit="abc123",
                inference_engine="my_custom_inference_engine",
                device_model_spec=sample_device_model_spec,
            )

    def test_parameter_count_inference(self):
        """Test parameter count inference from model names."""
        test_cases = [
            ("meta-llama/Llama-3.1-8B", 8),
            ("meta-llama/Llama-3.1-70B-Instruct", 70),
            ("Qwen/Qwen2.5-72B", 72),
            ("deepseek-ai/DeepSeek-R1-Distill-Llama-70B", 70),
            ("mistralai/Mistral-7B-Instruct-v0.3", 7),
            ("Qwen/Qwen2.5-3.5B", 3),
            ("test/model-without-param-count", None),
        ]

        for model_repo, expected_count in test_cases:
            result = ModelSpec.infer_param_count(model_repo)
            assert result == expected_count, f"Failed for {model_repo}"

    def test_json_serialization(self, sample_impl, sample_device_model_spec, tmp_path):
        """Test JSON serialization and deserialization."""
        original_spec = ModelSpec(
            device_type=DeviceTypes.T3K,
            impl=sample_impl,
            hf_model_repo="meta-llama/Llama-3.1-70B-Instruct",
            model_id="test-llama-70b-t3k",
            model_name="Llama-3.1-70B-Instruct",
            tt_metal_commit="v1.2.3-rc45",
            vllm_commit="abcdef123456",
            inference_engine=InferenceEngine.VLLM.value,
            device_model_spec=sample_device_model_spec,
            status=ModelStatusTypes.FUNCTIONAL,
        )

        # Test JSON export and import
        json_file = original_spec.to_json(run_id="test_run", output_dir=str(tmp_path))
        loaded_spec = ModelSpec.from_json(json_file)

        # Compare key fields
        assert loaded_spec.device_type == original_spec.device_type
        assert loaded_spec.model_id == original_spec.model_id
        assert loaded_spec.model_name == original_spec.model_name
        assert loaded_spec.status == original_spec.status
        assert (
            loaded_spec.device_model_spec.tensor_cache_timeout
            == original_spec.device_model_spec.tensor_cache_timeout
        )

    def test_apply_overrides_commits_from_docker_image(
        self, sample_impl, sample_device_model_spec
    ):
        """Test that apply_overrides updates commits from docker image tag."""
        from workflows.runtime_config import RuntimeConfig

        default_tt_metal_commit = "default-tt-metal-commit-1234567890"
        default_vllm_commit = "default-vllm"
        spec = ModelSpec(
            device_type=DeviceTypes.N150,
            impl=sample_impl,
            hf_model_repo="test/TestModel-7B",
            model_id="id_test-impl_TestModel-7B_n150",
            model_name="TestModel-7B",
            tt_metal_commit=default_tt_metal_commit,
            vllm_commit=default_vllm_commit,
            inference_engine=InferenceEngine.VLLM.value,
            device_model_spec=sample_device_model_spec,
        )

        assert spec.tt_metal_commit == default_tt_metal_commit
        assert spec.vllm_commit == default_vllm_commit

        new_tt_metal_commit = "fbbbd2da8cfab49ddf43d28dd9c0813a3c3ee2bd"
        new_vllm_commit = "7a9b86f"
        docker_image_with_commits = f"ghcr.io/tenstorrent/tt-shield/vllm-tt-metal-src-dev-ubuntu-22.04-amd64:0.4.0-{new_tt_metal_commit}-{new_vllm_commit}-58111263717"
        rc = RuntimeConfig(
            model="TestModel-7B",
            workflow="benchmarks",
            device="n150",
            override_docker_image=docker_image_with_commits,
        )

        spec.apply_overrides(rc)

        assert spec.tt_metal_commit == new_tt_metal_commit
        assert spec.vllm_commit == new_vllm_commit
        assert spec.docker_image == docker_image_with_commits
        # version is also re-parsed from the override tag — see comment in
        # apply_overrides. Drives the pre-0.11 support check in
        # validate_setup._check_image_version_supported.
        assert spec.version == "0.4.0"

    def test_apply_overrides_unparseable_tag_keeps_template_version(
        self, sample_impl, sample_device_model_spec
    ):
        """Override tags like ':dev' / ':latest' have no parseable version;
        the template's declared version must be left alone."""
        from workflows.runtime_config import RuntimeConfig

        spec = ModelSpec(
            device_type=DeviceTypes.N150,
            impl=sample_impl,
            hf_model_repo="test/TestModel-7B",
            model_id="id_test-impl_TestModel-7B_n150",
            model_name="TestModel-7B",
            tt_metal_commit="x",
            vllm_commit="y",
            inference_engine=InferenceEngine.VLLM.value,
            device_model_spec=sample_device_model_spec,
            version="0.13.0",
        )
        rc = RuntimeConfig(
            model="TestModel-7B",
            workflow="benchmarks",
            device="n150",
            override_docker_image="ghcr.io/foo/bar:dev",
        )

        spec.apply_overrides(rc)
        assert spec.version == "0.13.0"

    @pytest.mark.parametrize(
        ("spec_args", "override", "expected_args"),
        [
            # Every spelling of a vLLM Boolean option sets one destination.
            (
                {"enable_prefix_caching": True},
                {"disable-prefix-caching": True},
                {"disable-prefix-caching": True},
            ),
            (
                {"no-enable-prefix-caching": True},
                {"enable-prefix-caching": True},
                {"enable-prefix-caching": True},
            ),
            (
                {"enable-prefix-caching": True},
                {"no_enable_prefix_caching": True},
                {"no_enable_prefix_caching": True},
            ),
            (
                {"async-scheduling": True},
                {"no_async_scheduling": True},
                {"no_async_scheduling": True},
            ),
            # False adds no flag, so it leaves the other spellings alone.
            (
                {"enable_prefix_caching": True},
                {"disable-prefix-caching": False},
                {"enable_prefix_caching": True, "disable-prefix-caching": False},
            ),
            # x_y and x-y are one vLLM flag; the spec's spelling stays.
            ({"enable_auto_tool_choice": True}, {"enable-auto-tool-choice": None}, {}),
            (
                {"enable_auto_tool_choice": True},
                {"enable-auto-tool-choice": False},
                {"enable_auto_tool_choice": False},
            ),
            (
                {"async-scheduling": True},
                {"async_scheduling": True},
                {"async-scheduling": True},
            ),
            (
                {"data_parallel_size": 4},
                {"data-parallel-size": 2},
                {"data_parallel_size": 2},
            ),
        ],
    )
    def test_apply_overrides_replaces_every_spelling_of_a_vllm_flag(
        self, sample_impl, sample_device_model_spec, spec_args, override, expected_args
    ):
        from workflows.runtime_config import RuntimeConfig

        spec = ModelSpec(
            device_type=DeviceTypes.N150,
            impl=sample_impl,
            hf_model_repo="test/TestModel-7B",
            model_id="id_test-impl_TestModel-7B_n150",
            model_name="TestModel-7B",
            tt_metal_commit="x",
            vllm_commit="y",
            inference_engine=InferenceEngine.VLLM.value,
            device_model_spec=sample_device_model_spec,
        )
        object.__setattr__(spec.device_model_spec, "vllm_args", spec_args)
        rc = RuntimeConfig(
            model="TestModel-7B",
            workflow="server",
            device="n150",
            vllm_override_args=json.dumps(override),
        )

        spec.apply_overrides(rc)
        assert spec.device_model_spec.vllm_args == {**expected_args, "port": "8000"}


class TestSystemIntegration:
    """Integration tests for the model spec system."""

    @staticmethod
    def _impl(impl_id):
        return ImplSpec(
            impl_id=impl_id,
            impl_name=impl_id,
            repo_url=f"https://github.com/test/{impl_id}",
            code_path=f"models/{impl_id}",
        )

    @staticmethod
    def _template(
        impl,
        *,
        weights=None,
        device=DeviceTypes.N150,
        engine=InferenceEngine.VLLM.value,
        default_impl=False,
        model_display_name=None,
    ):
        return ProdModelSpecTemplate(
            impl=impl,
            version="0.0.0",
            tt_metal_commit="v1.0.0",
            vllm_commit="abc123",
            inference_engine=engine,
            device_model_specs=[
                DeviceModelSpec(
                    device=device,
                    max_concurrency=16,
                    max_context=64 * 1024,
                    default_impl=default_impl,
                ),
            ],
            weights=weights or ["test/model-A"],
            model_display_name=model_display_name,
        )

    def test_performance_reference_is_looked_up_per_weight(self, monkeypatch):
        """Every weight is graded against the targets measured for itself.

        Keying the lookup on the family name applied one member's numbers to all
        of its siblings, so a model built to be faster or slower than the family
        head was judged at a bar that had never been measured for it.
        """
        lookups = []
        monkeypatch.setattr(
            "workflows.model_spec.get_perf_reference_map",
            lambda model_name, targets, impl_id=None: (
                lookups.append((model_name, impl_id)) or {}
            ),
        )
        template = self._template(
            self._impl("impl-a"),
            weights=["org/model-base", "org/model-instruct"],
            model_display_name="stable-model-family",
        )

        template.expand_to_specs()

        assert lookups == [
            ("org/model-base", "impl-a"),
            ("org/model-instruct", "impl-a"),
        ]

    def _template_with_device_targets(self, device_targets, template_targets=None):
        """A two-device template where only the second device overrides its tiers."""
        impl = self._impl("impl-a")
        return ProdModelSpecTemplate(
            impl=impl,
            version="0.0.0",
            tt_metal_commit="v1.0.0",
            vllm_commit="abc123",
            inference_engine=InferenceEngine.VLLM.value,
            perf_targets_map=template_targets or {},
            device_model_specs=[
                DeviceModelSpec(
                    device=DeviceTypes.N150, max_concurrency=16, max_context=1024
                ),
                DeviceModelSpec(
                    device=DeviceTypes.N300,
                    max_concurrency=16,
                    max_context=1024,
                    perf_targets_map=device_targets,
                ),
            ],
            weights=["test/model-A"],
        )

    def test_device_perf_targets_override_the_template_tiers(self, monkeypatch):
        """A device can be graded at a different fraction of theoretical.

        The theoretical reference is a property of the model and the hardware, so
        it stays shared; what a device may differ in is how much of it counts as
        passing. Before this the field existed on `DeviceModelSpec`, was accepted
        from catalog YAML, and was never read -- the tiers always came from the
        template.
        """
        calls = []
        monkeypatch.setattr(
            "workflows.model_spec.get_perf_reference_map",
            lambda model_name, targets, impl_id=None: calls.append(dict(targets)) or {},
        )

        self._template_with_device_targets({"complete": 0.30}).expand_to_specs()

        template_default = {"functional": 0.10, "complete": 0.50, "target": 1.0}
        assert calls == [
            template_default,
            # tier-by-tier: `complete` loosened, the others inherited
            {**template_default, "complete": 0.30},
        ]

    def test_a_device_without_an_override_reuses_the_template_map(self, monkeypatch):
        """The common case must not pay for the feature: one lookup per weight."""
        calls = []
        monkeypatch.setattr(
            "workflows.model_spec.get_perf_reference_map",
            lambda model_name, targets, impl_id=None: calls.append(dict(targets)) or {},
        )

        self._template_with_device_targets({}).expand_to_specs()

        assert calls == [{"functional": 0.10, "complete": 0.50, "target": 1.0}]

    def _real_reference_template(self, device_targets):
        """A template on a weight that actually has reference data, so the tiers
        are computed from real numbers rather than a monkeypatched map."""
        return ProdModelSpecTemplate(
            impl=self._impl("impl-a"),
            version="0.0.0",
            tt_metal_commit="v1.0.0",
            vllm_commit="abc123",
            inference_engine=InferenceEngine.VLLM.value,
            device_model_specs=[
                DeviceModelSpec(
                    device=DeviceTypes.P300X2,
                    max_concurrency=16,
                    max_context=1024,
                    perf_targets_map=device_targets,
                ),
            ],
            weights=["google/gemma-4-31b-it"],
        )

    def test_device_override_reaches_the_expanded_targets(self):
        """End to end against the real reference data, not a monkeypatch.

        `tput` scales with the percentage and `ttft_ms` divides by it, so halving
        `complete` halves the throughput bar and doubles the latency budget, while
        the untouched tiers stay put.
        """
        base = self._real_reference_template({}).expand_to_specs()[0]
        halved = self._real_reference_template({"complete": 0.25}).expand_to_specs()[0]

        base_targets = base.device_model_spec.perf_reference[0].targets
        halved_targets = halved.device_model_spec.perf_reference[0].targets

        assert base_targets["complete"].tput == pytest.approx(37 * 0.50)
        assert halved_targets["complete"].tput == pytest.approx(37 * 0.25)
        assert halved_targets["complete"].ttft_ms == pytest.approx(46 / 0.25)
        # tier-by-tier: `functional` and `target` are inherited unchanged
        assert halved_targets["functional"].tput == pytest.approx(
            base_targets["functional"].tput
        )
        assert halved_targets["target"].tput == pytest.approx(
            base_targets["target"].tput
        )

    def test_model_spec_map_generation(self, sample_impl):
        """Test spec map generation from templates."""
        templates = [
            ProdModelSpecTemplate(
                impl=sample_impl,
                version="0.0.0",
                tt_metal_commit="v1.0.0",
                vllm_commit="abc123",
                inference_engine=InferenceEngine.VLLM.value,
                device_model_specs=[
                    DeviceModelSpec(
                        device=DeviceTypes.N150,
                        max_concurrency=16,
                        max_context=64 * 1024,
                    ),
                ],
                weights=["test/model-A", "test/model-B"],
            )
        ]

        spec_map = get_model_spec_map(templates)
        assert len(spec_map) == 2  # 2 weights × 1 device

        for model_id, spec in spec_map.items():
            assert isinstance(spec, ModelSpec)
            assert model_id.startswith("id_")
            assert spec.model_id == model_id

    def test_model_spec_map_rejects_duplicate_leaf_identity(self):
        template = self._template(self._impl("impl-a"))

        with pytest.raises(ValueError) as exc_info:
            get_model_spec_map([template, template])

        message = str(exc_info.value)
        assert "Duplicate model spec leaf identity" in message
        assert "test/model-A" in message
        assert DeviceTypes.N150.to_string() in message
        assert InferenceEngine.VLLM.value in message
        assert "impl-a" in message

    def test_model_spec_map_rejects_multiple_default_implementations(self):
        templates = [
            self._template(self._impl("impl-a"), default_impl=True),
            self._template(self._impl("impl-b"), default_impl=True),
        ]

        with pytest.raises(ValueError) as exc_info:
            get_model_spec_map(templates)

        message = str(exc_info.value)
        assert "Multiple default implementations" in message
        assert "test/model-A" in message
        assert DeviceTypes.N150.to_string() in message
        assert InferenceEngine.VLLM.value in message
        assert "impl-a" in message
        assert "impl-b" in message

    def test_model_spec_map_accepts_one_default_implementation(self):
        templates = [
            self._template(self._impl("impl-a"), default_impl=True),
            self._template(self._impl("impl-b")),
        ]

        assert len(get_model_spec_map(templates)) == 2

    def test_model_spec_map_accepts_no_default_implementation(self):
        templates = [
            self._template(self._impl("impl-a")),
            self._template(self._impl("impl-b")),
        ]

        assert len(get_model_spec_map(templates)) == 2

    def test_model_spec_map_accepts_distinct_leaf_groups(self):
        templates = [
            self._template(self._impl("impl-a"), default_impl=True),
            self._template(
                self._impl("impl-a"),
                device=DeviceTypes.N300,
                default_impl=True,
            ),
            self._template(
                self._impl("impl-b"),
                weights=["test/model-B"],
                engine=InferenceEngine.MEDIA.value,
                default_impl=True,
            ),
        ]

        assert len(get_model_spec_map(templates)) == 3

    def test_model_spec_map_rejects_distinct_leaves_with_same_model_id(self):
        impl = self._impl("impl-a")
        templates = [
            self._template(impl, weights=["org-one/model-A"]),
            self._template(impl, weights=["org-two/model-A"]),
        ]

        with pytest.raises(ValueError) as exc_info:
            get_model_spec_map(templates)

        message = str(exc_info.value)
        assert "maps to multiple leaf identities" in message
        assert "org-one/model-A" in message
        assert "org-two/model-A" in message

    def test_resolve_model_spec_selects_engine_scoped_default(self):
        specs = [
            spec
            for template in [
                self._template(self._impl("impl-a")),
                self._template(self._impl("impl-b"), default_impl=True),
            ]
            for spec in template.expand_to_specs()
        ]

        selected = resolve_model_spec(
            specs,
            model="test/model-A",
            device="n150",
            engine="vllm",
            catalog_name="test dev catalog",
        )

        assert selected.impl.impl_id == "impl-b"

    def test_resolve_model_spec_selects_explicit_non_default_impl(self):
        specs = [
            spec
            for template in [
                self._template(self._impl("impl-a"), default_impl=True),
                self._template(self._impl("impl-b")),
            ]
            for spec in template.expand_to_specs()
        ]

        selected = resolve_model_spec(
            specs,
            model="model-A",
            device=DeviceTypes.N150,
            engine=InferenceEngine.VLLM,
            impl="impl-b",
        )

        assert selected.impl.impl_id == "impl-b"

    def test_resolve_model_spec_rejects_engine_scoped_order_fallback(self):
        specs = [
            spec
            for template in [
                self._template(self._impl("impl-a")),
                self._template(self._impl("impl-b")),
            ]
            for spec in template.expand_to_specs()
        ]

        with pytest.raises(ValueError, match="No unique default implementation"):
            resolve_model_spec(
                specs,
                model="model-A",
                device="N150",
                engine="VLLM",
            )

    def test_resolve_model_spec_accepts_sole_engine_candidate_without_default(self):
        [spec] = self._template(self._impl("impl-a")).expand_to_specs()

        assert (
            resolve_model_spec(
                [spec],
                model="model-A",
                device="N150",
                engine="VLLM",
            )
            is spec
        )

    def test_resolve_model_spec_preserves_cross_engine_default_precedence(self):
        [vllm_spec] = self._template(
            self._impl("impl-a"), default_impl=True
        ).expand_to_specs()
        [media_spec] = self._template(
            self._impl("impl-b"),
            engine=InferenceEngine.MEDIA.value,
            default_impl=True,
        ).expand_to_specs()

        assert (
            resolve_model_spec(
                [vllm_spec, media_spec],
                model="model-A",
                device="N150",
            )
            is vllm_spec
        )

    def test_resolve_model_spec_rejects_basename_collision(self):
        specs = [
            spec
            for template in [
                self._template(self._impl("impl-a"), weights=["org-one/model-A"]),
                self._template(self._impl("impl-b"), weights=["org-two/model-A"]),
            ]
            for spec in template.expand_to_specs()
        ]

        with pytest.raises(ValueError) as exc_info:
            resolve_model_spec(
                specs,
                model="model-A",
                device="N150",
                engine="VLLM",
            )

        message = str(exc_info.value)
        assert "ambiguous" in message
        assert "org-one/model-A" in message
        assert "org-two/model-A" in message

    def test_resolve_model_spec_full_repo_disambiguates_basename_collision(self):
        specs = [
            spec
            for template in [
                self._template(
                    self._impl("impl-a"),
                    weights=["org-one/model-A"],
                    default_impl=True,
                ),
                self._template(
                    self._impl("impl-b"),
                    weights=["org-two/model-A"],
                    default_impl=True,
                ),
            ]
            for spec in template.expand_to_specs()
        ]

        selected = resolve_model_spec(
            specs,
            model="org-two/model-A",
            device="N150",
            engine="VLLM",
        )

        assert selected.hf_model_repo == "org-two/model-A"

    def test_resolve_model_spec_rejects_missing_leaf(self):
        [spec] = self._template(
            self._impl("impl-a"), default_impl=True
        ).expand_to_specs()

        with pytest.raises(ValueError, match="No model spec matches"):
            resolve_model_spec(
                [spec],
                model="model-A",
                device="N300",
                engine="VLLM",
            )

    def test_export_model_specs_json_includes_metadata(
        self, sample_impl, sample_device_model_spec, tmp_path
    ):
        """Test exported model spec JSON includes top-level metadata."""
        spec = ModelSpec(
            device_type=DeviceTypes.N150,
            impl=sample_impl,
            hf_model_repo="test/TestModel-7B",
            model_id="id_test-impl_TestModel-7B_n150",
            model_name="TestModel-7B",
            tt_metal_commit="v1.0.0",
            vllm_commit="abc123",
            inference_engine=InferenceEngine.VLLM.value,
            device_model_spec=sample_device_model_spec,
        )
        output_path = tmp_path / "model_spec.json"

        num_specs = export_model_specs_json({spec.model_id: spec}, output_path)

        assert num_specs == 1
        data = json.loads(output_path.read_text())
        assert data["schema_version"] == MODEL_SPECS_SCHEMA_VERSION
        assert data["release_version"] == VERSION
        assert (
            data["model_specs"][spec.hf_model_repo][spec.device_type.to_string()][
                spec.inference_engine
            ][spec.impl.impl_id]["model_id"]
            == spec.model_id
        )
        assert (
            data["model_specs"][spec.hf_model_repo][spec.device_type.to_string()][
                spec.inference_engine
            ][spec.impl.impl_id]["device_model_spec"]["tensor_cache_timeout"]
            == spec.device_model_spec.tensor_cache_timeout
        )

    def test_real_spec_templates(self):
        """Test that real spec templates generate valid specs."""
        real_spec_map = get_model_spec_map(spec_templates)
        assert len(real_spec_map) > 20

        for spec in real_spec_map.values():
            assert isinstance(spec, ModelSpec)
            assert isinstance(spec.device_type, DeviceTypes)
            assert spec.hf_model_repo
            assert spec.model_name


class TestModelSpecsStructure:
    """Test MODEL_SPECS structure and compatibility."""

    def test_model_specs_structure(self):
        """Test MODEL_SPECS has proper structure."""
        assert isinstance(MODEL_SPECS, dict)
        assert len(MODEL_SPECS) > 20

        for model_id, spec in MODEL_SPECS.items():
            assert isinstance(model_id, str)
            assert isinstance(spec, ModelSpec)
            assert spec.model_id == model_id
            assert isinstance(spec.device_type, DeviceTypes)

    def test_template_vs_spec_distinction(self):
        """Test that templates and specs have different structures."""
        # Templates should have these attributes
        for template in spec_templates:
            assert hasattr(template, "device_model_specs")
            assert hasattr(template, "weights")

        # Final specs should have different attributes
        for spec in MODEL_SPECS.values():
            assert hasattr(spec, "device_type")
            assert hasattr(spec, "device_model_spec")
            # Should NOT have template attributes
            assert not hasattr(spec, "device_model_specs")
            assert not hasattr(spec, "weights")

    def test_proprietary_tts_resolves_to_new_quad_implementation(self):
        from workflows.model_spec import _MODEL_SPECS_DIR, load_templates_from_yaml

        dev_specs = [
            spec
            for template in load_templates_from_yaml(
                _MODEL_SPECS_DIR / "dev" / "audio_tts.yaml", env="dev"
            )
            for spec in template.expand_to_specs()
        ]
        spec = resolve_model_spec(
            dev_specs,
            model="propritery/tts-2",
            device="quad_galaxy",
            impl="tt-tts",
        )

        assert spec.hf_model_repo == "propritery/tts-2"
        assert spec.impl.impl_id == "tt_tts"
        assert spec.impl.impl_name == "tt-tts"
        assert spec.model_type.name == "TEXT_TO_SPEECH"
        assert spec.inference_engine == InferenceEngine.MEDIA.value


class TestRequiredTargetTiers:
    """Tests for ModelStatusTypes.required_target_tiers property."""

    def test_experimental_has_no_required_tiers(self):
        assert ModelStatusTypes.EXPERIMENTAL.required_target_tiers == []

    def test_functional_requires_functional(self):
        assert ModelStatusTypes.FUNCTIONAL.required_target_tiers == ["functional"]

    def test_complete_requires_functional_and_complete(self):
        assert ModelStatusTypes.COMPLETE.required_target_tiers == [
            "functional",
            "complete",
        ]

    def test_top_perf_requires_all_tiers(self):
        assert ModelStatusTypes.TOP_PERF.required_target_tiers == [
            "functional",
            "complete",
            "target",
        ]

    def test_evals_enforced_false_only_for_experimental(self):
        assert ModelStatusTypes.EXPERIMENTAL.evals_enforced is False
        assert ModelStatusTypes.FUNCTIONAL.evals_enforced is True
        assert ModelStatusTypes.COMPLETE.evals_enforced is True
        assert ModelStatusTypes.TOP_PERF.evals_enforced is True

    def test_resolve_looks_up_by_name(self):
        assert ModelStatusTypes.resolve("EXPERIMENTAL") is ModelStatusTypes.EXPERIMENTAL

    def test_resolve_returns_none_for_missing_or_unrecognized(self):
        assert ModelStatusTypes.resolve(None) is None
        assert ModelStatusTypes.resolve("") is None
        assert ModelStatusTypes.resolve("not_a_real_status") is None


class TestKnownIssue:
    def test_known_issue_creation_with_enum(self):
        ki = KnownIssue(
            workflow_type=WorkflowType.BENCHMARKS,
            reason="GH#2600 - OOM on T3K",
            task_name="isl-128_osl-1024_con-32",
        )
        assert ki.workflow_type is WorkflowType.BENCHMARKS
        assert ki.reason == "GH#2600 - OOM on T3K"
        assert ki.task_name == "isl-128_osl-1024_con-32"

    def test_known_issue_string_workflow_type_is_coerced(self):
        ki = KnownIssue(workflow_type="benchmarks", reason="case insensitive")
        assert ki.workflow_type is WorkflowType.BENCHMARKS

    def test_known_issue_invalid_workflow_type_raises(self):
        with pytest.raises(ValueError):
            KnownIssue(workflow_type="BENCHMRKS", reason="typo should fail")

    def test_known_issue_defaults(self):
        ki = KnownIssue(workflow_type=WorkflowType.EVALS, reason="test reason")
        assert ki.task_name is None

    def test_device_model_spec_with_known_issues(self):
        dms = DeviceModelSpec(
            device=DeviceTypes.N150,
            max_concurrency=16,
            max_context=8192,
            known_issues=[
                KnownIssue(
                    workflow_type=WorkflowType.BENCHMARKS,
                    reason="whole workflow mask",
                ),
                KnownIssue(
                    workflow_type=WorkflowType.EVALS,
                    reason="specific task mask",
                    task_name="mmlu",
                ),
            ],
        )
        assert len(dms.known_issues) == 2

    def test_matches_workflow_level(self):
        ki = KnownIssue(workflow_type=WorkflowType.BENCHMARKS, reason="mask all")
        assert ki.matches(WorkflowType.BENCHMARKS, None) is True
        assert ki.matches(WorkflowType.BENCHMARKS, "any_task") is True
        assert ki.matches(WorkflowType.EVALS, None) is False

    def test_matches_task_level(self):
        ki = KnownIssue(
            workflow_type=WorkflowType.EVALS, reason="mask mmlu", task_name="mmlu"
        )
        assert ki.matches(WorkflowType.EVALS, "mmlu") is True
        assert ki.matches(WorkflowType.EVALS, "hellaswag") is False
        assert ki.matches(WorkflowType.EVALS, None) is False
        assert ki.matches(WorkflowType.BENCHMARKS, "mmlu") is False

    def test_find_known_issue_returns_first_match(self):
        dms = DeviceModelSpec(
            device=DeviceTypes.N150,
            max_concurrency=16,
            max_context=8192,
            known_issues=[
                KnownIssue(
                    workflow_type=WorkflowType.EVALS,
                    reason="mmlu broken",
                    task_name="mmlu",
                ),
            ],
        )
        assert dms.find_known_issue(WorkflowType.EVALS, "mmlu") is not None
        assert dms.find_known_issue(WorkflowType.EVALS, "hellaswag") is None
        assert dms.find_known_issue(WorkflowType.BENCHMARKS) is None

    def test_no_known_issues_matches_nothing(self):
        dms = DeviceModelSpec(
            device=DeviceTypes.N150,
            max_concurrency=16,
            max_context=8192,
        )
        assert dms.find_known_issue(WorkflowType.BENCHMARKS) is None
        assert dms.find_known_issue(WorkflowType.EVALS, "mmlu") is None

    def test_known_issue_json_roundtrip(self, tmp_path):
        impl = ImplSpec(
            impl_id="test-impl",
            impl_name="test-impl",
            repo_url="https://github.com/test/repo",
            code_path="models/test",
        )
        dms = DeviceModelSpec(
            device=DeviceTypes.N150,
            max_concurrency=16,
            max_context=8192,
            known_issues=[
                KnownIssue(
                    workflow_type=WorkflowType.BENCHMARKS,
                    reason="GH#100 - test issue",
                    task_name="specific_task",
                ),
                KnownIssue(
                    workflow_type=WorkflowType.EVALS,
                    reason="GH#200 - another issue",
                ),
            ],
        )
        spec = ModelSpec(
            device_type=DeviceTypes.N150,
            impl=impl,
            hf_model_repo="test/model-7B",
            model_id="test_id",
            model_name="model-7B",
            tt_metal_commit="v1.0.0",
            vllm_commit="abc123",
            inference_engine=InferenceEngine.VLLM.value,
            device_model_spec=dms,
        )

        json_file = spec.to_json(run_id="test_ki", output_dir=str(tmp_path))
        loaded_spec = ModelSpec.from_json(json_file)

        assert len(loaded_spec.device_model_spec.known_issues) == 2
        ki0 = loaded_spec.device_model_spec.known_issues[0]
        ki1 = loaded_spec.device_model_spec.known_issues[1]
        assert ki0.workflow_type is WorkflowType.BENCHMARKS
        assert ki0.reason == "GH#100 - test issue"
        assert ki0.task_name == "specific_task"
        assert ki1.workflow_type is WorkflowType.EVALS
        assert ki1.task_name is None

    def test_known_issue_json_roundtrip_serializes_enum_name(self, tmp_path):
        impl = ImplSpec(
            impl_id="test-impl",
            impl_name="test-impl",
            repo_url="https://github.com/test/repo",
            code_path="models/test",
        )
        dms = DeviceModelSpec(
            device=DeviceTypes.N150,
            max_concurrency=16,
            max_context=8192,
            known_issues=[
                KnownIssue(
                    workflow_type=WorkflowType.BENCHMARKS,
                    reason="GH#1 - serialized as name",
                ),
            ],
        )
        spec = ModelSpec(
            device_type=DeviceTypes.N150,
            impl=impl,
            hf_model_repo="test/model-7B",
            model_id="test_id",
            model_name="model-7B",
            tt_metal_commit="v1.0.0",
            vllm_commit="abc123",
            inference_engine=InferenceEngine.VLLM.value,
            device_model_spec=dms,
        )
        json_file = spec.to_json(run_id="test_ki_wire", output_dir=str(tmp_path))
        with open(json_file, "r", encoding="utf-8") as f:
            wire = json.load(f)

        ki_wire = wire["device_model_spec"]["known_issues"][0]
        assert ki_wire["workflow_type"] == "BENCHMARKS"

    def test_known_issue_from_json_with_invalid_workflow_type_raises(self, tmp_path):
        spec_json = tmp_path / "bad_known_issue_spec.json"
        spec_payload = {
            "device_type": "N150",
            "impl": {
                "impl_id": "test-impl",
                "impl_name": "test-impl",
                "repo_url": "https://github.com/test/repo",
                "code_path": "models/test",
            },
            "hf_model_repo": "test/model-7B",
            "model_id": "test_id",
            "model_name": "model-7B",
            "tt_metal_commit": "v1.0.0",
            "vllm_commit": "abc123",
            "inference_engine": InferenceEngine.VLLM.value,
            "device_model_spec": {
                "device": "N150",
                "max_concurrency": 16,
                "max_context": 8192,
                "known_issues": [
                    {
                        "workflow_type": "BOGUS_WORKFLOW",
                        "reason": "this should fail to deserialize",
                        "task_name": None,
                    }
                ],
            },
        }
        with open(spec_json, "w", encoding="utf-8") as f:
            json.dump(spec_payload, f)
        with pytest.raises(ValueError):
            ModelSpec.from_json(spec_json)


if __name__ == "__main__":
    pytest.main([__file__])


@pytest.mark.parametrize(
    "vllm_args",
    [{}, {"data_parallel_size": 1}, {"data_parallel_size": "8"}],
    ids=["no-dp", "dp1", "dp-str"],
)
def test_external_lb_needs_two_or_more_data_parallel_ranks(vllm_args):
    """data_parallel_external_lb runs one engine per data-parallel rank, so the spec refuses fewer than 2 int ranks."""
    with pytest.raises(AssertionError, match="data_parallel_size must be at least 2"):
        DeviceModelSpec(
            device=DeviceTypes.BLACKHOLE_GALAXY,
            max_concurrency=64,
            max_context=256 * 1024,
            vllm_args={**vllm_args, "data_parallel_external_lb": True},
        )
    spec = DeviceModelSpec(
        device=DeviceTypes.BLACKHOLE_GALAXY,
        max_concurrency=64,
        max_context=256 * 1024,
        vllm_args={"data_parallel_size": 8, "data_parallel_external_lb": True},
    )
    assert spec.vllm_args["data_parallel_external_lb"] is True
