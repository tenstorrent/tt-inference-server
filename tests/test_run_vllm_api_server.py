#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import argparse
import builtins
import copy
import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from workflows.model_spec import get_model_spec_map, load_templates_from_yaml
from workflows.run_docker_server import generate_docker_run_command
from workflows.run_local_server import generate_local_run_command
from workflows.runtime_config import RuntimeConfig
from workflows.utils import get_repo_root_path
from workflows.workflow_types import DeviceTypes

MODULE_PATH = get_repo_root_path() / "vllm-tt-metal" / "src" / "run_vllm_api_server.py"
DEV_LLM_SPECS_PATH = (
    get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
)
VLLM_DOCKERFILE_PATH = (
    get_repo_root_path() / "vllm-tt-metal" / "vllm.tt-metal.src.dev.Dockerfile"
)


def _build_catalog():
    model_spec = {
        "model_id": "id_tt-transformers_Mistral-7B-Instruct-v0.3_n150",
        "model_name": "Mistral-7B-Instruct-v0.3",
        "hf_model_repo": "mistralai/Mistral-7B-Instruct-v0.3",
        "inference_engine": "vLLM",
        "impl": {
            "impl_id": "tt-transformers",
            "impl_name": "tt-transformers",
        },
        "device_model_spec": {
            "default_impl": True,
        },
    }
    return {
        "mistralai/Mistral-7B-Instruct-v0.3": {
            "N150": {
                "vLLM": {
                    "tt-transformers": model_spec,
                }
            }
        }
    }


# The vllm serve flag shapes set_vllm_sys_argv has to tell apart, taken from the
# real parser in the serving image (vLLM 0.26.0):
#
#   from vllm.entrypoints.openai.cli_args import make_arg_parser
#   from vllm.utils.argparse_utils import FlexibleArgumentParser
#   for a in make_arg_parser(FlexibleArgumentParser())._actions:
#       print(a.dest, a.nargs, getattr(a.type, "__name__", a.type))
#
# nargs='+' (one token per value): lora_modules, api_key, allowed_media_domains,
#   served_model_name, logits_processors, ignore_patterns, numa_bind_nodes,
#   numa_bind_cpus, kv_cache_dtype_skip_layers, cpu_offload_params, offload_params,
#   lora_target_modules, collect_detailed_traces, cudagraph_capture_sizes.
# nargs=None with type=json.loads (one JSON token, list or dict): allowed_origins,
#   allowed_methods, allowed_headers, default_chat_template_kwargs.
# Several option strings set one destination (vLLM 0.34.0, the keys of
# parser._option_string_actions; a.option_strings leaves --no-enable-prefix-caching out):
#   async_scheduling: --async-scheduling, --no-async-scheduling;
#   enable_prefix_caching: --enable-prefix-caching, --no-enable-prefix-caching,
#   --disable-prefix-caching.
_MOCK_VLLM_SERVE_FLAGS = (
    ("served_model_name", "+"),
    ("cudagraph_capture_sizes", "+"),
    ("lora_modules", "+"),
    ("allowed_origins", None),
    ("default_chat_template_kwargs", None),
    ("hf_overrides", None),
    ("max_model_len", None),
    ("async_scheduling", None, ("--async-scheduling", "--no-async-scheduling")),
    (
        "enable_prefix_caching",
        None,
        (
            "--enable-prefix-caching",
            "--no-enable-prefix-caching",
            "--disable-prefix-caching",
        ),
    ),
)


def _mock_vllm_serve_action(dest, nargs, option_strings=None):
    if option_strings is None:
        option_strings = ("--" + dest.replace("_", "-"),)
    return types.SimpleNamespace(
        dest=dest, nargs=nargs, option_strings=list(option_strings)
    )


def _install_mock_vllm_serve_parser(monkeypatch, vllm, namespace="openai"):
    actions = [_mock_vllm_serve_action(*flag) for flag in _MOCK_VLLM_SERVE_FLAGS]
    parser = types.SimpleNamespace(
        _actions=actions,
        _option_string_actions={
            option_string: action
            for action in actions
            for option_string in action.option_strings
        },
    )
    vllm.__path__ = []
    entrypoints = types.ModuleType("vllm.entrypoints")
    entrypoints.__path__ = []
    frontend = types.ModuleType(f"vllm.entrypoints.{namespace}")
    frontend.__path__ = []
    cli_args = types.ModuleType(f"{frontend.__name__}.cli_args")
    cli_args.make_arg_parser = MagicMock(return_value=parser)
    utils = types.ModuleType("vllm.utils")
    utils.__path__ = []
    argparse_utils = types.ModuleType("vllm.utils.argparse_utils")
    argparse_utils.FlexibleArgumentParser = MagicMock()
    for name, module in (
        ("vllm.entrypoints", entrypoints),
        (frontend.__name__, frontend),
        (cli_args.__name__, cli_args),
        ("vllm.utils", utils),
        ("vllm.utils.argparse_utils", argparse_utils),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return cli_args


@pytest.fixture
def run_vllm_api_server_module(monkeypatch):
    monkeypatch.delenv("QZ_TRACE_REGION_BYTES", raising=False)
    module_name = "test_run_vllm_api_server_module"
    spec = importlib.util.spec_from_file_location(module_name, MODULE_PATH)
    module = importlib.util.module_from_spec(spec)

    huggingface_hub = types.ModuleType("huggingface_hub")
    huggingface_hub.snapshot_download = MagicMock()
    monkeypatch.setitem(sys.modules, "huggingface_hub", huggingface_hub)

    vllm = types.ModuleType("vllm")
    vllm.ModelRegistry = MagicMock()
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    _install_mock_vllm_serve_parser(monkeypatch, vllm)

    utils = types.ModuleType("utils")
    utils.__path__ = [str(get_repo_root_path() / "utils")]
    monkeypatch.setitem(sys.modules, "utils", utils)

    logging_utils = types.ModuleType("utils.logging_utils")
    logging_utils.set_vllm_logging_config = MagicMock()
    monkeypatch.setitem(sys.modules, "utils.logging_utils", logging_utils)

    prompt_client = types.ModuleType("utils.prompt_client")
    prompt_client.run_background_trace_capture = MagicMock()
    monkeypatch.setitem(sys.modules, "utils.prompt_client", prompt_client)

    vllm_run_utils = types.ModuleType("utils.vllm_run_utils")
    vllm_run_utils.create_model_symlink = MagicMock()
    vllm_run_utils.get_encoded_api_key = MagicMock(return_value="encoded-api-key")
    monkeypatch.setitem(sys.modules, "utils.vllm_run_utils", vllm_run_utils)

    assert spec is not None
    assert spec.loader is not None
    real_import = builtins.__import__
    vllm_imports = []

    def track_vllm_import(name, *args, **kwargs):
        if name == "vllm" or name.startswith("vllm."):
            vllm_imports.append(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", track_vllm_import)
    try:
        spec.loader.exec_module(module)
    finally:
        monkeypatch.setattr(builtins, "__import__", real_import)
    assert vllm_imports == []
    return module


def _install_artifact_discovery_module(monkeypatch, resolver):
    serving = types.ModuleType("serving")
    serving.__path__ = []
    artifact_discovery = types.ModuleType("serving.artifact_discovery")
    artifact_discovery.resolve_package_artifacts = resolver
    monkeypatch.setitem(sys.modules, "serving", serving)
    monkeypatch.setitem(sys.modules, "serving.artifact_discovery", artifact_discovery)


def _quetzal_model_spec(**overrides):
    spec = {
        "hf_model_repo": "meta-llama/Llama-3.2-1B-Instruct",
        "device_type": "P300X2",
        "impl": {"impl_id": "quetzal"},
        "device_model_spec": {
            "max_context": 32768,
            "max_concurrency": 1,
            "vllm_args": {
                "max_model_len": "32768",
                "max_num_seqs": "1",
                "revision": "9" * 40,
                "tokenizer_revision": "9" * 40,
                "additional_config": json.dumps(
                    {"tt": {"trace_region_size": 134217728}}
                ),
            },
        },
    }
    spec.update(overrides)
    return spec


def _quetzal_provider_env():
    return {
        "MESH_DEVICE": "P150x4",
        "QUETZAL_VLLM": "1",
        "VLLM_PLUGINS": "quetzal_model_registry,tt",
    }


def _set_quetzal_provider_runtime_env(monkeypatch, tmp_path):
    weights = tmp_path / "hf-snapshot"
    weights.mkdir()
    monkeypatch.setenv("MESH_DEVICE", "P150x4")
    monkeypatch.setenv("MODEL_WEIGHTS_DIR", str(weights))
    for name in (
        "PYTHONSAFEPATH",
        "QUETZAL_HF_REVISION",
        "QUETZAL_HF_SNAPSHOT",
        "QUETZAL_MODEL",
        "TT_VLLM_BUILTIN_MODELS",
    ):
        monkeypatch.setenv(name, "stale")
    monkeypatch.setenv("QUETZAL_CONTEXT_LEN", "32768")
    return weights


def _set_quetzal_bundle_env(monkeypatch, root, manifest_sha256="a" * 64):
    monkeypatch.setenv("QUETZAL_PACKAGE_ROOT", str(root))
    monkeypatch.setenv("QUETZAL_BUNDLE_MANIFEST_SHA256", manifest_sha256)
    monkeypatch.delenv("QUETZAL_AUXILIARY_ROOTS_JSON", raising=False)
    monkeypatch.delenv("QUETZAL_CONTEXT_LEN", raising=False)


def _quetzal_main_args():
    return argparse.Namespace(
        model="meta-llama/Llama-3.2-1B-Instruct",
        tt_device="p300x2",
        device=None,
        engine=None,
        impl="quetzal",
        no_auth=False,
        disable_trace_capture=False,
        service_port=None,
    )


def test_configure_quetzal_provider_exports_exact_catalog_selection(
    monkeypatch, tmp_path, run_vllm_api_server_module
):
    monkeypatch.setenv("QUETZAL_VLLM", "stale")
    monkeypatch.setenv("VLLM_PLUGINS", "tt_model_registry,tt")
    model_spec = _quetzal_model_spec(
        env_vars=_quetzal_provider_env(),
    )
    weights = _set_quetzal_provider_runtime_env(monkeypatch, tmp_path)

    run_vllm_api_server_module.configure_quetzal_provider(model_spec)

    assert os.environ["QUETZAL_VLLM"] == "1"
    assert os.environ["VLLM_PLUGINS"] == "quetzal_model_registry,tt"
    assert os.environ["TT_VLLM_BUILTIN_MODELS"] == "0"
    assert os.environ["PYTHONSAFEPATH"] == "1"
    assert os.environ["QUETZAL_MODEL"] == model_spec["hf_model_repo"]
    assert os.environ["QUETZAL_CONTEXT_LEN"] == "32768"
    assert os.environ["QUETZAL_HF_REVISION"] == "9" * 40
    assert os.environ["QUETZAL_HF_SNAPSHOT"] == str(weights.resolve())
    assert os.environ["MESH_DEVICE"] == "P150x4"


def test_configure_quetzal_provider_rejects_logical_mesh_for_physical_catalog(
    monkeypatch, tmp_path, run_vllm_api_server_module
):
    model_spec = _quetzal_model_spec(env_vars=_quetzal_provider_env())
    _set_quetzal_provider_runtime_env(monkeypatch, tmp_path)
    monkeypatch.setenv("MESH_DEVICE", "P300x2")

    with pytest.raises(RuntimeError, match="physical mesh"):
        run_vllm_api_server_module.configure_quetzal_provider(model_spec)


@pytest.mark.parametrize(
    "env_vars",
    [
        {"VLLM_PLUGINS": "quetzal_model_registry,tt"},
        dict(QUETZAL_VLLM="1", VLLM_PLUGINS="tt_model_registry,tt"),
    ],
)
def test_configure_quetzal_provider_rejects_missing_or_wrong_catalog_selection(
    monkeypatch, tmp_path, run_vllm_api_server_module, env_vars
):
    _set_quetzal_provider_runtime_env(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match="QUETZAL_VLLM|VLLM_PLUGINS"):
        run_vllm_api_server_module.configure_quetzal_provider(
            _quetzal_model_spec(env_vars=env_vars)
        )


@pytest.mark.parametrize(
    ("failure", "expected_error"),
    [
        ("root", "requires QUETZAL_PACKAGE_ROOT"),
        ("symlink", "is not a directory"),
        ("digest", "lowercase SHA-256"),
        ("model", "canonical hf_model_repo"),
        ("context", "context identity"),
        ("batch", "max_concurrency and vLLM max_num_seqs to match"),
        ("device", "does not support device_type"),
        ("environment", "context identity"),
        ("auxiliary", "QUETZAL_AUXILIARY_ROOTS_JSON"),
    ],
)
def test_admit_quetzal_bundle_rejects_bad_selection(
    monkeypatch, tmp_path, run_vllm_api_server_module, failure, expected_error
):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    _set_quetzal_bundle_env(monkeypatch, bundle)
    spec = _quetzal_model_spec()
    if failure == "root":
        monkeypatch.delenv("QUETZAL_PACKAGE_ROOT")
    elif failure == "symlink":
        link = tmp_path / "link"
        link.symlink_to(bundle, target_is_directory=True)
        monkeypatch.setenv("QUETZAL_PACKAGE_ROOT", str(link))
    elif failure == "digest":
        monkeypatch.delenv("QUETZAL_BUNDLE_MANIFEST_SHA256")
    elif failure == "model":
        spec["hf_model_repo"] = ""
    elif failure in ("context", "batch"):
        key = "max_model_len" if failure == "context" else "max_num_seqs"
        spec["device_model_spec"]["vllm_args"][key] = "2"
    elif failure == "device":
        spec["device_type"] = "N300"
    elif failure == "environment":
        monkeypatch.setenv("QUETZAL_CONTEXT_LEN", "8192")
    else:
        monkeypatch.setenv("QUETZAL_AUXILIARY_ROOTS_JSON", "not-json")

    with pytest.raises(RuntimeError, match=expected_error):
        run_vllm_api_server_module.admit_quetzal_bundle(spec)


def test_admit_quetzal_bundle_calls_public_runtime_resolver(
    monkeypatch, tmp_path, run_vllm_api_server_module
):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    _set_quetzal_bundle_env(monkeypatch, bundle)
    manifest_sha256 = "1" * 64
    monkeypatch.setenv("QUETZAL_BUNDLE_MANIFEST_SHA256", manifest_sha256)
    auxiliary_root = tmp_path / "sha256-experts"
    monkeypatch.setenv(
        "QUETZAL_AUXILIARY_ROOTS_JSON", json.dumps({"experts": str(auxiliary_root)})
    )
    monkeypatch.setenv("QUETZAL_WEIGHTS", "/untrusted/legacy/weights.pt")
    resolver = MagicMock(
        return_value={
            "schema": "ttq.artifact_bundle/v2",
            "manifest_sha256": manifest_sha256,
            "identity": {"model_id": "meta-llama/Llama-3.2-1B-Instruct"},
            "auxiliary": {"references": 1},
        }
    )
    _install_artifact_discovery_module(monkeypatch, resolver)
    mock_logger = MagicMock()
    monkeypatch.setattr(run_vllm_api_server_module, "logger", mock_logger)

    run_vllm_api_server_module.admit_quetzal_bundle(_quetzal_model_spec())

    resolver.assert_called_once_with(
        bundle,
        expected_manifest_sha256=manifest_sha256,
        model_id="meta-llama/Llama-3.2-1B-Instruct",
        context_len=32768,
        expected_variant="p150x4",
        expected_batch_size=1,
        auxiliary_roots={"experts": str(auxiliary_root)},
        runtime_tt_metal_commit=None,
        trace_region_bytes=134217728,
    )
    assert "weights.pt" not in repr(resolver.call_args)
    mock_logger.info.assert_called_once()


def test_admit_quetzal_bundle_passes_matching_batched_capacity_to_resolver(
    monkeypatch, tmp_path, run_vllm_api_server_module
):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    _set_quetzal_bundle_env(monkeypatch, bundle)
    spec = _quetzal_model_spec()
    spec["device_model_spec"]["max_concurrency"] = 32
    spec["device_model_spec"]["vllm_args"]["max_num_seqs"] = "32"
    runtime_commit = "f" * 40
    monkeypatch.setenv("TT_METAL_COMMIT_SHA_OR_TAG", runtime_commit)
    resolver = MagicMock(
        return_value={
            "schema": "ttq.artifact_bundle/v2",
            "manifest_sha256": "a" * 64,
            "auxiliary": {"references": 0},
        }
    )
    _install_artifact_discovery_module(monkeypatch, resolver)

    run_vllm_api_server_module.admit_quetzal_bundle(spec)

    assert resolver.call_args.kwargs["expected_batch_size"] == 32
    assert resolver.call_args.kwargs["runtime_tt_metal_commit"] == runtime_commit
    assert os.environ["QUETZAL_RUNTIME_TT_METAL_COMMIT"] == runtime_commit
    assert resolver.call_args.kwargs["trace_region_bytes"] == 134217728


@pytest.mark.parametrize("value", [None, True, False, 0, -1, 1.5, "134217728"])
def test_quetzal_trace_rejects_invalid_resolved_value(
    value, run_vllm_api_server_module
):
    spec = _quetzal_model_spec()
    spec["device_model_spec"]["vllm_args"]["additional_config"] = {
        "tt": {"trace_region_size": value}
    }
    with pytest.raises(RuntimeError, match="positive integer"):
        run_vllm_api_server_module._quetzal_trace_region_bytes(spec)


@pytest.mark.parametrize("config", [None, {}, [], "{broken", '{"tt": null}'])
def test_quetzal_trace_rejects_missing_or_malformed_config(
    config, run_vllm_api_server_module
):
    spec = _quetzal_model_spec()
    spec["device_model_spec"]["vllm_args"]["additional_config"] = config
    with pytest.raises(RuntimeError):
        run_vllm_api_server_module._quetzal_trace_region_bytes(spec)


@pytest.mark.parametrize("source", ["override", "environment", "catalog"])
def test_quetzal_trace_rejects_conflicting_sources(
    source, monkeypatch, run_vllm_api_server_module
):
    spec = _quetzal_model_spec()
    if source == "override":
        spec["device_model_spec"]["override_tt_config"] = {
            "trace_region_size": 90000000
        }
    elif source == "environment":
        monkeypatch.setenv("QZ_TRACE_REGION_BYTES", "90000000")
    else:
        spec["env_vars"] = {"QZ_TRACE_REGION_BYTES": "90000000"}
    with pytest.raises(RuntimeError, match="conflicts"):
        run_vllm_api_server_module._quetzal_trace_region_bytes(spec)


def test_quetzal_provider_exports_resolved_trace_for_bootstrap(
    monkeypatch, tmp_path, run_vllm_api_server_module
):
    spec = _quetzal_model_spec(env_vars=_quetzal_provider_env())
    _set_quetzal_provider_runtime_env(monkeypatch, tmp_path)
    spec["device_model_spec"]["override_tt_config"] = {"trace_region_size": 134217728}
    run_vllm_api_server_module.configure_quetzal_provider(spec)
    assert os.environ["QZ_TRACE_REGION_BYTES"] == "134217728"


@pytest.mark.parametrize(
    ("image_commit", "runtime_commit", "expected_error"),
    [
        (None, None, "immutable lowercase 40-hex"),
        ("v0.60.0", None, "immutable lowercase 40-hex"),
        ("f" * 40, "e" * 40, "runtime environment tt-metal commit differs"),
    ],
)
def test_batched_admission_rejects_unverified_runtime_revision(
    monkeypatch,
    tmp_path,
    run_vllm_api_server_module,
    image_commit,
    runtime_commit,
    expected_error,
):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    _set_quetzal_bundle_env(monkeypatch, bundle)
    spec = _quetzal_model_spec()
    spec["device_model_spec"]["max_concurrency"] = 32
    spec["device_model_spec"]["vllm_args"]["max_num_seqs"] = "32"
    if image_commit is None:
        monkeypatch.delenv("TT_METAL_COMMIT_SHA_OR_TAG", raising=False)
    else:
        monkeypatch.setenv("TT_METAL_COMMIT_SHA_OR_TAG", image_commit)
    if runtime_commit is None:
        monkeypatch.delenv("QUETZAL_RUNTIME_TT_METAL_COMMIT", raising=False)
    else:
        monkeypatch.setenv("QUETZAL_RUNTIME_TT_METAL_COMMIT", runtime_commit)

    with pytest.raises(RuntimeError, match=expected_error):
        run_vllm_api_server_module.admit_quetzal_bundle(spec)


def test_admit_quetzal_bundle_uses_catalog_package_fallback(
    monkeypatch, tmp_path, run_vllm_api_server_module
):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    auxiliary_root = tmp_path / "sha256-experts"
    manifest_sha256 = "2" * 64
    for name in run_vllm_api_server_module.QUETZAL_EXTERNAL_PACKAGE_ENV:
        monkeypatch.delenv(name, raising=False)
    spec = _quetzal_model_spec(
        env_vars={
            **_quetzal_provider_env(),
            "QUETZAL_PACKAGE_ROOT": str(bundle),
            "QUETZAL_BUNDLE_MANIFEST_SHA256": manifest_sha256,
            "QUETZAL_AUXILIARY_ROOTS_JSON": json.dumps(
                {"experts": str(auxiliary_root)}
            ),
        }
    )
    resolver = MagicMock(
        return_value={
            "schema": "ttq.artifact_bundle/v2",
            "manifest_sha256": manifest_sha256,
            "auxiliary": {"references": 1},
        }
    )
    _install_artifact_discovery_module(monkeypatch, resolver)

    run_vllm_api_server_module.admit_quetzal_bundle(spec)

    resolver.assert_called_once_with(
        bundle,
        expected_manifest_sha256=manifest_sha256,
        model_id="meta-llama/Llama-3.2-1B-Instruct",
        context_len=32768,
        expected_variant="p150x4",
        expected_batch_size=1,
        auxiliary_roots={"experts": str(auxiliary_root)},
        runtime_tt_metal_commit=None,
        trace_region_bytes=134217728,
    )


@pytest.mark.parametrize("wrapped_catalog", [False, True])
def test_load_model_spec_accepts_legacy_and_wrapped_catalogs(
    monkeypatch, tmp_path, run_vllm_api_server_module, wrapped_catalog
):
    catalog = _build_catalog()
    if wrapped_catalog:
        catalog = {
            "schema_version": "0.1.0",
            "release_version": "0.9.0",
            "model_specs": catalog,
        }

    specs_path = tmp_path / "model_spec.json"
    specs_path.write_text(json.dumps(catalog))

    monkeypatch.setenv("MODEL_SPECS_JSON_PATH", str(specs_path))
    monkeypatch.delenv("RUNTIME_MODEL_SPEC_JSON_PATH", raising=False)

    model_spec = run_vllm_api_server_module.load_model_spec(
        model_arg="mistralai/Mistral-7B-Instruct-v0.3",
        device_arg="n150",
    )

    assert model_spec["model_id"] == "id_tt-transformers_Mistral-7B-Instruct-v0.3_n150"
    assert model_spec["impl"]["impl_name"] == "tt-transformers"


def test_set_vllm_sys_argv_merges_defaults_and_passthrough_overrides(
    monkeypatch, run_vllm_api_server_module
):
    monkeypatch.setattr(sys, "argv", ["run_vllm_api_server.py", "--stale-wrapper-arg"])

    args = argparse.Namespace(service_port=7001)
    default_vllm_args = {
        "model": "mistralai/Mistral-7B-Instruct-v0.3",
        "port": 8000,
        "max_model_len": "8192",
        "seed": "9472",
        "disable-log-requests": False,
    }

    run_vllm_api_server_module.set_vllm_sys_argv(
        args,
        [
            "--max-model-len",
            "4096",
            "--disable-log-requests",
            "--guided-decoding-backend=outlines",
        ],
        default_vllm_args,
    )

    assert default_vllm_args == {
        "model": "mistralai/Mistral-7B-Instruct-v0.3",
        "port": 8000,
        "max_model_len": "8192",
        "seed": "9472",
        "disable-log-requests": False,
    }
    assert sys.argv == [
        "run_vllm_api_server.py",
        "--max-model-len",
        "4096",
        "--disable-log-requests",
        "--guided-decoding-backend=outlines",
        "--port",
        "7001",
        "--model",
        "mistralai/Mistral-7B-Instruct-v0.3",
        "--seed",
        "9472",
    ]


def test_set_vllm_sys_argv_honors_equals_style_overrides(
    monkeypatch, run_vllm_api_server_module
):
    monkeypatch.setattr(sys, "argv", ["run_vllm_api_server.py"])

    run_vllm_api_server_module.set_vllm_sys_argv(
        argparse.Namespace(service_port=None),
        [
            "--max-model-len=4096",
            "--max-log-len",
            "64",
        ],
        {
            "port": 8000,
            "max_model_len": "8192",
            "max-log-len": "32",
        },
    )

    assert sys.argv == [
        "run_vllm_api_server.py",
        "--max-model-len=4096",
        "--max-log-len",
        "64",
        "--port",
        "8000",
    ]


def test_set_vllm_sys_argv_logs_multiline_bash_command(
    monkeypatch, run_vllm_api_server_module
):
    monkeypatch.setattr(sys, "argv", ["run_vllm_api_server.py"])
    mock_logger = MagicMock()
    monkeypatch.setattr(run_vllm_api_server_module, "logger", mock_logger)

    run_vllm_api_server_module.set_vllm_sys_argv(
        argparse.Namespace(service_port=None),
        [
            "--disable-log-requests",
            "--served-model-name",
            "my model",
            "--guided-decoding-backend=outlines backend",
        ],
        {
            "port": 8000,
        },
    )

    mock_logger.info.assert_called_once_with(
        "vLLM command:\n"
        "vllm serve \\\n"
        "  --disable-log-requests \\\n"
        "  --served-model-name 'my model' \\\n"
        "  '--guided-decoding-backend=outlines backend' \\\n"
        "  --port 8000"
    )


def _vllm_argv_for(run_vllm_api_server_module, monkeypatch, passthrough, defaults):
    monkeypatch.setattr(sys, "argv", ["run_vllm_api_server.py"])
    run_vllm_api_server_module.set_vllm_sys_argv(
        argparse.Namespace(service_port=None), passthrough, defaults
    )
    return sys.argv[1:]


@pytest.fixture(params=["openai", "launchers", "common"])
def vllm_cli_args(monkeypatch, run_vllm_api_server_module, request):
    monkeypatch.delitem(sys.modules, "vllm.entrypoints.openai.cli_args")
    cli_args = _install_mock_vllm_serve_parser(
        monkeypatch, sys.modules["vllm"], namespace=request.param
    )
    if request.param == "launchers":
        # vLLM 0.32 ships the common package without cli_args
        common = types.ModuleType("vllm.entrypoints.common")
        common.__path__ = []
        monkeypatch.setitem(sys.modules, common.__name__, common)
    return cli_args


def test_set_vllm_sys_argv_supports_vllm_parser_locations(
    monkeypatch, run_vllm_api_server_module, vllm_cli_args
):
    origins = '["https://example.com"]'
    assert _vllm_argv_for(
        run_vllm_api_server_module,
        monkeypatch,
        ["--served-model-name", '["model", "alias"]', "--allowed-origins", origins],
        {"cudagraph_capture_sizes": [1, 2, 4]},
    ) == [
        "--served-model-name",
        "model",
        "alias",
        "--allowed-origins",
        origins,
        "--cudagraph_capture_sizes",
        "1",
        "2",
        "4",
    ]
    vllm_cli_args.make_arg_parser.assert_called_once()


def test_multi_value_arg_names_falls_back_when_launchers_has_no_cli_args(
    monkeypatch, run_vllm_api_server_module
):
    launchers = types.ModuleType("vllm.entrypoints.launchers")
    launchers.__path__ = []
    monkeypatch.setitem(sys.modules, launchers.__name__, launchers)

    names = run_vllm_api_server_module._vllm_multi_value_arg_names()

    assert "served_model_name" in names
    assert "allowed_origins" not in names


@pytest.mark.parametrize(
    "failing_location",
    ["vllm.entrypoints.common.cli_args", "vllm.entrypoints.launchers.cli_args"],
)
def test_multi_value_arg_names_preserves_missing_dependency_error(
    monkeypatch, run_vllm_api_server_module, failing_location
):
    real_import = builtins.__import__
    missing_dependency = ModuleNotFoundError("No module named 'torch'", name="torch")

    def import_with_missing_dependency(name, *args, **kwargs):
        if name == failing_location:
            raise missing_dependency
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_with_missing_dependency)

    with pytest.raises(ModuleNotFoundError) as exc_info:
        run_vllm_api_server_module._vllm_multi_value_arg_names()

    assert exc_info.value is missing_dependency
    sys.modules["vllm.entrypoints.openai.cli_args"].make_arg_parser.assert_not_called()


@pytest.mark.parametrize(
    "passthrough",
    [
        ["--served-model-name", '["Qwen/Qwen3.6-27B", "local-vlm"]'],
        ['--served-model-name=["Qwen/Qwen3.6-27B", "local-vlm"]'],
    ],
    ids=["separate", "equals"],
)
def test_set_vllm_sys_argv_splits_json_list_for_multi_value_flag(
    monkeypatch, run_vllm_api_server_module, passthrough
):
    assert _vllm_argv_for(run_vllm_api_server_module, monkeypatch, passthrough, {}) == [
        "--served-model-name",
        "Qwen/Qwen3.6-27B",
        "local-vlm",
    ]


def test_multi_value_arg_names_does_not_load_vllm_general_plugins(
    monkeypatch, run_vllm_api_server_module, vllm_cli_args
):
    # vLLM's EngineArgs.add_cli_args runs load_general_plugins() while the serve
    # parser is built. A plugin that refuses before model/context are on argv
    # (Quetzal: "manifest-selected Quetzal serving requires exact model and
    # context") must not end the entrypoint while it only reads flag shapes.
    def refusing_plugins():
        raise RuntimeError(
            "Quetzal generated-provider registration failed; "
            "refusing to serve the tt_transformers reference model"
        )

    plugins = types.ModuleType("vllm.plugins")
    plugins.load_general_plugins = refusing_plugins
    engine = types.ModuleType("vllm.engine")
    engine.__path__ = []
    arg_utils = types.ModuleType("vllm.engine.arg_utils")
    arg_utils.load_general_plugins = refusing_plugins
    for name, module in (
        ("vllm.plugins", plugins),
        ("vllm.engine", engine),
        ("vllm.engine.arg_utils", arg_utils),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    cli_args = vllm_cli_args
    parser = cli_args.make_arg_parser.return_value

    def make_arg_parser(_parser):
        # Both binding styles vLLM has used: a module-level import in
        # arg_utils, and a function-local `from vllm.plugins import ...`.
        arg_utils.load_general_plugins()
        sys.modules["vllm.plugins"].load_general_plugins()
        return parser

    monkeypatch.setattr(cli_args, "make_arg_parser", make_arg_parser)

    names = run_vllm_api_server_module._vllm_multi_value_arg_names()

    assert {"served_model_name", "cudagraph_capture_sizes", "lora_modules"} <= names
    assert "allowed_origins" not in names
    # The real loader is restored for vLLM's own startup.
    assert plugins.load_general_plugins is refusing_plugins
    assert arg_utils.load_general_plugins is refusing_plugins


def test_set_vllm_sys_argv_keeps_json_list_for_single_value_flag(
    monkeypatch, run_vllm_api_server_module
):
    # nargs=None, type=json.loads: splitting it makes vLLM exit at parsing.
    origins = '["https://a.example", "https://b.example"]'
    assert _vllm_argv_for(
        run_vllm_api_server_module,
        monkeypatch,
        ["--allowed-origins", origins],
        {"default_chat_template_kwargs": {"enable_thinking": False}},
    ) == [
        "--allowed-origins",
        origins,
        "--default_chat_template_kwargs",
        '{"enable_thinking": false}',
    ]


def test_set_vllm_sys_argv_leaves_plain_multi_value_tokens_alone(
    monkeypatch, run_vllm_api_server_module
):
    assert _vllm_argv_for(
        run_vllm_api_server_module,
        monkeypatch,
        ["--served-model-name", "Qwen/Qwen3.6-27B", "local-vlm"],
        {},
    ) == ["--served-model-name", "Qwen/Qwen3.6-27B", "local-vlm"]


def test_set_vllm_sys_argv_splits_spec_default_lists_for_multi_value_flags(
    monkeypatch, run_vllm_api_server_module
):
    assert _vllm_argv_for(
        run_vllm_api_server_module,
        monkeypatch,
        [],
        {
            "served_model_name": ["Qwen/Qwen3.6-27B", "local-vlm"],
            "cudagraph_capture_sizes": [1, 2, 4],
            "lora_modules": [{"name": "adapter", "path": "/adapters/a"}],
            "hf_overrides": {"max_seq_len": 4096},
        },
    ) == [
        "--served_model_name",
        "Qwen/Qwen3.6-27B",
        "local-vlm",
        "--cudagraph_capture_sizes",
        "1",
        "2",
        "4",
        "--lora_modules",
        '{"name": "adapter", "path": "/adapters/a"}',
        "--hf_overrides",
        '{"max_seq_len": 4096}',
    ]


def test_set_vllm_sys_argv_drops_empty_list_for_multi_value_flag(
    monkeypatch, run_vllm_api_server_module
):
    # A bare nargs='+' flag is an argparse error, so an empty list falls back to vLLM's default.
    assert (
        _vllm_argv_for(
            run_vllm_api_server_module,
            monkeypatch,
            ["--served-model-name", "[]"],
            {"cudagraph_capture_sizes": []},
        )
        == []
    )


@pytest.mark.parametrize(
    ("passthrough", "default_key"),
    [
        ("--no-async-scheduling", "async-scheduling"),
        ("--async-scheduling", "no_async_scheduling"),
        ("--disable-prefix-caching", "enable_prefix_caching"),
        ("--enable-prefix-caching", "no-enable-prefix-caching"),
    ],
)
def test_set_vllm_sys_argv_flag_drops_defaults_of_the_same_destination(
    monkeypatch, run_vllm_api_server_module, passthrough, default_key
):
    # A default with another spelling of the same vLLM destination would follow the
    # passthrough flag and win.
    assert _vllm_argv_for(
        run_vllm_api_server_module,
        monkeypatch,
        [passthrough],
        {default_key: True, "max_model_len": "8192"},
    ) == [passthrough, "--max_model_len", "8192"]


# vLLM 0.34 declares these options with EnableDisableAction: each spelling of an
# option sets its destination, the last flag wins, and FlexibleArgumentParser reads
# --x_y as --x-y.
_VLLM_BOOLEAN_SPELLINGS = {
    "--async-scheduling": ("async_scheduling", True),
    "--no-async-scheduling": ("async_scheduling", False),
    "--enable-prefix-caching": ("enable_prefix_caching", True),
    "--no-enable-prefix-caching": ("enable_prefix_caching", False),
    "--disable-prefix-caching": ("enable_prefix_caching", False),
}


def _vllm_boolean_flags(vllm_argv, dest):
    return [
        token
        for token in vllm_argv
        if _VLLM_BOOLEAN_SPELLINGS.get(token.replace("_", "-"), (None,))[0] == dest
    ]


def _vllm_boolean_value(vllm_argv, dest):
    flags = _vllm_boolean_flags(vllm_argv, dest)
    return _VLLM_BOOLEAN_SPELLINGS[flags[-1].replace("_", "-")][1] if flags else None


def _qwen38_galaxy_spec_with(spec_default, dest):
    """The Galaxy entry of the Qwen3.8 MTP dev spec, with spec_default as its only flag for dest."""
    spec = copy.deepcopy(
        next(
            spec
            for spec in get_model_spec_map(
                load_templates_from_yaml(DEV_LLM_SPECS_PATH)
            ).values()
            if spec.impl.impl_id == "qwen36_blackhole_mtp"
            and spec.device_type == DeviceTypes.BLACKHOLE_GALAXY
        )
    )
    vllm_args = {
        key: value
        for key, value in spec.device_model_spec.vllm_args.items()
        if not _vllm_boolean_flags([f"--{key}"], dest)
    }
    vllm_args[spec_default] = True
    object.__setattr__(spec.device_model_spec, "vllm_args", vllm_args)
    return spec


_BOOLEAN_OVERRIDES = pytest.mark.parametrize(
    ("spec_default", "override", "dest", "expected"),
    [
        ("async-scheduling", "no-async-scheduling", "async_scheduling", False),
        ("no-async-scheduling", "async-scheduling", "async_scheduling", True),
        (
            "enable_prefix_caching",
            "disable-prefix-caching",
            "enable_prefix_caching",
            False,
        ),
        (
            "no-enable-prefix-caching",
            "enable-prefix-caching",
            "enable_prefix_caching",
            True,
        ),
    ],
)


@_BOOLEAN_OVERRIDES
@pytest.mark.parametrize(
    "dev_mode", [True, False], ids=["runtime-spec-defaults", "catalog-defaults"]
)
def test_docker_boolean_override_replaces_every_spelling_of_the_spec_default(
    monkeypatch,
    run_vllm_api_server_module,
    spec_default,
    override,
    dest,
    expected,
    dev_mode,
):
    catalog_spec = _qwen38_galaxy_spec_with(spec_default, dest)

    # 1. run.py applies --vllm-override-args to the runtime model spec.
    runtime_config = RuntimeConfig(
        model=catalog_spec.model_name,
        workflow="server",
        device="blackhole_galaxy",
        docker_server=True,
        dev_mode=dev_mode,
        vllm_override_args=json.dumps({override: True}),
    )
    runtime_spec = copy.deepcopy(catalog_spec)
    runtime_spec.apply_overrides(runtime_config)
    runtime_vllm_args = runtime_spec.device_model_spec.vllm_args
    assert runtime_vllm_args[override] is True
    assert _vllm_boolean_flags([f"--{key}" for key in runtime_vllm_args], dest) == [
        f"--{override}"
    ]

    # 2. generate_docker_run_command forwards the override after the image name.
    with patch("workflows.run_docker_server.short_uuid", return_value="test"):
        docker_command, _ = generate_docker_run_command(runtime_spec, runtime_config)
    container_argv = docker_command[
        docker_command.index(runtime_spec.docker_image) + 1 :
    ]
    assert f"--{override}" in container_argv

    # 3. The container entrypoint merges the forwarded flags with the spec defaults:
    #    the mounted runtime spec in dev mode, the catalog spec of the image otherwise.
    monkeypatch.setattr(sys, "argv", ["run_vllm_api_server.py", *container_argv])
    args, passthrough_argv = run_vllm_api_server_module.parse_args()
    spec_for_defaults = runtime_spec if dev_mode else catalog_spec
    run_vllm_api_server_module.set_vllm_sys_argv(
        args,
        passthrough_argv,
        spec_for_defaults.get_serialized_dict()["device_model_spec"]["vllm_args"],
    )

    vllm_argv = sys.argv[1:]
    assert _vllm_boolean_flags(vllm_argv, dest) == [f"--{override}"]
    assert _vllm_boolean_value(vllm_argv, dest) is expected


@_BOOLEAN_OVERRIDES
def test_local_server_boolean_override_replaces_every_spelling_of_the_spec_default(
    monkeypatch,
    tmp_path,
    run_vllm_api_server_module,
    spec_default,
    override,
    dest,
    expected,
):
    catalog_spec = _qwen38_galaxy_spec_with(spec_default, dest)
    tt_metal_home = tmp_path / "tt-metal"
    (tt_metal_home / "python_env" / "bin").mkdir(parents=True)

    # 1. run.py applies --vllm-override-args to the runtime model spec and writes it.
    runtime_config = RuntimeConfig(
        model=catalog_spec.model_name,
        workflow="server",
        device="blackhole_galaxy",
        local_server=True,
        dev_mode=True,
        tt_metal_home=str(tt_metal_home),
        vllm_override_args=json.dumps({override: True}),
    )
    runtime_spec = copy.deepcopy(catalog_spec)
    runtime_spec.apply_overrides(runtime_config)
    json_fpath = runtime_spec.to_json(run_id="test", output_dir=str(tmp_path))

    # 2. generate_local_run_command forwards no vLLM flags: the runtime spec is the
    #    only source of the override.
    cache_root = tmp_path / "cache"
    setup_config = types.SimpleNamespace(
        host_model_volume_root=cache_root,
        host_tt_metal_cache_dir=cache_root / "tt_metal_cache",
        host_hf_cache=None,
        host_weights_dir=None,
        host_model_weights_snapshot_dir=None,
        host_model_weights_mount_dir=None,
        persistent_volume_root=tmp_path,
    )
    command, env, _ = generate_local_run_command(
        runtime_spec, runtime_config, json_fpath, setup_config
    )
    server_argv = command[2:]
    assert not _vllm_boolean_flags(server_argv, dest)

    # 3. The entrypoint reads the runtime spec and builds the vLLM argv from it.
    monkeypatch.setenv(
        "RUNTIME_MODEL_SPEC_JSON_PATH", env["RUNTIME_MODEL_SPEC_JSON_PATH"]
    )
    monkeypatch.setattr(sys, "argv", ["run_vllm_api_server.py", *server_argv])
    args, passthrough_argv = run_vllm_api_server_module.parse_args()
    model_spec = run_vllm_api_server_module.load_model_spec(
        model_arg=args.model, device_arg=args.tt_device
    )
    run_vllm_api_server_module.set_vllm_sys_argv(
        args, passthrough_argv, model_spec["device_model_spec"]["vllm_args"]
    )

    vllm_argv = sys.argv[1:]
    assert _vllm_boolean_flags(vllm_argv, dest) == [f"--{override}"]
    assert _vllm_boolean_value(vllm_argv, dest) is expected


def test_diffusiongemma_launch_uses_standalone_plugin_vllm_024_contract(
    monkeypatch, run_vllm_api_server_module
):
    template = next(
        item
        for item in load_templates_from_yaml(DEV_LLM_SPECS_PATH)
        if item.weights == ["google/diffusiongemma-26B-A4B-it"]
    )
    device_spec = template.expand_to_specs()[0].device_model_spec
    monkeypatch.setattr(sys, "argv", ["run_vllm_api_server.py"])

    run_vllm_api_server_module.set_vllm_sys_argv(
        argparse.Namespace(service_port=8000),
        [],
        device_spec.vllm_args,
    )

    # FlexibleArgumentParser accepts underscores, but normalize them here to
    # compare against the canonical vLLM 0.24 serve flag spellings.
    argv = [
        token.replace("_", "-") if token.startswith("--") else token
        for token in sys.argv[1:]
    ]

    def value(flag):
        return argv[argv.index(flag) + 1]

    assert value("--max-model-len") == "262144"
    assert value("--max-num-batched-tokens") == "262144"
    assert value("--max-num-seqs") == "1"
    assert value("--block-size") == "64"
    assert value("--generation-config") == "vllm"
    assert value("--default-chat-template-kwargs") == '{"enable_thinking": true}'
    assert "--no-enable-prefix-caching" in argv
    assert "--no-enable-chunked-prefill" in argv
    assert "--no-async-scheduling" in argv
    assert json.loads(value("--additional-config")) == {
        "tt": {
            "sample_on_device_mode": "all",
            "enable_model_warmup": True,
            "trace_mode": "all",
            "trace_region_size": 3758096384,
        }
    }
    assert "--reasoning-parser" not in argv
    assert "--vllm-dir" not in argv


def test_vllm_dockerfile_checks_out_supplied_standalone_plugin_ref():
    dockerfile = VLLM_DOCKERFILE_PATH.read_text()

    assert "git clone https://github.com/tenstorrent/vllm-tt-plugin.git" in dockerfile
    assert "git checkout ${TT_VLLM_COMMIT_SHA_OR_TAG}" in dockerfile
    # The plugin block is a plain checkout; the ref-resolution fallback is gone.
    # (tt-metal's own block still legitimately uses git fetch.)
    assert "git ls-remote" not in dockerfile
    assert "resolved_sha" not in dockerfile
    assert "git fetch --depth 1 origin ${TT_VLLM_COMMIT_SHA_OR_TAG}" not in dockerfile
    assert "source docs/install-vllm-tt.sh" in dockerfile
    assert "git clone https://github.com/tenstorrent/vllm.git" not in dockerfile
    # The tt-metal venv is Python 3.12 with its interpreter bundled, created and activated
    # before ttnn is built (build_metal.sh builds the bindings for the python3 on PATH); the
    # runtime stage keeps the venv's own links instead of re-linking a system python.
    create = dockerfile.index(
        "bash ./create_venv.sh --python-version 3.12 --bundle-python"
    )
    activate = dockerfile.index("source ${PYTHON_ENV_DIR}/bin/activate", create)
    assert create < activate < dockerfile.index("bash ./build_metal.sh")
    assert "/usr/bin/python3" not in dockerfile


def test_vllm_dockerfile_exposes_tt_metal_device_build_in_both_stages():
    dockerfile = VLLM_DOCKERFILE_PATH.read_text()

    assert dockerfile.count("TT_METAL_DEVICE_BUILD=${TT_METAL_HOME}/build") == 2


@pytest.mark.parametrize(
    ("argv", "expected_port"),
    [
        (["run_vllm_api_server.py", "--port", "9001"], 9001),
        (["run_vllm_api_server.py", "--port=9002"], 9002),
        (["run_vllm_api_server.py"], 8000),
    ],
)
def test_resolve_service_port_reads_port_from_sys_argv(
    monkeypatch, run_vllm_api_server_module, argv, expected_port
):
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setenv("SERVICE_PORT", "8000")

    assert run_vllm_api_server_module.resolve_service_port() == expected_port


@pytest.mark.parametrize(
    "plugin_config",
    [
        json.dumps({"tt": {}}),
        {"tt": {}},
        "",
        "not-json",
        None,
    ],
)
def test_absorb_empty_plugin_config(run_vllm_api_server_module, plugin_config):
    default_vllm_args = {"port": 8000}
    if plugin_config is not None:
        default_vllm_args["plugin_config"] = plugin_config

    run_vllm_api_server_module.absorb_plugin_config_into_additional_config(
        default_vllm_args
    )

    assert "plugin_config" not in default_vllm_args
    assert "plugin-config" not in default_vllm_args
    assert "additional_config" not in default_vllm_args


def test_absorb_plugin_config(
    run_vllm_api_server_module,
):
    default_vllm_args = {
        "port": 8000,
        "plugin_config": json.dumps({"tt": {"trace_mode": False, "foo": 1}}),
    }

    run_vllm_api_server_module.absorb_plugin_config_into_additional_config(
        default_vllm_args
    )

    assert "plugin_config" not in default_vllm_args
    assert default_vllm_args["additional_config"] == {
        "tt": {"trace_mode": False, "foo": 1}
    }


def test_absorb_plugin_config_preserves_existing_tt_values(
    run_vllm_api_server_module,
):
    default_vllm_args = {
        "plugin_config": {"tt": {"tt_data_parallel": 99, "foo": 1}},
        "additional_config": json.dumps(
            {
                "tt": {"tt_data_parallel": 2},
                "other_plugin": {"enabled": True},
            }
        ),
    }

    run_vllm_api_server_module.absorb_plugin_config_into_additional_config(
        default_vllm_args
    )

    assert default_vllm_args["additional_config"]["tt"] == {
        "tt_data_parallel": 2,
        "foo": 1,
    }
    assert default_vllm_args["additional_config"]["other_plugin"] == {"enabled": True}


def test_model_spec_can_disable_and_clear_inherited_metal_timeout(
    monkeypatch, run_vllm_api_server_module
):
    monkeypatch.setenv("TT_METAL_OPERATION_TIMEOUT_SECONDS", "5.0")
    monkeypatch.setenv(
        "TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE", "stale-triage-command"
    )
    # Registered with monkeypatch so the value set_runtime_env_vars writes
    # into os.environ is removed again at teardown.
    monkeypatch.setenv("DISABLE_METAL_OP_TIMEOUT", "0")
    model_spec = {
        "device_model_spec": {
            "env_vars": {
                "DISABLE_METAL_OP_TIMEOUT": "1",
            }
        }
    }

    run_vllm_api_server_module.set_runtime_env_vars(model_spec)
    run_vllm_api_server_module.set_metal_timeout_env_vars()

    assert os.environ["DISABLE_METAL_OP_TIMEOUT"] == "1"
    assert "TT_METAL_OPERATION_TIMEOUT_SECONDS" not in os.environ
    assert "TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE" not in os.environ


@pytest.mark.parametrize(
    "selected_root",
    [
        None,
        "/mnt/models/quetzal/package",
        "/home/container_app_user/quetzal/package",
    ],
)
def test_runtime_env_preserves_external_package_or_uses_catalog_fallback(
    monkeypatch, run_vllm_api_server_module, selected_root
):
    if selected_root:
        monkeypatch.setenv("QUETZAL_PACKAGE_ROOT", selected_root)
        monkeypatch.setenv("QUETZAL_BUNDLE_MANIFEST_SHA256", "a" * 64)
        monkeypatch.setenv(
            "QUETZAL_AUXILIARY_ROOTS_JSON", '{"experts":"/external/experts"}'
        )
    else:
        monkeypatch.delenv("QUETZAL_PACKAGE_ROOT", raising=False)
        monkeypatch.delenv("QUETZAL_BUNDLE_MANIFEST_SHA256", raising=False)
        monkeypatch.delenv("QUETZAL_AUXILIARY_ROOTS_JSON", raising=False)
    model_spec = {
        "impl": {"impl_id": "quetzal"},
        "env_vars": {
            "QUETZAL_PACKAGE_ROOT": "/catalog/package",
            "QUETZAL_BUNDLE_MANIFEST_SHA256": "b" * 64,
            "QUETZAL_AUXILIARY_ROOTS_JSON": '{"experts":"/catalog/experts"}',
        },
    }

    run_vllm_api_server_module.set_runtime_env_vars(model_spec)

    assert (
        os.environ["QUETZAL_PACKAGE_ROOT"],
        os.environ["QUETZAL_BUNDLE_MANIFEST_SHA256"],
    ) == (selected_root or "/catalog/package", ("a" if selected_root else "b") * 64)
    assert os.environ["QUETZAL_AUXILIARY_ROOTS_JSON"] == (
        '{"experts":"/external/experts"}'
        if selected_root
        else '{"experts":"/catalog/experts"}'
    )


def test_main_passes_passthrough_port_to_trace_capture(
    monkeypatch, run_vllm_api_server_module
):
    args = argparse.Namespace(
        model="mistralai/Mistral-7B-Instruct-v0.3",
        tt_device="n150",
        device=None,
        engine=None,
        impl=None,
        no_auth=False,
        disable_trace_capture=False,
        service_port=None,
    )
    model_spec = {
        "model_id": "id_tt-transformers_Mistral-7B-Instruct-v0.3_n150",
        "impl": {"impl_id": "tt-transformers"},
        "device_model_spec": {"vllm_args": {"port": 8000}},
    }

    monkeypatch.setattr(
        run_vllm_api_server_module, "parse_args", lambda: (args, ["--port", "9001"])
    )
    monkeypatch.setattr(
        run_vllm_api_server_module,
        "load_model_spec",
        MagicMock(return_value=model_spec),
    )
    monkeypatch.setattr(run_vllm_api_server_module, "set_cache_paths", MagicMock())
    monkeypatch.setattr(
        run_vllm_api_server_module, "ensure_weights_available", MagicMock()
    )
    register = MagicMock()
    monkeypatch.setattr(run_vllm_api_server_module, "register_tt_models", register)
    env_setup_order = []
    monkeypatch.setattr(
        run_vllm_api_server_module,
        "set_metal_timeout_env_vars",
        MagicMock(side_effect=lambda: env_setup_order.append("metal_timeout")),
    )
    monkeypatch.setattr(
        run_vllm_api_server_module,
        "set_runtime_env_vars",
        MagicMock(side_effect=lambda _spec: env_setup_order.append("runtime_env")),
    )
    monkeypatch.setattr(run_vllm_api_server_module, "runtime_settings", MagicMock())
    monkeypatch.setattr(run_vllm_api_server_module.runpy, "run_module", MagicMock())
    monkeypatch.setattr(sys, "argv", ["run_vllm_api_server.py"])
    start_trace_capture = MagicMock()
    monkeypatch.setattr(
        run_vllm_api_server_module, "start_trace_capture", start_trace_capture
    )

    run_vllm_api_server_module.main()

    start_trace_capture.assert_called_once_with(
        model_spec,
        disable_trace_capture=False,
        service_port=9001,
    )
    assert env_setup_order == ["runtime_env", "metal_timeout"]
    register.assert_called_once_with("tt-transformers")


def test_main_admits_quetzal_bundle_before_startup_side_effects(
    monkeypatch, run_vllm_api_server_module
):
    spec = _quetzal_model_spec(
        model_id="id_quetzal_Llama-3.2-1B-Instruct_p300x2",
        env_vars=_quetzal_provider_env(),
    )
    module = run_vllm_api_server_module
    monkeypatch.setattr(module, "parse_args", lambda: (_quetzal_main_args(), []))
    monkeypatch.setattr(module, "load_model_spec", lambda **_kwargs: spec)
    monkeypatch.setattr(
        module,
        "admit_quetzal_bundle",
        MagicMock(side_effect=RuntimeError("bundle admission failed")),
    )
    later = MagicMock()
    for name in (
        "set_cache_paths",
        "ensure_weights_available",
        "register_tt_models",
        "set_runtime_env_vars",
        "configure_quetzal_provider",
    ):
        monkeypatch.setattr(module, name, later)

    with pytest.raises(RuntimeError, match="bundle admission failed"):
        module.main()

    later.assert_not_called()


def test_main_skips_native_registration_for_quetzal(
    monkeypatch, tmp_path, run_vllm_api_server_module
):
    spec = _quetzal_model_spec(
        model_id="id_quetzal_Llama-3.2-1B-Instruct_p300x2",
        env_vars=_quetzal_provider_env(),
    )
    module = run_vllm_api_server_module
    monkeypatch.setenv("TT_CACHE_PATH", "/cache")
    weights = _set_quetzal_provider_runtime_env(monkeypatch, tmp_path)
    monkeypatch.setattr(module, "parse_args", lambda: (_quetzal_main_args(), []))
    monkeypatch.setattr(module, "load_model_spec", lambda **_kwargs: spec)
    register = MagicMock()
    monkeypatch.setattr(module, "register_tt_models", register)
    for name in (
        "admit_quetzal_bundle",
        "set_runtime_env_vars",
        "set_metal_timeout_env_vars",
        "runtime_settings",
        "set_vllm_sys_argv",
        "start_trace_capture",
    ):
        monkeypatch.setattr(module, name, MagicMock())

    def assert_complete_provider_identity(*_args, **_kwargs):
        assert os.environ["QUETZAL_VLLM"] == "1"
        assert os.environ["VLLM_PLUGINS"] == "quetzal_model_registry,tt"
        assert os.environ["TT_VLLM_BUILTIN_MODELS"] == "0"
        assert os.environ["PYTHONSAFEPATH"] == "1"
        assert os.environ["QUETZAL_MODEL"] == spec["hf_model_repo"]
        assert os.environ["QUETZAL_CONTEXT_LEN"] == "32768"
        assert os.environ["QUETZAL_HF_REVISION"] == "9" * 40
        assert os.environ["QUETZAL_HF_SNAPSHOT"] == str(weights)
        assert os.environ["MESH_DEVICE"] == "P150x4"

    run_module = MagicMock(side_effect=assert_complete_provider_identity)
    monkeypatch.setattr(module.runpy, "run_module", run_module)

    module.main()

    register.assert_not_called()
    run_module.assert_called_once_with(
        "vllm.entrypoints.openai.api_server", run_name="__main__"
    )


def _weights_spec():
    return {
        "model_name": "Mistral-7B-Instruct-v0.3",
        "hf_model_repo": "mistralai/Mistral-7B-Instruct-v0.3",
    }


def test_quetzal_fetches_only_pinned_metadata(
    monkeypatch, tmp_path, run_vllm_api_server_module
):
    module = run_vllm_api_server_module
    monkeypatch.delenv("MODEL_WEIGHTS_DIR", raising=False)
    monkeypatch.setenv("CACHE_ROOT", str(tmp_path))
    transformers = types.ModuleType("transformers")
    transformers.AutoConfig = MagicMock()
    transformers.AutoTokenizer = MagicMock()
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    spec = _weights_spec()
    spec.update(
        impl={"impl_id": "quetzal"},
        device_model_spec={
            "vllm_args": {"revision": "a" * 40, "tokenizer_revision": "a" * 40}
        },
    )
    path = module.ensure_weights_available(spec)
    kwargs = module.snapshot_download.call_args.kwargs
    assert kwargs["revision"] == "a" * 40
    assert kwargs["allow_patterns"]
    assert not any(
        pattern.endswith((".pt", ".bin", ".safetensors", ".py")) or pattern == "*"
        for pattern in kwargs["allow_patterns"]
    )
    transformers.AutoConfig.from_pretrained.assert_called_once_with(
        path, local_files_only=True, trust_remote_code=False
    )
    transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
        path, local_files_only=True, trust_remote_code=False
    )
    assert os.environ["MODEL_WEIGHTS_DIR"] == str(path)


def test_quetzal_missing_metadata_fails_closed(
    monkeypatch, tmp_path, run_vllm_api_server_module
):
    module = run_vllm_api_server_module
    monkeypatch.delenv("MODEL_WEIGHTS_DIR", raising=False)
    monkeypatch.setenv("CACHE_ROOT", str(tmp_path))
    module.snapshot_download.side_effect = RuntimeError("offline")
    transformers = types.ModuleType("transformers")
    transformers.AutoConfig = MagicMock()
    transformers.AutoConfig.from_pretrained.side_effect = ValueError("missing config")
    transformers.AutoTokenizer = MagicMock()
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    spec = _weights_spec()
    spec.update(
        impl={"impl_id": "quetzal"},
        device_model_spec={
            "vllm_args": {"revision": "a" * 40, "tokenizer_revision": "a" * 40}
        },
    )
    with pytest.raises(RuntimeError, match="metadata unavailable"):
        module.ensure_weights_available(spec)
    assert "MODEL_WEIGHTS_DIR" not in os.environ


@pytest.mark.parametrize(
    "revision,tokenizer",
    [
        (None, None),
        ("main", "main"),
        ("a" * 12, "a" * 12),
        (True, True),
        ("a" * 40, "b" * 40),
    ],
)
def test_quetzal_metadata_refuses_unpinned_or_mismatched_revision(
    monkeypatch, tmp_path, run_vllm_api_server_module, revision, tokenizer
):
    module = run_vllm_api_server_module
    monkeypatch.delenv("MODEL_WEIGHTS_DIR", raising=False)
    monkeypatch.setenv("CACHE_ROOT", str(tmp_path))
    spec = _weights_spec()
    spec.update(
        impl={"impl_id": "quetzal"},
        device_model_spec={
            "vllm_args": {"revision": revision, "tokenizer_revision": tokenizer}
        },
    )
    with pytest.raises(RuntimeError, match="revision"):
        module.ensure_weights_available(spec)
    module.snapshot_download.assert_not_called()


def test_quetzal_metadata_namespaces_equal_short_names(
    monkeypatch, tmp_path, run_vllm_api_server_module
):
    module = run_vllm_api_server_module
    monkeypatch.setenv("CACHE_ROOT", str(tmp_path))
    transformers = types.ModuleType("transformers")
    transformers.AutoConfig = MagicMock()
    transformers.AutoTokenizer = MagicMock()
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    paths = []
    for repo in ("first/same-name", "second/same-name"):
        monkeypatch.delenv("MODEL_WEIGHTS_DIR", raising=False)
        paths.append(
            module.ensure_weights_available(
                {
                    "model_name": "same-name",
                    "hf_model_repo": repo,
                    "impl": {"impl_id": "quetzal"},
                    "device_model_spec": {
                        "vllm_args": {
                            "revision": "a" * 40,
                            "tokenizer_revision": "a" * 40,
                        }
                    },
                }
            )
        )
    assert paths[0] != paths[1]


def test_ensure_weights_available_resumes_partial_download(
    monkeypatch, tmp_path, run_vllm_api_server_module
):
    """A non-empty (partially-downloaded) weights dir must still trigger
    snapshot_download so missing files are fetched, rather than being treated
    as complete."""
    monkeypatch.delenv("MODEL_WEIGHTS_DIR", raising=False)
    monkeypatch.setenv("CACHE_ROOT", str(tmp_path))
    spec = _weights_spec()
    weights_path = tmp_path / "weights" / spec["model_name"]
    weights_path.mkdir(parents=True)
    (weights_path / "config.json").write_text("{}")  # partial download

    result = run_vllm_api_server_module.ensure_weights_available(spec)

    run_vllm_api_server_module.snapshot_download.assert_called_once()
    kwargs = run_vllm_api_server_module.snapshot_download.call_args.kwargs
    assert kwargs["repo_id"] == spec["hf_model_repo"]
    assert Path(kwargs["local_dir"]) == weights_path
    # Meta's duplicate original/ checkpoint is never loaded; skip it like the host
    # download does.
    assert kwargs["ignore_patterns"] == ["original/**"]
    assert result == weights_path
    assert os.environ["MODEL_WEIGHTS_DIR"] == str(weights_path)


def test_ensure_weights_available_falls_back_when_hub_unreachable(
    monkeypatch, tmp_path, run_vllm_api_server_module
):
    """If the hub is unreachable but weights already exist locally, startup
    proceeds with the existing weights instead of crashing."""
    monkeypatch.delenv("MODEL_WEIGHTS_DIR", raising=False)
    monkeypatch.setenv("CACHE_ROOT", str(tmp_path))
    run_vllm_api_server_module.snapshot_download.side_effect = RuntimeError("offline")
    spec = _weights_spec()
    weights_path = tmp_path / "weights" / spec["model_name"]
    weights_path.mkdir(parents=True)
    (weights_path / "config.json").write_text("{}")

    result = run_vllm_api_server_module.ensure_weights_available(spec)

    assert result == weights_path
    assert os.environ["MODEL_WEIGHTS_DIR"] == str(weights_path)


def test_ensure_weights_available_raises_when_unreachable_and_no_weights(
    monkeypatch, tmp_path, run_vllm_api_server_module
):
    """If the hub is unreachable and nothing is cached locally, the failure
    must surface rather than starting with no weights."""
    monkeypatch.delenv("MODEL_WEIGHTS_DIR", raising=False)
    monkeypatch.setenv("CACHE_ROOT", str(tmp_path))
    run_vllm_api_server_module.snapshot_download.side_effect = RuntimeError("offline")

    with pytest.raises(RuntimeError):
        run_vllm_api_server_module.ensure_weights_available(_weights_spec())


@pytest.mark.parametrize(
    "canonical,colocated,disabled,expected",
    [
        (None, False, False, "5.0"),
        (None, True, False, "120.0"),
        ("42.0", True, False, "42.0"),
        ("42.0", False, False, "42.0"),
        ("42.0", True, True, None),
    ],
)
def test_metal_timeout_override_precedence(
    monkeypatch,
    run_vllm_api_server_module,
    canonical,
    colocated,
    disabled,
    expected,
):
    for name, value in {
        "TT_METAL_OPERATION_TIMEOUT_SECONDS": canonical,
        "TT_COLOCATED_INFERENCE": "1" if colocated else "0",
        "DISABLE_METAL_OP_TIMEOUT": "1" if disabled else "0",
        "TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE": "stale",
    }.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    run_vllm_api_server_module.set_metal_timeout_env_vars()
    assert os.environ.get("TT_METAL_OPERATION_TIMEOUT_SECONDS") == expected
    if disabled:
        assert "TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE" not in os.environ


def test_pinned_download_and_model_path_env_are_implementation_independent(
    monkeypatch, tmp_path, run_vllm_api_server_module
):
    module = run_vllm_api_server_module
    monkeypatch.delenv("MODEL_WEIGHTS_DIR", raising=False)
    monkeypatch.setenv("CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("TT_CACHE_PATH", str(tmp_path / "tt-cache"))
    monkeypatch.setenv("CUSTOM_MODEL_PATH", "/stale")
    monkeypatch.setenv("HF_MODEL", "/stale")
    monkeypatch.setenv("VLLM_LOGGING_CONFIG_PATH", "/stale")
    spec = _weights_spec()
    spec.update(
        impl={"impl_id": "another_impl"},
        metadata={"model_path_env": "CUSTOM_MODEL_PATH"},
        device_model_spec={
            "vllm_args": {"revision": "a" * 40, "tokenizer_revision": "a" * 40}
        },
    )
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    module.snapshot_download.return_value = str(snapshot)
    module.set_vllm_logging_config.return_value = ("logging.json", "server.log")
    module.create_model_symlink.return_value = str(snapshot)
    assert module.ensure_weights_available(spec) == snapshot
    module.model_setup(spec)
    assert os.environ["CUSTOM_MODEL_PATH"] == os.environ["HF_MODEL"] == str(snapshot)
    assert module.snapshot_download.call_args.kwargs["revision"] == "a" * 40


def _llama_qb2_spec():
    template = next(
        t
        for t in load_templates_from_yaml(DEV_LLM_SPECS_PATH)
        if t.impl.impl_id == "llama31_8b_qb2"
    )
    spec = template.expand_to_specs()[0]
    return {
        "model_name": spec.model_name,
        "metadata": dict(spec.metadata),
        "hf_model_repo": spec.hf_model_repo,
        "impl": {"impl_id": spec.impl.impl_id},
        "device_model_spec": {"vllm_args": dict(spec.device_model_spec.vllm_args)},
    }


def test_llama_qb2_launch_routes_plugin_and_preserves_published_flags(
    monkeypatch, run_vllm_api_server_module
):
    module = run_vllm_api_server_module
    monkeypatch.setenv("TT_LLAMA_TEXT_VER", "stale")
    module.register_tt_models("llama31_8b_qb2")
    assert os.environ["TT_LLAMA_TEXT_VER"] == "llama31_8b_qb2"
    module.register_tt_models("tt_transformers")
    assert os.environ["TT_LLAMA_TEXT_VER"] == "tt_transformers"
    spec = _llama_qb2_spec()
    monkeypatch.setattr(sys, "argv", ["run_vllm_api_server.py"])
    module.set_vllm_sys_argv(
        argparse.Namespace(service_port=8000),
        [],
        spec["device_model_spec"]["vllm_args"],
    )
    argv = [t.replace("_", "-") if t.startswith("--") else t for t in sys.argv[1:]]

    def value(flag):
        return argv[argv.index(flag) + 1]

    assert value("--block-size") == "128"
    assert value("--max-num-seqs") == "32"
    assert value("--max-model-len") == "131072"
    assert value("--data-parallel-size") == "1"
    assert (
        value("--revision")
        == value("--tokenizer-revision")
        == "0e9e39f249a16976918f6564b8830bc894c89659"
    )
    assert value("--max-logprobs") == "-1"
    assert "--async-scheduling" in argv
    assert "--no-enable-prefix-caching" in argv
    assert "--no-enable-chunked-prefill" in argv
    assert json.loads(value("--additional-config")) == {
        "tt": {
            "sample_on_device_mode": "all",
            "trace_region_size": 268435456,
            "l1_small_size": 16384,
        }
    }


def test_llama_qb2_download_and_tt_model_use_the_same_pinned_snapshot(
    monkeypatch, tmp_path, run_vllm_api_server_module
):
    module = run_vllm_api_server_module
    monkeypatch.delenv("MODEL_WEIGHTS_DIR", raising=False)
    monkeypatch.setenv("CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("TT_CACHE_PATH", str(tmp_path / "tt-cache"))
    monkeypatch.setenv("LLAMA_MODEL_PATH", "/stale/snapshot")
    spec = _llama_qb2_spec()
    snapshot = tmp_path / "pinned-snapshot"
    snapshot.mkdir()
    module.snapshot_download.return_value = str(snapshot)
    module.set_vllm_logging_config.return_value = ("logging.json", "server.log")
    module.create_model_symlink.return_value = str(snapshot)
    assert module.ensure_weights_available(spec) == snapshot
    module.snapshot_download.assert_called_once_with(
        repo_id=spec["hf_model_repo"],
        revision="0e9e39f249a16976918f6564b8830bc894c89659",
        cache_dir=tmp_path / "weights" / "hub",
        ignore_patterns=["original/**"],
    )
    # Track mutation through monkeypatch so the fixture restores the environment.
    monkeypatch.setenv("HF_MODEL", "stale")
    monkeypatch.setenv("VLLM_LOGGING_CONFIG_PATH", "stale")
    module.model_setup(spec)
    assert os.environ["HF_MODEL"] == os.environ["LLAMA_MODEL_PATH"] == str(snapshot)


@pytest.mark.parametrize(
    "revision,tokenizer_revision",
    [
        ("main", "main"),
        ("a" * 40, "b" * 40),
        (None, None),
    ],
)
def test_llama_qb2_rejects_unpinned_or_mismatched_downloads(
    monkeypatch, tmp_path, run_vllm_api_server_module, revision, tokenizer_revision
):
    monkeypatch.delenv("MODEL_WEIGHTS_DIR", raising=False)
    monkeypatch.setenv("CACHE_ROOT", str(tmp_path))
    spec = _llama_qb2_spec()
    spec["device_model_spec"]["vllm_args"].update(
        revision=revision, tokenizer_revision=tokenizer_revision
    )
    with pytest.raises(ValueError, match="matching full checkpoint/tokenizer"):
        run_vllm_api_server_module.ensure_weights_available(spec)
    run_vllm_api_server_module.snapshot_download.assert_not_called()


def test_llama_qb2_failed_download_does_not_use_shared_partial_weights(
    monkeypatch, tmp_path, run_vllm_api_server_module
):
    module = run_vllm_api_server_module
    monkeypatch.delenv("MODEL_WEIGHTS_DIR", raising=False)
    monkeypatch.setenv("CACHE_ROOT", str(tmp_path))
    spec = _llama_qb2_spec()
    shared = tmp_path / "weights" / spec["model_name"]
    shared.mkdir(parents=True)
    (shared / "config.json").write_text("{}")
    module.snapshot_download.side_effect = RuntimeError("offline")
    with pytest.raises(RuntimeError, match="offline"):
        module.ensure_weights_available(spec)


def _install_fake_transformers(monkeypatch, calls):
    transformers = types.ModuleType("transformers")

    class _Auto:
        def __init__(self, name):
            self.name = name

        def from_pretrained(self, path, **kwargs):
            calls.append((self.name, kwargs))
            return object()

    transformers.AutoConfig = _Auto("AutoConfig")
    transformers.AutoTokenizer = _Auto("AutoTokenizer")
    monkeypatch.setitem(sys.modules, "transformers", transformers)


def _install_fake_hf_compat(monkeypatch, calls):
    package = types.ModuleType("tt_quetzalcoatlus")
    package.__path__ = []
    hf_compat = types.ModuleType("tt_quetzalcoatlus.hf_compat")
    hf_compat.register_vendored_architectures = lambda: calls.append(("register", {}))
    monkeypatch.setitem(sys.modules, "tt_quetzalcoatlus", package)
    monkeypatch.setitem(sys.modules, "tt_quetzalcoatlus.hf_compat", hf_compat)


def test_quetzal_metadata_registers_vendored_architectures_before_config(
    run_vllm_api_server_module, monkeypatch, tmp_path
):
    """Vendored remote-code checkpoints (K2-Horizon, Kolibri) resolve locally:
    quetzal's vendored classes are registered before AutoConfig loads, and
    remote code is still never trusted."""
    monkeypatch.setenv("CACHE_ROOT", str(tmp_path))
    calls = []
    _install_fake_transformers(monkeypatch, calls)
    _install_fake_hf_compat(monkeypatch, calls)

    run_vllm_api_server_module._ensure_quetzal_metadata(_quetzal_model_spec())

    assert [name for name, _ in calls] == ["register", "AutoConfig", "AutoTokenizer"]
    for name, kwargs in calls[1:]:
        assert kwargs["trust_remote_code"] is False, name
        assert kwargs["local_files_only"] is True, name


def test_quetzal_metadata_without_vendored_registry_is_unchanged(
    run_vllm_api_server_module, monkeypatch, tmp_path
):
    """A quetzal predating hf_compat keeps today's behaviour: no registration,
    the same trust_remote_code=False loads."""
    monkeypatch.setenv("CACHE_ROOT", str(tmp_path))
    calls = []
    _install_fake_transformers(monkeypatch, calls)
    monkeypatch.setitem(sys.modules, "tt_quetzalcoatlus.hf_compat", None)

    run_vllm_api_server_module._ensure_quetzal_metadata(_quetzal_model_spec())

    assert [name for name, _ in calls] == ["AutoConfig", "AutoTokenizer"]
    assert all(kwargs["trust_remote_code"] is False for _, kwargs in calls)


# --- submesh engines (vllm_args data_parallel_size + data_parallel_external_lb) --------------------------------------


def test_submesh_engine_command_serves_its_own_port_on_loopback(
    run_vllm_api_server_module, monkeypatch
):
    module = run_vllm_api_server_module
    argv = [
        "--model",
        "m",
        "--port",
        "8000",
        "--service-port=8071",
        "--host",
        "0.0.0.0",
        "--host=::",
        # vLLM's data-parallel flags in every spelling the launcher can receive (the docker runner forwards
        # --vllm-override-args as --data-parallel-size 4 / a bare --data-parallel-external-lb): the launcher runs
        # each engine as one rank at data_parallel_size 1, so none reaches an engine
        "--data-parallel-size",
        "4",
        "--data-parallel-external-lb",
        "--data_parallel_size=4",
        "-dp",
        "4",
        "-dpe",
        "--no-data-parallel-external-lb",
        "--data-parallel-rank",
        "0",
        "--x",
        "1",
        "--flag",
    ]
    assert module._engine_argv(argv) == ["--model", "m", "--x", "1", "--flag"]
    command = module.submesh_engine_command(argv, 8071, 2)
    assert command[-4:] == ["--service-port", "8074", "--host", "127.0.0.1"]
    assert "8000" not in command and "0.0.0.0" not in command
    assert not any("data" in token or token.startswith("-dp") for token in command)
    # in a container the engines bind all interfaces: the docker runner publishes their ports on the host's loopback
    monkeypatch.setenv("TT_SUBMESH_ENGINE_HOST", "0.0.0.0")
    assert module.submesh_engine_command(argv, 8071, 2)[-2:] == ["--host", "0.0.0.0"]


def test_submesh_engine_count_and_engine_configuration(
    run_vllm_api_server_module, monkeypatch
):
    module = run_vllm_api_server_module
    spec = {"device_model_spec": {"vllm_args": {"data_parallel_size": 4}}}
    assert module.submesh_engine_count(spec) is None  # in-process DP
    spec["device_model_spec"]["vllm_args"]["data_parallel_external_lb"] = True
    assert module.submesh_engine_count(spec) == 4
    spec["device_model_spec"]["vllm_args"] = {
        "data-parallel-size": 1,
        "data-parallel-external-lb": True,
    }
    with pytest.raises(ValueError, match="at least 2"):
        module.submesh_engine_count(spec)

    monkeypatch.setenv(module.SUBMESH_ENGINE_INDEX_ENV, "1")
    monkeypatch.setenv(module.SUBMESH_ENGINE_DEVICES_ENV, "4,5,6,7,31,30,29,28")
    monkeypatch.setenv(module.SUBMESH_ENGINE_MESH_ENV, "(1, 8)")
    monkeypatch.setenv(
        "MESH_DEVICE", "BH-Galaxy"
    )  # the spec's whole-machine mesh, replaced per engine
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setenv("TT_VISIBLE_DEVICES", "")
    args = {
        "data-parallel-size": 4,
        "data_parallel_size": 4,
        "data_parallel_external_lb": True,
        "data-parallel-external-lb": True,
        "max_num_seqs": 32,
    }
    module.configure_submesh_engine(4, args)
    assert args == {"data_parallel_size": 1, "max_num_seqs": 32}
    assert (
        os.environ["TT_VISIBLE_DEVICES"] == "4,5,6,7,31,30,29,28"
        and os.environ["MESH_DEVICE"] == "(1, 8)"
    )
    assert int(os.environ["OMP_NUM_THREADS"]) >= 1

    # an engine inherits the launcher's model setup instead of racing the other engines on its symlink
    setups = []
    monkeypatch.setattr(module, "handle_secrets", lambda **_: None)
    monkeypatch.setattr(module, "model_setup", setups.append)
    module.runtime_settings({"model_id": "id_x"}, no_auth=True)
    assert setups == []
    monkeypatch.delenv(module.SUBMESH_ENGINE_INDEX_ENV)
    module.runtime_settings({"model_id": "id_x"}, no_auth=True)
    assert setups == [{"model_id": "id_x"}]


def test_stop_submesh_engines_kills_an_engine_that_ignores_sigterm(
    run_vllm_api_server_module,
):
    import subprocess

    module = run_vllm_api_server_module
    code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('up', flush=True); time.sleep(60)"
    proc = subprocess.Popen(
        [sys.executable, "-c", code], start_new_session=True, stdout=subprocess.PIPE
    )
    assert proc.stdout.readline().strip() == b"up"
    module.stop_submesh_engines([proc], timeout_s=0.5)
    assert proc.returncode == -9

    # the discovery child: one that does not exit after sending its groups is stopped and fails the launch, and a
    # non-zero exit fails it too
    import multiprocessing
    import signal
    import time

    def hang():
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(60)

    ctx = multiprocessing.get_context("fork")
    child = ctx.Process(target=hang)
    child.start()
    with pytest.raises(RuntimeError, match="did not exit"):
        module.join_discovery_process_or_raise(child, join_s=0.5)
    assert not child.is_alive()
    child = ctx.Process(target=sys.exit, args=(3,))
    child.start()
    with pytest.raises(RuntimeError, match="exited with 3"):
        module.join_discovery_process_or_raise(child, join_s=5.0)


def test_vllm_router_starts_once_every_engine_is_healthy_and_stops_with_them(
    run_vllm_api_server_module, monkeypatch
):
    import asyncio
    import subprocess

    module = run_vllm_api_server_module
    backends = ["http://127.0.0.1:8072", "http://127.0.0.1:8073"]
    monkeypatch.setenv(module.VLLM_ROUTER_ARGS_ENV, "--max-tree-size 67108864")
    command = module.vllm_router_command(backends, "0.0.0.0", 8071)
    assert command[:3] == [sys.executable, "-m", "vllm_router.launch_router"]
    assert (
        command[command.index("--worker-urls") + 1 : command.index("--policy")]
        == backends
    )
    assert command[command.index("--policy") + 1] == "cache_aware"
    assert not any(token.startswith("--balance") for token in command)  # defaults
    assert command[-2:] == ["--max-tree-size", "67108864"]

    # The router's own /health is 200 before its workers are up, so it starts only once both engines answer; an
    # engine exit ends the serve loop with its code and stops the router.
    healthy = {backends[0]: False, backends[1]: True}
    monkeypatch.setattr(module, "engine_healthy", healthy.__getitem__)
    monkeypatch.setattr(
        module,
        "vllm_router_command",
        lambda *_: [sys.executable, "-c", "import time; time.sleep(60)"],
    )
    routers = []
    popen = subprocess.Popen

    def record_router(command, **kwargs):
        routers.append(popen(command, **kwargs))
        return routers[-1]

    monkeypatch.setattr(subprocess, "Popen", record_router)

    class Engine:
        returncode, polls = None, 0

        def poll(self):
            self.polls += 1
            if self.polls == 3:
                assert not routers, "router started before every engine was healthy"
                healthy[backends[0]] = True
            if self.polls == 6:
                assert routers and routers[0].poll() is None
                self.returncode = 7
            return self.returncode

    code = asyncio.run(
        module.serve_vllm_router([Engine()], backends, "127.0.0.1", 8071, poll_s=0.01)
    )
    assert code == 7
    assert len(routers) == 1 and routers[0].returncode == -15

    # a router that exits ends the serve loop with its code (the launcher then stops the engines)
    monkeypatch.setattr(
        module, "vllm_router_command", lambda *_: [sys.executable, "-c", "exit(5)"]
    )

    class RunningEngine:
        def poll(self):
            return None

    code = asyncio.run(
        module.serve_vllm_router(
            [RunningEngine()], backends, "127.0.0.1", 8071, poll_s=0.01
        )
    )
    assert code == 5
