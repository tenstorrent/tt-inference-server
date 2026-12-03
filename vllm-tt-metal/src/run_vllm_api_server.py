# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import argparse
import asyncio
import json
import logging
import multiprocessing
import os
import re
import runpy
import select
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

from huggingface_hub import snapshot_download

from utils.cache_monitor import get_container_cache_dir
from utils.pinned_artifacts import get_pinned_revision
from utils.device_utils import get_mesh_device_name
from utils.logging_utils import set_vllm_logging_config
from utils.prompt_client import run_background_trace_capture
from utils.submesh_engines import (
    DEFAULT_SUBMESH_ENGINE_HOST,
    SUBMESH_ENGINE_HOST_ENV,
    submesh_engine_port,
)
from utils.submesh_engines import submesh_engine_count as engine_count_of_vllm_args
from utils.vllm_run_utils import (
    create_model_symlink,
    get_encoded_api_key,
)

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(filename)s:%(lineno)d - %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


DEFAULT_VLLM_SERVER_PORT = "8000"
# Meta repos ship a second copy of the weights in original/ (Meta's own format, e.g.
# 141 GB extra for Llama-3.1-70B) that nothing here loads. The host-side download
# (workflows/setup_host.py) already skips it; keep the container download in line.
HF_DOWNLOAD_IGNORE_PATTERNS = ["original/**"]
QUETZAL_IMPL_ID = "quetzal"
QUETZAL_PROVIDER_ENV = {
    "QUETZAL_VLLM": "1",
    "PYTHONSAFEPATH": "1",
    "TT_VLLM_BUILTIN_MODELS": "0",
    "VLLM_PLUGINS": "quetzal_model_registry,tt",
}
QUETZAL_EXTERNAL_PACKAGE_ENV = {
    "QUETZAL_PACKAGE_ROOT",
    "QUETZAL_BUNDLE_MANIFEST_SHA256",
    "QUETZAL_AUXILIARY_ROOTS_JSON",
}
QUETZAL_VARIANT_BY_DEVICE = {
    "P150": "1chip",
    "P150X4": "p150x4",
    "P300X2": "p150x4",
}


def _model_spec_env_vars(model_spec: dict) -> dict:
    """Merge catalog environment using the runtime's precedence rules."""
    device_spec = model_spec.get("device_model_spec", {})
    nested = (
        device_spec.get("env_vars", {}) or {} if isinstance(device_spec, dict) else {}
    )
    return {**nested, **(model_spec.get("env_vars", {}) or {})}


def _quetzal_package_selection(model_spec: dict) -> dict:
    """Resolve package selectors with explicit launch values taking precedence."""
    catalog_env = _model_spec_env_vars(model_spec)
    selection = {}
    for name in QUETZAL_EXTERNAL_PACKAGE_ENV:
        value = os.getenv(name)
        if value is None:
            value = catalog_env.get(name)
        if value is not None:
            selection[name] = value
    return selection


def configure_quetzal_provider(model_spec: dict) -> None:
    """Export complete generated-provider identity before vLLM is imported."""
    if model_spec.get("impl", {}).get("impl_id") != QUETZAL_IMPL_ID:
        return
    env_vars = _model_spec_env_vars(model_spec)
    for name in ("QUETZAL_VLLM", "VLLM_PLUGINS"):
        expected = QUETZAL_PROVIDER_ENV[name]
        actual = env_vars.get(name)
        if actual != expected:
            raise RuntimeError(
                f"impl=quetzal requires catalog {name}={expected!r}, got {actual!r}"
            )

    model_id = model_spec.get("hf_model_repo")
    if not isinstance(model_id, str) or not model_id.strip():
        raise RuntimeError("impl=quetzal requires a canonical hf_model_repo")
    context_len = _quetzal_runtime_context(model_spec)
    try:
        revision = get_pinned_revision(model_spec, required=True)
    except ValueError as exc:
        raise RuntimeError(f"impl=quetzal: {exc}") from exc
    device_type = model_spec.get("device_type")
    if not isinstance(device_type, str) or not device_type:
        raise RuntimeError("impl=quetzal requires a canonical device_type")
    mesh_device = env_vars.get("MESH_DEVICE")
    if not isinstance(mesh_device, str) or not mesh_device.strip():
        raise RuntimeError(
            "impl=quetzal requires a physical MESH_DEVICE in the catalog"
        )
    runtime_mesh_device = os.getenv("MESH_DEVICE")
    if runtime_mesh_device != mesh_device:
        raise RuntimeError(
            "impl=quetzal requires runtime MESH_DEVICE to match the catalog "
            f"physical mesh ({mesh_device!r}), got {runtime_mesh_device!r}"
        )
    weights_dir = os.getenv("MODEL_WEIGHTS_DIR")
    if not weights_dir or not Path(weights_dir).is_absolute():
        raise RuntimeError(
            "impl=quetzal requires MODEL_WEIGHTS_DIR as an absolute snapshot path"
        )

    os.environ.update(QUETZAL_PROVIDER_ENV)
    os.environ.update(
        {
            "QUETZAL_CONTEXT_LEN": str(context_len),
            "QUETZAL_HF_REVISION": revision,
            "QUETZAL_HF_SNAPSHOT": str(Path(weights_dir).resolve()),
            "QUETZAL_MODEL": model_id,
            "MESH_DEVICE": mesh_device,
            "QZ_TRACE_REGION_BYTES": str(_quetzal_trace_region_bytes(model_spec)),
        }
    )


def _quetzal_auxiliary_roots(raw=None) -> Optional[dict]:
    """Return the v2 auxiliary-name to immutable-root mapping, when present."""
    if raw is None:
        raw = os.getenv("QUETZAL_AUXILIARY_ROOTS_JSON", "")
    if not isinstance(raw, str):
        raise RuntimeError("QUETZAL_AUXILIARY_ROOTS_JSON must be a JSON string")
    raw = raw.strip()
    if not raw:
        return None
    try:
        roots = json.loads(raw)
    except json.JSONDecodeError as error:
        raise RuntimeError("QUETZAL_AUXILIARY_ROOTS_JSON is not valid JSON") from error
    if (
        not isinstance(roots, dict)
        or not roots
        or not all(
            isinstance(name, str) and name and isinstance(path, str) and path
            for name, path in roots.items()
        )
    ):
        raise RuntimeError(
            "QUETZAL_AUXILIARY_ROOTS_JSON must map auxiliary names to paths"
        )
    return roots


def _quetzal_manifest_sha256(expected_sha256=None) -> str:
    if expected_sha256 is None:
        expected_sha256 = os.getenv("QUETZAL_BUNDLE_MANIFEST_SHA256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise RuntimeError(
            "impl=quetzal requires QUETZAL_BUNDLE_MANIFEST_SHA256 as a "
            "lowercase SHA-256"
        )
    return expected_sha256


def _quetzal_positive_int(value, name: str) -> int:
    try:
        value = int(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"impl=quetzal requires a positive {name}") from error
    if value <= 0:
        raise RuntimeError(f"impl=quetzal requires a positive {name}")
    return value


def _quetzal_runtime_context(model_spec: dict) -> int:
    device_spec = model_spec.get("device_model_spec", {})
    catalog_context = _quetzal_positive_int(
        device_spec.get("max_context"), "max_context"
    )
    vllm_context = _quetzal_positive_int(
        device_spec.get("vllm_args", {}).get("max_model_len", catalog_context),
        "vLLM max_model_len",
    )
    inherited_context = os.getenv("QUETZAL_CONTEXT_LEN")
    if inherited_context is not None:
        inherited_context = _quetzal_positive_int(
            inherited_context, "QUETZAL_CONTEXT_LEN"
        )
    if vllm_context != catalog_context or inherited_context not in (
        None,
        catalog_context,
    ):
        raise RuntimeError(
            "impl=quetzal requires catalog, vLLM, and environment context identity "
            "to match"
        )
    return catalog_context


def _quetzal_trace_region_bytes(model_spec: dict) -> int:
    """Bind admission and the generated provider to vLLM's resolved TT config."""
    device = model_spec.get("device_model_spec", {})
    config = device.get("vllm_args", {}).get("additional_config")
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except ValueError as error:
            raise RuntimeError(
                "impl=quetzal requires valid additional_config JSON"
            ) from error
    tt_config = config.get("tt") if isinstance(config, dict) else None
    value = tt_config.get("trace_region_size") if isinstance(tt_config, dict) else None
    if type(value) is not int or value <= 0:
        raise RuntimeError(
            "impl=quetzal requires a positive integer additional_config.tt.trace_region_size"
        )
    override = (device.get("override_tt_config") or {}).get("trace_region_size")
    if override is not None and (type(override) is not int or override != value):
        raise RuntimeError(
            "impl=quetzal trace reservation conflicts with override_tt_config"
        )
    for source, inherited in (
        ("environment", os.getenv("QZ_TRACE_REGION_BYTES")),
        ("catalog", _model_spec_env_vars(model_spec).get("QZ_TRACE_REGION_BYTES")),
    ):
        if inherited is not None and str(inherited) != str(value):
            raise RuntimeError(
                f"impl=quetzal trace reservation conflicts with {source}"
            )
    return value


def _quetzal_scheduler_capacity(model_spec: dict) -> int:
    device_spec = model_spec.get("device_model_spec", {})
    max_concurrency = _quetzal_positive_int(
        device_spec.get("max_concurrency"), "max_concurrency"
    )
    max_num_seqs = _quetzal_positive_int(
        device_spec.get("vllm_args", {}).get("max_num_seqs", max_concurrency),
        "vLLM max_num_seqs",
    )
    if max_concurrency != max_num_seqs:
        raise RuntimeError(
            "impl=quetzal requires catalog max_concurrency and vLLM "
            "max_num_seqs to match"
        )
    return max_concurrency


def _quetzal_runtime_tt_metal_commit(model_spec: dict) -> str:
    """Bind package admission to the exact tt-metal revision in this image."""
    image_commit = os.getenv("TT_METAL_COMMIT_SHA_OR_TAG")
    if not isinstance(image_commit, str) or not re.fullmatch(
        r"[0-9a-f]{40}", image_commit
    ):
        raise RuntimeError(
            "impl=quetzal batched serving requires the runtime image to be "
            "built from an immutable lowercase 40-hex tt-metal commit"
        )
    declared = os.getenv("QUETZAL_RUNTIME_TT_METAL_COMMIT")
    catalog_declared = _model_spec_env_vars(model_spec).get(
        "QUETZAL_RUNTIME_TT_METAL_COMMIT"
    )
    for source, value in (
        ("runtime environment", declared),
        ("catalog", catalog_declared),
    ):
        if value is not None and value != image_commit:
            raise RuntimeError(
                f"impl=quetzal {source} tt-metal commit differs from the "
                "runtime image build"
            )
    os.environ["QUETZAL_RUNTIME_TT_METAL_COMMIT"] = image_commit
    return image_commit


def _quetzal_variant(model_spec: dict) -> str:
    device_type = model_spec.get("device_type")
    if not isinstance(device_type, str):
        raise RuntimeError("impl=quetzal requires a canonical device_type")
    try:
        return QUETZAL_VARIANT_BY_DEVICE[device_type.upper()]
    except KeyError:
        raise RuntimeError(
            f"impl=quetzal does not support device_type={device_type!r}"
        ) from None


def admit_quetzal_bundle(model_spec: dict) -> None:
    """Admit the selected Quetzal package before device use."""
    if model_spec.get("impl", {}).get("impl_id") != QUETZAL_IMPL_ID:
        return

    selection = _quetzal_package_selection(model_spec)
    package_root = selection.get("QUETZAL_PACKAGE_ROOT")
    if not package_root:
        raise RuntimeError(
            "impl=quetzal requires QUETZAL_PACKAGE_ROOT (the content-addressed "
            "package directory)"
        )
    root = Path(package_root)
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError(f"QUETZAL_PACKAGE_ROOT is not a directory: {package_root}")

    model_id = model_spec.get("hf_model_repo")
    if not isinstance(model_id, str) or not model_id.strip():
        raise RuntimeError("impl=quetzal requires a canonical hf_model_repo")

    expected_sha256 = _quetzal_manifest_sha256(
        selection.get("QUETZAL_BUNDLE_MANIFEST_SHA256")
    )
    context_len = _quetzal_runtime_context(model_spec)
    batch_size = _quetzal_scheduler_capacity(model_spec)
    runtime_tt_metal_commit = (
        _quetzal_runtime_tt_metal_commit(model_spec) if batch_size > 1 else None
    )
    expected_variant = _quetzal_variant(model_spec)
    auxiliary_roots = _quetzal_auxiliary_roots(
        selection.get("QUETZAL_AUXILIARY_ROOTS_JSON")
    )
    try:
        from serving.artifact_discovery import resolve_package_artifacts
    except Exception as error:  # pragma: no cover - depends on the runtime image
        raise RuntimeError(
            "impl=quetzal requires the tt-quetzalcoatlus serving package in the "
            f"runtime image, but it could not be imported: {error}"
        ) from error

    result = resolve_package_artifacts(
        root,
        expected_manifest_sha256=expected_sha256,
        model_id=model_id,
        context_len=context_len,
        expected_variant=expected_variant,
        expected_batch_size=batch_size,
        auxiliary_roots=auxiliary_roots,
        runtime_tt_metal_commit=runtime_tt_metal_commit,
        trace_region_bytes=_quetzal_trace_region_bytes(model_spec),
    )
    logger.info(
        "Quetzal content-address admission succeeded: state=%s schema=%s files=%s "
        "manifest_sha256=%s auxiliary=%s",
        result.get("state"),
        result.get("schema"),
        result.get("total_files"),
        result.get("manifest_sha256"),
        result.get("auxiliary"),
    )


def parse_args():
    """Parse wrapper CLI args and return remaining vLLM passthrough args."""
    parser = argparse.ArgumentParser(description="TT vLLM API Server")
    parser.add_argument(
        "--model",
        type=str,
        help="HuggingFace model repo (e.g., meta-llama/Llama-3.1-8B)",
    )
    parser.add_argument(
        "--tt-device",
        type=str,
        required=True,
        help="Device type (e.g., n300, t3k, galaxy)",
    )
    parser.add_argument(
        "--device",
        type=str,
        help="Device type (e.g., n300, t3k, galaxy)",
    )
    parser.add_argument(
        "--engine",
        type=str,
        choices=["vllm", "media", "forge"],
        help="Inference engine override (vllm/media/forge).",
    )
    parser.add_argument(
        "--impl",
        type=str,
        help="Implementation name override (e.g. tt-transformers).",
    )
    parser.add_argument(
        "--no-auth",
        action="store_true",
        help="Disable vLLM API key authorization (skips JWT_SECRET requirement)",
    )
    parser.add_argument(
        "--disable-trace-capture",
        action="store_true",
        help="Disable automatic trace capture requests on server startup",
    )
    parser.add_argument(
        "--service-port",
        type=int,
        default=None,
        help="Service port for vLLM server and trace capture client",
    )
    # Parse known args to allow vLLM args to pass through
    args, remaining_args = parser.parse_known_args()

    return args, remaining_args


def normalize_device_type(device_arg: str) -> str:
    """Convert user-provided device string to canonical device type name.

    Args:
        device_arg: User-provided device type (e.g., "n300", "galaxy", "T3K")

    Returns:
        Canonical device type name (e.g., "N300", "GALAXY", "T3K")
    """
    return device_arg.upper()


def normalize_engine_type(engine_arg: Optional[str]) -> Optional[str]:
    if not engine_arg:
        return None
    engine_map = {
        "vllm": "vLLM",
        "media": "media",
        "forge": "forge",
    }
    return engine_map[engine_arg.lower()]


def unwrap_model_specs_catalog(model_specs: dict) -> dict:
    """Return the nested model specs catalog from wrapped or legacy JSON."""
    if "model_specs" in model_specs and isinstance(model_specs["model_specs"], dict):
        return model_specs["model_specs"]
    return model_specs


def load_model_spec(
    model_arg: Optional[str],
    device_arg: Optional[str],
    engine_arg: Optional[str] = None,
    impl_arg: Optional[str] = None,
) -> dict:
    """Load and resolve a single model spec.

    Resolution order:
    1. Runtime mode: RUNTIME_MODEL_SPEC_JSON_PATH points to a pre-resolved spec
       (produced by run.py --docker-server)
    2. Catalog mode: MODEL_SPECS_JSON_PATH + --model/--tt-device/--device (+ optional
       --engine/--impl) are used to resolve one spec from the built-in catalog.

    Returns:
        dict: The resolved single model spec.

    Raises:
        RuntimeError: If runtime path is not available and required CLI args are missing.
    """
    runtime_path = os.getenv("RUNTIME_MODEL_SPEC_JSON_PATH")
    if runtime_path:
        runtime_path = Path(runtime_path)
        if runtime_path.exists():
            logger.info(
                "Using pre-resolved runtime model spec from "
                f"RUNTIME_MODEL_SPEC_JSON_PATH={runtime_path}"
            )
            logger.info(f"Loading runtime model spec from: {runtime_path}")
            with open(runtime_path, "r") as f:
                data = json.load(f)
            return data.get("runtime_model_spec", data)
        logger.warning(
            f"RUNTIME_MODEL_SPEC_JSON_PATH={runtime_path} does not exist, "
            "falling back to default model spec catalog."
        )

    if not model_arg or not device_arg:
        raise RuntimeError(
            "Either set RUNTIME_MODEL_SPEC_JSON_PATH env var "
            "(for 'python run.py --docker-server' workflow), or provide --model and "
            "--tt-device/--device for direct docker run. "
            "Example: docker run <image> --model meta-llama/Llama-3.1-8B --tt-device n300"
        )

    # Catalog mode (model_spec.json built into image)
    specs_path = os.getenv(
        "MODEL_SPECS_JSON_PATH",
        "/home/container_app_user/model_specs/model_spec.json",
    )
    logger.info(f"Loading all model specs from MODEL_SPECS_JSON_PATH: {specs_path}")
    with open(specs_path, "r") as f:
        model_specs = unwrap_model_specs_catalog(json.load(f))

    device_type = normalize_device_type(device_arg)
    model_spec = find_default_impl(
        model_specs,
        model_arg,
        device_type,
        engine_arg=engine_arg,
        impl_arg=impl_arg,
    )
    logger.info(
        f"Using default interface: found model spec for --model={model_arg}, "
        f"--device={device_type}, --engine={engine_arg}, --impl={impl_arg}"
    )
    return model_spec


def _resolve_hf_repo(model_specs: dict, model_arg: str) -> str:
    """Resolve model_arg to an hf_model_repo key in model_specs.

    Tries exact match first, then falls back to matching the short model name
    (last path segment) against all hf_model_repo keys. An ambiguous basename
    is rejected rather than resolved to the first key.

    Args:
        model_specs: Nested model specs dict keyed by hf_model_repo at top level
        model_arg: The --model argument (HuggingFace repo or model name)

    Returns:
        The matching hf_model_repo key

    Raises:
        ValueError: If no matching hf_model_repo is found, or if the basename
            matches more than one hf_model_repo
    """
    if model_arg in model_specs:
        return model_arg

    short_name = model_arg.split("/")[-1]
    matches = [
        hf_repo for hf_repo in model_specs if hf_repo.split("/")[-1] == short_name
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        # Picking the first key would be an arbitrary choice of weights; fail
        # like workflows.model_spec.resolve_model_spec does.
        raise ValueError(
            f"Model basename {short_name!r} is ambiguous; matching Hugging Face "
            f"repositories: {sorted(matches)!r}; use the full Hugging Face "
            "repository id"
        )

    raise ValueError(
        f"No model spec found for model={model_arg}. "
        f"Available models: {list(model_specs.keys())[:10]}..."
    )


def find_default_impl(
    model_specs: dict,
    model_arg: str,
    device_type: str,
    engine_arg: Optional[str] = None,
    impl_arg: Optional[str] = None,
) -> dict:
    """Find the default implementation spec for a given model and device.

    Navigates the nested model spec structure to find the spec with
    default_impl=True for the given hf_model_repo and device_type.

    Args:
        model_specs: Nested dict: hf_model_repo > device_type > engine > impl_id > spec
        model_arg: The --model argument (HuggingFace repo or model name)
        device_type: Canonical device type name (e.g., "N300", "GALAXY")

    Returns:
        dict: The matching model spec with default_impl=True

    Raises:
        ValueError: If no matching spec is found
    """
    hf_repo = _resolve_hf_repo(model_specs, model_arg)
    device_specs = model_specs[hf_repo].get(device_type)
    if not device_specs:
        available_devices = list(model_specs[hf_repo].keys())
        raise ValueError(
            f"No model spec found for model={model_arg}, device={device_type}. "
            f"Available devices for {hf_repo}: {available_devices}"
        )

    if engine_arg:
        device_specs = {engine_arg: device_specs.get(engine_arg, {})}

    for engine_specs in device_specs.values():
        for spec in engine_specs.values():
            spec_impl_name = spec.get("impl", {}).get("impl_name")
            if impl_arg and spec_impl_name != impl_arg:
                continue
            if spec.get("device_model_spec", {}).get("default_impl"):
                return spec

    for engine_specs in device_specs.values():
        for spec in engine_specs.values():
            spec_impl_name = spec.get("impl", {}).get("impl_name")
            if impl_arg and spec_impl_name != impl_arg:
                continue
            return spec

    raise ValueError(
        f"No default_impl found for model={model_arg}, device={device_type}, "
        f"engine={engine_arg}, impl={impl_arg}. "
        f"Check that at least one impl has default_impl=True."
    )


def _ensure_quetzal_metadata(model_spec: dict) -> Path:
    """Fetch only pinned HF metadata; generated package owns all model tensors."""
    try:
        revision = get_pinned_revision(model_spec, required=True)
    except ValueError as exc:
        raise RuntimeError(f"Quetzal metadata: {exc}") from exc
    hf_repo = model_spec.get("hf_weights_repo") or model_spec["hf_model_repo"]
    path = (
        Path(os.getenv("CACHE_ROOT", "/home/container_app_user/cache_root"))
        / "hf_metadata"
        / ("models--" + hf_repo.replace("/", "--"))
        / revision
    )
    path.mkdir(parents=True, exist_ok=True)
    allowed = [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "spiece.model",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "vocab.txt",
        "merges.txt",
        "chat_template.jinja",
        "chat_templates/*.jinja",
    ]
    try:
        snapshot_download(
            repo_id=hf_repo, revision=revision, local_dir=path, allow_patterns=allowed
        )
    except Exception as error:
        logger.warning(
            "Pinned Quetzal metadata fetch unavailable: %s; validating local metadata",
            error,
        )
    try:
        from transformers import AutoConfig, AutoTokenizer

        # A checkpoint whose config.json names remote code (auto_map) resolves
        # here only if its architecture is registered locally: quetzal vendors
        # those classes byte-pinned (tt_quetzalcoatlus.hf_compat, #320/#323) and
        # registers them with AutoConfig/AutoModel, so remote code is never
        # trusted. A quetzal that predates the vendoring keeps today's
        # behaviour (fails closed on such a config).
        try:
            from tt_quetzalcoatlus.hf_compat import register_vendored_architectures
        except ImportError:
            register_vendored_architectures = None
        if register_vendored_architectures is not None:
            register_vendored_architectures()

        AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
    except Exception as error:
        raise RuntimeError(
            f"Quetzal metadata unavailable or incomplete for revision {revision} at {path}"
        ) from error
    files = [
        (str(p.relative_to(path)), p.stat().st_size)
        for p in sorted(path.rglob("*"))
        if p.is_file() and ".cache" not in p.relative_to(path).parts
    ]
    logger.info("Quetzal HF metadata revision=%s files_and_bytes=%s", revision, files)
    os.environ["MODEL_WEIGHTS_DIR"] = str(path)
    return path


def ensure_weights_available(model_spec: dict) -> Path:
    """Ensure model weights are available, downloading if necessary.

    If MODEL_WEIGHTS_DIR is already set (e.g. from --host-weights-dir bind mount),
    uses that directory directly and skips downloading.

    Args:
        model_spec: The model specification dictionary

    Returns:
        Path: Path to the model weights directory
    """
    # If MODEL_WEIGHTS_DIR is already set, use it directly and skip downloading
    model_weights_dir = os.getenv("MODEL_WEIGHTS_DIR")
    if model_weights_dir:
        weights_path = Path(model_weights_dir)
        if not weights_path.exists():
            raise RuntimeError(
                f"MODEL_WEIGHTS_DIR={model_weights_dir} does not exist. "
                "Ensure the host directory is correctly bind-mounted."
            )
        if not any(weights_path.iterdir()):
            raise RuntimeError(
                f"MODEL_WEIGHTS_DIR={model_weights_dir} is empty. "
                "Ensure the host directory contains model weight files."
            )
        logger.info(f"Using pre-mounted weights from MODEL_WEIGHTS_DIR: {weights_path}")
        return weights_path

    if model_spec.get("impl", {}).get("impl_id") == QUETZAL_IMPL_ID:
        return _ensure_quetzal_metadata(model_spec)

    revision = get_pinned_revision(model_spec)
    if revision:
        # Keep pinned checkpoints separate from mutable downloads, regardless
        # of implementation selection.
        cache_root = Path(
            os.getenv("CACHE_ROOT", "/home/container_app_user/cache_root")
        )
        weights_path = Path(
            snapshot_download(
                repo_id=model_spec["hf_model_repo"],
                revision=revision,
                cache_dir=cache_root / "weights" / "hub",
                ignore_patterns=HF_DOWNLOAD_IGNORE_PATTERNS,
            )
        )
        os.environ["MODEL_WEIGHTS_DIR"] = str(weights_path)
        return weights_path

    # Default: download weights into cache_root.
    # snapshot_download resumes partial downloads and skips files already present, so
    # always invoke it: a partially-downloaded directory looks non-empty but would crash
    # the server at load time if treated as complete. Fall back to existing weights only
    # when the hub is unreachable, preserving offline startup with complete weights.
    cache_root = Path(os.getenv("CACHE_ROOT", "/home/container_app_user/cache_root"))
    model_name = model_spec["model_name"]
    weights_path = cache_root / "weights" / model_name
    hf_repo = model_spec.get("hf_weights_repo") or model_spec["hf_model_repo"]
    # A spec that pins vLLM to an immutable checkpoint (vllm_args.revision) gets the
    # same checkpoint here, so the served weights do not drift when the hub's main moves.
    revision = (
        (model_spec.get("device_model_spec") or {}).get("vllm_args", {}).get("revision")
    )

    weights_path.mkdir(parents=True, exist_ok=True)
    at_revision = f" at revision {revision}" if revision else ""
    logger.info(f"Downloading weights from {hf_repo}{at_revision} to {weights_path}")
    try:
        snapshot_download(
            repo_id=hf_repo,
            local_dir=weights_path,
            revision=revision,
            ignore_patterns=HF_DOWNLOAD_IGNORE_PATTERNS,
        )
    except Exception as e:
        if any(weights_path.iterdir()):
            logger.warning(
                f"Could not reach Hugging Face to verify weights ({e}); "
                f"using existing weights at {weights_path}"
            )
        else:
            raise

    os.environ["MODEL_WEIGHTS_DIR"] = str(weights_path)
    return weights_path


def set_cache_paths(model_spec: dict, device_type: str):
    """Set TT_CACHE_PATH and MESH_DEVICE for model-specific cache directory.

    Args:
        model_spec: The model specification dictionary
        device_type: Canonical device type name (e.g., "N300", "GALAXY")
    """
    mesh_device = get_mesh_device_name(device=device_type)
    tt_cache_path = get_container_cache_dir(model_spec, device=device_type)
    if tt_cache_path is None:
        raise RuntimeError("Could not resolve TT cache path from model spec.")

    # Set MESH_DEVICE env var for other components that need it
    os.environ["MESH_DEVICE"] = mesh_device
    logger.info(f"Set MESH_DEVICE to {mesh_device}")

    tt_cache_path.mkdir(parents=True, exist_ok=True)
    os.environ["TT_CACHE_PATH"] = str(tt_cache_path)
    logger.info(f"Set TT_CACHE_PATH to {tt_cache_path}")


def register_tt_models(impl_id=None):
    """Configure vLLM ModelRegistry according to ModelSpec.impl.impl_id.

    Args:
        impl_id: Implementation ID from ModelSpec JSON (e.g., "tt_transformers",
                 "llama3_70b_galaxy", "qwen3_32b_galaxy"). If None, defaults to
                 "tt_transformers".
    """
    from vllm import ModelRegistry

    impl_id = impl_id or "tt_transformers"

    llama_text_versions = {
        "llama3_70b_galaxy": "llama3_70b_galaxy",
        "llama31_8b_qb2": "llama31_8b_qb2",
    }
    os.environ["TT_LLAMA_TEXT_VER"] = llama_text_versions.get(
        impl_id, "tt_transformers"
    )

    # Qwen3 env var setting based on impl_id
    if impl_id == "qwen3_32b_galaxy":
        os.environ["TT_QWEN3_TEXT_VER"] = "qwen3_32b_galaxy"
    else:
        os.environ["TT_QWEN3_TEXT_VER"] = "tt_transformers"

    # Arcee AFM-4.5B - Text
    ModelRegistry.register_model(
        "TTArceeForCausalLM",
        "models.tt_transformers.tt.generator_vllm:TTArceeForCausalLM",
    )


def _tt_cache_path_env_vars(
    tt_cache_path_envs, tt_cache_path: Path, key: str = "tt_cache_path_envs"
) -> dict:
    """Environment variables that point a model at its files under the TT cache.

    ``metadata.tt_cache_path_envs`` and ``metadata.tt_cache_dir_envs`` map a
    variable name to a path relative to ``TT_CACHE_PATH``. A model that reads
    its files from several places named by its own variables declares them
    there instead of carrying host paths in ``env_vars``.
    """
    if not tt_cache_path_envs:
        return {}
    if not isinstance(tt_cache_path_envs, dict):
        raise ValueError(f"{key} must map variable names to paths")
    env_vars = {}
    for name, relative_path in tt_cache_path_envs.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
            raise ValueError(f"{key} keys must be environment variable names")
        if not isinstance(relative_path, str) or not relative_path:
            raise ValueError(f"{key}[{name}] must be a relative path")
        path = Path(relative_path)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(
                f"{key}[{name}] must stay inside the TT cache: {relative_path}"
            )
        env_vars[name] = str(tt_cache_path / path)
    return env_vars


def _tt_cache_env_vars(metadata: dict, tt_cache_path: Path) -> dict:
    """The model's path variables under the TT cache, checked before the server starts.

    ``tt_cache_path_envs`` names files and directories that are prepared ahead
    of the first start: nothing in a start makes them, so a missing one is
    refused here, in one message that lists every missing variable and path,
    instead of failing inside the model build with the device open.
    ``tt_cache_dir_envs`` names directories the start itself writes (caches it
    fills when they are empty): they are created when missing.
    """
    prepared = _tt_cache_path_env_vars(
        metadata.get("tt_cache_path_envs"), tt_cache_path
    )
    missing = [
        f"{name}={path}" for name, path in prepared.items() if not Path(path).exists()
    ]
    if missing:
        raise FileNotFoundError(
            "prepared model files are missing under the TT cache "
            f"(TT_CACHE_PATH={tt_cache_path}): {', '.join(missing)}. "
            "They are not made at a start: prepare them first (the model's "
            "entry in the model specs says what makes each)."
        )
    written = _tt_cache_path_env_vars(
        metadata.get("tt_cache_dir_envs"), tt_cache_path, key="tt_cache_dir_envs"
    )
    both = sorted(set(prepared) & set(written))
    if both:
        raise ValueError(
            f"tt_cache_path_envs and tt_cache_dir_envs both set: {', '.join(both)}"
        )
    for path in written.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    return {**prepared, **written}


def model_setup(model_spec_json):
    # step 1: validate env vars passed in
    cache_root = Path(os.getenv("CACHE_ROOT"))
    assert cache_root.exists(), f"CACHE_ROOT: {cache_root} does not exist"
    symlinks_dir = cache_root / "model_file_symlinks_map"
    symlinks_dir.mkdir(parents=True, exist_ok=True)

    logging.info(f"MODEL_WEIGHTS_DIR: {os.getenv('MODEL_WEIGHTS_DIR')}")
    assert os.getenv("MODEL_WEIGHTS_DIR") is not None, "MODEL_WEIGHTS_DIR must be set"
    weights_dir = Path(os.getenv("MODEL_WEIGHTS_DIR"))
    assert weights_dir.exists(), f"MODEL_WEIGHTS_DIR: {weights_dir} does not exist"

    logging.info(f"TT_CACHE_PATH: {os.getenv('TT_CACHE_PATH')}")
    assert os.getenv("TT_CACHE_PATH") is not None, "TT_CACHE_PATH must be set"

    # step 2: set default runtime env vars
    # set up logging
    config_path, log_path = set_vllm_logging_config(level="DEBUG")
    logger.info(f"setting vllm logging config at: {config_path}")
    logger.info(f"setting vllm logging file at: {log_path}")

    # set HF_MODEL environment variable for loading
    logging.info(f"HF model setup for {model_spec_json['hf_model_repo']}")
    model_dir_name = model_spec_json["hf_model_repo"].split("/")[-1]
    hf_dir = create_model_symlink(symlinks_dir, model_dir_name, weights_dir)

    dynamic_env_vars = {
        "VLLM_LOGGING_CONFIG_PATH": str(config_path),
        "HF_MODEL": hf_dir,
    }
    model_path_env = model_spec_json.get("metadata", {}).get("model_path_env")
    if model_path_env:
        if not isinstance(model_path_env, str) or not re.fullmatch(
            r"[A-Z][A-Z0-9_]*", model_path_env
        ):
            raise ValueError("model_path_env must be an environment variable name")
        dynamic_env_vars[model_path_env] = str(weights_dir)
    dynamic_env_vars.update(
        _tt_cache_env_vars(
            model_spec_json.get("metadata") or {}, Path(os.environ["TT_CACHE_PATH"])
        )
    )

    # Set dynamic environment variables
    logger.info("setting dynamic runtime environment variables:")
    for key, value in dynamic_env_vars.items():
        if value is not None:
            logger.info(f"setting env var: {key}={value}")
            os.environ[key] = str(value)
        elif key in os.environ:
            logger.warning(
                f"removing env var: {key} from os.environ, previous value={os.environ[key]}"
            )
            del os.environ[key]


def handle_secrets(no_auth=False):
    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        logger.info("HF_TOKEN is set")
    else:
        logger.warning(
            "HF_TOKEN is not set - this may cause issues accessing private models or models requiring authorization"
        )

    if no_auth:
        # Remove VLLM_API_KEY if present to disable authorization
        if "VLLM_API_KEY" in os.environ:
            del os.environ["VLLM_API_KEY"]
        logger.info(
            "--no-auth is set: requests to vLLM API will not require authorization. "
            "HTTP Authorization header will not be checked."
        )
        return

    # Check for VLLM_API_KEY first, then fall back to JWT_SECRET
    vllm_api_key = os.getenv("VLLM_API_KEY")
    if vllm_api_key:
        logger.info("VLLM_API_KEY is already set, using existing value")
        return

    # VLLM_API_KEY is not set, check if JWT_SECRET is available
    jwt_secret = os.getenv("JWT_SECRET")
    if not jwt_secret:
        logger.warning(
            "Neither VLLM_API_KEY nor JWT_SECRET are set: HTTP requests to vLLM API will not require authorization"
        )
        return

    encoded_api_key = get_encoded_api_key(jwt_secret)
    if encoded_api_key is not None:
        os.environ["VLLM_API_KEY"] = encoded_api_key
        logger.info(
            "JWT_SECRET is set: HTTP requests to vLLM API require bearer token in 'Authorization' header. See docs for how to get bearer token."
        )


def runtime_settings(model_spec_json, no_auth=False):
    logger.info(f"using model: {model_spec_json['model_id']}")
    handle_secrets(no_auth=no_auth)

    # In multihost deployments, model weights are on shared storage and accessed
    # via model-specific environment variables (e.g., DEEPSEEK_V3_HF_MODEL).
    # Skip model_setup() which requires MODEL_WEIGHTS_DIR and creates symlinks.
    # TODO(tt-metal): Update DeepSeek model impl to use standard HF_MODEL env var
    # so we can reuse existing model setup and standard weight/cache mounting.
    if os.getenv("MULTIHOST_ROLE"):
        logger.info(
            "Multihost mode detected, skipping model_setup() - "
            "weights accessed via model-specific env vars on shared storage"
        )
        return

    # A submesh engine inherits the launcher's setup (HF_MODEL, the weight symlink, the logging
    # config): the engines start together, and four model_setup() calls racing on one symlink can fail the boot.
    if os.getenv(SUBMESH_ENGINE_INDEX_ENV) is not None:
        logger.info("Submesh engine: model_setup() already ran in the launcher")
        return

    # TODO: check HF repo access with HF_TOKEN supplied
    model_setup(model_spec_json)


def set_metal_timeout_env_vars():
    """Set tt-metal operation timeout env vars for automatic hang detection.

    When enabled (default), configures TT_METAL_OPERATION_TIMEOUT_SECONDS and
    TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE so that tt-triage runs
    automatically when an op dispatch hangs.

    Disabled when DISABLE_METAL_OP_TIMEOUT=1 is set by either the model spec or
    ``run.py --disable-metal-timeout``.
    """
    if os.getenv("DISABLE_METAL_OP_TIMEOUT") == "1":
        # DISABLE_METAL_OP_TIMEOUT is an inference-server control flag; tt-metal
        # itself only reads these two variables. Clear inherited values so an
        # explicit model/CLI disable cannot leave a previously configured timeout
        # active in this process.
        os.environ.pop("TT_METAL_OPERATION_TIMEOUT_SECONDS", None)
        os.environ.pop("TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE", None)
        logger.info("Metal op timeout disabled via DISABLE_METAL_OP_TIMEOUT=1")
        return

    # The op-timeout watchdog is sized for a single generation step, but the
    # colocated worker also services device-socket weight updates: recv_state()
    # blocks in ttnn.synchronize_device() for several seconds while it streams
    # the full state dict, so the default 5s watchdog fires mid-transfer. Give
    # the colocated path a much larger budget (or an explicit override).
    override = os.getenv("TT_METAL_OPERATION_TIMEOUT_SECONDS")
    if override:
        timeout_seconds = override
    elif os.getenv("TT_COLOCATED_INFERENCE") == "1":
        timeout_seconds = "120.0"
    else:
        timeout_seconds = "5.0"

    tt_metal_home = os.getenv("TT_METAL_HOME", "/home/container_app_user/tt-metal")
    python_env_dir = os.getenv("PYTHON_ENV_DIR", f"{tt_metal_home}/python_env")
    # Triage report dir: TT_TRIAGE_LOGS_PATH (the cache_root volume in CI) if set,
    # else the tt-metal logs dir. Separate from TT_METAL_LOGS_PATH so tt-metal's
    # high-churn Inspector/watcher logs stay off the host-owned volume. See #4255.
    log_dir = os.getenv("TT_TRIAGE_LOGS_PATH") or os.getenv(
        "TT_METAL_LOGS_PATH", "/home/container_app_user/logs"
    )

    triage_new = Path(tt_metal_home) / "tools" / "triage" / "triage.py"
    triage_old = Path(tt_metal_home) / "scripts" / "debugging_scripts" / "triage.py"
    triage_script = str(triage_new if triage_new.exists() else triage_old)

    # mkdir -p so the redirect succeeds when log_dir doesn't exist yet (in CI it
    # points at the cache_root volume, which has no pre-created logs/ dir). See #2670.
    # Tee rather than redirect: the triage report names the stalled core/kernel and
    # is the only artifact that explains a dispatch hang. Writing it solely into
    # log_dir loses it whenever that directory is a container volume CI does not
    # upload (the Galaxy release job is exactly this case), so a hang reproduces as
    # an unexplained TT_THROW with the diagnosis stranded inside the dead container.
    # Teeing keeps the on-disk copy and also puts the report on stdout, where it is
    # captured in the server log and therefore in the CI job log.
    timeout_cmd = (
        f"mkdir -p {log_dir} && "
        f"{python_env_dir}/bin/python {triage_script} "
        f"--disable-progress 2>&1 | "
        f"tee {log_dir}/tt-triage-$(date +%Y%m%d-%H%M%S).log"
    )

    os.environ["TT_METAL_OPERATION_TIMEOUT_SECONDS"] = timeout_seconds
    os.environ["TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE"] = timeout_cmd
    logger.info(f"Set TT_METAL_OPERATION_TIMEOUT_SECONDS={timeout_seconds}")
    logger.info(f"Set TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE={timeout_cmd}")


def set_runtime_env_vars(model_spec_json):
    """Set runtime environment variables from model spec.

    Handles env_vars in two possible locations:
    1. Top level: model_spec_json["env_vars"] (from ModelSpec.__post_init__ merge)
    2. Nested: model_spec_json["device_model_spec"]["env_vars"] (raw JSON)

    Both locations are checked and merged, with top-level taking precedence.
    """
    env_vars = _model_spec_env_vars(model_spec_json)
    preserve_package_env = (
        model_spec_json.get("impl", {}).get("impl_id") == QUETZAL_IMPL_ID
    )

    if not env_vars:
        logger.info("No env_vars found in model spec")
        return

    for key, value in env_vars.items():
        if preserve_package_env and key in QUETZAL_EXTERNAL_PACKAGE_ENV:
            selected = os.getenv(key)
            if selected is not None:
                logger.info(
                    "preserving externally selected Quetzal package value: %s=%s",
                    key,
                    selected,
                )
                continue
        if not isinstance(key, str):
            key = str(key)
            logger.warning(
                f"env var key:={key} is not a string, converting to string: {key}"
            )
        if not isinstance(value, str):
            logger.warning(
                f"env var value:={value} is not a string, converting to string: {value}"
            )
            value = str(value)

        original_value = os.getenv(key)
        if original_value is not None:
            logger.warning(
                f"env var {key} is already set to {original_value}, overriding with {value}"
            )
        logger.info(f"setting env var: {key}={value}")
        os.environ[key] = value


def start_trace_capture(
    model_spec_json, service_port: int, disable_trace_capture: bool = False
):
    # Models with builtin warmup handle their own trace capture internally
    if not disable_trace_capture and model_spec_json.get("has_builtin_warmup", False):
        disable_trace_capture = True
        logger.info(
            "Model has builtin warmup (has_builtin_warmup=True), "
            "skipping background trace capture"
        )

    if disable_trace_capture:
        logger.info("Trace capture is disabled via --disable-trace-capture")
        return

    supported_modalities = model_spec_json.get("supported_modalities", ["text"])

    # Get max_context from device_model_spec for trace calculation
    max_context = model_spec_json.get("device_model_spec", {}).get("max_context")
    if max_context is None:
        # Fallback to vllm_args if not in device_model_spec
        max_model_len_str = (
            model_spec_json.get("device_model_spec", {})
            .get("vllm_args", {})
            .get("max_model_len")
        )
        if max_model_len_str:
            max_context = int(max_model_len_str)

    logger.info("Starting background trace capture process...")
    trace_process = multiprocessing.Process(
        target=run_background_trace_capture,
        args=(
            model_spec_json["hf_model_repo"],
            service_port,
            supported_modalities,
            max_context,
        ),
        daemon=True,
        name="trace_capture",
    )
    trace_process.start()
    logger.info(
        f"Background trace capture process started (PID: {trace_process.pid}, "
        f"max_context: {max_context})"
    )


def _normalize_vllm_arg_name(arg_name: str) -> str:
    return arg_name.lstrip("-").split("=", 1)[0].replace("-", "_")


def _vllm_multi_value_arg_names() -> set[str]:
    """Normalized names of the vLLM serve flags that take one argv token per value (nargs='+').

    Lists reach this entrypoint as one JSON token, from the model spec and from
    --vllm-override-args alike, because only vLLM knows which flags read several
    tokens. --served-model-name reads ["a", "b"] as a single model named ["a", "b"],
    while --allowed-origins (nargs=None, type=json.loads) only parses the JSON form.
    """
    import importlib

    # The serve parser lives in common from vLLM 0.33, in launchers in 0.29-0.32 and
    # in openai before that. A location whose module or package is missing moves on
    # to the next one; any other import error (a missing dependency) is raised.
    locations = (
        "vllm.entrypoints.common.cli_args",
        "vllm.entrypoints.launchers.cli_args",
        "vllm.entrypoints.openai.cli_args",
    )
    for i, location in enumerate(locations):
        try:
            make_arg_parser = __import__(
                location, fromlist=["make_arg_parser"]
            ).make_arg_parser
            break
        except ModuleNotFoundError as exc:
            if i == len(locations) - 1 or exc.name not in (
                location,
                location.rpartition(".")[0],
            ):
                raise
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    # Building the serve parser runs vLLM's general plugins (EngineArgs.add_cli_args
    # calls load_general_plugins()). A plugin may refuse to register before the
    # model and context are on argv (Quetzal does), and that refusal would end
    # the server here. Only flag shapes are read, so suppress plugin loading for
    # this one parser and restore it; vLLM loads the plugins itself at startup.
    suppressed = []
    for module_name in ("vllm.plugins", "vllm.engine.arg_utils"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        if hasattr(module, "load_general_plugins"):
            suppressed.append((module, module.load_general_plugins))
            module.load_general_plugins = lambda: None
    try:
        parser = make_arg_parser(FlexibleArgumentParser())
    finally:
        for module, original in suppressed:
            module.load_general_plugins = original
    return {action.dest for action in parser._actions if action.nargs == "+"}


def _multi_value_tokens(value) -> list[str]:
    # Dict items stay JSON: --lora-modules parses each token as JSON or name=path.
    return [json.dumps(item) if isinstance(item, dict) else str(item) for item in value]


def _append_vllm_arg(
    argv: list[str], arg_name: str, value, multi_value_arg_names: set[str]
) -> None:
    if value is None:
        return
    if isinstance(value, bool):
        if value:
            argv.append(arg_name)
        return
    if (
        isinstance(value, list)
        and _normalize_vllm_arg_name(arg_name) in multi_value_arg_names
    ):
        if value:
            argv.append(arg_name)
            argv.extend(_multi_value_tokens(value))
        return
    if isinstance(value, (dict, list)):
        argv.extend([arg_name, json.dumps(value)])
        return
    argv.extend([arg_name, str(value)])


def _split_json_list_value(value: str) -> Optional[list]:
    if not value.startswith("["):
        return None
    try:
        parsed = json.loads(value)
    except ValueError:
        return None
    return parsed if isinstance(parsed, list) else None


def _extract_cli_arg_value(argv: list[str], arg_name: str) -> Optional[str]:
    for index, token in enumerate(argv):
        if token == arg_name:
            if index + 1 < len(argv):
                return argv[index + 1]
            return None
        if token.startswith(f"{arg_name}="):
            return token.split("=", 1)[1]
    return None


def resolve_service_port() -> int:
    port_value = _extract_cli_arg_value(sys.argv[1:], "--port")
    if port_value is not None:
        return int(port_value)
    return int(DEFAULT_VLLM_SERVER_PORT)


def format_vllm_serve_command(argv) -> str:
    """Render the normalized argv as a multi-line bash command."""
    command_lines = ["vllm serve"]
    index = 1
    while index < len(argv):
        token = argv[index]
        rendered_tokens = [shlex.quote(token)]
        has_separate_value = (
            token.startswith("--")
            and "=" not in token
            and index + 1 < len(argv)
            and not argv[index + 1].startswith("--")
        )
        if has_separate_value:
            rendered_tokens.append(shlex.quote(argv[index + 1]))
            index += 1

        command_lines.append(" ".join(rendered_tokens))
        index += 1

    return " \\\n  ".join(command_lines)


def set_vllm_sys_argv(args, remaining_sys_argv, default_vllm_args):
    # runpy uses sys.argv, rebuild it with the merged vLLM args.
    vllm_argv = [sys.argv[0]]
    multi_value_arg_names = _vllm_multi_value_arg_names()
    remaining_default_vllm_args = dict(default_vllm_args)
    default_arg_name_by_normalized_name = {
        _normalize_vllm_arg_name(arg_name): arg_name
        for arg_name in remaining_default_vllm_args
    }
    input_vllm_argv = list(remaining_sys_argv)
    if args.service_port is not None:
        already_set_port = _extract_cli_arg_value(input_vllm_argv, "--port")
        if already_set_port is not None:
            logger.warning(
                f"vLLM server --port={already_set_port} already set direcly, ignoring --service-port={args.service_port}"
            )
        else:
            # Remap wrapper --service-port to vLLM's --port.
            input_vllm_argv.extend(["--port", str(args.service_port)])

    index = 0
    while index < len(input_vllm_argv):
        token = input_vllm_argv[index]
        if not token.startswith("--"):
            vllm_argv.append(token)
            index += 1
            continue

        cli_arg_name, separator, inline_value = token.partition("=")
        overridden_default_arg_name = default_arg_name_by_normalized_name.pop(
            _normalize_vllm_arg_name(cli_arg_name), None
        )
        if overridden_default_arg_name is not None:
            remaining_default_vllm_args.pop(overridden_default_arg_name, None)

        is_multi_value = _normalize_vllm_arg_name(cli_arg_name) in multi_value_arg_names

        if separator:
            items = _split_json_list_value(inline_value) if is_multi_value else None
            if items is None:
                vllm_argv.append(f"{cli_arg_name}={inline_value}")
            elif items:
                vllm_argv.append(cli_arg_name)
                vllm_argv.extend(_multi_value_tokens(items))
            index += 1
            continue

        next_token_is_value = index + 1 < len(input_vllm_argv) and not input_vllm_argv[
            index + 1
        ].startswith("--")
        if next_token_is_value:
            value = input_vllm_argv[index + 1]
            items = _split_json_list_value(value) if is_multi_value else None
            if items is None:
                vllm_argv.extend([cli_arg_name, value])
            elif items:
                vllm_argv.append(cli_arg_name)
                vllm_argv.extend(_multi_value_tokens(items))
            index += 2
            continue

        vllm_argv.append(cli_arg_name)
        index += 1

    for key, value in remaining_default_vllm_args.items():
        cli_arg_name = f"--{key}"
        _append_vllm_arg(vllm_argv, cli_arg_name, value, multi_value_arg_names)

    # finally set sys.argv to the vllm server args
    sys.argv = vllm_argv
    logger.info(f"vLLM command:\n{format_vllm_serve_command(sys.argv)}")


def absorb_plugin_config_into_additional_config(default_vllm_args):
    """Translate the fork-only ``plugin_config`` into ``additional_config['tt']``.

    ``model_spec.py`` serializes the general ``override_tt_config`` as
    ``plugin_config = json.dumps({"tt": {...}})``. That flag only exists in the
    TT vLLM fork; upstream vLLM rejects ``--plugin_config``. Upstream's supported
    channel is ``--additional-config``, so we pop ``plugin_config`` here and
    fold its inner ``tt`` dict into ``additional_config['tt']``. Only pre-seeds
    keys so the ``inject_*`` functions (called afterwards) always win. Tolerates
    a JSON string, a dict, or empty/missing/unparseable input (no-op, and the
    ``--plugin_config`` flag is never forwarded).
    """
    raw = default_vllm_args.pop("plugin_config", None)
    if raw is None:
        raw = default_vllm_args.pop("plugin-config", None)
    else:
        default_vllm_args.pop("plugin-config", None)
    if raw is None:
        return
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            return
    if not isinstance(raw, dict):
        return
    tt_override = raw.get("tt")
    if not isinstance(tt_override, dict) or not tt_override:
        return
    additional, tt_cfg = _additional_config_tt(default_vllm_args)
    for key, value in tt_override.items():
        tt_cfg.setdefault(key, value)
    additional["tt"] = tt_cfg
    default_vllm_args["additional_config"] = additional
    logger.info(
        f"Absorbed plugin_config into additional_config['tt']: {tt_override} "
        "(routed through upstream --additional-config)"
    )


def _additional_config_tt(default_vllm_args):
    """Return ``(additional_config, additional_config['tt'])`` as mutable dicts.

    The model spec serializes ``additional_config`` as a JSON *string*
    (``'{"tt": {}}'``), while the ``inject_*`` helpers below build it as a dict.
    Treating a string as "not a dict" and starting from ``{}`` silently discards
    everything the spec asked for, so parse it instead. Unparseable or absent
    values still fall back to an empty dict.
    """
    additional = default_vllm_args.get("additional_config")
    if isinstance(additional, str):
        try:
            additional = json.loads(additional)
        except (TypeError, ValueError):
            additional = {}
    if not isinstance(additional, dict):
        additional = {}
    tt_cfg = additional.get("tt")
    if not isinstance(tt_cfg, dict):
        tt_cfg = {}
    return additional, tt_cfg


def inject_tt_data_parallel(default_vllm_args):
    """Route ``TT_DATA_PARALLEL`` into ``additional_config['tt']['tt_data_parallel']``.

    vLLM spawns the EngineCore with a curated env that drops arbitrary env vars,
    so ``TT_DATA_PARALLEL`` would not survive to the worker (DP silently falls
    back to 1). ``additional_config`` is serialized to the EngineCore reliably.
    Only fires when TT_DATA_PARALLEL>1, so other modes are unchanged.
    """
    raw = os.environ.get("TT_DATA_PARALLEL")
    if raw is None:
        return
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return
    if n <= 1:
        return
    additional, tt_cfg = _additional_config_tt(default_vllm_args)
    tt_cfg["tt_data_parallel"] = n
    additional["tt"] = tt_cfg
    default_vllm_args["additional_config"] = additional
    logger.info(
        f"Injected tt_data_parallel={n} into additional_config['tt'] from "
        "TT_DATA_PARALLEL (in-process submesh DP)"
    )


def inject_tt_weight_bridge_dir(default_vllm_args):
    """Route ``TT_WEIGHT_BRIDGE_DIR`` into ``additional_config['tt']['tt_weight_bridge_dir']``
    so the receiver can locate ``inference_bridge.py`` (same curated-env issue as
    ``inject_tt_data_parallel``). The worker resolves this key first and falls
    back to the ``TT_WEIGHT_BRIDGE_DIR`` env var. Only fires when the env var is set.
    """
    bridge_dir = os.environ.get("TT_WEIGHT_BRIDGE_DIR")
    if not bridge_dir:
        return
    additional, tt_cfg = _additional_config_tt(default_vllm_args)
    tt_cfg["tt_weight_bridge_dir"] = bridge_dir
    additional["tt"] = tt_cfg
    default_vllm_args["additional_config"] = additional
    logger.info(
        f"Injected tt_weight_bridge_dir={bridge_dir} into additional_config['tt'] "
        "from TT_WEIGHT_BRIDGE_DIR (co-located device-socket weight bridge)"
    )


def inject_tt_colocated_fabric_config(default_vllm_args):
    """Force ``additional_config['tt']['fabric_config'] = FABRIC_2D`` on the
    co-located RL inference server so the vLLM worker joins the SAME
    world-collective ``SetFabricConfig`` the trainer issues via
    ``enable_fabric``. Single-chip inference (P150) otherwise skips fabric
    setup entirely (``get_fabric_config`` returns None for num_devices==1),
    leaving the trainer's fabric-config all_gather without a peer -> deadlock.
    Only fires co-located; never overrides an explicit fabric_config.
    """
    if os.getenv("TT_COLOCATED_INFERENCE") != "1":
        return
    additional, tt_cfg = _additional_config_tt(default_vllm_args)
    if "fabric_config" not in tt_cfg:
        tt_cfg["fabric_config"] = "FABRIC_2D"
    # RL rollouts issue many prompts of varying lengths, so the model
    # captures more distinct prefill traces at runtime than a fixed-length
    # inference warmup. The stock default (~50MB) overflows
    # (mesh_trace.cpp: get_trace_buffers_size() <= trace_region_size).
    # Reserve a larger trace region co-located; never override an explicit one.
    if "trace_region_size" not in tt_cfg:
        tt_cfg["trace_region_size"] = 134217728
    additional["tt"] = tt_cfg
    default_vllm_args["additional_config"] = additional
    logger.info(
        "Injected fabric_config=FABRIC_2D into additional_config['tt'] "
        "(co-located: match trainer enable_fabric world-collective)"
    )


# Submesh engines: a spec whose vllm_args set data_parallel_size N >= 2 and data_parallel_external_lb (vLLM's mode of
# one server per DP rank behind an external load balancer) runs N independent vLLM engines, one per device group,
# instead of one engine over the whole mesh. This launcher discovers the groups, starts a copy of itself per group (the
# copy sees SUBMESH_ENGINE_INDEX_ENV and its group in SUBMESH_ENGINE_DEVICES_ENV / SUBMESH_ENGINE_MESH_ENV) on port
# service_port + 1 + index with data_parallel_size 1, and serves vllm-router (cache_aware policy) on the service port,
# so clients keep one endpoint. An engine schedules prefill and decode on its own, so one group prefills while the
# others decode, and the router sends a follow-up turn to the engine that holds its prefix.
SUBMESH_ENGINE_INDEX_ENV = "TT_SUBMESH_ENGINE_INDEX"
SUBMESH_ENGINE_DEVICES_ENV = "TT_SUBMESH_ENGINE_DEVICES"
SUBMESH_ENGINE_MESH_ENV = "TT_SUBMESH_ENGINE_MESH"
SUBMESH_ENGINE_STOP_TIMEOUT_S = 120.0
SUBMESH_ENGINE_DISCOVERY_TIMEOUT_S = 300.0
# Extra vllm-router arguments (shlex-split), appended after the launcher's own, e.g. "--max-tree-size 67108864".
VLLM_ROUTER_ARGS_ENV = "TT_VLLM_ROUTER_ARGS"
# The engines take no request timeout; the router's default (1800 s) would cut a long-context request short.
VLLM_ROUTER_REQUEST_TIMEOUT_S = 14400
VLLM_ROUTER_STOP_TIMEOUT_S = 10.0
ENGINE_HEALTH_TIMEOUT_S = 3.0


def submesh_engine_count(model_spec: dict) -> Optional[int]:
    """The number of submesh engines (utils.submesh_engines) for the spec's vllm_args; None for one server."""
    return engine_count_of_vllm_args(
        model_spec.get("device_model_spec", {}).get("vllm_args", {})
    )


SUBMESH_ENGINE_DISCOVERY_JOIN_S = 5.0


def stop_discovery_process(
    proc, join_s: float = SUBMESH_ENGINE_DISCOVERY_JOIN_S
) -> None:
    """Terminate, then kill, a discovery child that is still alive, and reap it."""
    if proc.is_alive():
        proc.terminate()
        proc.join(join_s)
    if proc.is_alive():
        proc.kill()
    proc.join(join_s)


def join_discovery_process_or_raise(
    proc, join_s: float = SUBMESH_ENGINE_DISCOVERY_JOIN_S
) -> None:
    """Reap the discovery child after it sent its groups (as vllm-tt-plugin's own discovery does): one that has not
    exited within ``join_s`` still holds the mesh the engines are about to open, so it is stopped and the launch
    fails; a non-zero exit fails it too."""
    proc.join(join_s)
    if proc.is_alive():
        stop_discovery_process(proc, join_s)
        raise RuntimeError(
            f"Submesh engine discovery did not exit within {join_s:.0f} s of returning its device groups"
        )
    if proc.exitcode != 0:
        raise RuntimeError(f"Submesh engine discovery exited with {proc.exitcode}")


def discover_submesh_engine_groups(count: int) -> List[Tuple[str, str]]:
    """Each engine's (TT_VISIBLE_DEVICES, MESH_DEVICE): the machine's mesh (MESH_DEVICE) split into ``count``
    submeshes, discovered as vllm-tt-plugin's standard DP discovers its ranks' groups (on a Galaxy split 4 ways, its
    1 x 8 rows). Chip ids depend on the machine, so they are not part of the spec. A spawned process opens the mesh,
    so this one holds no device when the engines start."""
    from vllm_tt_plugin.utils.dp_discovery import (
        run_standard_dp_visible_device_group_discovery,
    )

    ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=run_standard_dp_visible_device_group_discovery,
        args=(child_conn, os.environ.get("MESH_DEVICE"), count),
        name="TTSubmeshEngineDiscovery",
    )
    proc.start()
    child_conn.close()
    try:
        if not parent_conn.poll(SUBMESH_ENGINE_DISCOVERY_TIMEOUT_S):
            raise RuntimeError(
                f"Submesh engine discovery timed out after {SUBMESH_ENGINE_DISCOVERY_TIMEOUT_S:.0f} s"
            )
        status, payload = parent_conn.recv()
    except EOFError as error:
        stop_discovery_process(proc)
        raise RuntimeError(
            "Submesh engine discovery exited before returning device groups"
        ) from error
    except BaseException:
        stop_discovery_process(proc)
        raise
    finally:
        parent_conn.close()
    join_discovery_process_or_raise(proc)
    if status != "ok":
        raise RuntimeError(f"Submesh engine discovery failed: {payload}")
    if len(payload) != count:
        raise RuntimeError(
            f"Submesh engine discovery returned {len(payload)} device groups for {count} engines: {payload}"
        )
    groups = [(devices, f"({rows}, {cols})") for devices, (rows, cols) in payload]
    logger.info(
        "Submesh engine device groups: "
        + ", ".join(f"{devices} as {mesh}" for devices, mesh in groups)
    )
    return groups


# vLLM's short data-parallel aliases (--data-parallel-size is -dp, --data-parallel-external-lb is -dpe, ...).
_DATA_PARALLEL_SHORT_FLAGS = frozenset(
    ("-dp", "-dpn", "-dpr", "-dpl", "-dpa", "-dpp", "-dpb", "-dph", "-dpe", "-dpm")
)


def _engine_drops(flag: str) -> bool:
    """Whether an engine drops this launcher flag: the port and host (the router's), and every vLLM data-parallel
    flag in any spelling (--data-parallel-*, --data_parallel_*, --no-data-parallel-*, -dp*)."""
    if flag in _DATA_PARALLEL_SHORT_FLAGS:
        return True
    if not flag.startswith("--"):
        return False
    name = flag[2:].replace("_", "-")
    name = name[len("no-") :] if name.startswith("no-") else name
    return name in ("port", "service-port", "host") or name.startswith("data-parallel-")


def _engine_argv(argv: List[str]) -> List[str]:
    """The launcher's arguments for an engine. Without the launcher's port and host: the engine serves its own port
    (submesh_engine_command), and the service port and host are the router's. Without vLLM's data-parallel flags:
    the launcher owns data parallelism and runs each engine as one standalone rank at data_parallel_size 1
    (configure_submesh_engine), and a flag here would override that, e.g. a data_parallel_size or
    data_parallel_external_lb that the docker runner forwards from --vllm-override-args."""
    out, index = [], 0
    while index < len(argv):
        token = argv[index]
        flag, separator, _ = token.partition("=")
        if not _engine_drops(flag):
            out.append(token)
            index += 1
            continue
        # A dropped flag takes the next token as its value unless the value is inline or the flag is a bare switch.
        takes_next = (
            not separator
            and index + 1 < len(argv)
            and not argv[index + 1].startswith("-")
        )
        index += 2 if takes_next else 1
    return out


def submesh_engine_command(
    launcher_argv: List[str], service_port: int, index: int
) -> List[str]:
    """This launcher with the same arguments, serving engine ``index`` on its own port."""
    return [
        sys.executable,
        os.path.abspath(__file__),
        *_engine_argv(launcher_argv),
        "--service-port",
        str(submesh_engine_port(service_port, index)),
        "--host",
        os.environ.get(SUBMESH_ENGINE_HOST_ENV, DEFAULT_SUBMESH_ENGINE_HOST),
    ]


def configure_submesh_engine(engines: int, default_vllm_args: dict) -> None:
    """In a submesh engine: the device group and mesh the launcher discovered for it, one engine's data parallelism, and
    a share of the host's threads. Runs after the spec's env vars, which set the whole machine's MESH_DEVICE."""
    index = os.environ[SUBMESH_ENGINE_INDEX_ENV]
    os.environ["TT_VISIBLE_DEVICES"] = os.environ[SUBMESH_ENGINE_DEVICES_ENV]
    os.environ["MESH_DEVICE"] = os.environ[SUBMESH_ENGINE_MESH_ENV]
    # Torch's default intra-op pool (a thread per core) in every engine oversubscribes the host: the small torch ops on
    # each step then wait on the other engines' spinning pools (MiMo-V2.6-Flash, four engines: a 23 ms speculative step
    # took 61 ms).
    os.environ.setdefault(
        "OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 1) // (2 * engines)))
    )
    for name in (
        "data-parallel-size",
        "data_parallel_external_lb",
        "data-parallel-external-lb",
    ):
        default_vllm_args.pop(name, None)
    default_vllm_args["data_parallel_size"] = 1
    logger.info(
        f"Submesh engine {index}/{engines}: TT_VISIBLE_DEVICES={os.environ['TT_VISIBLE_DEVICES']} "
        f"MESH_DEVICE={os.environ['MESH_DEVICE']} OMP_NUM_THREADS={os.environ['OMP_NUM_THREADS']}"
    )


def require_vllm_router() -> None:
    """Fail before device discovery and the engines' model load, not after, when vllm-router (from
    vllm-tt-metal/requirements.txt) is missing from this environment."""
    import importlib.util

    if importlib.util.find_spec("vllm_router") is None:
        raise RuntimeError(
            "data_parallel_external_lb serves the engines behind vllm-router, which is not installed in this "
            "environment (vllm-tt-metal/requirements.txt)"
        )


def vllm_router_command(backends: List[str], host: str, port: int) -> List[str]:
    """vllm-router (pip vllm-router, installed from requirements.txt) on host:port over the engines: the cache_aware
    policy at its default thresholds (prefix-holder routing unless the engines' loads diverge), plus
    VLLM_ROUTER_ARGS_ENV."""
    return [
        sys.executable,
        "-m",
        "vllm_router.launch_router",
        "--host",
        host,
        "--port",
        str(port),
        "--worker-urls",
        *backends,
        "--policy",
        "cache_aware",
        "--request-timeout-secs",
        str(VLLM_ROUTER_REQUEST_TIMEOUT_S),
        *shlex.split(os.environ.get(VLLM_ROUTER_ARGS_ENV, "")),
    ]


def engine_healthy(backend: str) -> bool:
    """Whether the engine at ``backend`` answers /health with 200."""
    import urllib.request

    try:
        with urllib.request.urlopen(
            f"{backend}/health", timeout=ENGINE_HEALTH_TIMEOUT_S
        ) as response:
            return response.status == 200
    except OSError:  # refused while the engine loads, timeouts, HTTP errors
        return False


def stop_vllm_router(router, timeout_s: float = VLLM_ROUTER_STOP_TIMEOUT_S) -> None:
    if router.poll() is None:
        router.terminate()
        try:
            router.wait(timeout_s)
        except subprocess.TimeoutExpired:
            router.kill()
            router.wait()


async def serve_vllm_router(
    procs, backends: List[str], host: str, port: int, poll_s: float = 1.0
) -> int:
    """Serve vllm-router on host:port until SIGINT / SIGTERM or an engine or the router exits. Returns the exit code.

    The router starts once every engine answers /health: its own /health is 200 before its workers are up, so a
    client that waits for the service port would otherwise reach engines that are not listening yet."""
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    pending, router = list(backends), None
    try:
        while not stop.is_set():
            exited = [
                (index, proc)
                for index, proc in enumerate(procs)
                if proc.poll() is not None
            ]
            if exited:
                index, proc = exited[0]
                logger.error(
                    f"Submesh engine {index} exited with {proc.returncode}; stopping the others"
                )
                return proc.returncode or 1
            if router is not None and router.poll() is not None:
                logger.error(
                    f"vllm-router exited with {router.returncode}; stopping the engines"
                )
                return router.returncode or 1
            if router is None:
                # In this thread, not a pool: the router's Popen runs a preexec_fn, which is unsafe in a process that
                # has other threads. An engine that is not listening yet refuses at once.
                pending = [b for b in pending if not engine_healthy(b)]
                if not pending:
                    command = vllm_router_command(backends, host, port)
                    logger.info(f"vllm-router on {host}:{port}: {shlex.join(command)}")
                    router = subprocess.Popen(
                        command,
                        start_new_session=True,
                        preexec_fn=_engine_preexec(os.getpid()),
                    )
            try:
                await asyncio.wait_for(stop.wait(), poll_s)
            except asyncio.TimeoutError:
                pass
        return 0
    finally:
        if router is not None:
            stop_vllm_router(router)


def _engine_preexec(launcher_pid: int):
    """Popen preexec_fn of an engine: SIGTERM it when the launcher dies (Linux PR_SET_PDEATHSIG). The engines run in
    their own sessions (stop_submesh_engines signals each one's group), so a killpg of the launcher's group, e.g. the
    local server's SIGKILL fallback, does not reach them; without this an engine left running would keep its chips."""

    def preexec() -> None:
        try:
            import ctypes

            ctypes.CDLL(None, use_errno=True).prctl(
                1, signal.SIGTERM
            )  # 1 = PR_SET_PDEATHSIG
        except (OSError, AttributeError):  # not Linux
            return
        if os.getppid() != launcher_pid:  # the launcher died before the prctl
            os.kill(os.getpid(), signal.SIGTERM)

    return preexec


def _signal_engine(proc, sig) -> None:
    """Signal an engine's whole process group (its API server and EngineCore): killing only the API server, e.g.
    while it waits for its engine to load, would leave the EngineCore running on the devices."""
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def stop_submesh_engines(
    procs, timeout_s: float = SUBMESH_ENGINE_STOP_TIMEOUT_S
) -> None:
    """SIGTERM every engine (vLLM shuts down cleanly on it), then SIGKILL what is left after timeout_s. Not SIGINT: an
    engine started while this launcher ignores SIGINT (started in the background by a shell) inherits it ignored, and
    its EngineCore installs a handler only once the model is loaded, so SIGINT would not stop one that is loading."""
    for proc in procs:
        _signal_engine(proc, signal.SIGTERM)
    deadline = time.monotonic() + timeout_s
    for proc in procs:
        try:
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            _signal_engine(proc, signal.SIGKILL)
            proc.wait()
    for proc in procs:
        # The group may outlive its leader (an EngineCore still shutting down).
        _signal_engine(proc, signal.SIGKILL)


def run_submesh_engines(
    groups: List[Tuple[str, str]],
    launcher_argv: List[str],
    service_port: int,
    host: str,
) -> int:
    """One engine per (TT_VISIBLE_DEVICES, MESH_DEVICE) group behind vllm-router on service_port; returns the exit
    code."""
    procs = []
    try:
        for index, (devices, mesh) in enumerate(groups):
            command = submesh_engine_command(launcher_argv, service_port, index)
            logger.info(
                f"Starting submesh engine {index} on devices {devices} as {mesh}: {shlex.join(command)}"
            )
            env = dict(
                os.environ,
                **{
                    SUBMESH_ENGINE_INDEX_ENV: str(index),
                    SUBMESH_ENGINE_DEVICES_ENV: devices,
                    SUBMESH_ENGINE_MESH_ENV: mesh,
                },
            )
            procs.append(
                subprocess.Popen(
                    command,
                    env=env,
                    start_new_session=True,  # its own process group: stop_submesh_engines signals all of it
                    preexec_fn=_engine_preexec(
                        os.getpid()
                    ),  # and it dies with this launcher
                )
            )
        backends = [
            f"http://127.0.0.1:{submesh_engine_port(service_port, i)}"
            for i in range(len(groups))
        ]
        return asyncio.run(serve_vllm_router(procs, backends, host, service_port))
    finally:
        stop_submesh_engines(procs)


# --- a stop held until the server is ready (device_model_spec.hold_stop_until_ready) ----------------------------------
#
# vLLM loses a SIGTERM that arrives while its front process waits for the engine process to start: the start-up
# handler raises KeyboardInterrupt, the wait runs inside a context manager that catches it, and the front goes on
# waiting. The server then comes up and serves, or front and engine wait for each other until the engine-ready
# time-out. Either way the stop is gone, and what follows it (docker's SIGKILL after the stop timeout) reaches a
# process that has the device open. An entry whose engine must close the device itself opts in with
# hold_stop_until_ready: this launcher then runs the server as a child (a copy of itself, marked with
# HELD_STOP_SERVER_ENV) in a session of its own and
#   - holds a SIGTERM / SIGINT that arrives before /health answers, and passes ONE SIGTERM to the server's front
#     process once it does (vLLM's serving handler is installed by then); the build is never interrupted;
#   - ends with the server when the server ends by itself (a failed build), held stop or not;
#   - returns only when every process of the server's session is gone: vLLM's engine process outlives its front
#     while it releases the model and closes the device.
# Entries that do not opt in keep the single process below (runpy in main()).
HELD_STOP_SERVER_ENV = "TT_HELD_STOP_SERVER"
HELD_STOP_POLL_S = 2.0


def holds_stop_until_ready(model_spec: dict) -> bool:
    """Whether the spec asks for its stop to be held until the server is ready (hold_stop_until_ready)."""
    return bool(
        model_spec.get("device_model_spec", {}).get("hold_stop_until_ready", False)
    )


def launcher_service_port(
    args, remaining_sys_argv: List[str], default_vllm_args: Optional[dict] = None
) -> int:
    """The port the server will listen on, by set_vllm_sys_argv's rule: a direct --port, else --service-port, else
    the spec's vllm_args port, else vLLM's default."""
    port_value = _extract_cli_arg_value(list(remaining_sys_argv), "--port")
    if port_value is not None:
        return int(port_value)
    if args.service_port is not None:
        return int(args.service_port)
    for name, value in (default_vllm_args or {}).items():
        if _normalize_vllm_arg_name(name) == "port" and value is not None:
            return int(value)
    return int(DEFAULT_VLLM_SERVER_PORT)


def _session_alive(session_id: int) -> bool:
    """Whether a process of the session's process group is left. Zombies count, so the caller reaps first."""
    try:
        os.killpg(session_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _reap_adopted_children() -> None:
    """Reap children that are not this launcher's own: as PID 1 of a container it adopts the server's orphans (vLLM's
    engine process once its front is gone), and an unreaped one keeps its process group alive for killpg."""
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def run_server_with_held_stop(
    launcher_argv: List[str],
    service_port: int,
    poll_s: float = HELD_STOP_POLL_S,
    healthy=None,
    command: Optional[List[str]] = None,
) -> int:
    """Run this launcher as a child that serves, hold a stop until its /health answers, and return its exit code once
    every process of its session is gone. ``healthy`` and ``command`` are the tests' (the /health probe and the
    child's command line)."""
    healthy = healthy or engine_healthy
    backend = f"http://127.0.0.1:{service_port}"
    stop_signals: List[int] = []
    wake_r, wake_w = os.pipe()
    os.set_blocking(wake_w, False)

    def on_stop(signum, _frame) -> None:
        stop_signals.append(signum)
        try:
            os.write(wake_w, b"s")  # ends the wait below at once
        except OSError:
            pass

    previous = {
        sig: signal.signal(sig, on_stop) for sig in (signal.SIGTERM, signal.SIGINT)
    }
    command = command or [sys.executable, os.path.abspath(__file__), *launcher_argv]
    logger.info(
        f"hold_stop_until_ready: the server runs as a child of this launcher (pid {os.getpid()}); a stop that "
        f"arrives before {backend}/health answers is held until it does"
    )
    server = subprocess.Popen(
        command,
        env=dict(os.environ, **{HELD_STOP_SERVER_ENV: "1"}),
        start_new_session=True,  # its own process group: what must be gone before this launcher returns
        preexec_fn=_engine_preexec(os.getpid()),
    )
    held = passed_on = False
    try:
        while server.poll() is None:
            if stop_signals and not passed_on:
                if healthy(backend):
                    logger.info(
                        f"Stop ({signal.Signals(stop_signals[0]).name}): the server is ready, SIGTERM to its front "
                        f"process {server.pid}"
                    )
                    try:
                        os.kill(server.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    passed_on = True
                elif not held:
                    held = True
                    logger.info(
                        f"Stop ({signal.Signals(stop_signals[0]).name}) received before the server is ready: held "
                        f"until /health answers or the server {server.pid} is gone (the build is not interrupted)"
                    )
            if select.select([wake_r], [], [], poll_s)[0]:
                os.read(wake_r, 4096)
        code = server.returncode
        # The engine process may outlive the front while it closes the device.
        waited = False
        while True:
            _reap_adopted_children()
            if not _session_alive(server.pid):
                break
            if not waited:
                waited = True
                logger.info(
                    f"The server's front process ended ({code}); waiting for the rest of its session"
                )
            time.sleep(min(poll_s, 1.0))
        logger.info(f"Every process of the server is gone (exit code {code})")
        return code if code >= 0 else 128 - code
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        os.close(wake_r)
        os.close(wake_w)


def main():
    launcher_argv = list(sys.argv[1:])
    # Step 1: Parse --model argument (if provided)
    args, remaining_sys_argv = parse_args()
    args.device = args.tt_device or args.device
    args.engine = normalize_engine_type(args.engine)

    # Step 2: Load model spec
    model_spec = load_model_spec(
        model_arg=args.model,
        device_arg=args.device,
        engine_arg=args.engine,
        impl_arg=args.impl,
    )
    device_type = model_spec.get("device_type")
    if device_type:
        device_type = normalize_device_type(device_type)
    elif args.device:
        device_type = normalize_device_type(args.device)

    if holds_stop_until_ready(model_spec) and not os.environ.get(HELD_STOP_SERVER_ENV):
        # The server is a child that does the whole start-up; this process only holds and passes on its stop.
        sys.exit(
            run_server_with_held_stop(
                launcher_argv,
                launcher_service_port(
                    args,
                    remaining_sys_argv,
                    model_spec.get("device_model_spec", {}).get("vllm_args"),
                ),
            )
        )

    admit_quetzal_bundle(model_spec)

    if device_type and not os.getenv("TT_CACHE_PATH"):
        set_cache_paths(model_spec, device_type)
    # NOTE: In multihost deployments, model weights are expected to reside on shared
    # storage (e.g., NFS) and are read directly by each worker via model-specific
    # environment variables (e.g., DEEPSEEK_V3_HF_MODEL). Users are responsible for
    # downloading weights to a location on shared storage beforehand. Therefore,
    # automatic weight download is skipped when MULTIHOST_ROLE is set.
    if not os.getenv("MODEL_WEIGHTS_DIR") and not os.getenv("MULTIHOST_ROLE"):
        ensure_weights_available(model_spec)

    logger.info(f"Using model spec: {model_spec['model_id']}")

    # Step 3: Register TT models (after lookup, with correct impl_id)
    impl_id = model_spec.get("impl", {}).get("impl_id")
    if impl_id != QUETZAL_IMPL_ID:
        register_tt_models(impl_id)

    # Step 4: Set runtime environment variables and vLLM server args
    set_runtime_env_vars(model_spec)
    set_metal_timeout_env_vars()
    runtime_settings(model_spec, no_auth=args.no_auth)
    default_vllm_args = model_spec["device_model_spec"]["vllm_args"]
    submesh_engines = submesh_engine_count(model_spec)
    in_submesh_engine = os.environ.get(SUBMESH_ENGINE_INDEX_ENV) is not None
    if submesh_engines and in_submesh_engine:
        configure_submesh_engine(submesh_engines, default_vllm_args)
    absorb_plugin_config_into_additional_config(default_vllm_args)
    inject_tt_data_parallel(default_vllm_args)
    inject_tt_weight_bridge_dir(default_vllm_args)
    inject_tt_colocated_fabric_config(default_vllm_args)
    set_vllm_sys_argv(args, remaining_sys_argv, default_vllm_args)
    if submesh_engines and not in_submesh_engine:
        # One engine per device group behind vllm-router; the engines do the rest of the startup.
        require_vllm_router()
        host = _extract_cli_arg_value(sys.argv[1:], "--host") or "0.0.0.0"
        groups = discover_submesh_engine_groups(submesh_engines)
        sys.exit(
            run_submesh_engines(groups, launcher_argv, resolve_service_port(), host)
        )
    configure_quetzal_provider(model_spec)

    # Step 5: Start trace capture if needed
    start_trace_capture(
        model_spec,
        service_port=resolve_service_port(),
        disable_trace_capture=args.disable_trace_capture,
    )

    # The internal weight-update routes (/v1/internal/weights/*) exist ONLY for
    # the co-located RL trainer and must never mount on a normal (non-colocated)
    # inference server -- they would expose a device-socket rendezvous that
    # hangs. Gate the install strictly on the co-located signal.
    if os.getenv("TT_COLOCATED_INFERENCE") == "1":
        try:
            from weight_update_api import install as install_weight_update_routes

            install_weight_update_routes()
        except Exception as exc:  # noqa: BLE001 - never block server startup on this
            logger.warning("Could not install weight-update routes: %s", exc)

    # Step 6: Launch vLLM server
    # runpy uses the same process and environment so the registered models are available
    runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__")


if __name__ == "__main__":
    main()
