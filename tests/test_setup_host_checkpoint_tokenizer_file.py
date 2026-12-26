# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""metadata.checkpoint_tokenizer_file: a checkpoint whose tokenizers-format tokenizer is not a
top-level tokenizer.json (Qwen/Qwen4-35B-A3B: tiktoken tokenizer, tokenizer-compat/tokenizer.json).

Without the key every check keeps requiring tokenizer.json at the top level; with it, the named file
is required instead, in the pinned-shard check and in the format check, and a missing or empty copy
still fails setup.
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from workflows.model_spec import (
    DeviceModelSpec,
    ImplSpec,
    ModelSpec,
    load_templates_from_yaml,
)
from workflows.setup_host import HostSetupManager
from workflows.utils import get_repo_root_path
from workflows.workflow_types import DeviceTypes, InferenceEngine, WorkflowVenvType

COMPAT = "tokenizer-compat/tokenizer.json"
REVISION = "a" * 40
SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


@pytest.fixture
def tiny_spec():
    """A minimal ModelSpec (as tests/test_setup_host.py's tiny_spec)."""
    return ModelSpec(
        device_type=DeviceTypes.N150,
        impl=ImplSpec(
            impl_id="tt-transformers",
            impl_name="tt-transformers",
            repo_url="https://github.com/test/repo",
            code_path="models/test",
        ),
        hf_model_repo="hf-internal-testing/tiny-random-gpt2",
        model_id="id_tt-transformers_tiny-random-gpt2_n150",
        model_name="tiny-random-gpt2",
        tt_metal_commit="v1.0.0",
        vllm_commit="abc123",
        inference_engine=InferenceEngine.VLLM.value,
        device_model_spec=DeviceModelSpec(
            device=DeviceTypes.N150,
            max_concurrency=16,
            max_context=4096,
            default_impl=True,
        ),
        docker_image="test-image:latest",
        min_disk_gb=1,
        min_ram_gb=1,
    )


def _checkpoint(root, tokenizer=COMPAT, tokenizer_bytes=b"{}", sharded=True):
    """A checkpoint directory: shards (with an index when sharded), config.json and one tokenizer file."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text("{}")
    if sharded:
        for name in SHARDS:
            (root / name).write_bytes(b"\x00" * 16)
        (root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": SHARDS[0], "b": SHARDS[1]}})
        )
    else:
        (root / "model.safetensors").write_bytes(b"\x00" * 16)
    if tokenizer:
        (root / tokenizer).parent.mkdir(parents=True, exist_ok=True)
        (root / tokenizer).write_bytes(tokenizer_bytes)
    return root


def _manager(spec, tmp_path, pinned, key):
    if pinned:
        spec.device_model_spec.vllm_args.update(
            revision=REVISION, tokenizer_revision=REVISION
        )
    if key:
        spec.metadata["checkpoint_tokenizer_file"] = key
    return HostSetupManager(
        model_spec=spec, hf_token="test-token", host_volume=str(tmp_path / "volume")
    )


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("sharded", [False, True])
def test_the_key_points_the_checks_at_the_nested_tokenizer(
    tmp_path, tiny_spec, pinned, sharded
):
    manager = _manager(tiny_spec, tmp_path, pinned, COMPAT)
    root = _checkpoint(tmp_path / "w", sharded=sharded)
    assert not (root / "tokenizer.json").exists()
    assert manager.check_model_weights_dir(root)


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("sharded", [False, True])
def test_with_the_key_a_missing_nested_tokenizer_fails(
    tmp_path, tiny_spec, pinned, sharded
):
    manager = _manager(tiny_spec, tmp_path, pinned, COMPAT)
    # A top-level tokenizer.json does not stand in for the named file.
    root = _checkpoint(tmp_path / "w", tokenizer="tokenizer.json", sharded=sharded)
    assert not manager.check_model_weights_dir(root)


def test_with_the_key_an_empty_nested_tokenizer_fails_the_pinned_check(
    tmp_path, tiny_spec
):
    manager = _manager(tiny_spec, tmp_path, True, COMPAT)
    root = _checkpoint(tmp_path / "w", tokenizer_bytes=b"")
    assert not manager.check_model_weights_dir(root)


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("sharded", [False, True])
def test_without_the_key_the_tokenizer_is_top_level_tokenizer_json(
    tmp_path, tiny_spec, pinned, sharded
):
    manager = _manager(tiny_spec, tmp_path, pinned, None)
    assert "checkpoint_tokenizer_file" not in tiny_spec.metadata
    assert manager.check_model_weights_dir(
        _checkpoint(tmp_path / "top", tokenizer="tokenizer.json", sharded=sharded)
    )
    # Only the nested copy: not enough without the key.
    assert not manager.check_model_weights_dir(
        _checkpoint(tmp_path / "nested", sharded=sharded)
    )


def test_pinned_download_without_the_nested_tokenizer_raises(
    tmp_path, monkeypatch, tiny_spec
):
    """setup_weights_huggingface: the download "succeeds" but leaves no named tokenizer -> setup stops."""
    manager = _manager(tiny_spec, tmp_path, True, COMPAT)
    snapshot = manager.setup_config.host_model_weights_snapshot_dir
    _checkpoint(snapshot, tokenizer="tokenizer.json")
    venv = MagicMock()
    venv.venv_path = tmp_path / "venv"
    (venv.venv_path / "bin").mkdir(parents=True)
    (venv.venv_path / "bin/hf").touch()
    monkeypatch.setenv("HF_TOKEN", "test-token")
    with patch(
        "workflows.setup_host.VENV_CONFIGS", {WorkflowVenvType.HF_SETUP: venv}
    ), patch(
        "workflows.setup_host.subprocess.run", return_value=MagicMock(returncode=0)
    ):
        with pytest.raises(RuntimeError, match="Pinned checkpoint download failed"):
            manager.setup_weights_huggingface()
        # The same download with the named file present is accepted.
        (snapshot / COMPAT).parent.mkdir(parents=True)
        (snapshot / COMPAT).write_text("{}")
        manager.setup_weights_huggingface()


def _qwen4_p300_spec():
    path = get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
    return next(
        spec
        for template in load_templates_from_yaml(path)
        if template.impl.impl_id == "qwen4_35b_a3b_p300"
        for spec in template.expand_to_specs()
        if spec.device_type == DeviceTypes.P300
    )


def test_the_qwen4_p300_catalog_spec_names_the_checkpoints_compat_tokenizer(tmp_path):
    spec = _qwen4_p300_spec()
    assert spec.metadata["checkpoint_tokenizer_file"] == COMPAT
    # Host minimums set from the real size: the name's last "<n>B" is A3B (3B -> 7.5 GB RAM).
    assert (spec.min_ram_gb, spec.min_disk_gb) == (88, 170)
    assert spec.device_model_spec.vllm_args["revision"] == (
        "c93e56b88723044caa5fb44d752795e41f7a0cc8"
    )
    manager = HostSetupManager(
        model_spec=spec, hf_token="test-token", host_volume=str(tmp_path / "volume")
    )
    assert manager.check_model_weights_dir(_checkpoint(tmp_path / "ok"))
    assert not manager.check_model_weights_dir(
        _checkpoint(tmp_path / "none", tokenizer=None)
    )


def test_the_qwen4_p300_catalog_spec_requires_the_checkpoint_index(tmp_path):
    """The model's weight loader opens model.safetensors.index.json unconditionally: a pinned checkpoint
    without it (here: one shard, no index) must fail setup, not pass the generic format check."""
    spec = _qwen4_p300_spec()
    assert spec.metadata["checkpoint_index"] == "model.safetensors.index.json"
    manager = HostSetupManager(
        model_spec=spec, hf_token="test-token", host_volume=str(tmp_path / "volume")
    )
    root = _checkpoint(tmp_path / "w")
    assert manager.check_model_weights_dir(root)
    (root / "model.safetensors.index.json").unlink()
    (root / SHARDS[1]).unlink()
    assert not manager.check_model_weights_dir(root)
    # Without the key the same partial checkpoint passed (the generic glob finds a shard).
    del spec.metadata["checkpoint_index"]
    assert manager.check_model_weights_dir(root)
