# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""setup_host and a Mistral-native checkpoint (metadata checkpoint_layout: mistral).

NemoChonk-Nano ships params.json, tekken.json, consolidated-*.safetensors and
consolidated.safetensors.index.json, and no config.json. The weights check requires
params.json, tekken.json and every shard of the index; specs without the key keep the
Hugging Face checks.
"""

import copy
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from utils.pinned_artifacts import get_pinned_revision
from workflows.model_spec import load_templates_from_yaml
from workflows.setup_host import HostSetupManager
from workflows.utils import get_repo_root_path
from workflows.workflow_types import WorkflowVenvType

DEV_LLM_SPECS_PATH = (
    get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
)
NEMOCHONK_REVISION = "734979ee6f2e51b194a223139ce58b00f7a6dde2"
SHARDS = (
    "consolidated-00001-of-00002.safetensors",
    "consolidated-00002-of-00002.safetensors",
)


@pytest.fixture
def nemochonk_spec():
    template = next(
        t
        for t in load_templates_from_yaml(DEV_LLM_SPECS_PATH)
        if t.impl.impl_id == "nemochonk_nano_qb2"
    )
    return copy.deepcopy(template.expand_to_specs()[0])


def _unpinned(spec):
    for name in ("revision", "tokenizer_revision"):
        spec.device_model_spec.vllm_args.pop(name, None)
    return spec


def _write_checkpoint(path: Path, *, skip=(), empty=(), index_shards=SHARDS):
    path.mkdir(parents=True, exist_ok=True)
    files = {"params.json": "{}", "tekken.json": "{}"}
    files.update({shard: "weights" for shard in SHARDS})
    files["consolidated.safetensors.index.json"] = json.dumps(
        {"weight_map": {f"w{i}": shard for i, shard in enumerate(index_shards)}}
    )
    for name, text in files.items():
        if name in skip:
            continue
        (path / name).write_text("" if name in empty else text)
    return path


def test_the_catalog_entry_pins_734979ee_and_names_the_layout(nemochonk_spec):
    assert get_pinned_revision(nemochonk_spec) == NEMOCHONK_REVISION
    assert nemochonk_spec.metadata["checkpoint_layout"] == "mistral"


@pytest.mark.parametrize("pinned", [True, False])
def test_a_complete_mistral_checkpoint_is_accepted(tmp_path, nemochonk_spec, pinned):
    spec = nemochonk_spec if pinned else _unpinned(nemochonk_spec)
    manager = HostSetupManager(model_spec=spec, hf_token="t", host_volume=str(tmp_path))
    weights = _write_checkpoint(tmp_path / "w")
    assert manager.check_model_weights_dir(weights)
    assert manager.setup_config.model_weights_format == "mistral"


@pytest.mark.parametrize("pinned", [True, False])
@pytest.mark.parametrize(
    "damage",
    [
        {"skip": ("params.json",)},
        {"skip": ("tekken.json",)},
        {"skip": ("consolidated.safetensors.index.json",)},
        {"skip": (SHARDS[1],)},  # a shard the index names is missing
        {"empty": (SHARDS[0],)},
        {"empty": ("params.json",)},
        {"index_shards": ()},  # an index without shards
    ],
)
def test_an_incomplete_mistral_checkpoint_is_refused(
    tmp_path, nemochonk_spec, pinned, damage
):
    spec = nemochonk_spec if pinned else _unpinned(nemochonk_spec)
    manager = HostSetupManager(model_spec=spec, hf_token="t", host_volume=str(tmp_path))
    weights = _write_checkpoint(tmp_path / "w", **damage)
    assert not manager.check_model_weights_dir(weights)


def test_a_broken_shard_link_is_refused(tmp_path, nemochonk_spec):
    manager = HostSetupManager(
        model_spec=nemochonk_spec, hf_token="t", host_volume=str(tmp_path)
    )
    weights = _write_checkpoint(tmp_path / "w", skip=(SHARDS[1],))
    (weights / SHARDS[1]).symlink_to("../blobs/missing")
    assert not manager.check_model_weights_dir(weights)


def test_without_the_layout_key_a_mistral_checkpoint_stays_unrecognised(
    tmp_path, nemochonk_spec
):
    # Every other spec keeps the Hugging Face format checks.
    spec = _unpinned(nemochonk_spec)
    spec.metadata.pop("checkpoint_layout")
    manager = HostSetupManager(model_spec=spec, hf_token="t", host_volume=str(tmp_path))
    assert not manager.check_model_weights_dir(_write_checkpoint(tmp_path / "w"))


def _pinned_snapshot_manager(tmp_path, spec):
    manager = HostSetupManager(
        model_spec=spec, hf_token="t", host_volume=str(tmp_path / "store")
    )
    snapshot = manager.setup_config.host_model_weights_snapshot_dir
    assert snapshot.name == NEMOCHONK_REVISION
    return manager, snapshot


def test_a_complete_pinned_snapshot_restarts_without_a_new_setup(
    tmp_path, nemochonk_spec
):
    manager, snapshot = _pinned_snapshot_manager(tmp_path, nemochonk_spec)
    assert not manager.check_setup()  # nothing downloaded yet
    _write_checkpoint(snapshot, skip=(SHARDS[1],))
    assert not manager.check_setup()  # a partial snapshot is set up again
    _write_checkpoint(snapshot)
    assert manager.check_setup()  # no second download or disk check


def _hf_venv(tmp_path):
    venv = MagicMock()
    venv.venv_path = tmp_path / "venv"
    (venv.venv_path / "bin").mkdir(parents=True)
    (venv.venv_path / "bin/hf").touch()
    return venv


@pytest.mark.parametrize("complete", [True, False])
def test_the_pinned_download_fetches_734979ee_and_checks_the_layout(
    tmp_path, monkeypatch, nemochonk_spec, complete
):
    manager, snapshot = _pinned_snapshot_manager(tmp_path, nemochonk_spec)
    commands = []

    def download(command):
        commands.append(command)
        _write_checkpoint(snapshot, skip=() if complete else (SHARDS[0],))
        return MagicMock(returncode=0)

    monkeypatch.setenv("HF_TOKEN", "t")
    with patch(
        "workflows.setup_host.VENV_CONFIGS",
        {WorkflowVenvType.HF_SETUP: _hf_venv(tmp_path)},
    ), patch("workflows.setup_host.subprocess.run", side_effect=download):
        if complete:
            manager.setup_weights_huggingface()
        else:
            with pytest.raises(RuntimeError, match="incomplete"):
                manager.setup_weights_huggingface()
    command = commands[0]
    assert command[command.index("--revision") + 1] == NEMOCHONK_REVISION
    assert "--local-dir" not in command
