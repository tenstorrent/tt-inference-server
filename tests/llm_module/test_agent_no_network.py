# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

import json
import tomllib
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from llm_module import DriverContext, ServerConnection
from llm_module.agentic import agent_no_network, harbor
from llm_module.agentic.agent_no_network import (
    block_agent_network,
    local_task_name,
    prepare_agent_no_network_dataset,
)
from llm_module.drivers import agentic
from llm_module.drivers.agentic import _agent_no_network_config, build_harbor_config
from reference_config.evals.eval_config import (
    SWE_BENCH_PRO_DATASET_REF,
    _qb2_swe_bench_pro_task,
    _QB2Sampling,
)

# The shape of a scale-ai/swe-bench-pro task.toml.
_SWE_PRO_TOML = """schema_version = "1.1"

[task]
name = "scale-ai/instance_x"

[verifier]
timeout_sec = 3000.0

[agent]
timeout_sec = 3000.0

[environment]
build_timeout_sec = 1800.0
allow_internet = true

[verifier.env]
"""
_REF = "sha256:" + "0" * 64
_NAMES = ["scale-ai/instance_b", "scale-ai/instance_a"]


def test_blocks_the_agent_phase_and_changes_nothing_else(tmp_path):
    toml = tmp_path / "task.toml"
    toml.write_text(_SWE_PRO_TOML)

    block_agent_network(toml)
    text = toml.read_text()
    block_agent_network(toml)

    assert toml.read_text() == text
    data = tomllib.loads(text)
    assert data["agent"] == {"timeout_sec": 3000.0, "network_mode": "no-network"}
    assert data["environment"]["allow_internet"] is True
    added = [
        line for line in text.splitlines() if line not in _SWE_PRO_TOML.splitlines()
    ]
    assert added == ['network_mode = "no-network"']


def test_adds_an_agent_table_when_the_task_has_none(tmp_path):
    toml = tmp_path / "task.toml"
    toml.write_text('[task]\nname = "x"\n')
    block_agent_network(toml)
    assert tomllib.loads(toml.read_text())["agent"] == {"network_mode": "no-network"}


def test_does_not_override_another_agent_policy(tmp_path):
    toml = tmp_path / "task.toml"
    toml.write_text('[agent]\nnetwork_mode = "allowlist"\nallowed_hosts = ["x"]\n')
    with pytest.raises(ValueError, match="allowlist"):
        block_agent_network(toml)


def test_local_task_names_are_exact_directory_names():
    assert local_task_name("scale-ai/instance_a") == "instance_a"
    with pytest.raises(ValueError):
        local_task_name("scale-ai/instance_*")


def _fake_harbor_download(calls, skip=()):
    def run(cmd, **kwargs):
        calls.append(cmd)
        out = Path(cmd[5])
        for name in cmd[6:]:
            if name in skip:
                continue
            task = out / local_task_name(name)
            task.mkdir(parents=True)
            (task / "task.toml").write_text(_SWE_PRO_TOML)
            block_agent_network(task / "task.toml")

    return run


def test_downloads_the_pinned_tasks_once_in_the_harbor_interpreter(tmp_path):
    python = tmp_path / "venv" / "bin" / "python"
    calls = []
    with patch.object(
        agent_no_network.subprocess, "run", side_effect=_fake_harbor_download(calls)
    ):
        first, names = prepare_agent_no_network_dataset(
            "scale-ai/swe-bench-pro", _REF, _NAMES, python
        )
        second, _ = prepare_agent_no_network_dataset(
            "scale-ai/swe-bench-pro", _REF, list(reversed(_NAMES)), python
        )

    assert first == second and len(calls) == 1
    (cmd,) = calls
    assert cmd[:3] == [str(python), "-I", agent_no_network.__file__]
    assert cmd[3:5] == ["scale-ai/swe-bench-pro", _REF]
    assert cmd[6:] == sorted(_NAMES)
    assert first.parent.parent == tmp_path / "venv" / "harbor-datasets"
    assert first.name == "swe-bench-pro"
    assert sorted(names) == ["instance_a", "instance_b"]
    assert sorted(p.name for p in first.iterdir()) == ["instance_a", "instance_b"]
    assert not list(first.parent.parent.glob("*.tmp-*"))


def test_a_missing_task_fails_the_copy(tmp_path):
    python = tmp_path / "venv" / "bin" / "python"
    fake = _fake_harbor_download([], skip={"scale-ai/instance_b"})
    with patch.object(agent_no_network.subprocess, "run", side_effect=fake):
        with pytest.raises(RuntimeError, match="expected"):
            prepare_agent_no_network_dataset(
                "scale-ai/swe-bench-pro", _REF, _NAMES, python
            )


@pytest.mark.parametrize("ref, names", [(None, _NAMES), (_REF, [])])
def test_needs_a_pinned_ref_and_exact_tasks(tmp_path, ref, names):
    with pytest.raises(ValueError):
        prepare_agent_no_network_dataset(
            "scale-ai/swe-bench-pro", ref, names, tmp_path / "python"
        )


# Three tasks of different repositories (the ones the protections were proven on).
SWE_PRO_TASKS = (
    "scale-ai/instance_ansible__ansible-949c503f2ef4b2c5d668af0492a5c0db1ab86140-v0f01c69f1e2528b935359cfe578530722bca2c59",
    "scale-ai/instance_future-architect__vuls-1832b4ee3a20177ad313d806983127cb6e53f5cf",
    "scale-ai/instance_qutebrowser__qutebrowser-ed19d7f58b2664bb310c7cb6b52c5b9a06ea60b2-v059c6fdc75567943479b23ebca7c07b5e9a7f34c",
)


def _swe_pro_run_config(tmp_path, **kwargs):
    task = _qb2_swe_bench_pro_task(
        sampling=_QB2Sampling(temperature=1.0, top_p=1.0),
        task_subset=SWE_PRO_TASKS,
        min_solved=1,
        **kwargs,
    )
    server = ServerConnection(
        base_url="http://127.0.0.1", service_port=8000, model="org/model"
    )
    return build_harbor_config(
        task, server, DriverContext(output_dir=tmp_path, device="P300X2")
    )


@patch.object(harbor, "_docker_host_address", return_value="172.17.0.1")
def test_runs_the_offline_copy_with_only_the_endpoint_allowed(_host, tmp_path):
    cfg = _swe_pro_run_config(tmp_path)
    assert cfg.agent_no_network and cfg.allow_agent_endpoint
    local = tmp_path / "copy" / "swe-bench-pro"
    local_names = [n.rsplit("/", 1)[-1] for n in cfg.task_names]
    with patch.object(
        agentic,
        "prepare_agent_no_network_dataset",
        return_value=(local, local_names),
    ) as prepare:
        cfg = _agent_no_network_config(cfg, None)

    prepare.assert_called_once()
    assert prepare.call_args.args[1] == SWE_BENCH_PRO_DATASET_REF
    path = harbor._write_harbor_config(cfg)
    try:
        job = json.loads(Path(path).read_text())
    finally:
        Path(path).unlink()
    (dataset,) = job["datasets"]
    assert dataset["path"] == str(local)
    assert dataset["task_names"] == local_names
    (agent,) = job["agents"]
    assert agent["extra_allowed_hosts"] == ["172.17.0.1"]
    assert agent["env"]["OPENAI_BASE_URL"] == "http://172.17.0.1:8000/v1"


def test_refuses_without_the_endpoint_allowlist_or_on_a_generated_dataset(tmp_path):
    cfg = _swe_pro_run_config(tmp_path)
    with pytest.raises(ValueError, match="allow_agent_endpoint"):
        _agent_no_network_config(replace(cfg, allow_agent_endpoint=False), None)
    with pytest.raises(ValueError, match="generated"):
        _agent_no_network_config(cfg, tmp_path)
    with pytest.raises(ValueError, match="excludes"):
        _agent_no_network_config(replace(cfg, exclude_task_names=["x"]), None)
