# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""metadata.benchmark_tokenizer_files: the vLLM benchmark client tokenizes from those files of the
pinned checkpoint revision (a local directory passed as --tokenizer), not from the bare repo name,
which would load the Hub's current tokenizer (and, with --trust-remote-code, its current code).

Opt-in: without the key nothing changes (no --tokenizer, no download).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from llm_module.config import LLMRunConfig, ServerConnection
from llm_module.drivers.vllm import build_vllm_bench_serve_argv
from llm_module.runner import RunnerResult
from test_module.llm_tests import llm_performance_tests as lpt
from workflows.model_spec import load_templates_from_yaml
from workflows.utils import get_repo_root_path
from workflows.workflow_types import DeviceTypes

REVISION = "c" * 40
FILES = ["tokenizer_config.json", "tokenization_x.py", "tiktoken.model"]


def _spec(files=FILES, revision=REVISION):
    args = (
        {}
        if revision is None
        else {"revision": revision, "tokenizer_revision": revision}
    )
    metadata = {} if files is None else {"benchmark_tokenizer_files": files}
    return SimpleNamespace(
        hf_model_repo="org/model",
        metadata=metadata,
        device_model_spec=SimpleNamespace(vllm_args=args),
    )


def _driver(name="vllm"):
    driver = MagicMock()
    driver.name = name
    return driver


def _argv(server, **config):
    values = dict(isl=128, osl=128, max_concurrency=1, num_prompts=8)
    values.update(config)
    cmd, _ = build_vllm_bench_serve_argv(
        vllm_binary="vllm",
        config=LLMRunConfig(**values),
        server=server,
        result_filename=Path("/tmp/out.json"),
    )
    return cmd


def _server(**kwargs):
    return ServerConnection(
        base_url="http://127.0.0.1", service_port=8000, model="org/model", **kwargs
    )


def test_the_client_gets_the_pinned_tokenizer_directory():
    cmd = _argv(_server(benchmark_tokenizer="/snap", tokenizer_trust_remote_code=True))
    assert cmd.count("--tokenizer") == 1
    assert cmd[cmd.index("--tokenizer") + 1] == "/snap"
    assert cmd[cmd.index("--model") + 1] == "org/model"
    assert cmd.count("--trust-remote-code") == 1


def test_without_it_the_client_command_is_unchanged():
    assert "--tokenizer" not in _argv(_server())
    # Token-timing points keep their own (hash-verified) tokenizer.
    cmd = _argv(_server(tokenizer="/hashed"), token_timing=True)
    assert cmd[cmd.index("--tokenizer") + 1] == "/hashed"
    assert cmd.count("--tokenizer") == 1


def _snapshot(tmp_path, names=FILES):
    snap = tmp_path / "snapshot"
    snap.mkdir()
    for name in names:
        (snap / name).write_text(name)
    return snap


def test_the_named_files_come_from_the_pinned_revision(tmp_path):
    snap = _snapshot(tmp_path)
    with patch("huggingface_hub.snapshot_download", return_value=str(snap)) as dl:
        got = lpt._pinned_benchmark_tokenizer(_spec(), _driver(), tmp_path / "llm")
    assert got == str(snap)
    assert dl.call_args.kwargs == {
        "repo_id": "org/model",
        "revision": REVISION,
        "allow_patterns": sorted(FILES),
    }
    identity = json.loads((tmp_path / "llm" / "tokenizer_identity.json").read_text())
    assert identity["revision"] == REVISION
    assert sorted(identity["sha256"]) == sorted(FILES)


def test_without_the_key_nothing_is_downloaded(tmp_path):
    with patch(
        "huggingface_hub.snapshot_download", side_effect=AssertionError("network")
    ):
        assert lpt._pinned_benchmark_tokenizer(_spec(None), _driver(), tmp_path) == ""
        assert (
            lpt._pinned_benchmark_tokenizer(_spec(None), _driver("aiperf"), tmp_path)
            == ""
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "spec,driver,match",
    [
        (_spec(revision=None), _driver(), "revision pins"),
        (_spec(files=[]), _driver(), "list of file names"),
        (_spec(files="tiktoken.model"), _driver(), "list of file names"),
        (_spec(files=["../x"]), _driver(), "list of file names"),
        (_spec(files=["*.py"]), _driver(), "list of file names"),
        (_spec(), _driver("aiperf"), "vLLM client"),
    ],
)
def test_an_unusable_opt_in_fails_before_the_sweep(tmp_path, spec, driver, match):
    with patch(
        "huggingface_hub.snapshot_download", side_effect=AssertionError("network")
    ):
        with pytest.raises(ValueError, match=match):
            lpt._pinned_benchmark_tokenizer(spec, driver, tmp_path)


def test_the_sweep_connection_carries_the_pinned_tokenizer(tmp_path, monkeypatch):
    seen = []

    class _Runner:
        def __init__(self, *_a, **_k):
            pass

        def run(self, configs, server, context, *, on_block=None, **_k):
            seen.append(server)
            return RunnerResult()

    monkeypatch.setattr(lpt, "LLMPerformanceRunner", _Runner)
    monkeypatch.setattr(
        lpt,
        "_pinned_benchmark_tokenizer",
        lambda spec, driver, out: f"/snap:{spec.metadata['benchmark_tokenizer_files']}",
    )
    ctx = MagicMock()
    ctx.remote_server = False
    ctx.server_host = "http://127.0.0.1"
    ctx.server_port = 8000
    ctx.output_path = str(tmp_path)
    ctx.model_spec = _spec()
    ctx.model_spec.model_name = "model"
    lpt.run_llm_performance(
        ctx, driver=_driver(), configs=[], server_controller=MagicMock()
    )
    assert seen[0].benchmark_tokenizer == f"/snap:{FILES}"
    # The token-timing tokenizer keeps its default (the repo name).
    assert seen[0].tokenizer == "org/model"


def test_the_qwen4_p300_spec_benchmarks_with_its_pinned_tokenizer_files():
    path = get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
    spec = next(
        spec
        for template in load_templates_from_yaml(path)
        if template.impl.impl_id == "qwen4_35b_a3b_p300"
        for spec in template.expand_to_specs()
        if spec.device_type == DeviceTypes.P300
    )
    # The checkpoint's tokenizer is remote code: the class (auto_map), its module and import, the vocab.
    assert spec.metadata["benchmark_tokenizer_files"] == [
        "tokenizer_config.json",
        "tokenization_qwen4.py",
        "encoding_qwen4.py",
        "tiktoken.model",
    ]
    assert spec.metadata["tokenizer_trust_remote_code"] is True
    snap = "/snap"
    with patch("huggingface_hub.snapshot_download", return_value=snap) as dl, patch(
        "pathlib.Path.read_bytes", return_value=b""
    ), patch("pathlib.Path.write_text"), patch("pathlib.Path.mkdir"):
        assert lpt._pinned_benchmark_tokenizer(spec, _driver(), Path("/out")) == snap
    assert dl.call_args.kwargs["revision"] == "c93e56b88723044caa5fb44d752795e41f7a0cc8"
