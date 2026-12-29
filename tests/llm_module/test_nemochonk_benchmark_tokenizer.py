# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""NemoChonk-Nano on QB2: the vLLM benchmark client tokenizes from tekken.json of the
pinned revision 734979ee (metadata.benchmark_tokenizer_files), not from the repo name."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from llm_module.config import LLMRunConfig, ServerConnection
from llm_module.drivers.vllm import build_vllm_bench_serve_argv
from test_module.llm_tests import llm_performance_tests as lpt
from workflows.model_spec import load_templates_from_yaml
from workflows.utils import get_repo_root_path
from workflows.workflow_types import DeviceTypes

REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
REVISION = "734979ee6f2e51b194a223139ce58b00f7a6dde2"


def _catalog_spec():
    path = get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
    return next(
        spec
        for template in load_templates_from_yaml(path)
        if template.impl.impl_id == "nemochonk_nano_qb2"
        for spec in template.expand_to_specs()
        if spec.device_type == DeviceTypes.P300X2
    )


def test_the_nemochonk_spec_benchmarks_with_tekken_json_of_the_pinned_revision(
    tmp_path,
):
    spec = _catalog_spec()
    assert spec.metadata["benchmark_tokenizer_files"] == ["tekken.json"]
    # The Tekken tokenizer is data, not remote code.
    assert not spec.metadata.get("tokenizer_trust_remote_code")
    snap = tmp_path / "snapshot"
    snap.mkdir()
    (snap / "tekken.json").write_text("{}")
    driver = MagicMock()
    driver.name = "vllm"
    with patch("huggingface_hub.snapshot_download", return_value=str(snap)) as dl:
        got = lpt._pinned_benchmark_tokenizer(spec, driver, tmp_path / "llm")
    assert got == str(snap)
    assert dl.call_args.kwargs == {
        "repo_id": REPO,
        "revision": REVISION,
        "allow_patterns": ["tekken.json"],
    }
    identity = json.loads((tmp_path / "llm" / "tokenizer_identity.json").read_text())
    assert identity["revision"] == REVISION
    assert list(identity["sha256"]) == ["tekken.json"]

    cmd, _ = build_vllm_bench_serve_argv(
        vllm_binary="vllm",
        config=LLMRunConfig(isl=128, osl=128, max_concurrency=1, num_prompts=8),
        server=ServerConnection(
            base_url="http://127.0.0.1",
            service_port=8000,
            model=REPO,
            benchmark_tokenizer=got,
        ),
        result_filename=Path("/tmp/out.json"),
    )
    assert cmd[cmd.index("--tokenizer") + 1] == str(snap)
    assert cmd[cmd.index("--model") + 1] == REPO
    assert "--trust-remote-code" not in cmd
