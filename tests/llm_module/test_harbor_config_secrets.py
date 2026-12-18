# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The Harbor job config kept in jobs_dir, which CI uploads, holds no secret
values. Harbor runs from a full private copy, deleted once Harbor exits."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from llm_module.agentic import harbor

KEY = "sk-test-0123456789"
ENDPOINT = "http://inference.example:8000/v1"


def _run_config(tmp_path):
    return harbor.HarborRunConfig(
        task_name="tau3_bench_banking",
        dataset="tau3-bench",
        agent="terminus-2",
        model_name="openai/m",
        jobs_dir=tmp_path / "jobs",
        api_base=ENDPOINT,
        n_concurrent_trials=1,
        n_attempts=1,
        environment_type="docker",
        agent_kwargs={},
        n_tasks=None,
        override_cpus=None,
        override_memory_mb=None,
        timeout_multiplier=None,
        agent_timeout_sec=None,
        venv_python=Path("/opt/venvs/evals_agentic/bin/python"),
        agent_env={"HF_TOKEN": KEY},
        environment_env={"TAU2_USER_MODEL": "openai/m", "OPENAI_API_KEY": KEY},
        verifier_env={"TAU2_NL_ASSERTIONS_MODEL": "openai/m", "JUDGE_API_KEY": KEY},
    )


def test_kept_config_redacts_secret_env_values(tmp_path):
    run_path = harbor._write_harbor_config(_run_config(tmp_path))
    try:
        kept_path = tmp_path / "jobs" / "tau3_bench_banking_harbor_config.json"
        assert KEY not in kept_path.read_text()
        kept = json.loads(kept_path.read_text())
        assert kept["environment"]["env"] == {
            "TAU2_USER_MODEL": "openai/m",
            "OPENAI_API_KEY": "<redacted>",
        }
        assert kept["verifier"]["env"] == {
            "TAU2_NL_ASSERTIONS_MODEL": "openai/m",
            "JUDGE_API_KEY": "<redacted>",
        }
        assert kept["agents"][0]["env"] == {
            "HF_TOKEN": "<redacted>",
            "OPENAI_BASE_URL": ENDPOINT,
            "OPENAI_API_BASE": ENDPOINT,
        }

        # Harbor's copy is the full config, and lives outside jobs_dir.
        assert tmp_path not in run_path.parents
        full = json.loads(run_path.read_text())
        assert full["environment"]["env"]["OPENAI_API_KEY"] == KEY
        assert harbor._redact_secret_env(full) == kept
    finally:
        run_path.unlink(missing_ok=True)


@pytest.mark.parametrize("outcome", [17, RuntimeError("harbor crashed")])
def test_run_deletes_harbors_copy_when_harbor_exits(tmp_path, outcome):
    seen = {}

    def fake_run_with_progress(cmd, **kwargs):
        seen["path"] = Path(cmd[cmd.index("--config") + 1])
        seen["config"] = json.loads(seen["path"].read_text())
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    with patch(
        "llm_module.agentic.harbor.run_with_progress",
        side_effect=fake_run_with_progress,
    ):
        if isinstance(outcome, Exception):
            with pytest.raises(RuntimeError):
                harbor.run(_run_config(tmp_path))
        else:
            assert harbor.run(_run_config(tmp_path)) == outcome

    assert seen["config"]["environment"]["env"]["OPENAI_API_KEY"] == KEY
    assert not seen["path"].exists()
