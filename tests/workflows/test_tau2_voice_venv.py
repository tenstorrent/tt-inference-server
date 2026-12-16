# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

"""The EVALS_TAU2_VOICE venv: tau2-bench at its pin, then the voices."""

from __future__ import annotations

from types import SimpleNamespace

import workflows.workflow_venvs as wv
from workflow_module.engine_types import WorkflowVenvType


class _Setup:
    """Records the export and the commands; ``fail`` names the step to fail."""

    def __init__(self, monkeypatch, fail=None):
        self.fail = fail
        self.exports = []
        self.commands = []
        monkeypatch.setattr(wv, "export_repo_commit", self.export)
        monkeypatch.setattr(wv, "run_command", self.run)

    def export(self, dest, repo, commit, paths):
        self.exports.append((dest, repo, commit, tuple(paths)))
        return self.fail != "export"

    def run(self, command, logger=None):
        self.commands.append(command)
        if self.fail == "install" and "pip install" in command:
            return 1
        if self.fail == "voices" and str(wv.TAU2_VOICES_SCRIPT) in command:
            return 1
        return 0


def _config(tmp_path):
    return SimpleNamespace(
        venv_path=tmp_path,
        venv_python=tmp_path / "bin" / "python",
        requirements_file="evals-tau2-voice.txt",
    )


def test_tau2_is_installed_from_the_pin_with_the_requirements(monkeypatch, tmp_path):
    setup = _Setup(monkeypatch)

    assert wv.setup_evals_tau2_voice(_config(tmp_path), None)

    source = tmp_path / wv.TAU2_BENCH_DIR_NAME
    assert setup.exports == [
        (source, wv.TAU2_BENCH_REPO, wv.TAU2_BENCH_COMMIT, wv.TAU2_BENCH_PATHS)
    ]
    install, voices = setup.commands
    # One resolution: tau2's own requirements cannot move the pins.
    assert f"'{source}'" in install
    assert f"-r {wv.REQUIREMENTS_DIR / 'evals-tau2-voice.txt'}" in install
    assert voices.endswith(f"{wv.TAU2_VOICES_SCRIPT} {tmp_path / 'voices'}")


def test_each_failed_step_fails_the_setup(monkeypatch, tmp_path):
    for step, commands in (("export", 0), ("install", 1), ("voices", 2)):
        setup = _Setup(monkeypatch, fail=step)

        assert not wv.setup_evals_tau2_voice(_config(tmp_path), None), step
        assert len(setup.commands) == commands, step


def test_the_pin_is_v2_and_keeps_the_task_data():
    assert wv.TAU2_BENCH_REPO == "https://github.com/sierra-research/tau2-bench.git"
    assert wv.TAU2_BENCH_COMMIT == "989d3285ae669e49503324bdb9981bf14fccedeb"
    # The runner points TAU2_DATA_DIR at the export's data/.
    assert {"src", "data", "pyproject.toml"} <= set(wv.TAU2_BENCH_PATHS)
    assert wv.TAU2_VOICES_SCRIPT.is_file()


def test_the_tau2_voice_venv_is_registered():
    config = wv.VENV_CONFIGS[WorkflowVenvType.EVALS_TAU2_VOICE]

    assert config.python_version == "3.12"
    assert config.setup_function is wv.setup_evals_tau2_voice
    assert (wv.REQUIREMENTS_DIR / config.requirements_file).is_file()
