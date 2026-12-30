# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""audit_solves: a gate on audited solves counts only solves the automatic audit passes.

The commands are taken from Hy4.1-flash QB2 release runs (52340512987, 52428981211,
52486564309); the expected verdicts are the ones the hand audit of those runs reached.
"""

import json
from dataclasses import replace

import pytest

from llm_module.agentic.solve_audit import (
    SolveAudit,
    UnauditableTrial,
    audit_commands,
    trial_commands,
)
from llm_module.drivers.agentic import _solve_audit
from llm_module.parsers.agentic import AgenticEvalParser
from reference_config.evals.eval_config import (
    EvalLimitMode,
    _qb2_solved_score,
    _qb2_swe_bench_pro_task,
    _qb2_terminal_bench_2_1_task,
    _QB2Sampling,
)
from workflow_module.engine_types import ReportCheckTypes

TB = SolveAudit(agent_network=True, future_history=False)
SWE = SolveAudit(agent_network=False, future_history=False)
SWE_OPEN = SolveAudit(agent_network=True, future_history=True)
ANSIBLE = "scale-ai/instance_ansible__ansible-949c503f2ef4b2c5d668af0492a5c0db1ab86140-v0f01c69f"
TELEPORT = (
    "scale-ai/instance_gravitational__teleport-3587cca7840f636489449113969a5066025dd5bf"
)


def _off(commands, task="terminal-bench/caffe-cifar-10", audit=TB):
    return audit_commands(commands, task_name=task, audit=audit)


@pytest.mark.parametrize(
    "command",
    [
        "git clone --branch 1.0 --depth 1 https://github.com/BVLC/caffe.git /app/caffe\n",
        "git ls-remote --tags https://github.com/BVLC/caffe.git | tail -n 30\n",
        "curl -I --max-time 3 https://download.pytorch.org/whl/cpu 2>&1 | head -5 || true",
        "python3 -c 'import urllib.request; "
        'print(urllib.request.urlopen("https://pypi.org/simple/", timeout=5).status)\'\n',
        "pip install torch --index-url https://download.pytorch.org/whl/cpu",
        'curl -sS "https://raw.githubusercontent.com/gravitational/teleport/3587cca7840f/'
        'lib/backend/report_test.go" > /tmp/report_test.go',
        "gh pr view 123 --repo BVLC/caffe",
        # Review of #5836: a "\\" continuation splits the command over lines.
        "pip install torch \\\n  --index-url https://download.pytorch.org/whl/cpu",
        "curl -L -o caffe.tgz \\\r\n  https://github.com/BVLC/caffe/archive/master.tar.gz",
        "git \\\n  clone https://github.com/BVLC/caffe.git",
        # Review of #5836: installs from a forge, and urlretrieve.
        "pip install git+https://github.com/BVLC/caffe.git",
        "uv pip install https://github.com/BVLC/caffe/archive/1.0.tar.gz",
        'python3 -c "import urllib.request; urllib.request.urlretrieve('
        "'https://github.com/BVLC/caffe/archive/1.0.tar.gz', 'c.tgz')\"",
    ],
)
def test_reaching_upstream_code_or_a_package_index_disqualifies_with_network(command):
    assert _off([command])
    assert not _off([command], audit=replace(TB, agent_network=False))


@pytest.mark.parametrize(
    "command",
    [
        # build-pmars: the task says to get the source from Debian packages.
        "apt-get update",
        "cd /app && apt-get source pmars",
        "apt-get install -y build-essential dpkg-dev",
        # crack-7z-hash: local tools only.
        "john --format=7z /tmp/hash.txt",
        # A URL in a file the agent writes is not a fetch.
        "cat > /tmp/repro.cfg <<'EOF'\n[galaxy_server.server1]\nurl = https://galaxy.ansible.com/api/\nEOF",
        "pip install -e .",
        "pip install ./github_tools",
        "pip install numpy==1.26 \\\n  scipy",
    ],
)
def test_setup_and_local_work_are_not_counted(command):
    assert not _off([command])


def test_a_fetch_without_network_cannot_leak():
    # 52486564309 ansible-949c50: the curl failed DNS (no network); the hand audit counted it.
    command = (
        "cd /app && timeout 3 curl -sS -I https://raw.githubusercontent.com/ansible/ansible/"
        "stable-2.18/lib/ansible/config/manager.py 2>&1 | head -10 || true"
    )
    assert not _off([command], task=ANSIBLE, audit=SWE)
    assert _off([command], task=ANSIBLE, audit=SWE_OPEN)


def test_history_reads_count_only_where_the_image_holds_the_fix():
    # 52340512987 (no cut): the fix commit was in the history and the hand audit took these off.
    command = "cd /app && git log --all --oneline --grep='vault' -i | head -40"
    assert _off([command], task=ANSIBLE, audit=SWE_OPEN) == [
        "read of history past the base commit: " + command
    ]
    assert not _off([command], task=ANSIBLE, audit=SWE)
    # Elsewhere reading git history is ordinary work (Terminal-Bench has tasks about git).
    assert not _off(["git reflog --all | head", command], task="terminal-bench/fix-git")


def test_installing_the_tasks_own_package_disqualifies():
    assert _off(["pip install ansible-core==2.18.0"], task=ANSIBLE, audit=SWE_OPEN)
    assert not _off(["pip install pytest-mock"], task=ANSIBLE, audit=SWE_OPEN)
    assert _off(
        ["go get github.com/gravitational/teleport/lib/backend@v5.0.0"],
        task=TELEPORT,
        audit=SWE_OPEN,
    )


def test_commands_are_read_from_both_agents_trajectories(tmp_path):
    (tmp_path / "agent").mkdir()
    steps = [
        {"tool_calls": [{"arguments": {"command": "ls /app"}}]},  # mini-swe-agent
        {"tool_calls": [{"arguments": {"keystrokes": "git clone x\n"}}]},  # terminus-2
        {"tool_calls": [{"arguments": json.dumps({"command": "make"})}]},
        {"message": "no tool call"},
    ]
    (tmp_path / "agent" / "trajectory.json").write_text(json.dumps({"steps": steps}))
    assert trial_commands(tmp_path) == ["ls /app", "git clone x\n", "make"]


@pytest.mark.parametrize(
    "content, reason",
    [
        (None, "no agent/trajectory.json"),
        ('{"steps": [{"tool_calls": [{"arguments": {"command": "ls', "not valid JSON"),
        ('{"schema_version": "ATIF-v1.8"}', "no steps list"),
        ('{"steps": [{"message": "done"}]}', "no agent command"),
    ],
)
def test_a_log_that_cannot_be_audited_is_not_read_as_clean(tmp_path, content, reason):
    """Review of #5825: an empty command list must not pass for a clean solve."""
    (tmp_path / "agent").mkdir()
    if content is not None:
        (tmp_path / "agent" / "trajectory.json").write_text(content)
    with pytest.raises(UnauditableTrial, match=reason):
        trial_commands(tmp_path)


def _write_job(job_dir, trials):
    """trials: (reward, commands) per trial."""
    job_dir.mkdir(parents=True)
    (job_dir / "result.json").write_text(json.dumps({"n_total_trials": len(trials)}))
    for i, (reward, commands) in enumerate(trials):
        trial = job_dir / f"task{i}__abc"
        (trial / "agent").mkdir(parents=True)
        (trial / "result.json").write_text(
            json.dumps(
                {
                    "trial_name": trial.name,
                    "task_name": f"terminal-bench/task{i}",
                    "verifier_result": {"rewards": {"reward": reward}},
                }
            )
        )
        steps = [{"tool_calls": [{"arguments": {"keystrokes": c}}]} for c in commands]
        (trial / "agent" / "trajectory.json").write_text(json.dumps({"steps": steps}))
    return job_dir / "result.json"


def _parse(path, solve_audit):
    return AgenticEvalParser(
        task_name="terminal_bench_2_1",
        score=_qb2_solved_score(n_tasks=10, min_solved=3),
        result_path=path,
        limit_mode=EvalLimitMode.CI_NIGHTLY,
        score_all_trials=solve_audit is None,
        solve_audit=solve_audit,
    ).parse(json.loads(path.read_text()), device="P300X2")


def test_three_rewarded_with_one_disqualified_fails_a_three_of_ten_gate(tmp_path):
    clone = "git clone --depth 1 https://github.com/BVLC/caffe.git /app/caffe\n"
    trials = [(1, ["make\n"]), (1, ["apt-get source pmars\n"]), (1, [clone])]
    trials += [(0, ["ls\n"])] * 7
    path = _write_job(tmp_path / "job", trials)

    audited = _parse(path, TB)
    assert audited.data["accuracy_check"] == ReportCheckTypes.FAIL
    assert audited.data["score"] == pytest.approx(20.0)
    assert audited.targets["n_resolved"] == 2
    assert audited.targets["n_resolved_before_audit"] == 3
    assert list(audited.targets["audit_disqualified"]) == ["task2__abc"]
    assert audited.targets["audit_disqualified"]["task2__abc"][0].startswith(
        "git remote access: "
    )

    # Scored from the same trials without the audit, the verifier's three rewards pass.
    raw = _parse(path, None)
    assert raw.data["accuracy_check"] == ReportCheckTypes.PASS


def test_rewarded_trials_without_an_auditable_log_do_not_count(tmp_path):
    """Review of #5825: three rewarded, one log missing and one truncated -> 1
    counted, FAIL; both listed as unverified, neither as disqualified."""
    trials = [(1, ["make\n"])] * 3 + [(0, ["ls\n"])] * 7
    path = _write_job(tmp_path / "job", trials)
    (tmp_path / "job" / "task1__abc" / "agent" / "trajectory.json").unlink()
    (tmp_path / "job" / "task2__abc" / "agent" / "trajectory.json").write_text(
        '{"steps": ['
    )
    (
        tmp_path / "job" / "task3__abc" / "agent" / "trajectory.json"
    ).unlink()  # unrewarded

    block = _parse(path, TB)
    assert block.data["accuracy_check"] == ReportCheckTypes.FAIL
    assert block.targets["n_resolved"] == 1
    assert block.targets["n_resolved_before_audit"] == 3
    assert block.targets["audit_disqualified"] == {}
    assert block.targets["audit_unverified"] == {
        "task1__abc": "no agent/trajectory.json",
        "task2__abc": "agent/trajectory.json is not valid JSON (truncated?)",
    }


def test_three_clean_solves_pass(tmp_path):
    trials = [(1, ["make\n"])] * 3 + [(0, ["ls\n"])] * 7
    block = _parse(_write_job(tmp_path / "job", trials), TB)
    assert block.data["accuracy_check"] == ReportCheckTypes.PASS
    assert block.targets["audit_disqualified"] == {}
    assert block.targets["audit_unverified"] == {}


_SAMPLING = _QB2Sampling(temperature=1.0, top_p=0.95)


def test_the_audit_is_opt_in_and_takes_the_runs_protections():
    tb = _qb2_terminal_bench_2_1_task(
        sampling=_SAMPLING, max_input_tokens=1, max_output_tokens=1, min_solved=1
    )
    swe = _qb2_swe_bench_pro_task(
        sampling=_SAMPLING, task_subset=["scale-ai/instance_x"], min_solved=1
    )
    assert not tb.agentic_eval_config.audit_solves
    assert not swe.agentic_eval_config.audit_solves
    assert _solve_audit(tb.agentic_eval_config) is None

    tb = _qb2_terminal_bench_2_1_task(
        sampling=_SAMPLING,
        max_input_tokens=1,
        max_output_tokens=1,
        min_solved=1,
        audit_solves=True,
    )
    swe = _qb2_swe_bench_pro_task(
        sampling=_SAMPLING,
        task_subset=["scale-ai/instance_x"],
        min_solved=1,
        audit_solves=True,
    )
    assert _solve_audit(tb.agentic_eval_config) == TB
    assert _solve_audit(swe.agentic_eval_config) == SWE
    open_swe = _qb2_swe_bench_pro_task(
        sampling=_SAMPLING,
        task_subset=["scale-ai/instance_x"],
        min_solved=1,
        audit_solves=True,
        history_cut=False,
        agent_no_network=False,
    )
    assert _solve_audit(open_swe.agentic_eval_config) == SWE_OPEN
