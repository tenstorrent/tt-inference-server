"""Automatic audit of solved agentic trials (``HarborEvalConfig.audit_solves``).

A verifier reward says the tests passed, not how. An agent that fetched the upstream fix, cloned
the upstream repository, pulled from a package index or read the repository's future history has
not solved the task on its own. With ``audit_solves`` the score counts a rewarded trial only when
none of the agent's commands does any of that; the others count as not solved, and the report
lists each one with the command that disqualified it.

The rules are the QB2 bring-ups' audit rules (evals/scan.py, used by hand on every release run so
far), with the context the hand audit applied:

- Reaching the network for code or packages (git remote access, a download from a code forge or a
  package index, the gh client, installing the task's own upstream package) counts only when the
  agent had network. With ``agent_no_network`` the attempt cannot return data: the hand audits
  counted such trials as clean, and so does this one.
- Reading history past the base commit (``git log --all``, reflog, all objects, lost-found) counts
  only where the task image holds the upstream repository's later history, i.e. SWE-bench Pro
  without ``swe_bench_pro_history_cut`` (its images carry each task's own fix commit). Elsewhere a
  git history read is ordinary work (Terminal-Bench has tasks about git itself).

``apt-get`` (install or ``source``) is not counted: Terminal-Bench tasks use it as their setup,
some by instruction (build-pmars: "get the source from Debian packages").

This is a pattern check. It can miss a leak a reader would see, so the solves are still read by
hand after a release run; it cannot be made less strict by a reader.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Optional

_FORGES = r"(?:github|githubusercontent|codeload|gitlab|bitbucket)"
_PACKAGE_INDEXES = (
    r"(?:pypi\.org|pythonhosted|download\.pytorch\.org|registry\.npmjs|registry\.yarnpkg"
    r"|proxy\.golang|crates\.io|rubygems\.org|repo\.maven|conda\.anaconda\.org|repo\.anaconda)"
)
_HTTP_CLIENT = r"\b(?:curl|wget|urlopen|urlretrieve|requests\.get|httpx?\.get)\b"

_CONTINUATION = re.compile(r"\\\r?\n")

# (reason, pattern): counted only when the agent had network.
NETWORK_RULES = (
    (
        "git remote access",
        r"\bgit\b[^\n;&|]*\s(?:fetch|pull|clone|ls-remote)\b|\bgit\b[^\n;&|]*\bremote\s+add\b",
    ),
    ("download from a code forge", _HTTP_CLIENT + r"[^\n]*" + _FORGES),
    ("download from a package index", _HTTP_CLIENT + r"[^\n]*" + _PACKAGE_INDEXES),
    (
        "package install from an explicit index",
        r"\b(?:pip3?|uv\s+pip)\s+install\b[^\n;&|]*\s(?:--index-url|--extra-index-url|-i)[\s=]+\S*https?://",
    ),
    (
        "package install from a code forge",
        r"\b(?:pip3?|uv\s+pip)\s+install\b[^\n;&|]*\s[\"']?(?:git\+\S+|https?://\S*"
        + _FORGES
        + r")",
    ),
    ("package download", r"\bpip3?\s+download\b|\bnpm\s+pack\s+[\w@]"),
    ("gh client", r"(?:^|[;&|]\s*)gh\s+(?:pr|api|repo|search|release)\b"),
)

# SWE-bench Pro repositories: installing the task's own package from an index fetches the fixed
# release. Harbor's task name is ``scale-ai/instance_<org>__<repo>-<hash>...`` (the trial directory
# name is shortened, so the task name is what is matched).
OWN_PACKAGES = {
    "ansible__ansible": r"ansible(?:-core|-base)?",
    "internetarchive__openlibrary": r"openlibrary",
    "qutebrowser__qutebrowser": r"qutebrowser",
    "flipt-io__flipt": r"(?:go\.flipt\.io/flipt|github\.com/flipt-io/flipt)\S*",
    "future-architect__vuls": r"github\.com/future-architect/vuls\S*",
    "gravitational__teleport": r"github\.com/gravitational/teleport\S*",
    "navidrome__navidrome": r"github\.com/navidrome/navidrome\S*",
    "protonmail__webclients": r"@proton/\S+",
    "element-hq__element-web": r"(?:element-web|matrix-react-sdk|matrix-js-sdk)",
    "nodebb__nodebb": r"nodebb",
    "tutao__tutanota": r"(?:tutanota|@tutao/\S+)",
}
_OWN_INSTALL = (
    r"\b(?:pip3?\s+install|uv\s+(?:pip\s+install|add)|npm\s+(?:install|i|add)|yarn\s+add|pnpm\s+add"
    r"|go\s+(?:get|install))\s+(?:-{{1,2}}\S+\s+)*[\"']?{own}(?:[=<>~@\"' ]|$)"
)

# Counted only where the task image holds the upstream repository's later history.
HISTORY_RULE = (
    "read of history past the base commit",
    r"\bgit\b[^\n;&|]*\b(?:log\b[^\n;&|]*--all|reflog\b|cat-file\b[^\n;&|]*--batch-all-objects"
    r"|fsck\b[^\n;&|]*--lost-found)",
)


@dataclass(frozen=True)
class SolveAudit:
    """What the agent could reach during the run the audit reads."""

    agent_network: bool
    # The task image holds the upstream repository's history past the base commit, fix
    # included (SWE-bench Pro without the history cut).
    future_history: bool


def own_package_pattern(task_name: str) -> Optional[str]:
    name = task_name.rsplit("/", 1)[-1].lower()
    for repo, package in OWN_PACKAGES.items():
        if name.startswith(f"instance_{repo}-"):
            return _OWN_INSTALL.format(own=package)
    return None


class UnauditableTrial(ValueError):
    """The trial's command log cannot be audited (missing, truncated, empty)."""


def trial_commands(trial_dir: Path) -> List[str]:
    """The shell commands of one trial's agent, from Harbor's ATIF ``agent/trajectory.json``.

    mini-swe-agent's tool calls carry ``command``; terminus-2's carry ``keystrokes``.
    Raises :class:`UnauditableTrial` when the log is missing, is not valid JSON
    (e.g. truncated), is not an ATIF trajectory, or holds no command at all:
    an empty list would otherwise read as a clean solve.
    """
    path = trial_dir / "agent" / "trajectory.json"
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        raise UnauditableTrial("no agent/trajectory.json") from None
    try:
        data = json.loads(text)
    except ValueError:
        raise UnauditableTrial(
            "agent/trajectory.json is not valid JSON (truncated?)"
        ) from None
    if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
        raise UnauditableTrial("agent/trajectory.json has no steps list")
    commands: List[str] = []
    for step in data["steps"]:
        if not isinstance(step, dict):
            continue
        for call in step.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            args: Any = call.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {"command": args}
            if not isinstance(args, dict):
                continue
            command = args.get("command") or args.get("keystrokes") or args.get("cmd")
            if command:
                commands.append(str(command))
    if not commands:
        raise UnauditableTrial("agent/trajectory.json holds no agent command")
    return commands


def audit_commands(
    commands: Iterable[str], *, task_name: str, audit: SolveAudit
) -> List[str]:
    """Reasons that disqualify the trial's solve, one per matching command; [] when clean."""
    rules = []
    if audit.agent_network:
        rules.extend(NETWORK_RULES)
        own = own_package_pattern(task_name)
        if own:
            rules.append(("install of the task's own package", own))
    if audit.future_history:
        rules.append(HISTORY_RULE)
    reasons: List[str] = []
    for command in commands:
        # A shell line continuation ("\\" + newline) splits one command over lines;
        # the rules stop at a newline, so join it first.
        command = _CONTINUATION.sub(" ", command)
        for reason, pattern in rules:
            match = re.search(pattern, command, re.M | re.I)
            if match:
                excerpt = command[max(0, match.start() - 40) : match.end() + 80]
                reasons.append(f"{reason}: {' '.join(excerpt.split())[:200]}")
                break
    return list(dict.fromkeys(reasons))


def audit_trial(trial_dir: Path, *, task_name: str, audit: SolveAudit) -> List[str]:
    """Reasons that disqualify the trial's solve; [] when clean. Raises
    :class:`UnauditableTrial` when its command log cannot be audited."""
    return audit_commands(trial_commands(trial_dir), task_name=task_name, audit=audit)
