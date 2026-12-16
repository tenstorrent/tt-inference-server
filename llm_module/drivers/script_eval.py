# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

"""Driver for script evals (``ScriptEvalConfig``): a vendored client script run against the running server."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any, Optional

from ..config import DriverContext, LLMRunConfig, ServerConnection
from ..parsers.script_eval import ScriptEvalParser
from .agentic import (
    AgenticEvalDriver,
    _get_limit_mode,
    _run_timestamp,
    resolve_n_tasks,
)
from .base import DriverResult

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
NOT_RUN_RC = 3


def script_cache_dir(cfg: Any, runtime_config: Any = None) -> Path:
    """<--host-volume>/<cache_subdir> when the run has a host volume (persistent on a CI runner), else a user cache."""
    host_volume = getattr(runtime_config, "host_volume", None)
    if host_volume:
        return Path(host_volume) / cfg.cache_subdir
    return (
        Path.home()
        / ".cache"
        / "tt-inference-server"
        / "script_evals"
        / cfg.cache_subdir
    )


class ScriptEvalDriver(AgenticEvalDriver):
    name = "script"

    def __init__(self, task: Any, *, runtime_config: Any = None) -> None:
        super().__init__(task, runtime_config=runtime_config)
        self._parser = self._make_parser()

    def _make_parser(self, result_path: Optional[Path] = None) -> ScriptEvalParser:
        cfg = self.task.agentic_eval_config
        return ScriptEvalParser(
            task_name=self.task.task_name,
            score=self.task.score,
            result_path=result_path,
            limit_mode=_get_limit_mode(self.runtime_config),
            priority="should"
            if cfg.report_only
            else getattr(self.task, "priority", "must"),
            zero_counters=cfg.zero_counters,
            report_only=cfg.report_only,
            not_run_ok=cfg.not_run_ok,
        )

    def environment(self, server: ServerConnection, out_dir: Path) -> dict:
        cfg = self.task.agentic_eval_config
        n_tasks = resolve_n_tasks(self.task, self.runtime_config)
        env = dict(os.environ)
        env.update(cfg.env)
        env.update(
            {
                "BASE_URL": f"{server.url_with_port}/v1",
                "API_KEY": os.environ.get("OPENAI_API_KEY")
                or os.environ.get("API_KEY")
                or "",
                "MODEL": server.model,
                "OUT_DIR": str(out_dir),
                "CACHE_DIR": str(script_cache_dir(cfg, self.runtime_config)),
                "LIMIT": "" if n_tasks is None else str(n_tasks),
                "TASK_NAME": self.task.task_name,
            }
        )
        return env

    def run(
        self, config: LLMRunConfig, server: ServerConnection, context: DriverContext
    ) -> DriverResult:
        cfg = self.task.agentic_eval_config
        self._run_stamp = _run_timestamp()
        result_path = self.result_path(server, context)
        out_dir = result_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        env = self.environment(server, out_dir)
        Path(env["CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
        entry = REPO_ROOT / cfg.entry
        logger.info(
            "[script-eval] %s: bash %s (LIMIT=%r, OUT_DIR=%s, CACHE_DIR=%s)",
            self.task.task_name,
            entry,
            env["LIMIT"],
            out_dir,
            env["CACHE_DIR"],
        )
        log_path = out_dir / "script.log"
        try:
            with log_path.open("w", encoding="utf-8") as log:
                rc = subprocess.run(
                    ["bash", str(entry)],
                    env=env,
                    cwd=str(REPO_ROOT),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=cfg.timeout_sec,
                    check=False,
                ).returncode
        except subprocess.TimeoutExpired:
            logger.error(
                "[script-eval] %s: timed out after %s s",
                self.task.task_name,
                cfg.timeout_sec,
            )
            rc = 124
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-5:]
        for line in tail:
            logger.info("[script-eval] %s | %s", self.task.task_name, line)
        if rc == NOT_RUN_RC:
            reason_file = out_dir / "not_run.txt"
            reason = (
                reason_file.read_text().strip()
                if reason_file.exists()
                else "prerequisite missing"
            )
            logger.warning("[script-eval] %s NOT RUN: %s", self.task.task_name, reason)
            raw = {"not_run": True, "reason": reason, "task": self.task.task_name}
            result_path.write_text(json.dumps(raw, indent=1))
            self._parser = self._make_parser(result_path)
            return DriverResult(return_code=0, raw=raw, raw_path=result_path)
        if rc != 0:
            return DriverResult(return_code=rc, raw=None, raw_path=None)
        if not result_path.exists():
            raise RuntimeError(
                f"{self.task.task_name}: script exited 0 without {result_path}"
            )
        raw = json.loads(result_path.read_text(encoding="utf-8"))
        self._parser = self._make_parser(result_path)
        return DriverResult(return_code=0, raw=raw, raw_path=result_path)


__all__ = ["ScriptEvalDriver", "script_cache_dir"]
