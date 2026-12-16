# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Run tau2-bench v2.0.0 with a voice agent built on our servers; summarize it.

Voice mode: a simulated caller (``--caller-llm``, speaking through the TTS
server) phones an agent that hears it through the ASR server under test,
thinks with ``--agent-llm`` and its tools, and speaks through the TTS server.
Text mode runs the same agent LLM and caller in text, the baseline for what
the voice channel loses.

Runs in the EVALS_TAU2_VOICE venv. tau2 runs in a child process with
bootstrap/ on PYTHONPATH, which patches it (patch.py); keys for third-party
services are removed from that process's environment. Writes ``--out``, a
JSON summary: pass rate, mean reward, termination reasons, per-task rewards,
and the servers and models of the run.

    python run_tau2_voice.py --domain intake --task-split-name base \\
        --asr-base-url http://localhost:8000/v1 --asr-model Qwen/Qwen3-ASR-1.7B \\
        --tts-base-url http://localhost:8001/v1 \\
        --tts-model Qwen/Qwen3-TTS-12Hz-1.7B-Base \\
        --voices-dir <venv>/voices --save-dir out/run --out out/summary.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Optional, Sequence

try:
    from .settings import (
        CONSOLE_BASE_URL,
        DEFAULT_AGENT_LLM,
        DEFAULT_CALLER_LLM,
        DEFAULT_JUDGE_LLM,
        ENABLE_ENV,
        PRESET,
        Settings,
        litellm_model,
    )
except ImportError:  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tau2_voice.settings import (
        CONSOLE_BASE_URL,
        DEFAULT_AGENT_LLM,
        DEFAULT_CALLER_LLM,
        DEFAULT_JUDGE_LLM,
        ENABLE_ENV,
        PRESET,
        Settings,
        litellm_model,
    )

logger = logging.getLogger(__name__)

TAU2_VERSION = "v2.0.0"
BOOTSTRAP_DIR = Path(__file__).resolve().parent / "bootstrap"
# Key for the LLM server (console.tenstorrent.com by default): caller, judges,
# and the agent LLM unless --agent-llm-api-key-env names another.
LLM_API_KEY_ENV = "TT_CONSOLE_API_KEY"
# Services tau2 would call unpatched; their keys never reach the tau2 process.
THIRD_PARTY_KEYS = (
    "ELEVENLABS_API_KEY",
    "ELEVEN_API_KEY",
    "DEEPGRAM_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "XAI_API_KEY",
    "DASHSCOPE_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "LIVEKIT_API_KEY",
    "LIVEKIT_API_SECRET",
)
TAU2_MAIN = "import sys; from tau2.cli import main; sys.argv[0] = 'tau2'; main()"


def thinking_off(model: str) -> Optional[dict]:
    """Qwen3 answers after a thinking block unless asked not to; a voice agent should not."""
    if "qwen3" in model.lower():
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return None


def child_env(
    settings: Settings,
    llm_api_key: str,
    tau2_data_dir: Optional[Path],
    base: Optional[dict] = None,
) -> dict:
    """The tau2 process's environment: patch on, our servers, no third-party keys."""
    env = dict(os.environ if base is None else base)
    for key in THIRD_PARTY_KEYS:
        env.pop(key, None)
    env.update(settings.to_env())
    env[ENABLE_ENV] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(BOOTSTRAP_DIR), env.get("PYTHONPATH")) if p
    )
    # LiteLLM and the OpenAI SDK: the caller, judges and text-mode agent.
    env["OPENAI_API_KEY"] = llm_api_key
    env["OPENAI_BASE_URL"] = settings.llm_base_url
    env["OPENAI_API_BASE"] = settings.llm_base_url
    if tau2_data_dir is not None:
        env["TAU2_DATA_DIR"] = str(tau2_data_dir)
    return env


def tau2_command(
    python: str,
    settings: Settings,
    *,
    mode: str,
    domain: str,
    save_dir: Path,
    task_ids: Sequence[str] = (),
    num_tasks: Optional[int] = None,
    task_split_name: Optional[str] = None,
    num_trials: int = 1,
    max_concurrency: int = 3,
    seed: int = 300,
    speech_complexity: str = "control",
    extra: Sequence[str] = (),
) -> list[str]:
    command = [python, "-c", TAU2_MAIN, "run", "--domain", domain]
    command += ["--benchmark", "none", "--save-to", str(save_dir)]
    command += ["--user-llm", litellm_model(settings.caller_llm)]
    command += ["--user-llm-args", json.dumps({"temperature": 0.0})]
    command += ["--num-trials", str(num_trials)]
    command += ["--max-concurrency", str(max_concurrency), "--seed", str(seed)]
    if mode == "voice":
        command += ["--audio-native", "--audio-native-provider", "livekit"]
        command += ["--cascaded-config", PRESET]
        command += ["--speech-complexity", speech_complexity]
    elif mode == "text":
        # The agent LLM through LiteLLM; its key comes from OPENAI_API_KEY.
        agent_args = {"temperature": 0.0, "api_base": settings.agent_llm_base_url}
        if settings.agent_llm_extra_body:
            agent_args["extra_body"] = settings.agent_llm_extra_body
        command += ["--agent-llm", litellm_model(settings.agent_llm_model)]
        command += ["--agent-llm-args", json.dumps(agent_args)]
    else:
        raise ValueError(f"mode must be voice or text, got {mode!r}")
    if task_ids:
        command += ["--task-ids", *task_ids]
    if num_tasks is not None:
        command += ["--num-tasks", str(num_tasks)]
    if task_split_name:
        command += ["--task-split-name", task_split_name]
    return command + list(extra)


def summarize(save_dir: Path) -> dict:
    """Pass rate (reward 1), mean reward and termination reasons of a tau2 run.

    Reads tau2's results.json as JSON: voice runs keep a per-simulation index
    there, text runs the simulations themselves. A simulation without a reward
    counts as failed and as unscored.
    """
    results = json.loads((Path(save_dir) / "results.json").read_text())
    if results.get("simulation_index"):
        rows = [
            (s["task_id"], s.get("reward"), s.get("termination_reason"))
            for s in results["simulation_index"]
        ]
    else:
        rows = [
            (
                s["task_id"],
                (s.get("reward_info") or {}).get("reward"),
                s.get("termination_reason"),
            )
            for s in results.get("simulations", [])
        ]
    rewards: dict[str, list] = {}
    for task_id, reward, _ in rows:
        rewards.setdefault(str(task_id), []).append(reward)
    scored = [reward for _, reward, _ in rows if reward is not None]
    n = len(rows)
    return {
        "tasks": len({str(task_id) for task_id, _, _ in rows}),
        "simulations": n,
        "pass_rate": 100.0 * sum(r >= 1.0 for r in scored) / n if n else None,
        "mean_reward": sum(scored) / n if n else None,
        "unscored": n - len(scored),
        "termination_reasons": dict(Counter(str(t) for _, _, t in rows)),
        "rewards": rewards,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mode", choices=("voice", "text"), default="voice")
    parser.add_argument("--domain", required=True)
    parser.add_argument("--task-ids", nargs="+", default=())
    parser.add_argument("--num-tasks", type=int)
    parser.add_argument("--task-split-name")
    parser.add_argument("--num-trials", type=int, default=1)
    parser.add_argument("--max-concurrency", type=int, default=3)
    parser.add_argument("--seed", type=int, default=300)
    parser.add_argument("--speech-complexity", default="control")
    parser.add_argument("--asr-base-url", required=True)
    parser.add_argument("--asr-model", required=True)
    parser.add_argument("--asr-api-key-env", default="TT_ASR_API_KEY")
    parser.add_argument("--tts-base-url", required=True)
    parser.add_argument("--tts-model", required=True)
    parser.add_argument("--tts-api-key-env", default="TT_TTS_API_KEY")
    parser.add_argument("--voices-dir", type=Path, required=True)
    parser.add_argument("--agent-voice", choices=("tts", "silent"), default="tts")
    parser.add_argument("--agent-llm", default=DEFAULT_AGENT_LLM)
    parser.add_argument("--agent-llm-base-url", default=CONSOLE_BASE_URL)
    parser.add_argument("--agent-llm-api-key-env", default=LLM_API_KEY_ENV)
    parser.add_argument("--caller-llm", default=DEFAULT_CALLER_LLM)
    parser.add_argument("--judge-llm", default=DEFAULT_JUDGE_LLM)
    parser.add_argument("--llm-base-url", default=CONSOLE_BASE_URL)
    parser.add_argument("--llm-api-key-env", default=LLM_API_KEY_ENV)
    parser.add_argument(
        "--real-time",
        action="store_true",
        help="let server latency reach the conversation, as tau2 does by default",
    )
    parser.add_argument("--tau2-data-dir", type=Path)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("tau2_args", nargs="*", help="passed on to tau2 run, after --")
    opts = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    llm_api_key = os.environ.get(opts.llm_api_key_env)
    if not llm_api_key:
        parser.error(f"{opts.llm_api_key_env} must hold the LLM server's key")
    settings = Settings(
        asr_base_url=opts.asr_base_url,
        asr_model=opts.asr_model,
        asr_api_key=os.environ.get(opts.asr_api_key_env) or None,
        tts_base_url=opts.tts_base_url,
        tts_model=opts.tts_model,
        tts_api_key=os.environ.get(opts.tts_api_key_env) or None,
        voices_dir=opts.voices_dir.resolve(),
        agent_voice=opts.agent_voice,
        agent_llm_base_url=opts.agent_llm_base_url,
        agent_llm_model=opts.agent_llm,
        agent_llm_api_key=os.environ.get(opts.agent_llm_api_key_env) or None,
        agent_llm_extra_body=thinking_off(opts.agent_llm),
        llm_base_url=opts.llm_base_url,
        caller_llm=opts.caller_llm,
        judge_llm=opts.judge_llm,
        real_time=opts.real_time,
    )
    save_dir = opts.save_dir.resolve()
    command = tau2_command(
        sys.executable,
        settings,
        mode=opts.mode,
        domain=opts.domain,
        save_dir=save_dir,
        task_ids=opts.task_ids,
        num_tasks=opts.num_tasks,
        task_split_name=opts.task_split_name,
        num_trials=opts.num_trials,
        max_concurrency=opts.max_concurrency,
        seed=opts.seed,
        speech_complexity=opts.speech_complexity,
        extra=opts.tau2_args,
    )
    save_dir.parent.mkdir(parents=True, exist_ok=True)
    logger.info("tau2: %s", " ".join(command[3:]))
    completed = subprocess.run(
        command,
        env=child_env(settings, llm_api_key, opts.tau2_data_dir),
        cwd=save_dir.parent,
    )
    if completed.returncode != 0:
        logger.error("tau2 exited with %d", completed.returncode)
        return completed.returncode
    summary = {
        "mode": opts.mode,
        "domain": opts.domain,
        "tau2": TAU2_VERSION,
        "results_dir": str(save_dir),
        **summarize(save_dir),
        "settings": settings.manifest(),
    }
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    opts.out.write_text(json.dumps(summary, indent=2))
    print(f"PASS_RATE {summary['pass_rate']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
