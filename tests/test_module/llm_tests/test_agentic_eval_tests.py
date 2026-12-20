# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

"""Tests for v2 agentic eval parser, drivers, and bridge helpers."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace

import pytest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

from llm_module import DriverContext, ServerConnection
from llm_module.drivers.agentic import (
    HarborAgenticDriver,
    build_harbor_config,
    resolve_n_tasks,
    resolve_task_names,
)
from llm_module.agentic import harbor
from llm_module.agentic.harbor import run as run_harbor
from llm_module.parsers.agentic import (
    AgenticEvalParser,
    compute_accuracy_check,
    extract_harbor_metrics,
)
from test_module.llm_tests.agentic_eval_tests import (
    _filter_agentic_tasks_by_benchmark,
    _parse_agentic_benchmark,
    _select_agentic_tasks,
)
from workflows.workflow_types import EvalLimitMode, ReportCheckTypes, WorkflowVenvType


@dataclass
class FakeScore:
    published_score: float = 0.5
    published_score_ref: str = "https://example.com"
    gpu_reference_score: Optional[float] = 0.45
    tolerance: float = 0.05


@dataclass
class FakeHarborConfig:
    dataset: str = "terminal-bench/terminal-bench-2"
    agent: str = "terminus-2"
    model: Optional[str] = None
    n_concurrent_trials: int = 5
    n_attempts: int = 1
    n_tasks: Optional[int] = 89
    task_names: List[str] = field(default_factory=list)
    exclude_task_names: List[str] = field(default_factory=list)
    agent_kwargs: Dict[str, Any] = field(default_factory=dict)
    environment_type: str = "docker"
    override_cpus: Optional[int] = 16
    override_memory_mb: Optional[int] = 48 * 1024
    cpu_enforcement_policy: Optional[str] = "limit"
    memory_enforcement_policy: Optional[str] = None
    timeout_multiplier: Optional[float] = None
    agent_timeout_sec: Optional[float] = 3 * 60 * 60
    agent_setup_timeout_multiplier: Optional[float] = None
    quiet: bool = True
    yes: bool = True
    task_names_map: Dict[EvalLimitMode, List[str]] = field(default_factory=dict)
    agent_import_path: Optional[str] = None
    agent_env: Dict[str, str] = field(default_factory=dict)
    environment_env: Dict[str, str] = field(default_factory=dict)
    verifier_env: Dict[str, str] = field(default_factory=dict)
    environment_kwargs: Dict[str, Any] = field(default_factory=dict)
    harbor_timeout_sec: Optional[float] = None
    llm_timeout_sec: Optional[int] = 10 * 60
    per_task_overhead_sec: int = 20 * 60
    startup_grace_sec: int = 10 * 60
    stall_grace_sec: int = 5 * 60
    progress_log_interval_sec: int = 60
    enforce_agent_deadline: bool = False


def _runtime(limit_samples_mode: Optional[str] = None):
    return SimpleNamespace(limit_samples_mode=limit_samples_mode)


def _harbor_task(**overrides):
    task = SimpleNamespace(
        task_name="terminal_bench_2",
        workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
        score=FakeScore(),
        agentic_eval_config=FakeHarborConfig(),
        limit_samples_map={EvalLimitMode.SMOKE_TEST: 5},
    )
    for key, value in overrides.items():
        setattr(task, key, value)
    return task


def _swebench_task(**overrides):
    """SWE-bench is just another Harbor eval: the registry dataset plus the
    mini-swe-agent agent, with instance ids as ordinary Harbor task names."""
    task = _harbor_task(
        task_name="swe_bench_verified",
        agentic_eval_config=FakeHarborConfig(
            dataset="swebench-verified",
            agent="mini-swe-agent",
            n_tasks=None,
            override_cpus=None,
            override_memory_mb=None,
        ),
    )
    for key, value in overrides.items():
        setattr(task, key, value)
    return task


def _server():
    return ServerConnection(
        base_url="http://127.0.0.1",
        service_port=8000,
        model="Qwen/Qwen3.6-27B",
    )


def _driver_context():
    return DriverContext(output_dir=Path("/tmp/out"), device="N150")


HARBOR_RESULT_FIXTURE = {
    "stats": {
        "evals": {
            "terminal_bench_2": {
                "metrics": [{"mean": 0.62, "std": 0.05}],
                "n_trials": 89,
                "reward_stats": {
                    "reward": {
                        "1.0": ["task-a", "task-b", "task-c"],
                        "0.0": ["task-d"],
                    }
                },
                "pass_at_k": {"1": 0.62},
            }
        }
    },
}

# DeepSWE's verifier writes several rewards, so Harbor reports each key's mean
# under its own name instead of a single "mean".
HARBOR_MULTI_REWARD_FIXTURE = {
    "stats": {
        "evals": {
            "deepswe": {
                "metrics": [
                    {"f2p": 0.89, "p2p": 0.97, "partial": 0.94, "reward": 0.56}
                ],
                "n_trials": 25,
                "reward_stats": {
                    "reward": {"1": [f"t{i}" for i in range(14)], "0": ["x"] * 11},
                    "f2p": {"1.0": ["t0"], "0.5": ["x"]},
                },
                "pass_at_k": {},
            }
        }
    },
}

HARBOR_ZERO_TRIALS_FIXTURE = {
    "stats": {
        "evals": {
            "terminal_bench_2": {
                "metrics": [],
                "n_trials": 0,
                "n_errors": 5,
                "pass_at_k": {"1": 0.0},
            }
        },
    },
}


class TestAgenticParser:
    def test_parse_keeps_harbor_error_and_job_counts_in_targets(self):
        # Scored trials, errored trials and the job size travel with the
        # block, so a consumer can check the scored coverage.
        raw = dict(HARBOR_ZERO_TRIALS_FIXTURE, n_total_trials=5)
        block = AgenticEvalParser(task_name="terminal_bench_2").parse(
            raw, device="N150"
        )
        assert block.targets["n_trials"] == 0
        assert block.targets["n_errors"] == 5
        assert block.targets["n_total_trials"] == 5

    def test_parse_harbor_result_to_evals_block(self):
        parser = AgenticEvalParser(task_name="terminal_bench_2", score=FakeScore())
        block = parser.parse(HARBOR_RESULT_FIXTURE, device="N150")

        assert block.kind == "evals"
        assert block.task_type == "llm"
        assert block.title == "LLM Eval — terminal_bench_2"
        assert block.targets["task_name"] == "terminal_bench_2"
        assert block.targets["n_trials"] == 89
        assert block.targets["n_resolved"] == 3
        assert abs(block.data["score"] - 62.0) < 1e-9
        assert block.data["task_name"] == "terminal_bench_2"
        assert block.data["published_score"] == 0.5
        assert block.data["gpu_reference_score"] == 0.45
        assert abs(block.data["ratio_to_published"] - (62.0 / 0.5)) < 1e-9
        assert block.data["accuracy_check"] == ReportCheckTypes.PASS
        assert "success" not in block.data
        assert "accuracy" not in block.data

    def test_multi_reward_harbor_result_scores_from_reward(self):
        block = AgenticEvalParser(task_name="deepswe", score=FakeScore()).parse(
            HARBOR_MULTI_REWARD_FIXTURE, device="GPU"
        )

        assert abs(block.data["score"] - 56.0) < 1e-9
        assert abs(block.targets["pass_at_1"] - 0.56) < 1e-9
        assert block.targets["n_resolved"] == 14
        assert block.data["accuracy_check"] != ReportCheckTypes.NA

    def test_priority_defaults_to_must_on_parsed_and_failure_blocks(self):
        # Acceptance reads block.data["priority"] and treats a missing key as
        # "must"; stamping it explicitly keeps agentic blocks aligned with the
        # lm-eval emitter.
        parser = AgenticEvalParser(task_name="terminal_bench_2", score=FakeScore())
        assert (
            parser.parse(HARBOR_RESULT_FIXTURE, device="N150").data["priority"]
            == "must"
        )
        assert (
            parser.failure_block(return_code=1, device="N150").data["priority"]
            == "must"
        )

    def test_should_priority_travels_on_parsed_and_failure_blocks(self):
        # A catalog task with priority="should" is informational: the agentic
        # blocks must carry that, or a 0/5 terminal_bench_2 subset blocks a
        # COMPLETE entry exactly as if the task were "must".
        parser = AgenticEvalParser(
            task_name="terminal_bench_2", score=FakeScore(), priority="should"
        )
        assert (
            parser.parse(HARBOR_RESULT_FIXTURE, device="N150").data["priority"]
            == "should"
        )
        assert (
            parser.failure_block(return_code=1, device="N150").data["priority"]
            == "should"
        )

    @staticmethod
    def _write_harbor_job(job_dir: Path, trials: Dict[str, Any]) -> Path:
        # Harbor's summary scored 1 of the 2 trials it kept; it dropped the
        # third (mislabelled ApiRateLimitError) although its verifier passed.
        raw = {
            "n_total_trials": 4,
            "stats": {
                "evals": {
                    "cwe_bench": {
                        "metrics": [{"mean": 0.5}],
                        "n_trials": 2,
                        "reward_stats": {"reward": {"1": ["a"], "0": ["b"]}},
                    }
                }
            },
        }
        job_dir.mkdir(parents=True)
        (job_dir / "result.json").write_text(json.dumps(raw))
        for name, reward in trials.items():
            (job_dir / name).mkdir()
            result: Dict[str, Any] = {"trial_name": name}
            if reward is not None:
                result["verifier_result"] = {"rewards": {"reward": reward}}
            (job_dir / name / "result.json").write_text(json.dumps(result))
        return job_dir / "result.json"

    def test_score_all_trials_counts_every_trial(self, tmp_path):
        # a and c passed, b failed, d has no reward: 2/4 = 50%, where Harbor
        # reported 1/2 over the trials it kept.
        path = self._write_harbor_job(
            tmp_path / "job", {"a": 1, "b": 0, "c": 1.0, "d": None}
        )
        raw = json.loads(path.read_text())
        block = AgenticEvalParser(
            task_name="cwe_bench", result_path=path, score_all_trials=True
        ).parse(raw, device="GPU")

        assert block.data["score"] == 50.0
        assert block.targets["n_trials"] == 4
        assert block.targets["n_resolved"] == 2
        assert block.targets["n_unrewarded"] == 1
        assert block.targets["harbor_accuracy"] == 0.5
        assert block.targets["harbor_n_trials"] == 2

    def test_score_all_trials_counts_missing_trial_results_as_zero(self, tmp_path):
        # n_total_trials is 4 but only 2 trials wrote a result.
        path = self._write_harbor_job(tmp_path / "job", {"a": 1, "b": 1})
        block = AgenticEvalParser(
            task_name="cwe_bench", result_path=path, score_all_trials=True
        ).parse(json.loads(path.read_text()), device="GPU")

        assert block.data["score"] == 50.0
        assert block.targets["n_unrewarded"] == 2

    def test_harbor_summary_is_kept_without_score_all_trials(self, tmp_path):
        path = self._write_harbor_job(
            tmp_path / "job", {"a": 1, "b": 0, "c": 1, "d": None}
        )
        block = AgenticEvalParser(task_name="cwe_bench", result_path=path).parse(
            json.loads(path.read_text()), device="GPU"
        )

        assert block.data["score"] == 50.0
        assert block.targets["n_trials"] == 2
        assert "harbor_accuracy" not in block.targets

    def test_zero_trial_harbor_result_stays_na(self):
        # Shared by every EVALS_AGENTIC catalog task. A Harbor setup failure
        # (n_trials=0, no score metric) must keep the historical N/A row rather
        # than success=False/FAIL, so ENFORCED models are not newly blocked.
        block = AgenticEvalParser(
            task_name="terminal_bench_2", score=FakeScore()
        ).parse(HARBOR_ZERO_TRIALS_FIXTURE, device="N150")

        assert block.targets["n_trials"] == 0
        assert block.targets["pass_at_1"] == 0.0
        assert block.data["score"] is None
        assert block.data["accuracy_check"] == ReportCheckTypes.NA
        assert "success" not in block.data
        assert "error" not in block.data

    def test_mean_seconds_per_task_from_harbor_timing(self):
        raw = {
            **HARBOR_RESULT_FIXTURE,
            "started_at": "2026-06-30T07:00:00.000000",
            "finished_at": "2026-06-30T08:29:00.000000",
            "n_total_trials": 89,
        }
        block = AgenticEvalParser(
            task_name="terminal_bench_2", score=FakeScore()
        ).parse(raw, device="N150")

        # 89 minutes (5340s) across 89 trials -> 60s/task.
        assert abs(block.data["mean_seconds_per_task"] - 60.0) < 1e-6

    def test_mean_seconds_per_task_falls_back_to_n_trials(self):
        raw = {
            **HARBOR_RESULT_FIXTURE,
            "started_at": "2026-06-30T07:00:00",
            "finished_at": "2026-06-30T07:01:29",
        }
        metrics = extract_harbor_metrics(raw)

        # 89 seconds across the summary's 89 n_trials -> 1s/task.
        assert abs(metrics["mean_seconds_per_task"] - 1.0) < 1e-6

    def test_mean_seconds_per_task_absent_without_timing(self):
        block = AgenticEvalParser(
            task_name="terminal_bench_2", score=FakeScore()
        ).parse(HARBOR_RESULT_FIXTURE, device="N150")

        assert block.data["mean_seconds_per_task"] is None

    def test_failure_block_uses_failing_accuracy_check(self):
        parser = AgenticEvalParser(task_name="terminal_bench_2", score=FakeScore())
        block = parser.failure_block(return_code=7, device="N150")

        assert block.kind == "evals"
        assert block.title == "LLM Eval — terminal_bench_2"
        assert block.data["task_name"] == "terminal_bench_2"
        assert block.data["score"] is None
        assert block.data["accuracy_check"] == ReportCheckTypes.FAIL
        assert block.data["success"] is False
        assert block.data["subprocess_rc"] == 7

    def test_compute_accuracy_check_boundaries(self):
        score = FakeScore(gpu_reference_score=50.0, tolerance=0.05)

        assert (
            compute_accuracy_check({"accuracy": 0.49}, score) == ReportCheckTypes.PASS
        )
        assert (
            compute_accuracy_check({"accuracy": 0.40}, score) == ReportCheckTypes.FAIL
        )
        assert compute_accuracy_check({}, score) == ReportCheckTypes.NA
        assert compute_accuracy_check({"accuracy": 0.90}, None) == ReportCheckTypes.NA

    def test_compute_accuracy_check_preserves_percent_accuracy(self):
        score = FakeScore(gpu_reference_score=50.0, tolerance=0.05)

        assert (
            compute_accuracy_check({"accuracy": 49.0}, score) == ReportCheckTypes.PASS
        )


class TestAgenticModeReference:
    """Under --ci-mode, agentic scoring compares against the task's CI-subset
    reference (mode_reference_scores) using the sample-count-aware check
    (n_trials = subset size) instead of the full gpu_reference_score."""

    def _score(self):
        from reference_config.evals.eval_config import EvalTaskScore, ModeReferenceScore

        return EvalTaskScore(
            published_score=None,
            published_score_ref="x",
            score_func=lambda *a, **k: 0.0,
            gpu_reference_score=64.80,
            gpu_reference_score_ref="full (500)",
            tolerance=0.05,
            mode_reference_scores={
                EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(
                    40.0, ref="ci-nightly 5 instances", tolerance=0.10
                )
            },
        )

    def test_subset_20pct_fails_full_but_passes_ci_sample_aware(self):
        # 5-instance subset: 1/5 (20%). threshold = floor(5*0.40*0.9) = 1.
        score = self._score()
        metrics = {"accuracy": 0.20, "n_trials": 5}
        assert compute_accuracy_check(metrics, score, None) == ReportCheckTypes.FAIL
        assert (
            compute_accuracy_check(metrics, score, EvalLimitMode.CI_NIGHTLY)
            == ReportCheckTypes.PASS
        )

    def test_subset_zero_fails_ci(self):
        score = self._score()
        metrics = {"accuracy": 0.0, "n_trials": 5}
        assert (
            compute_accuracy_check(metrics, score, EvalLimitMode.CI_NIGHTLY)
            == ReportCheckTypes.FAIL
        )

    def test_parser_block_labels_subset_reference(self):
        parser = AgenticEvalParser(
            task_name="swe_bench_verified",
            score=self._score(),
            limit_mode=EvalLimitMode.CI_NIGHTLY,
        )
        block = parser.parse(HARBOR_RESULT_FIXTURE, device="N150")

        assert block.targets["gpu_reference_score"] == 40.0
        assert "[CI_NIGHTLY subset]" in block.targets["gpu_reference_score_ref"]


class TestMuseGlimmerAgenticFloor:
    """Muse-Glimmer-30B's 5-task agentic CI subsets gate on at least 1 solved."""

    @pytest.mark.parametrize("task_name", ["terminal_bench_2_1", "swe_bench_verified"])
    def test_one_solved_passes_zero_fails(self, task_name):
        from reference_config.evals.eval_config import _eval_config_map

        tasks = {
            t.task_name: t
            for t in _eval_config_map["meta-models/Muse-Glimmer-30B"].tasks
        }
        task = tasks[task_name]
        subset = task.agentic_eval_config.task_names_map[EvalLimitMode.CI_NIGHTLY]
        assert len(subset) == 5

        def check(solved):
            metrics = {"accuracy": solved / 5, "n_trials": 5}
            return compute_accuracy_check(metrics, task.score, EvalLimitMode.CI_NIGHTLY)

        assert check(0) == ReportCheckTypes.FAIL
        assert check(1) == ReportCheckTypes.PASS

        # Incomplete scoring: an errored trial is not in n_trials, so 4 scored
        # failures + 1 error grade on n = 4, where floor(4 * 20%) = 0.
        def check_scored(solved, scored):
            metrics = {
                "accuracy": solved / scored,
                "n_trials": scored,
                "n_errors": 5 - scored,
            }
            return compute_accuracy_check(metrics, task.score, EvalLimitMode.CI_NIGHTLY)

        assert check_scored(0, 4) == ReportCheckTypes.FAIL
        assert check_scored(0, 1) == ReportCheckTypes.FAIL
        assert check_scored(1, 4) == ReportCheckTypes.PASS
        assert check_scored(1, 1) == ReportCheckTypes.PASS
        # Without a limit mode there is no reference to grade against.
        assert (
            compute_accuracy_check({"accuracy": 0.0, "n_trials": 5}, task.score, None)
            == ReportCheckTypes.NA
        )


class TestStandardEvalModeReference:
    """Standard lm-eval scoring (_score_one) honors the CI-subset reference."""

    def _gpqa_score(self):
        from reference_config.evals.eval_config import EvalTaskScore, ModeReferenceScore
        from reference_config.evals.eval_utils import score_task_single_key

        return EvalTaskScore(
            published_score=84.3,
            published_score_ref="x",
            score_func=score_task_single_key,
            gpu_reference_score=83.33,
            gpu_reference_score_ref="full (198)",
            tolerance=0.05,
            score_func_kwargs={"result_keys": ["exact_match,none"], "unit": "percent"},
            mode_reference_scores={
                EvalLimitMode.CI_NIGHTLY: ModeReferenceScore(72.5, tolerance=0.10)
            },
        )

    def test_subset_score_fails_full_but_passes_ci_subset(self):
        from reference_config.evals.eval_config import resolve_eval_reference
        from test_module.llm_tests.llm_eval_tests import _score_one

        score = self._gpqa_score()
        task = SimpleNamespace(score=score, task_name="r1_gpqa_diamond")
        # 28/40 correct = 70%; full ref 83.33 FAIL, subset ref 72.5 PASS.
        results = {"r1_gpqa_diamond": {"exact_match,none": 0.70}}

        ref_full = resolve_eval_reference(score, None)
        _, _, _, ac_full = _score_one(
            task, results, "r1_gpqa_diamond", ref_full, n_total=40
        )
        assert ac_full == ReportCheckTypes.FAIL

        ref_ci = resolve_eval_reference(score, EvalLimitMode.CI_NIGHTLY)
        s, _, _, ac_ci = _score_one(
            task, results, "r1_gpqa_diamond", ref_ci, n_total=40
        )
        assert abs(s - 70.0) < 1e-6
        assert ac_ci == ReportCheckTypes.PASS

    def test_load_eval_results_reads_effective_count(self, tmp_path):
        import json as _json
        from test_module.llm_tests.llm_eval_tests import load_eval_results

        f = tmp_path / "results_x.json"
        f.write_text(
            _json.dumps(
                {
                    "results": {"r1_gpqa_diamond": {"exact_match,none": 0.7}},
                    "configs": {"r1_gpqa_diamond": {"dataset_path": "gpqa"}},
                    "n-samples": {
                        "r1_gpqa_diamond": {"original": 198, "effective": 40}
                    },
                }
            )
        )
        _, counts = load_eval_results([str(f)])
        assert counts == {"r1_gpqa_diamond": 40}


class TestAgenticDriverConfigMapping:
    def test_harbor_config_uses_limit_mode_task_names_and_n_tasks(self):
        task = _harbor_task()
        task.agentic_eval_config.task_names_map = {
            EvalLimitMode.CI_NIGHTLY: ["terminal-bench/caffe-cifar-10"]
        }

        cfg = build_harbor_config(
            task,
            _server(),
            _driver_context(),
            runtime_config=_runtime("ci-nightly"),
            n_tasks=resolve_n_tasks(task, _runtime("smoke-test")),
        )

        assert cfg.n_tasks == 5
        assert cfg.task_names == ["terminal-bench/caffe-cifar-10"]
        assert cfg.jobs_dir == Path("/tmp/out/eval_Qwen__Qwen3.6-27B/agentic")
        assert cfg.model_name == "openai/Qwen/Qwen3.6-27B"

    def test_harbor_config_preserves_prefixed_server_model_id(self):
        server = ServerConnection(
            base_url="http://127.0.0.1",
            service_port=8000,
            model="openai/gpt-oss-120b",
        )

        cfg = build_harbor_config(_harbor_task(), server, _driver_context())

        assert cfg.model_name == "openai/openai/gpt-oss-120b"

    def test_harbor_config_forwards_harbor_adapter_fields(self):
        task = _harbor_task()
        task.agentic_eval_config.agent_import_path = (
            "adapters.tau3-bench.tau3_llm_agent:Tau3LLMAgent"
        )
        task.agentic_eval_config.environment_env = {"TAU2_USER_MODEL": "openai/Qwen"}
        task.agentic_eval_config.verifier_env = {
            "TAU2_NL_ASSERTIONS_MODEL": "openai/Qwen"
        }

        cfg = build_harbor_config(
            task,
            _server(),
            _driver_context(),
        )

        assert (
            cfg.agent_import_path == "adapters.tau3-bench.tau3_llm_agent:Tau3LLMAgent"
        )
        assert cfg.environment_env == {"TAU2_USER_MODEL": "openai/Qwen"}
        assert cfg.verifier_env == {"TAU2_NL_ASSERTIONS_MODEL": "openai/Qwen"}

    def test_harbor_config_forwards_resource_enforcement_policies(self):
        task = _harbor_task()
        task.agentic_eval_config.memory_enforcement_policy = "guarantee"

        cfg = build_harbor_config(task, _server(), _driver_context())

        assert cfg.cpu_enforcement_policy == "limit"
        assert cfg.memory_enforcement_policy == "guarantee"

    def test_swebench_config_uses_limit_mode_task_names_and_n_tasks(self):
        # SWE-bench instance ids are plain Harbor task names in the
        # swebench-verified registry dataset, so the CI subset rides the same
        # task_names_map every other agentic eval uses.
        task = _swebench_task()
        task.agentic_eval_config.task_names_map = {
            EvalLimitMode.CI_NIGHTLY: ["django__django-11299"]
        }

        cfg = build_harbor_config(
            task,
            _server(),
            _driver_context(),
            runtime_config=_runtime("ci-nightly"),
            n_tasks=resolve_n_tasks(task, _runtime("smoke-test")),
        )

        assert cfg.n_tasks == 5
        assert cfg.dataset == "swebench-verified"
        assert cfg.agent == "mini-swe-agent"
        assert cfg.task_names == ["django__django-11299"]
        assert cfg.jobs_dir == Path("/tmp/out/eval_Qwen__Qwen3.6-27B/agentic")
        assert cfg.model_name == "openai/Qwen/Qwen3.6-27B"

    def test_harbor_config_forwards_agent_env(self):
        task = _harbor_task()
        task.agentic_eval_config.agent_env = {"OPENAI_BASE_URL": "http://alt/v1"}

        cfg = build_harbor_config(task, _server(), _driver_context())

        assert cfg.agent_env == {"OPENAI_BASE_URL": "http://alt/v1"}

    def test_harbor_config_caps_concurrency_from_env(self):
        task = _harbor_task()
        task.agentic_eval_config.n_concurrent_trials = 62

        with patch.dict(os.environ, {"AGENTIC_MAX_CONCURRENT_TRIALS": "28"}):
            assert (
                build_harbor_config(
                    task, _server(), _driver_context()
                ).n_concurrent_trials
                == 28
            )
        with patch.dict(os.environ, {"AGENTIC_MAX_CONCURRENT_TRIALS": "100"}):
            assert (
                build_harbor_config(
                    task, _server(), _driver_context()
                ).n_concurrent_trials
                == 62
            )

    def test_invalid_max_concurrent_trials_cap_names_the_env_var(self):
        task = _harbor_task()
        for cap in ("0", "-3", "abc"):
            with patch.dict(os.environ, {"AGENTIC_MAX_CONCURRENT_TRIALS": cap}):
                with pytest.raises(ValueError, match="AGENTIC_MAX_CONCURRENT_TRIALS"):
                    build_harbor_config(task, _server(), _driver_context())

    def test_harbor_config_injects_runtime_openai_environment(self):
        task = _harbor_task()
        task.agentic_eval_config.environment_env = {"TAU2_USER_MODEL": "openai/Qwen"}

        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "runtime-key",
                "OPENAI_BASE_URL": "http://runtime.example/v1",
            },
            clear=False,
        ):
            cfg = build_harbor_config(task, _server(), _driver_context())

        assert cfg.environment_env == {
            "TAU2_USER_MODEL": "openai/Qwen",
            "OPENAI_API_KEY": "runtime-key",
            "OPENAI_BASE_URL": "http://runtime.example/v1",
        }

    def test_explicit_openai_environment_overrides_runtime_values(self):
        task = _harbor_task()
        task.agentic_eval_config.environment_env = {
            "TAU2_USER_MODEL": "openai/Qwen",
            "OPENAI_API_KEY": "explicit-key",
            "OPENAI_BASE_URL": "http://explicit.example/v1",
        }

        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "runtime-key",
                "OPENAI_BASE_URL": "http://runtime.example/v1",
            },
            clear=False,
        ):
            cfg = build_harbor_config(task, _server(), _driver_context())

        assert cfg.environment_env == {
            "TAU2_USER_MODEL": "openai/Qwen",
            "OPENAI_API_KEY": "explicit-key",
            "OPENAI_BASE_URL": "http://explicit.example/v1",
        }

    def test_runtime_credentials_are_not_exposed_to_regular_task_environments(self):
        task = _harbor_task()

        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "runtime-key",
                "OPENAI_BASE_URL": "http://runtime.example/v1",
            },
            clear=False,
        ):
            cfg = build_harbor_config(task, _server(), _driver_context())

        assert cfg.environment_env == {}

    def test_non_kubernetes_environment_drops_kubernetes_kwargs(self):
        task = _harbor_task()
        task.agentic_eval_config.environment_type = "docker"
        task.agentic_eval_config.environment_kwargs = {
            "namespace": "must-not-reach-docker"
        }

        cfg = build_harbor_config(task, _server(), _driver_context())

        assert cfg.environment_kwargs == {}


class TestHarborHarness:
    def test_nonzero_return_code_does_not_require_result_file(self, tmp_path):
        task = _harbor_task()
        cfg = build_harbor_config(
            task,
            _server(),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )

        with patch("llm_module.agentic.harbor.run_with_progress") as run_cmd:
            run_cmd.return_value = 17

            assert run_harbor(cfg) == 17

    def test_harbor_config_includes_adapter_and_env_overrides(self, tmp_path):
        task = _harbor_task()
        task.agentic_eval_config.agent_timeout_sec = None
        task.agentic_eval_config.agent_import_path = (
            "adapters.tau3-bench.tau3_llm_agent:Tau3LLMAgent"
        )
        task.agentic_eval_config.environment_env = {
            "TAU2_USER_MODEL": "openai/Qwen/Qwen3.6-27B"
        }
        task.agentic_eval_config.verifier_env = {
            "TAU2_NL_ASSERTIONS_MODEL": "openai/Qwen/Qwen3.6-27B"
        }
        cfg = build_harbor_config(
            task,
            _server(),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )

        with patch("llm_module.agentic.harbor.run_with_progress") as run_cmd:
            run_cmd.return_value = 17

            assert run_harbor(cfg) == 17

        config_path = cfg.jobs_dir / f"{cfg.task_name}_harbor_config.json"
        harbor_config = json.loads(config_path.read_text())
        assert harbor_config["agents"][0]["import_path"] == (
            "adapters.tau3-bench.tau3_llm_agent:Tau3LLMAgent"
        )
        assert "name" not in harbor_config["agents"][0]
        assert harbor_config["environment"]["env"] == {
            "TAU2_USER_MODEL": "openai/Qwen/Qwen3.6-27B"
        }
        assert harbor_config["verifier"]["env"] == {
            "TAU2_NL_ASSERTIONS_MODEL": "openai/Qwen/Qwen3.6-27B"
        }
        run_cmd.assert_called_once()

    def test_environment_kwargs_force_the_config_file_path(self, tmp_path):
        """Cluster knobs have no CLI equivalent, so they must select --config.

        With every other config-file trigger cleared, kwargs alone have to flip
        run() off the flag-based command line -- otherwise the namespace and
        node selector are silently dropped and trials land in the wrong place
        (or on the wrong cluster).
        """
        task = _harbor_task()
        task.agentic_eval_config.agent_timeout_sec = None
        task.agentic_eval_config.environment_type = "kubernetes"
        task.agentic_eval_config.environment_kwargs = {
            "namespace": "harbor-kube-env",
            "image_mode": "prebuilt",
            "node_selector": {"tt-pool": "shield"},
        }
        cfg = build_harbor_config(
            task,
            _server(),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )

        # Nonzero so run() returns before _annotate_result_file, which would
        # otherwise demand a result.json no mocked harbor ever wrote.
        with patch("llm_module.agentic.harbor.run_with_progress") as run_cmd:
            run_cmd.return_value = 17

            assert run_harbor(cfg) == 17

        cmd = run_cmd.call_args.args[0]
        assert "--config" in cmd

        config_path = cfg.jobs_dir / f"{cfg.task_name}_harbor_config.json"
        harbor_config = json.loads(config_path.read_text())
        assert harbor_config["environment"]["type"] == "kubernetes"
        assert harbor_config["environment"]["kwargs"] == {
            "namespace": "harbor-kube-env",
            "image_mode": "prebuilt",
            "node_selector": {"tt-pool": "shield"},
        }

    def test_local_dataset_replaces_the_registry_name(self, tmp_path):
        task = _harbor_task()
        task.agentic_eval_config.agent_timeout_sec = None
        task.agentic_eval_config.dataset = "sierra-research/tau3-bench"
        task.agentic_eval_config.task_names = [
            "sierra-research/tau3-bench__tau3-banking_knowledge-*"
        ]
        task.agentic_eval_config.exclude_task_names = [
            "sierra-research/tau3-bench__tau3-banking_knowledge-task-002"
        ]
        cfg = replace(
            build_harbor_config(
                task,
                _server(),
                DriverContext(output_dir=tmp_path, device="N150"),
                n_tasks=97,
            ),
            dataset_path=tmp_path / "tasks" / "tau3-bench",
        )

        with patch("llm_module.agentic.harbor.run_with_progress") as run_cmd:
            run_cmd.return_value = 17

            assert run_harbor(cfg) == 17

        assert "--config" in run_cmd.call_args.args[0]
        config_path = cfg.jobs_dir / f"{cfg.task_name}_harbor_config.json"
        assert json.loads(config_path.read_text())["datasets"] == [
            {
                "path": str(tmp_path / "tasks" / "tau3-bench"),
                "n_tasks": 97,
                "task_names": ["tau3-banking_knowledge-*"],
                "exclude_task_names": ["tau3-banking_knowledge-task-002"],
            }
        ]

    def test_local_dataset_drops_the_registry_ref(self, tmp_path, caplog):
        """A generated copy has no registry version to pin."""
        task = _harbor_task()
        task.agentic_eval_config.agent_timeout_sec = None
        task.agentic_eval_config.dataset = "sierra-research/tau3-bench"
        cfg = replace(
            build_harbor_config(
                task, _server(), DriverContext(output_dir=tmp_path, device="N150")
            ),
            dataset_ref="1.0",
            dataset_path=tmp_path / "tasks" / "tau3-bench",
        )

        with patch("llm_module.agentic.harbor.run_with_progress") as run_cmd:
            run_cmd.return_value = 17
            with caplog.at_level("WARNING", logger="llm_module.agentic.harbor"):
                run_harbor(cfg)

        config_path = cfg.jobs_dir / f"{cfg.task_name}_harbor_config.json"
        (dataset,) = json.loads(config_path.read_text())["datasets"]
        assert dataset["path"] == str(tmp_path / "tasks" / "tau3-bench")
        assert "ref" not in dataset and "name" not in dataset
        assert "Ignoring dataset_ref '1.0'" in caplog.text
        assert str(tmp_path / "tasks" / "tau3-bench") in caplog.text

    @pytest.mark.parametrize("local", [False, True])
    def test_driver_runs_a_generated_dataset_from_its_local_path(self, tmp_path, local):
        task = _harbor_task()
        task.agentic_eval_config.dataset = "sierra-research/tau3-bench"
        driver = HarborAgenticDriver(task)
        driver.venv_python = tmp_path / "venv" / "bin" / "python"
        local_path = tmp_path / "tasks" / "tau3-bench" if local else None

        prepare_patch = patch(
            "llm_module.drivers.agentic.prepare_local_dataset", return_value=local_path
        )
        run_patch = patch("llm_module.drivers.agentic.run_harbor", return_value=1)
        with prepare_patch as prepare, run_patch as run:
            result = driver.run(
                None, _server(), DriverContext(output_dir=tmp_path, device="N150")
            )

        assert result.return_code == 1
        prepare.assert_called_once_with(
            "sierra-research/tau3-bench", tmp_path / "venv" / "bin" / "python"
        )
        (run_config,) = run.call_args.args
        assert run_config.dataset == "sierra-research/tau3-bench"
        assert run_config.dataset_path == local_path

    def test_harbor_timeout_is_passed_to_the_watchdog(self, tmp_path):
        # ``harbor_timeout_sec`` is forwarded to the progress watchdog as the
        # optional flat ``hard_timeout_s`` backstop.
        task = _harbor_task()
        task.agentic_eval_config.harbor_timeout_sec = 7200.0
        cfg = build_harbor_config(
            task,
            _server(),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )

        with patch("llm_module.agentic.harbor.run_with_progress") as run_cmd:
            run_cmd.return_value = 17

            assert run_harbor(cfg) == 17

        assert run_cmd.call_args.kwargs["hard_timeout_s"] == 7200.0

    def test_watchdog_budget_includes_non_agent_trial_overhead(self, tmp_path):
        task = _harbor_task()
        task.agentic_eval_config.agent_timeout_sec = 3600
        task.agentic_eval_config.per_task_overhead_sec = 1200
        cfg = build_harbor_config(
            task,
            _server(),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )

        with patch("llm_module.agentic.harbor.run_with_progress") as run_cmd:
            run_cmd.return_value = 17

            assert run_harbor(cfg) == 17

        assert run_cmd.call_args.kwargs["per_task_budget_s"] == 4800

    def test_watchdog_timeout_without_result_file_returns_124(self, tmp_path):
        # The watchdog killed harbor (124) before it wrote any result.json, so
        # there is nothing to annotate and the timeout code propagates. A stuck
        # harbor otherwise hangs to the outer job cap (70h in CI).
        task = _harbor_task()
        cfg = build_harbor_config(
            task,
            _server(),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )

        with patch("llm_module.agentic.harbor.run_with_progress", return_value=124):
            assert run_harbor(cfg) == 124

    def test_watchdog_timeout_annotates_partial_results(self, tmp_path):
        # Keep partial output for diagnostics, but preserve the timeout status.
        # Harbor computes accuracy over completed trials only, so treating this
        # file as success can inflate one completion out of five to 100%.
        task = _harbor_task()
        cfg = build_harbor_config(
            task,
            _server(),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )
        result_path = cfg.jobs_dir / cfg.task_name / "result.json"
        result_path.parent.mkdir(parents=True)
        result_path.write_text('{"n_total_trials": 5}', encoding="utf-8")

        with patch("llm_module.agentic.harbor.run_with_progress", return_value=124):
            assert run_harbor(cfg) == 124

        annotated = json.loads(result_path.read_text(encoding="utf-8"))
        assert annotated["_result_format"] == "harbor"

    def test_watchdog_timeout_preserves_124_for_malformed_partial_result(
        self, tmp_path
    ):
        task = _harbor_task()
        cfg = build_harbor_config(
            task,
            _server(),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )
        result_path = cfg.jobs_dir / cfg.task_name / "result.json"
        result_path.parent.mkdir(parents=True)
        result_path.write_text('{"n_total_trials":', encoding="utf-8")

        with patch("llm_module.agentic.harbor.run_with_progress", return_value=124):
            assert run_harbor(cfg) == 124


@patch.object(harbor, "_docker_host_address", return_value="172.17.0.1")
class TestTau3UserLlmArgsOverlay:
    """tencent/Hy4's tau3 eval hands the user simulator its own LLM args
    through a compose overlay; no other eval changes."""

    @staticmethod
    def _harbor_config(model: str, task_name: str, tmp_path) -> Dict[str, Any]:
        from reference_config.evals.eval_config import ALL_EVAL_CONFIGS

        (task,) = [t for t in ALL_EVAL_CONFIGS[model].tasks if t.task_name == task_name]
        cfg = build_harbor_config(
            task,
            _server(),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )
        return json.loads(harbor._write_harbor_config(cfg).read_text())

    def test_hy4_tau3_carries_the_overlay_and_the_args(self, _host, tmp_path):
        from reference_config.evals.eval_config import TAU3_USER_LLM_ARGS_COMPOSE

        environment = self._harbor_config(
            "tencent/Hy4", "tau3_bench_banking", tmp_path
        )["environment"]
        repo_root = Path(__file__).resolve().parents[3]
        overlay = repo_root / TAU3_USER_LLM_ARGS_COMPOSE
        assert environment["extra_docker_compose"] == [str(overlay)]
        assert overlay.is_file()
        args = json.loads(environment["env"]["TAU2_USER_LLM_ARGS_JSON"])
        assert args == {
            "extra_body": {"chat_template_kwargs": {"reasoning_effort": "no_think"}},
            "max_tokens": 8192,
        }
        # vLLM lets a top-level reasoning_effort override chat_template_kwargs.
        assert "reasoning_effort" not in args

    def test_the_overlay_adds_only_the_args_to_the_simulator(self, _host):
        import yaml

        from reference_config.evals.eval_config import TAU3_USER_LLM_ARGS_COMPOSE

        repo_root = Path(__file__).resolve().parents[3]
        overlay = yaml.safe_load((repo_root / TAU3_USER_LLM_ARGS_COMPOSE).read_text())
        assert overlay == {
            "services": {
                "tau3-runtime": {
                    "environment": [
                        "TAU2_USER_LLM_ARGS_JSON=${TAU2_USER_LLM_ARGS_JSON:-}"
                    ]
                }
            }
        }

    def test_hy4_preview_tau3_is_unchanged(self, _host, tmp_path):
        environment = self._harbor_config(
            "tencent/Hy4-preview", "tau3_bench_banking", tmp_path
        )["environment"]
        assert "extra_docker_compose" not in environment
        assert "TAU2_USER_LLM_ARGS_JSON" not in environment.get("env", {})

    def test_no_other_eval_sets_the_overlay_or_the_args(self, _host):
        from reference_config.evals.eval_config import ALL_EVAL_CONFIGS

        found = [
            (model, task.task_name)
            for model, config in ALL_EVAL_CONFIGS.items()
            for task in config.tasks
            if task.agentic_eval_config is not None
            and (
                getattr(task.agentic_eval_config, "extra_docker_compose", None)
                or "TAU2_USER_LLM_ARGS_JSON"
                in getattr(task.agentic_eval_config, "environment_env", {})
            )
        ]
        assert found == [("tencent/Hy4", "tau3_bench_banking")]


class TestMiniSweAgentParity:
    """The mini-swe-agent backend gets the standalone SWE-bench harness's model
    defaults injected so a run through Harbor matches the old harness."""

    def _agent_model_cfg(self, task, tmp_path):
        cfg = build_harbor_config(
            task,
            _server(),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )
        kwargs = harbor._get_agent_kwargs(cfg)
        return kwargs["config"]["model"]

    def test_defaults_injected_for_mini_swe_agent(self, tmp_path):
        task = _swebench_task(
            agentic_eval_config=FakeHarborConfig(
                dataset="swebench-verified",
                agent="mini-swe-agent",
                agent_kwargs={
                    "version": "2.2.8",
                    "config": {"model": {"model_kwargs": {"temperature": 1.0}}},
                },
            )
        )
        model = self._agent_model_cfg(task, tmp_path)
        assert model["cost_tracking"] == "ignore_errors"
        assert model["model_kwargs"]["drop_params"] is True
        assert model["model_kwargs"]["timeout"] == 10 * 60
        # Per-eval sampling values are preserved alongside the injected defaults.
        assert model["model_kwargs"]["temperature"] == 1.0

    def test_llm_timeout_none_opts_out_of_read_timeout(self, tmp_path):
        task = _swebench_task(
            agentic_eval_config=FakeHarborConfig(
                dataset="swebench-verified",
                agent="mini-swe-agent",
                llm_timeout_sec=None,
                agent_kwargs={"config": {"model": {"model_kwargs": {}}}},
            )
        )
        model = self._agent_model_cfg(task, tmp_path)
        assert "timeout" not in model["model_kwargs"]
        assert model["model_kwargs"]["drop_params"] is True

    def test_explicit_values_win_over_injected_defaults(self, tmp_path):
        task = _swebench_task(
            agentic_eval_config=FakeHarborConfig(
                dataset="swebench-verified",
                agent="mini-swe-agent",
                llm_timeout_sec=600,
                agent_kwargs={
                    "config": {
                        "model": {
                            "cost_tracking": "raise",
                            "model_kwargs": {"drop_params": False, "timeout": 42},
                        }
                    }
                },
            )
        )
        model = self._agent_model_cfg(task, tmp_path)
        assert model["cost_tracking"] == "raise"
        assert model["model_kwargs"]["drop_params"] is False
        assert model["model_kwargs"]["timeout"] == 42

    def test_injection_does_not_mutate_shared_eval_config(self, tmp_path):
        task = _swebench_task(
            agentic_eval_config=FakeHarborConfig(
                dataset="swebench-verified",
                agent="mini-swe-agent",
                agent_kwargs={"config": {"model": {"model_kwargs": {}}}},
            )
        )
        self._agent_model_cfg(task, tmp_path)
        # The original config object is untouched by the deep-copied injection.
        original = task.agentic_eval_config.agent_kwargs["config"]["model"]
        assert "cost_tracking" not in original
        assert "drop_params" not in original["model_kwargs"]

    def test_non_mini_agent_is_untouched(self, tmp_path):
        # terminus-2 carries its own config shape; mini defaults must not leak in.
        task = _harbor_task()  # agent="terminus-2"
        cfg = build_harbor_config(
            task,
            _server(),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )
        kwargs = harbor._get_agent_kwargs(cfg)
        assert "config" not in kwargs

    @patch.object(harbor, "_docker_host_address", return_value="172.17.0.1")
    def test_mini_swe_docker_reaches_the_host_address(self, _host_address, tmp_path):
        cfg = build_harbor_config(
            _swebench_task(),
            _server(),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )

        with patch.object(harbor, "run_with_progress", return_value=17) as run_cmd:
            assert harbor.run(cfg) == 17

        assert run_cmd.call_args.kwargs["env"]["OPENAI_API_BASE"] == (
            "http://127.0.0.1:8000/v1"
        )
        config_path = cfg.jobs_dir / f"{cfg.task_name}_harbor_config.json"
        harbor_config = json.loads(config_path.read_text())
        assert harbor_config["agents"][0]["env"] == {
            "OPENAI_BASE_URL": "http://172.17.0.1:8000/v1",
            "OPENAI_API_BASE": "http://172.17.0.1:8000/v1",
        }
        # No extra_hosts overlay: Docker rejects one on a service that shares the
        # egress-control sidecar's network namespace.
        assert "extra_docker_compose" not in harbor_config["environment"]

    @patch.object(harbor, "_docker_host_address", return_value="172.17.0.1")
    def test_opencode_runs_in_the_container_under_its_own_provider(
        self, _host_address, tmp_path
    ):
        """opencode runs inside the task container, so it gets the host address;
        model_provider names its provider (opencode sends "openai" to the
        Responses API)."""
        task = _swebench_task()
        object.__setattr__(task.agentic_eval_config, "agent", "opencode")
        object.__setattr__(task.agentic_eval_config, "model_provider", "vllm")
        object.__setattr__(task.agentic_eval_config, "allow_agent_endpoint", True)
        cfg = build_harbor_config(
            task,
            _server(),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )
        assert cfg.model_name.startswith("vllm/")

        with patch.object(harbor, "run_with_progress", return_value=17):
            harbor.run(cfg)

        config_path = cfg.jobs_dir / f"{cfg.task_name}_harbor_config.json"
        agent = json.loads(config_path.read_text())["agents"][0]
        assert agent["env"]["OPENAI_BASE_URL"] == "http://172.17.0.1:8000/v1"
        assert agent["extra_allowed_hosts"] == ["172.17.0.1"]

    @patch.object(harbor, "_docker_host_address", return_value="172.17.0.1")
    def test_allow_agent_endpoint_allowlists_the_task_side_host(
        self, _host_address, tmp_path
    ):
        """A no-network task (DeepSWE) must still let the agent reach the
        server, at the host the container actually dials."""
        task = _swebench_task()
        object.__setattr__(task.agentic_eval_config, "allow_agent_endpoint", True)
        cfg = build_harbor_config(
            task,
            _server(),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )
        assert cfg.allow_agent_endpoint

        with patch.object(harbor, "run_with_progress", return_value=17):
            harbor.run(cfg)

        config_path = cfg.jobs_dir / f"{cfg.task_name}_harbor_config.json"
        agent = json.loads(config_path.read_text())["agents"][0]
        assert agent["extra_allowed_hosts"] == ["172.17.0.1"]

    @patch.object(harbor, "_docker_host_address", return_value="172.17.0.1")
    def test_tau3_agent_and_its_containers_reach_the_host_address(
        self, _host_address, tmp_path
    ):
        """tau3's LLM agent, user simulator and NL-assertion verifier all call
        the model from task containers."""
        task = _harbor_task(
            task_name="tau3_bench_banking",
            agentic_eval_config=FakeHarborConfig(
                dataset="sierra-research/tau3-bench",
                agent="tau3_llm_agent",
                agent_import_path="adapters.tau3-bench.tau3_llm_agent:Tau3LLMAgent",
                environment_env={
                    "TAU2_USER_MODEL": "openai/m",
                    "OPENAI_BASE_URL": "http://127.0.0.1:8000/v1",
                },
                verifier_env={
                    "TAU2_NL_ASSERTIONS_MODEL": "openai/m",
                    "OPENAI_API_BASE": "http://localhost:8000/v1",
                },
            ),
        )
        cfg = build_harbor_config(
            task,
            _server(),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )

        with patch.object(harbor, "run_with_progress", return_value=17):
            harbor.run(cfg)

        config_path = cfg.jobs_dir / f"{cfg.task_name}_harbor_config.json"
        harbor_config = json.loads(config_path.read_text())
        assert harbor_config["agents"][0]["env"]["OPENAI_BASE_URL"] == (
            "http://172.17.0.1:8000/v1"
        )
        assert harbor_config["environment"]["env"] == {
            "TAU2_USER_MODEL": "openai/m",
            "OPENAI_BASE_URL": "http://172.17.0.1:8000/v1",
        }
        assert harbor_config["verifier"]["env"] == {
            "TAU2_NL_ASSERTIONS_MODEL": "openai/m",
            "OPENAI_API_BASE": "http://172.17.0.1:8000/v1",
        }

    def test_remote_endpoint_is_not_rewritten(self, tmp_path):
        cfg = build_harbor_config(
            _swebench_task(),
            ServerConnection(
                base_url="http://172.17.0.1", service_port=8004, model="m"
            ),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )
        with patch.object(harbor, "_docker_host_address") as host_address:
            assert harbor._get_agent_env(cfg)["OPENAI_BASE_URL"] == (
                "http://172.17.0.1:8004/v1"
            )
        host_address.assert_not_called()

    @pytest.mark.parametrize(
        "override, docker_os, gateways, expected",
        [
            ("10.0.0.5", "", "", "10.0.0.5"),
            ("", "Docker Desktop", "", "host.docker.internal"),
            ("", "Ubuntu 22.04.5 LTS", "172.17.0.1 ", "172.17.0.1"),
            ("", "Ubuntu 22.04.5 LTS", "", "172.17.0.1"),
        ],
    )
    def test_docker_host_address(
        self, monkeypatch, override, docker_os, gateways, expected
    ):
        monkeypatch.setenv("AGENTIC_DOCKER_HOST_ADDRESS", override)
        harbor._docker_host_address.cache_clear()

        def fake_run(cmd, **kwargs):
            out = docker_os if cmd[1] == "info" else gateways
            return SimpleNamespace(returncode=0, stdout=out, stderr="")

        with patch.object(harbor.subprocess, "run", side_effect=fake_run):
            assert harbor._docker_host_address() == expected
        harbor._docker_host_address.cache_clear()

    def test_docker_host_address_without_docker(self, monkeypatch):
        monkeypatch.delenv("AGENTIC_DOCKER_HOST_ADDRESS", raising=False)
        harbor._docker_host_address.cache_clear()
        with patch.object(
            harbor.subprocess, "run", side_effect=FileNotFoundError("docker")
        ):
            assert harbor._docker_host_address() == "172.17.0.1"
        harbor._docker_host_address.cache_clear()

    def test_prepull_images_reach_the_harbor_run_config(self, tmp_path):
        task = _swebench_task()
        object.__setattr__(
            task.agentic_eval_config, "prepull_images", ["python:3.12-slim"]
        )
        cfg = build_harbor_config(
            task,
            _server(),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )
        assert cfg.prepull_images == ["python:3.12-slim"]

    def test_agent_endpoint_is_not_allowlisted_by_default(self, tmp_path):
        cfg = build_harbor_config(
            _swebench_task(),
            _server(),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )

        with patch.object(harbor, "run_with_progress", return_value=17):
            harbor.run(cfg)

        config_path = cfg.jobs_dir / f"{cfg.task_name}_harbor_config.json"
        agent = json.loads(config_path.read_text())["agents"][0]
        assert "extra_allowed_hosts" not in agent

    def test_host_executed_agent_keeps_loopback_endpoint(self, tmp_path):
        cfg = build_harbor_config(
            _harbor_task(),
            _server(),
            DriverContext(output_dir=tmp_path, device="N150"),
            n_tasks=1,
        )

        assert harbor._get_agent_env(cfg) == {
            "OPENAI_BASE_URL": "http://127.0.0.1:8000/v1",
            "OPENAI_API_BASE": "http://127.0.0.1:8000/v1",
        }


class TestAgenticLimitResolution:
    def test_fractional_agentic_limits_become_one_task(self):
        task = _harbor_task(limit_samples_map={EvalLimitMode.CI_COMMIT: 0.01})

        assert resolve_n_tasks(task, _runtime("ci-commit")) == 1

    def test_zero_limit_means_skip(self):
        task = _harbor_task(limit_samples_map={EvalLimitMode.CI_COMMIT: 0})

        assert resolve_n_tasks(task, _runtime("ci-commit")) == 0

    def test_default_task_names_without_limit_mode(self):
        terminal = _harbor_task()
        terminal.agentic_eval_config.task_names = ["default-task"]
        swe = _swebench_task()

        assert resolve_task_names(terminal, None) == ["default-task"]
        # No task_names and no limit mode -> the whole dataset.
        assert resolve_task_names(swe, None) == []


class TestSelectAgenticTasks:
    def _ctx_with_tasks(self, tasks):
        ctx = MagicMock()
        ctx.all_params.tasks = tasks
        ctx.model_spec.model_name = "test-llm"
        return ctx

    def test_returns_only_agentic_tasks(self):
        t1 = _harbor_task()
        t2 = _swebench_task()
        ctx = self._ctx_with_tasks([t1, t2])

        assert _select_agentic_tasks(ctx) == [t1, t2]

    def test_empty_task_list_returns_empty(self):
        assert _select_agentic_tasks(self._ctx_with_tasks([])) == []

    def test_mixed_tasks_returns_only_agentic(self):
        # Mixed configs (e.g. GPQA + agentic) are normal; the agentic runner
        # selects the agentic tasks and skips the standard ones (which run under
        # --workflow evals). --eval-samples can't be used under --ci-mode, so a
        # hard failure here would block agentic CI runs.
        t_agentic = _harbor_task()
        t_other = _harbor_task(
            task_name="mmlu",
            workflow_venv_type=WorkflowVenvType.EVALS_META,
        )
        ctx = self._ctx_with_tasks([t_agentic, t_other])

        assert _select_agentic_tasks(ctx) == [t_agentic]

    def test_applies_device_overrides_for_ctx_device(self):
        from reference_config.evals.eval_config import EvalTask, HarborEvalConfig

        task = EvalTask(
            task_name="terminal_bench_2_1",
            workflow_venv_type=WorkflowVenvType.EVALS_AGENTIC,
            agentic_eval_config=HarborEvalConfig(
                dataset="terminal-bench/terminal-bench-2-1",
                agent="terminus-2",
                n_concurrent_trials=16,
            ),
            device_overrides={
                "SUPER_CLUSTER": {"agentic_eval_config": {"n_concurrent_trials": 9}}
            },
        )
        ctx = self._ctx_with_tasks([task])

        ctx.device = SimpleNamespace(name="SUPER_CLUSTER")
        (resolved,) = _select_agentic_tasks(ctx)
        assert resolved.agentic_eval_config.n_concurrent_trials == 9

        ctx.device = SimpleNamespace(name="GPU")
        assert _select_agentic_tasks(ctx) == [task]


class TestAgenticBenchmarkSelection:
    def _ctx(self, tasks, agentic_benchmark):
        ctx = MagicMock()
        ctx.all_params.tasks = tasks
        ctx.model_spec.model_name = "test-llm"
        ctx.runtime_config = SimpleNamespace(agentic_benchmark=agentic_benchmark)
        return ctx

    def _tasks(self):
        return [
            _harbor_task(task_name="terminal_bench_2"),
            _harbor_task(task_name="terminal_bench_2_1"),
            _harbor_task(task_name="tau3_bench_banking"),
            _swebench_task(task_name="swe_bench_verified"),
        ]

    def test_parse_aliases(self):
        prefixes, exacts = _parse_agentic_benchmark("tau3,tb2.0,swebench")
        assert "tau3_bench_" in prefixes
        assert "swe_bench_" in prefixes
        assert "terminal_bench_2" in exacts

    def test_parse_all_and_blank_yield_no_matchers(self):
        assert _parse_agentic_benchmark("all") == ([], set())
        assert _parse_agentic_benchmark("  ") == ([], set())

    def test_tb20_excludes_tb21(self):
        tasks = self._tasks()
        ctx = self._ctx(tasks, "tb2.0")
        selected = _select_agentic_tasks(ctx)
        assert [t.task_name for t in selected] == ["terminal_bench_2"]

    def test_tb21_selects_only_21(self):
        ctx = self._ctx(self._tasks(), "tb2.1")
        assert [t.task_name for t in _select_agentic_tasks(ctx)] == [
            "terminal_bench_2_1"
        ]

    def test_automationbench_selects_only_its_task(self):
        tasks = self._tasks() + [_harbor_task(task_name="automation_bench")]
        ctx = self._ctx(tasks, "automationbench")
        assert [t.task_name for t in _select_agentic_tasks(ctx)] == ["automation_bench"]

    def test_tau3_prefix_selects_family(self):
        ctx = self._ctx(self._tasks(), "tau3")
        assert [t.task_name for t in _select_agentic_tasks(ctx)] == [
            "tau3_bench_banking"
        ]

    def test_swebench_prefix(self):
        ctx = self._ctx(self._tasks(), "swebench")
        assert [t.task_name for t in _select_agentic_tasks(ctx)] == [
            "swe_bench_verified"
        ]

    def test_comma_separated_union(self):
        ctx = self._ctx(self._tasks(), "tau3,swebench")
        assert [t.task_name for t in _select_agentic_tasks(ctx)] == [
            "tau3_bench_banking",
            "swe_bench_verified",
        ]

    def test_raw_task_name_accepted(self):
        ctx = self._ctx(self._tasks(), "swe_bench_verified")
        assert [t.task_name for t in _select_agentic_tasks(ctx)] == [
            "swe_bench_verified"
        ]

    def test_all_returns_everything(self):
        tasks = self._tasks()
        ctx = self._ctx(tasks, "all")
        assert _select_agentic_tasks(ctx) == tasks

    def test_no_match_raises(self):
        ctx = self._ctx(self._tasks(), "does_not_exist")
        with pytest.raises(RuntimeError, match="matched no EVALS_AGENTIC tasks"):
            _select_agentic_tasks(ctx)

    def test_filter_direct(self):
        tasks = self._tasks()
        selected = _filter_agentic_tasks_by_benchmark(tasks, "tb2.1")
        assert [t.task_name for t in selected] == ["terminal_bench_2_1"]


class TestAgenticRunTimestamp:
    """Harbor refuses to start a new run in an existing folder, so each run
    stamps its per-task folder to stay collision-free; the driver's result_path
    must point at the stamped folder."""

    STAMP = "20260813T120000"

    def test_harbor_config_stamps_job_folder(self):
        cfg = build_harbor_config(
            _harbor_task(),
            _server(),
            _driver_context(),
            n_tasks=1,
            run_stamp=self.STAMP,
        )
        assert cfg.jobs_dir == Path("/tmp/out/eval_Qwen__Qwen3.6-27B/agentic")
        assert cfg.task_name == f"terminal_bench_2_{self.STAMP}"
        assert cfg.jobs_dir / cfg.task_name == Path(
            f"/tmp/out/eval_Qwen__Qwen3.6-27B/agentic/terminal_bench_2_{self.STAMP}"
        )

    def test_swebench_harbor_config_stamps_job_folder(self):
        cfg = build_harbor_config(
            _swebench_task(),
            _server(),
            _driver_context(),
            n_tasks=1,
            run_stamp=self.STAMP,
        )
        assert cfg.jobs_dir == Path("/tmp/out/eval_Qwen__Qwen3.6-27B/agentic")
        assert cfg.task_name == f"swe_bench_verified_{self.STAMP}"

    def test_harbor_driver_result_path_matches_stamped_folder(self):
        driver = HarborAgenticDriver(_harbor_task())
        driver._run_stamp = self.STAMP
        assert driver.result_path(_server(), _driver_context()) == Path(
            f"/tmp/out/eval_Qwen__Qwen3.6-27B/agentic/terminal_bench_2_{self.STAMP}/result.json"
        )

    def test_driver_hands_the_task_priority_to_its_parser(self):
        assert HarborAgenticDriver(_harbor_task())._parser.priority == "must"
        assert (
            HarborAgenticDriver(_harbor_task(priority="should"))._parser.priority
            == "should"
        )

    def test_swebench_driver_result_path_matches_stamped_folder(self):
        driver = HarborAgenticDriver(_swebench_task())
        driver._run_stamp = self.STAMP
        assert driver.result_path(_server(), _driver_context()) == Path(
            f"/tmp/out/eval_Qwen__Qwen3.6-27B/agentic/swe_bench_verified_{self.STAMP}/result.json"
        )

    def test_no_stamp_preserves_legacy_layout(self):
        cfg = build_harbor_config(
            _harbor_task(), _server(), _driver_context(), n_tasks=1
        )
        assert cfg.task_name == "terminal_bench_2"
        assert cfg.jobs_dir == Path("/tmp/out/eval_Qwen__Qwen3.6-27B/agentic")


class TestAgenticBridge:
    def test_bridge_delegates_to_driver_and_accepts_blocks(self):
        from test_module.llm_tests.agentic_eval_tests import run_llm_agentic_eval

        ctx = MagicMock()
        ctx.all_params.tasks = [_harbor_task()]
        ctx.model_spec.model_name = "test-llm"
        ctx.model_spec.hf_model_repo = "Qwen/Qwen3.6-27B"
        ctx.device.name = "N150"
        ctx.service_port = 8000
        ctx.output_path = "/tmp/out"
        ctx.runtime_config = _runtime("smoke-test")

        block = AgenticEvalParser(
            task_name="terminal_bench_2",
            score=FakeScore(),
        ).parse(HARBOR_RESULT_FIXTURE, device="N150")
        driver = MagicMock()
        driver.name = "terminal_bench"
        driver.run.return_value.return_code = 0
        driver.run.return_value.raw = HARBOR_RESULT_FIXTURE
        driver.parse.return_value = block

        with patch(
            "test_module.llm_tests.agentic_eval_tests._require_openai_server"
        ), patch(
            "test_module.llm_tests.agentic_eval_tests.make_agentic_driver",
            return_value=driver,
        ), patch("test_module.llm_tests.agentic_eval_tests.accept_blocks") as accept:
            blocks = run_llm_agentic_eval(ctx)

        assert blocks == [block]
        driver.run.assert_called_once()
        driver.parse.assert_called_once_with(HARBOR_RESULT_FIXTURE, device="N150")
        accept.assert_called_once()

    def test_each_task_is_accepted_before_the_next_one_starts(self):
        """A job cancelled during task N must still have tasks 1..N-1 accepted.

        Accepting is what checkpoints the report (the WorkflowExecution hook),
        so a bridge that accepts only after the loop loses every finished
        multi-hour task when a later one is killed.
        """
        from test_module.llm_tests.agentic_eval_tests import run_llm_agentic_eval

        ctx = MagicMock()
        ctx.all_params.tasks = [_harbor_task(), _swebench_task()]
        ctx.model_spec.model_name = "test-llm"
        ctx.model_spec.hf_model_repo = "Qwen/Qwen3.6-27B"
        ctx.device.name = "N150"
        ctx.service_port = 8000
        ctx.output_path = "/tmp/out"
        ctx.runtime_config = _runtime("smoke-test")

        first_block = AgenticEvalParser(
            task_name="terminal_bench_2",
            score=FakeScore(),
        ).parse(HARBOR_RESULT_FIXTURE, device="N150")
        finished = MagicMock()
        finished.name = "terminal_bench"
        finished.run.return_value.return_code = 0
        finished.run.return_value.raw = HARBOR_RESULT_FIXTURE
        finished.parse.return_value = first_block
        killed = MagicMock()
        killed.name = "swe_bench"
        killed.run.side_effect = KeyboardInterrupt  # SIGINT from a GitHub cancel

        with patch(
            "test_module.llm_tests.agentic_eval_tests._require_openai_server"
        ), patch(
            "test_module.llm_tests.agentic_eval_tests.make_agentic_driver",
            side_effect=[finished, killed],
        ), patch(
            "test_module.llm_tests.agentic_eval_tests.accept_blocks"
        ) as accept, pytest.raises(KeyboardInterrupt):
            run_llm_agentic_eval(ctx)

        accept.assert_called_once()
        assert accept.call_args.args[0] == [first_block]

    def test_failed_task_block_is_accepted_as_it_happens(self):
        from test_module.llm_tests.agentic_eval_tests import run_llm_agentic_eval

        ctx = MagicMock()
        ctx.all_params.tasks = [_harbor_task(), _swebench_task()]
        ctx.model_spec.model_name = "test-llm"
        ctx.model_spec.hf_model_repo = "Qwen/Qwen3.6-27B"
        ctx.device.name = "N150"
        ctx.service_port = 8000
        ctx.output_path = "/tmp/out"
        ctx.runtime_config = _runtime("smoke-test")

        failure_block = MagicMock()
        failed = MagicMock()
        failed.name = "terminal_bench"
        failed.run.return_value.return_code = 3
        failed.failure_block.return_value = failure_block
        killed = MagicMock()
        killed.name = "swe_bench"
        killed.run.side_effect = KeyboardInterrupt

        with patch(
            "test_module.llm_tests.agentic_eval_tests._require_openai_server"
        ), patch(
            "test_module.llm_tests.agentic_eval_tests.make_agentic_driver",
            side_effect=[failed, killed],
        ), patch(
            "test_module.llm_tests.agentic_eval_tests.accept_blocks"
        ) as accept, pytest.raises(KeyboardInterrupt):
            run_llm_agentic_eval(ctx)

        assert accept.call_args.args[0] == [failure_block]


class TestAgenticRequestOverrides:
    def test_thinking_off_becomes_the_agents_extra_body(self):
        task = _harbor_task(
            thinking=False, request_body={}, thinking_kwarg="enable_thinking"
        )
        task.agentic_eval_config.agent = "terminus-2"
        task.agentic_eval_config.agent_kwargs = {"parser_name": "json"}

        cfg = build_harbor_config(task, _server(), _driver_context())

        assert cfg.agent_kwargs == {
            "parser_name": "json",
            "llm_call_kwargs": {
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}
            },
        }
        # the shared eval config is never mutated
        assert task.agentic_eval_config.agent_kwargs == {"parser_name": "json"}

    def test_no_override_leaves_agent_kwargs_untouched(self):
        task = _harbor_task()
        cfg = build_harbor_config(task, _server(), _driver_context())
        assert cfg.agent_kwargs == dict(task.agentic_eval_config.agent_kwargs)
