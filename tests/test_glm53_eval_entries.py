# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""GLM-5.3's eval entries: tau3-bench airline beside banking, and AA-Omniscience."""

from reference_config.evals.eval_config import _eval_config_map


def _glm53_tasks():
    return {task.task_name: task for task in _eval_config_map["zai-org/GLM-5.3"].tasks}


def test_glm53_tau3_banking_keeps_its_scores_and_limits():
    banking = _glm53_tasks()["tau3_bench_banking"]

    assert banking.score.published_score == 50.3
    assert banking.score.gpu_reference_score == 35.05
    assert banking.score.tolerance == 0.10
    config = banking.agentic_eval_config
    assert config.task_names == ["sierra-research/tau3-bench__tau3-banking_knowledge-*"]
    assert config.n_tasks == 97
    assert config.n_concurrent_trials == 40
    assert len(config.task_names_map) == 1


def test_glm53_tau3_airline_runs_like_banking_on_the_airline_tasks():
    tasks = _glm53_tasks()
    banking = tasks["tau3_bench_banking"].agentic_eval_config
    airline_task = tasks["tau3_bench_airline"]
    airline = airline_task.agentic_eval_config

    assert airline.task_names == ["sierra-research/tau3-bench__tau3-airline-*"]
    assert airline.n_tasks == 50
    for field in (
        "dataset",
        "agent",
        "agent_import_path",
        "n_concurrent_trials",
        "n_attempts",
        "override_cpus",
        "override_memory_mb",
        "agent_timeout_sec",
        "agent_kwargs",
        "environment_env",
        "verifier_env",
    ):
        assert getattr(airline, field) == getattr(banking, field), field
    # No published or GPU reference score for GLM-5.3 on the airline domain yet.
    assert airline_task.score.published_score is None
    assert airline_task.score.gpu_reference_score is None
    assert (
        airline_task.workflow_venv_type
        == tasks["tau3_bench_banking"].workflow_venv_type
    )


def test_glm53_runs_aa_omniscience_over_the_chat_api():
    task = _glm53_tasks()["aa_omniscience"]

    assert task.include_path.endswith("lm_eval_tasks/aa_omniscience")
    assert task.use_chat_api is True
    assert task.max_concurrent == 80
    assert task.gen_kwargs["until"] == ["<|endoftext|>"]
    assert task.gen_kwargs["temperature"] == 1.0
    assert task.gen_kwargs["top_p"] == 0.95
    # The server's reasoning parser keeps the reasoning out of the content, so the recorded
    # response is the final answer and no special tokens are requested back.
    assert not task.request_body
