# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""lmms-eval tasks that raise the generation budget set a real HTTP timeout."""

from reference_config.evals.eval_config import ALL_EVAL_CONFIGS
from workflow_module.engine_types import WorkflowVenvType

# lmms-eval v0.4.1's openai_compatible client caps max_new_tokens at 4096; a
# request_body max_tokens above that is what makes a reply long enough to pass
# the openai SDK's default 600 s read timeout.
_CLIENT_CAP = 4096


def test_long_lmms_eval_requests_set_request_timeout():
    missing = [
        f"{repo}: {task.task_name}"
        for repo, config in ALL_EVAL_CONFIGS.items()
        for task in config.tasks
        if task.workflow_venv_type
        in (WorkflowVenvType.EVALS_VISION, WorkflowVenvType.EVALS_AUDIO)
        and task.eval_class in ("openai_compatible", "openai_compatible_chat")
        and (task.request_body.get("max_tokens") or 0) > _CLIENT_CAP
        and task.request_timeout is None
    ]
    assert not missing, (
        "set request_timeout on these tasks (lmms-eval otherwise keeps the SDK's "
        f"600 s timeout and two silent retries): {missing}"
    )
