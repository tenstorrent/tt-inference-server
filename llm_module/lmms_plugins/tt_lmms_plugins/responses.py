# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""Response handling for the TT chat client (no lmms-eval import, unit-testable)."""

DEFAULT_THREADS = 32
# The reply text of a request that failed all its retries. It must match
# test_module.llm_tests.llm_eval_tests.INFERENCE_ERROR_MARKER (this package
# runs in the eval venv, so it cannot import it): the report counts samples
# whose response carries it and grades the run incomplete.
INFERENCE_ERROR_MARKER = "__INFERENCE_ERROR__"


def response_text(response) -> str:
    """The assistant text of a chat completion, "" when the server sent none.

    With a reasoning parser a thought that never closes leaves ``content`` as
    None; upstream passes that None through and the task's selection filter
    then raises IndexError after the whole run, losing every answer.
    """
    try:
        text = response.choices[0].message.content
    except (AttributeError, IndexError):
        return ""
    return text if isinstance(text, str) else ""


def inference_error_text(error) -> str:
    """The reply for a request whose retries are exhausted: the marker plus
    the last error, so the failure is never read as an empty answer."""
    if error is None:
        return f"{INFERENCE_ERROR_MARKER}: no attempt was made"
    return f"{INFERENCE_ERROR_MARKER}: {type(error).__name__}: {error}"


def thread_cap(n_tasks: int, num_concurrent=None) -> int:
    """Workers for one batch: the client's num_concurrent (default 32), never
    more than the batch has requests."""
    cap = int(num_concurrent) if num_concurrent else DEFAULT_THREADS
    return max(1, min(n_tasks, cap))


def parse_enable_thinking(value):
    """None (server default), or the boolean an ``enable_thinking`` model arg
    spells (``true``/``false``, ``1``/``0``, ``on``/``off``)."""
    if value is None or isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("", "none", "default"):
        return None
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"enable_thinking={value!r} is not a boolean")
