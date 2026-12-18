# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Regression tests for the aime25_openai grader (reference_config/evals/lm_eval_tasks/gpt_oss/utils.py).

The grader must match OpenAI's gpt_oss.evals aime_eval.py: the last \\boxed{} or \\framebox{} content (after its last
comma), else the last integer in the reply. A change here moves the reported aime25 score.
"""

import importlib.util
from pathlib import Path

import pytest

_UTILS = (
    Path(__file__).resolve().parents[1]
    / "reference_config/evals/lm_eval_tasks/gpt_oss/utils.py"
)
_spec = importlib.util.spec_from_file_location("gpt_oss_aime_utils", _UTILS)
utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(utils)


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("so the answer is \\boxed{504}.", "504"),
        ("first \\boxed{12} then \\boxed{70}", "70"),  # the last boxed answer wins
        ("\\boxed{3} and finally \\framebox{204}", "204"),  # framebox counts like boxed
        ("\\framebox{17} then \\boxed{18}", "18"),
        ("\\boxed{x = 1, 23}", "23"),  # the part after the last comma
        (
            "\\boxed{} then 99",
            "99",
        ),  # an empty box is skipped; falls back to the last integer
        (
            "we get \\[ 504 \\] after 3 steps of 12",
            "12",
        ),  # no box: the last integer in the reply
        ("no number here", ""),
    ],
)
def test_extract_boxed_text(reply: str, expected: str) -> None:
    assert utils.extract_boxed_text(reply) == expected


def test_box_precedes_a_later_integer() -> None:
    """A boxed answer wins over integers written after it."""
    assert utils.extract_boxed_text("\\boxed{42} (checked with 7 cases)") == "42"


@pytest.mark.parametrize(
    "reply, answer, score",
    [
        ("\\boxed{504}", "504", 1),
        ("\\boxed{0504}", "504", 1),  # compared as integers
        ("\\[ 504 \\]", "504", 1),  # lm-eval's own aime25 grader scores this 0
        ("\\boxed{503}", "504", 0),
        ("\\boxed{five hundred}", "504", 0),  # not an integer
        ("nothing", "504", 0),
    ],
)
def test_process_results(reply: str, answer: str, score: int) -> None:
    assert utils.process_results({"Answer": answer}, [reply]) == {"exact_match": score}
