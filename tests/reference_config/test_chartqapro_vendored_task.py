# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The vendored lmms-eval ChartQA Pro scorer: answer extraction and raw score."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

_UTILS = (
    Path(__file__).resolve().parents[2]
    / "reference_config"
    / "evals"
    / "lmms_eval_tasks"
    / "chartqapro"
    / "utils.py"
)


def _anls_score(prediction, gold_labels, threshold=0.5):
    # Exact-match stand-in: enough to tell a clean answer from one with text after it.
    return 1.0 if prediction in gold_labels else 0.0


@pytest.fixture(scope="module")
def utils():
    stubs = {}
    if importlib.util.find_spec("anls") is None:
        stubs["anls"] = types.SimpleNamespace(anls_score=_anls_score)
    if importlib.util.find_spec("PIL") is None:
        pil = types.ModuleType("PIL")
        pil.Image = types.SimpleNamespace()
        stubs["PIL"] = pil
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location("chartqapro_utils", _UTILS)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("3", "3"),
        # The smoke-run reply that scored 0 as-is.
        ("\n\n3\n\n(The first-decade average is the 6.1 % line, so ...)", "3"),
        ("Looking at the bars, two years qualify.\n\\boxed{2}", "2"),
        ("The chart shows a peak in 2019.\n**Final answer:** 2019", "2019"),
        ("Answer: United Airlines.", "United Airlines"),
        ("The answer is 42.", "42"),
        ("[2019, 2020]", "[2019, 2020]"),
        # Explanation first, bold answer on the last line.
        (
            "Based on the chart, the threshold is **4.1%**.\n1. Around 2005\n\n**3 times**",
            "3 times",
        ),
        ("", ""),
    ],
)
def test_extract_answer(utils, reply, expected):
    assert utils.extract_answer(reply) == expected


def test_official_score_is_the_reply_as_is_and_extracted_is_reported(utils):
    doc = {"Answer": ["3"], "Question Type": "Factoid", "Year": ["NO"]}
    reply = "\n\n3\n\n(The first-decade average is the 6.1 % line, so ...)"

    out = utils.chartqapro_process_results(doc, [reply])

    assert out["relaxed_overall"] == 0.0
    assert out["relaxed_factoid"] == 0.0
    assert out["relaxed_overall_extracted"] == 1.0


def test_fact_checking_uses_the_official_relaxed_scoring(utils):
    # The official script never applies exact match to Fact Checking.
    doc = {"Answer": ["True"], "Question Type": "Fact Checking", "Year": ["NO"]}
    assert (
        utils.chartqapro_process_results(doc, ["true"])["relaxed_fact_checking"] == 1.0
    )


@pytest.mark.parametrize(
    "qtype, needle",
    [
        ("Factoid", "your answer should be unanswerable. Do not generate units."),
        ("Multi Choice", "one of the options letters only: a, b, c or d"),
        ("Fact Checking", "either true or false"),
        ("Hypothetical", "hypothetical question"),
    ],
)
def test_prompt_is_the_papers_direct_prompt(utils, qtype, needle):
    doc = {"Question": ["What is the peak?"], "Answer": ["x"], "Question Type": qtype}
    text = utils.chartqapro_doc_to_text(doc)
    assert needle in text
    assert text.endswith("Question: What is the peak?")
    assert "final answer only" in text


def test_conversational_prompt_carries_the_history(utils):
    doc = {
        "Question": ["Q1?", "Q2?"],
        "Answer": ["A1", "A2"],
        "Question Type": "Conversational",
        "Paragraph": "Some context.",
    }
    text = utils.chartqapro_doc_to_text(doc)
    assert text.startswith("Some context.\n")
    assert text.endswith("Conversation: ['Q1?', 'A1'] Question: Q2?")


def test_task_yaml_declares_the_extracted_metric_and_shuffle():
    text = (_UTILS.parent / "chartqapro.yaml").read_text(encoding="utf-8")
    assert "metric: relaxed_overall_extracted" in text
    assert "process_docs: !function utils.chartqapro_process_docs" in text
