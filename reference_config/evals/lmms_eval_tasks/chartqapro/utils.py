# ChartQA Pro for lmms-eval, following the benchmark's official protocol.
#
# Task structure from EvolvingLMMs-Lab/lmms-eval v0.7.4
# (lmms_eval/tasks/chartqapro, MIT License, (c) 2025 LMMs-Lab). Prompts and
# scoring from open-compass/VLMEvalKit (vlmeval/dataset/utils/chartqapro.py,
# Apache License 2.0), which the ChartQA Pro authors recommend for evaluation;
# its prompts are the paper's "Direct" prompts (arXiv 2504.05506, App. A.4).
#
# Differences from the lmms-eval v0.7.4 task:
# - Prompts: the paper's per-question-type Direct prompts (answer format,
#   "unanswerable", units, final answer only) instead of lmms-eval's generic
#   "Answer the question with a short phrase." With the generic prompt, most
#   misses on a 390-question run were format mismatches (e.g. "Not provided in
#   the chart" for "unanswerable", "Approximately 110,000" for 125000).
# - Scoring: the official script, which scores Fact Checking and Multi Choice
#   with the same relaxed accuracy as the other types (it computes
#   always_use_exact_match but never passes it); lmms-eval passes it.
# - Docs are shuffled with a fixed seed, so a --limit subset mixes question
#   types (the dataset lists them grouped; its first 20% are all Factoid).
# - relaxed_overall_extracted: the score after extract_answer, reported beside
#   the official relaxed_overall to show how often a reply carried extra text.
"""ChartQAPro task utilities."""

import ast
import io
import re
from typing import Any, List, Optional

from anls import anls_score
from PIL import Image

# Fixed so every run, and every --limit subset, sees the same documents.
_SHUFFLE_SEED = 1234


def chartqapro_process_docs(dataset):
    return dataset.shuffle(seed=_SHUFFLE_SEED)


def _load_image(doc):
    img = doc["image"]
    if isinstance(img, (bytes, bytearray)):
        img = Image.open(io.BytesIO(img))
    return img.convert("RGB")


def chartqapro_doc_to_visual(doc):
    return [_load_image(doc)]


def _as_list(value) -> List[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


_FORMAT = (
    "Your answer should be a single word, number, or phrase. If the question is "
    "unanswerable based on the information in the provided image, your answer "
    "should be unanswerable. Do not generate units. But if numerical units such "
    "as million, m, billion, B, or K are required, use the exact notation shown "
    "in the chart."
)
_MULTIPLE = (
    "If there are multiple answers, put them in brackets using this format "
    "[’Answer1’, ’Answer2’]."
)
_FINAL_ONLY = "Remember to generate the final answer only without any additional text!"

# The paper's Direct prompts, per question type (VLMEvalKit prompt_context).
_PREAMBLE = {
    "Factoid": (
        "You are given a factoid question that you need to answer based on the "
        "provided image.\n" + _FORMAT
    ),
    "Multi Choice": (
        "You are given a question along with different possible answers. You need "
        "to select the correct answer from them based on the provided image.\n"
        "Your answer should be one of the options letters only: a, b, c or d (just "
        "the letter itself without any additional text). If the question is "
        "unanswerable based on the information in the provided image, your answer "
        "should be unanswerable."
    ),
    "Conversational": (
        "You are given a multi-turn conversation, and your job is to answer the "
        "final question based on the conversation history and the information in "
        "the provided image.\n" + _FORMAT
    ),
    "Fact Checking": (
        "You are given a fact statement that you need to assess based on the "
        "provided image.\nYour answer should be either true or false (without any "
        "additional text). If the question is unanswerable based on the "
        "information in the provided image, your answer should be unanswerable."
    ),
    "Hypothetical": (
        "You are given a hypothetical question that you need to answer based on "
        "the provided image.\n" + _FORMAT
    ),
}


def chartqapro_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    questions = [str(q) for q in _as_list(doc["Question"])]
    answers = [str(a) for a in _as_list(doc.get("Answer"))]
    qt = doc.get("Question Type", "Factoid")
    preamble = _PREAMBLE.get(qt, _PREAMBLE["Factoid"])

    if qt == "Conversational":
        history = [x for qa in zip(questions[:-1], answers[:-1]) for x in qa]
        question = f"Conversation: {history} Question: {questions[-1]}"
    else:
        question = f"Question: {questions[0]}"

    prompt = f"{preamble}\n{_MULTIPLE}\n{_FINAL_ONLY}\n{question}"
    paragraph = (doc.get("Paragraph") or "").strip()
    if paragraph:
        # VLMEvalKit sends the paragraph as its own text part before the prompt.
        prompt = f"{paragraph}\n{prompt}"
    return prompt


def chartqapro_doc_to_target(doc):
    return str(_as_list(doc["Answer"])[-1])


def _fix_list_format(item: str) -> Any:
    if not isinstance(item, str):
        return item
    match = re.match(r"^\[(.*)\]$", item.strip())
    if not match:
        return item
    content = match.group(1)
    corrected = re.sub(r"(?<!['\w])(\w[^,]*?)(?!['\w])", r"'\1'", content)
    try:
        return ast.literal_eval(f"[{corrected}]")
    except (SyntaxError, ValueError):
        return item


def _parse_to_list(text: str) -> Optional[List[str]]:
    if not isinstance(text, str):
        return None
    try:
        parsed = ast.literal_eval(text)
    except Exception:
        return None
    if isinstance(parsed, list):
        return [str(x).strip(" '") for x in parsed]
    return None


def _to_float(text: str) -> Optional[float]:
    try:
        return float(text.strip().strip("%"))
    except (ValueError, AttributeError):
        return None


def _evaluate_single_answer(
    target: str,
    prediction: str,
    max_relative_change: float = 0.05,
) -> float:
    t = target.strip().strip("%").strip()
    p = prediction.strip().strip("%").strip()
    t_f = _to_float(t)
    p_f = _to_float(p)
    if t_f is not None and p_f is not None:
        if t_f == 0.0:
            return 1.0 if p_f == 0.0 else 0.0
        change = abs(p_f - t_f) / abs(t_f)
        return 1.0 if change <= max_relative_change else 0.0
    return float(
        anls_score(prediction=p.lower(), gold_labels=[t.lower()], threshold=0.5)
    )


def _relaxed_correctness_chartqapro(
    target: str,
    prediction: str,
    max_relative_change: float = 0.05,
    year_flags: Optional[List[str]] = None,
) -> float:
    fixed_t = _fix_list_format(target)
    t_list = _parse_to_list(str(fixed_t)) or [str(target)]
    p_list = _parse_to_list(str(prediction)) or [str(prediction)]
    n = len(t_list)
    if not year_flags:
        year_flags = ["NO"] * max(n, len(p_list))
    elif len(year_flags) < n:
        year_flags = list(year_flags) * n

    scores: List[float] = []
    for idx in range(max(len(t_list), len(p_list))):
        if idx >= len(t_list) or idx >= len(p_list):
            scores.append(0.0)
            continue
        t_item, p_item = t_list[idx], p_list[idx]
        flag = year_flags[idx] if idx < len(year_flags) else "NO"
        if isinstance(flag, str) and flag.upper() == "YES":
            scores.append(
                1.0 if t_item.strip().lower() == p_item.strip().lower() else 0.0
            )
        else:
            scores.append(_evaluate_single_answer(t_item, p_item, max_relative_change))
    return sum(scores) / len(scores) if scores else 0.0


_BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
# "Answer: X" / "**Final answer:** X" at the start of a line, or
# "... the (final) answer is X" anywhere in it.
_ANSWER_LINE_RES = (
    re.compile(r"^\W*(?:final\s+answer|answer)\s*[:：]\s*(.+)$", re.IGNORECASE),
    re.compile(r"\bthe\s+(?:final\s+)?answer\s+is\s*[:：]?\s*(.+)$", re.IGNORECASE),
)


def _clean(text: str) -> str:
    return text.strip().strip("*").strip().strip(".").strip()


def extract_answer(reply: str) -> str:
    """The answer in a reply that may carry an explanation with it.

    In order: the last ``\\boxed{...}``; the last line that gives the answer
    ("Answer: X", "Final answer: X", "... the answer is X"); otherwise the
    shorter of the first and last non-empty lines. The reasoning itself never
    reaches here (the server returns it separately).
    """
    text = (reply or "").strip()
    if not text:
        return ""
    boxed = _BOXED_RE.findall(text)
    if boxed:
        return _clean(boxed[-1])
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines):
        for pattern in _ANSWER_LINE_RES:
            match = pattern.search(line)
            if match:
                return _clean(match.group(1))
    # No marker: the answer is either first (then an explanation) or last
    # (after one); it is the shorter of the two.
    return min((_clean(lines[0]), _clean(lines[-1])), key=len)


_SPLIT_TO_METRIC = {
    "Factoid": "relaxed_factoid",
    "Conversational": "relaxed_conversational",
    "Hypothetical": "relaxed_hypothetical",
    "Fact Checking": "relaxed_fact_checking",
    "Multi Choice": "relaxed_multi_choice",
}


def chartqapro_process_results(doc, results):
    reply = results[0] or ""
    # Official: the reply as-is, stripped of a trailing period and newlines.
    pred = str(reply).strip(".").strip("\n")
    extracted = extract_answer(reply)
    gt = chartqapro_doc_to_target(doc).strip(".").strip("\n")

    qt = doc.get("Question Type", "")
    year_flags = _as_list(doc.get("Year"))
    if qt == "Conversational" and year_flags:
        year_flags = year_flags[-1:]

    score = _relaxed_correctness_chartqapro(gt, pred, year_flags=year_flags)
    extracted_score = _relaxed_correctness_chartqapro(
        gt, extracted, year_flags=year_flags
    )

    out = {"relaxed_overall": score, "relaxed_overall_extracted": extracted_score}
    metric = _SPLIT_TO_METRIC.get(qt)
    if metric is not None:
        out[metric] = score
    return out
