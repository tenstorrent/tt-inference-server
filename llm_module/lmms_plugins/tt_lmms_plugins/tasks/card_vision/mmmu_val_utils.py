# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""MMMU validation with the reply's final answer read before upstream's parser.

Upstream mmmu_val asks for the option letter "directly" and runs MMMU's
official parser over the whole reply. A reasoning model answers with an
explanation that ends in "**B**", "Final Answer: B" or \\boxed{B}. The official
parser then picks up letters the explanation mentions ("A typical...", option
lists), and when it finds no letter it takes a random one. On Qwen4-35B-A3B
(thinking, reasoning_effort high; 150 stratified questions, workstream V J2)
it scored 0.500 where the final answers score 0.807. Hand checks showed every
gained row was a clear final answer, and every lost row a real error that the
random fallback had guessed right.

Prompt, images, documents and aggregation are upstream's, unchanged:
- mmmu_val_extract keeps upstream's prompt; only the scoring differs.
- mmmu_val_boxed asks for the answer in \\boxed{} (0.827 on the same questions;
  every reply carried a box).
"""

import ast
import re

from lmms_eval.tasks.mmmu.utils import (  # noqa: F401
    get_multi_choice_info,
    mmmu_aggregate_results,
    mmmu_doc_to_messages,
    mmmu_doc_to_text,
    mmmu_doc_to_visual,
)
from lmms_eval.tasks.mmmu.utils import (
    mmmu_process_results as _upstream_mmmu_process_results,
)
from lmms_eval.tasks.mmmu.utils import parse_open_response

_BOXED_LETTER_RE = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([A-Z])\)?")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
# "Final Answer: **B**", "the correct answer is (B)", "Answer: B"; a letter
# directly followed by more letters ("Answer: Because") does not count.
# The phrase is case-insensitive, the letter is not ("the answer a ..." is no answer).
_FINAL_RE = re.compile(
    r"(?i:final answer|correct answer|correct option|the answer|answer)\s*"
    r"(?i:is|would be)?\s*[:：]?\s*(?i:option\s*)?[*_`\s$]*\(?([A-Z])\)?(?![A-Za-z])"
)
# a lone letter on the last line ("**B**", "C", "(D)."), how thinking replies end
_TAIL_RE = re.compile(r"[\s*_`(]*([A-Z])[\s*_`).]*")
# a leading letter: "B. text", "(C)", "**D**", "A" alone on the first line
_LEAD_RE = re.compile(r"^[\s*_`]*\(?([A-Z])(?:[.):]|\*\*|[ \t]*\n|\s*$)")


def final_answer_letter(reply, all_choices):
    """(letter, rule) for the reply's final answer, or (None, None) when none
    of the rules finds one of the question's options. Rule order: last
    \\boxed{X}, last "answer is X" phrase, lone letter on the last line,
    leading letter."""
    t = reply or ""
    b = _BOXED_LETTER_RE.findall(t)
    if b and b[-1] in all_choices:
        return b[-1], "boxed"
    f = [m for m in _FINAL_RE.findall(t) if m in all_choices]
    if f:
        return f[-1], "final"
    lines = [ln for ln in t.strip().splitlines() if ln.strip()]
    m = _TAIL_RE.fullmatch(lines[-1]) if lines else None
    if m and m.group(1) in all_choices:
        return m.group(1), "tail"
    m = _LEAD_RE.match(t)
    if m and m.group(1) in all_choices:
        return m.group(1), "lead"
    return None, None


_THINK_END = "</think>"


def final_part(reply):
    """The reply after its last "</think>" (a server without a reasoning parser
    returns the thought in the content), stripped; the whole reply if there is
    none. Same rule as C's mmmu_val_final_answer (c/qwen4-mmmu 5835dd728)."""
    reply = reply or ""
    cut = reply.rfind(_THINK_END)
    return (reply[cut + len(_THINK_END) :] if cut >= 0 else reply).strip()


def mmmu_val_process_results(doc, results):
    """Upstream's result dicts, with the final answer as parsed_pred, read from
    the reply after any "</think>" (final_part):
    - multiple choice: the final_answer_letter when found, else upstream's
      parse (unchanged);
    - open questions: upstream's open parser over the last \\boxed{...} when
      the reply has one, else over the final part. The parse stays a LIST:
      lmms-eval v0.4.1 keeps only str(parse[0]), which eval_open then walks
      character by character, so every open question scores wrong there
      (found by C, c/qwen4-mmmu 5835dd728).
    Upstream's own scoring is kept as mmmu_acc_upstream (legacy column)."""
    out = _upstream_mmmu_process_results(doc, results)
    upstream = dict(out["mmmu_acc"])
    upstream["parsed_pred"] = list(upstream["parsed_pred"])
    preds = list(out["mmmu_acc"]["parsed_pred"])
    for i, reply in enumerate(results):
        text = final_part(reply)
        if doc["question_type"] == "multiple-choice":
            _, all_choices = get_multi_choice_info(ast.literal_eval(doc["options"]))
            letter, _ = final_answer_letter(text, all_choices)
            if letter is not None:
                preds[i] = letter
        else:
            boxed = _BOXED_RE.findall(text)
            preds[i] = list(parse_open_response(boxed[-1] if boxed else text))
    out["mmmu_acc"] = dict(out["mmmu_acc"], parsed_pred=preds)
    if "mmmu_acc_pass_at_k" in out:
        out["mmmu_acc_pass_at_k"] = out["mmmu_acc"]
    if "submission" in out:
        out["submission"] = {doc["id"]: preds[0]}
    out["mmmu_acc_upstream"] = upstream
    return out
