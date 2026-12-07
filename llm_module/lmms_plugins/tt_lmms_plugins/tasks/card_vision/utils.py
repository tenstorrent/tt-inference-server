# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""Shuffled MMMU-Pro (standard, 10 options, CoT) and MATH-Vision test tasks.

Both upstream test splits are grouped (by subject / source), so a --limit prefix
covers only the first few groups. These tasks reuse lmms-eval's own prompt,
image and scoring functions and add a fixed shuffle. MMMU-Pro also reads the
CoT reply's "Answer:" line before upstream's parser (mmmu_pro_process_results).
"""

import ast
import random
import re

from lmms_eval.tasks.mathvision.utils import (  # noqa: F401
    mathvision_aggregate_results_eval,
    mathvision_doc_to_text,
    mathvision_doc_to_visual,
    mathvision_process_results,
)
from lmms_eval.tasks.mmmu_pro.utils import (  # noqa: F401
    get_multi_choice_info,
    mmmu_pro_aggregate_results,
    mmmu_pro_doc_to_text,
    mmmu_pro_doc_to_visual,
)
from lmms_eval.tasks.mmmu_pro.utils import (
    mmmu_pro_process_results as _upstream_mmmu_pro_process_results,
)

SHUFFLE_SEED = 1234

# The CoT prompt asks for a last line "Answer: $LETTER". Replies often keep the
# "$" ("Answer: $H") or bold it ("**Answer:** H"). Upstream runs MMMU's
# option-letter heuristics over the whole reply instead: they miss "$H", take
# letters the reasoning mentions, and fall back to a random letter.
_ANSWER_LINE_RE = re.compile(r"Answer\s*:\s*[*_]*\s*\$?\s*\(?([A-Z])\)?(?![A-Za-z])")


def process_docs(dataset):
    order = list(range(len(dataset)))
    random.Random(SHUFFLE_SEED).shuffle(order)
    return dataset.select(order)


def mmmu_pro_answer_letter(reply, all_choices):
    """The letter on the reply's last "Answer:" line, or None when there is no
    such line or its letter is not one of the question's options."""
    letters = _ANSWER_LINE_RE.findall(reply or "")
    if letters and letters[-1] in all_choices:
        return letters[-1]
    return None


def mmmu_pro_process_results(doc, results):
    """Upstream's result dict, with the "Answer:" line's letter as parsed_pred
    when the reply has one; otherwise upstream's parse, unchanged."""
    out = _upstream_mmmu_pro_process_results(doc, results)
    if "question" in doc and "options" in doc:
        _, all_choices = get_multi_choice_info(ast.literal_eval(doc["options"]))
        letter = mmmu_pro_answer_letter(results[0], all_choices)
        if letter is not None:
            out["mmmu_acc"]["parsed_pred"] = letter
    return out
