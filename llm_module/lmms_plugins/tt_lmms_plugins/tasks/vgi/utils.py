# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""VGI-Bench public split for lmms-eval.

build_prompt / parse_answer are copied verbatim (multiple-choice branch) from the VGIBench harness,
https://github.com/Seldon-Foundation/VGIBench vgibench/prompts.py at c7b4dc35 (MIT License, Copyright (c) 2026
Seldon), so the score matches ``vgibench score``: an unparsed or empty reply counts as wrong.
"""

import re

LETTERS = "abcdefghijklmnopqrstuvwxyz"
ANSWER_LINE = re.compile(r"answer\s*[:\-]\s*\**\s*\(?\s*([a-zA-Z])\b", re.IGNORECASE)


def build_prompt(question: dict) -> str:
    options = "\n".join(f"{LETTERS[i]}) {a}" for i, a in enumerate(question["answers"]))
    return (
        "Watch the video and answer the multiple-choice question about it.\n\n"
        f"Question: {question['question']}\n\n"
        f"{options}\n\n"
        "Reply with the letter of the correct answer only."
    )


def parse_answer(text: str, n_options: int):
    match = ANSWER_LINE.search(text)
    if match:
        index = LETTERS.index(match.group(1).lower())
        if index < n_options:
            return index
    for match in re.finditer(r"\b([a-zA-Z])\b", text):
        index = LETTERS.index(match.group(1).lower())
        if index < n_options:
            return index
    return None


def vgi_doc_to_visual(doc):
    return [doc["video_url"]]


def vgi_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    return build_prompt(doc)


def vgi_process_results(doc, results):
    reply = results[0] or ""
    picked = parse_answer(reply, len(doc["answers"]))
    return {
        "vgi_accuracy": float(picked == doc["correct_answer"]),
        "vgi_empty": float(not reply.strip()),
    }
