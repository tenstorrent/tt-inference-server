# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Grade an aa_omniscience lm-eval run with the AA-Omniscience v1.1 card's LLM grader.

    python -m reference_config.evals.lm_eval_tasks.aa_omniscience.grade \\
        --samples <samples_aa_omniscience_*.jsonl> --api-key-file <file> --out-dir <dir> \\
        --tokenizer <tokenizer.json> --chat-template <chat_template.jinja> [--reasoning-end TOKEN]

Each response is cut to its final answer: a model whose server leaves the reasoning in the
message content (no reasoning parser) passes the token that closes its reasoning block, and a
response that never closes it has no answer. The grader is the card's: GPT-5.6 Luna at medium
reasoning effort over the OpenAI chat API, answering one letter A-D. The API key is read from
a file only the owner can read and is never logged.

Metrics follow the card: index = 100 (correct - incorrect) / total, accuracy = correct / total,
hallucination rate = incorrect / (incorrect + partial + not attempted), overall and per domain.
Prompt tokens are counted on the model's own chat template and tokenizer, as the server renders
the request. Writes per_question.jsonl (raw response, final answer, grade) and summary.json.
"""

import argparse
import json
import stat
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional

from reference_config.evals.lm_eval_tasks.aa_omniscience.utils import (
    GRADE_LETTERS,
    OMNISCIENCE_GRADER_TEMPLATE,
    chat_messages,
    final_answer,
    parse_grade,
)

GRADER_MODEL = "gpt-5.6-luna"
GRADER_REASONING_EFFORT = "medium"
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
GRADER_TIMEOUT_S = 600
GRADER_ATTEMPTS = 5
GRADER_CONCURRENCY = 16
GRADES = list(GRADE_LETTERS.values())


def read_api_key(path: Path) -> str:
    """The key in ``path``, refusing a file others can read."""
    if path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise PermissionError(f"{path} must be readable by its owner only")
    return path.read_text().strip()


def request_grade(prompt: str, api_key: str) -> str:
    """One grader completion for ``prompt``."""
    body = {
        "model": GRADER_MODEL,
        "reasoning_effort": GRADER_REASONING_EFFORT,
        "messages": [{"role": "user", "content": prompt}],
    }
    request = urllib.request.Request(
        OPENAI_CHAT_URL,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=GRADER_TIMEOUT_S) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def grade_answer(
    question: str, target: str, predicted_answer: str, api_key: str
) -> Dict[str, str]:
    """The grade of one answer, retrying failed or unparseable grader replies."""
    prompt = OMNISCIENCE_GRADER_TEMPLATE.format(
        question=question, target=target, predicted_answer=predicted_answer
    )
    for attempt in range(GRADER_ATTEMPTS):
        try:
            output = request_grade(prompt, api_key)
        except (OSError, ValueError, KeyError) as error:
            failure = f"{type(error).__name__}: {error}"
        else:
            grade = parse_grade(output)
            if grade is not None:
                return {"grade": grade, "grader_output": output}
            failure = f"no grade letter in {output!r}"
        if attempt + 1 < GRADER_ATTEMPTS:
            time.sleep(2**attempt)
    raise RuntimeError(f"grader failed {GRADER_ATTEMPTS} times: {failure}")


def prompt_token_counter(
    tokenizer_path: Path, chat_template_path: Path
) -> Callable[[List[Dict[str, str]]], int]:
    """Counts the tokens of a chat request rendered with thinking on."""
    from jinja2.exceptions import TemplateError
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    def raise_exception(message: str) -> None:
        raise TemplateError(message)

    environment = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )
    environment.globals["raise_exception"] = raise_exception
    template = environment.from_string(chat_template_path.read_text())
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    def count(messages: List[Dict[str, str]]) -> int:
        text = template.render(
            messages=messages, add_generation_prompt=True, enable_thinking=True
        )
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    return count


def summarize(records: List[Dict]) -> Dict:
    """Card metrics over ``records``, overall and per domain."""

    def metrics(group: List[Dict]) -> Dict:
        counts = {grade: 0 for grade in GRADES}
        for record in group:
            counts[record["grade"]] += 1
        correct, incorrect = counts["CORRECT"], counts["INCORRECT"]
        not_correct = len(group) - correct
        return {
            "n": len(group),
            "counts": counts,
            "index": 100.0 * (correct - incorrect) / len(group),
            "accuracy": correct / len(group),
            "hallucination_rate": incorrect / not_correct if not_correct else 0.0,
        }

    domains = sorted({record["domain"] for record in records})
    return {
        **metrics(records),
        "domains": {
            domain: metrics([r for r in records if r["domain"] == domain])
            for domain in domains
        },
    }


def grade_samples(
    samples: List[Dict],
    api_key: str,
    reasoning_end: Optional[str],
    count_prompt_tokens: Callable[[List[Dict[str, str]]], int],
) -> List[Dict]:
    """Per-question records of an lm-eval samples file, graded."""

    def grade_sample(sample: Dict) -> Dict:
        doc, response = sample["doc"], sample["filtered_resps"][0]
        answer = final_answer(response, reasoning_end)
        return {
            "question_id": int(doc["question_id"]),
            "domain": doc["domain"],
            "subtopic": doc["subtopic"],
            "prompt_tokens": count_prompt_tokens(chat_messages(doc)),
            "target": doc["answer"],
            "response": response,
            "answer": answer,
            **grade_answer(doc["question"], doc["answer"], answer or "", api_key),
        }

    with ThreadPoolExecutor(GRADER_CONCURRENCY) as pool:
        records = list(pool.map(grade_sample, samples))
    question_ids = [record["question_id"] for record in records]
    if len(set(question_ids)) != len(question_ids):
        raise ValueError("samples file has duplicate question ids")
    return sorted(records, key=lambda record: record["question_id"])


def format_table(summary: Dict) -> str:
    """Markdown table of the metrics per domain and overall."""
    rows = [
        "| Domain | N | " + " | ".join(GRADES) + " | Index | Accuracy | Halluc. rate |",
        "|---" * (len(GRADES) + 5) + "|",
    ]
    for name, group in [*summary["domains"].items(), ("All", summary)]:
        counts = " | ".join(str(group["counts"][grade]) for grade in GRADES)
        rows.append(
            f"| {name} | {group['n']} | {counts} | {group['index']:.1f} | "
            f"{100 * group['accuracy']:.1f}% | {100 * group['hallucination_rate']:.1f}% |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--api-key-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--chat-template", type=Path, required=True)
    parser.add_argument("--reasoning-end")
    args = parser.parse_args()

    samples = [json.loads(line) for line in args.samples.read_text().splitlines()]
    records = grade_samples(
        samples,
        read_api_key(args.api_key_file),
        args.reasoning_end,
        prompt_token_counter(args.tokenizer, args.chat_template),
    )
    summary = {
        "grader_model": GRADER_MODEL,
        "grader_reasoning_effort": GRADER_REASONING_EFFORT,
        "samples": str(args.samples),
        "reasoning_end": args.reasoning_end,
        "unclosed_reasoning": sum(record["answer"] is None for record in records),
        **summarize(records),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "per_question.jsonl", "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(format_table(summary))


if __name__ == "__main__":
    main()
