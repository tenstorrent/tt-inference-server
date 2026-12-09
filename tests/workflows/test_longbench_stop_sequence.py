# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""LongBench v2 (longbench2_generate) must send a non-empty stop list.

The task's own YAML in the lm-evaluation-harness fork sets ``generation_kwargs.until: []``, and the
``local-chat-completions`` client turns that into ``"stop": []``. vLLM accepts an empty list; the Dynamo
frontend of a d-gen deployment answers HTTP 400 ``Validation: Stop sequences array cannot be empty`` to every
request, so a whole LongBench run fails in a second (tt-shield run 48180111920, Hy4-flash on Blaze: 67/67
prompts). Each model's task therefore names its own end-of-text string in ``gen_kwargs["until"]``.
"""

import pytest

from reference_config.evals.eval_config import ALL_EVAL_CONFIGS

# tencent/Hy4-flash tokenizer_config.json eos_token (generation_config.json eos_token_id 120025). The bars are the
# fullwidth U+FF5C, not the ASCII pipe.
HY4_FLASH_EOS = "<｜hy_end:opensource｜>"


def _longbench_tasks():
    for repo, config in ALL_EVAL_CONFIGS.items():
        for task in config.tasks:
            if task.task_name == "longbench2_generate":
                yield pytest.param(repo, task, id=repo)


@pytest.mark.parametrize("repo,task", list(_longbench_tasks()))
def test_longbench_names_a_stop_string(repo, task):
    until = (task.gen_kwargs or {}).get("until")
    assert until, (
        f"{repo}: longbench2_generate sends an empty stop list; set gen_kwargs['until'] to the model's EOS string"
    )


def test_hy4_flash_longbench_stops_on_its_own_eos():
    task = next(
        t
        for t in ALL_EVAL_CONFIGS["tencent/Hy4-flash"].tasks
        if t.task_name == "longbench2_generate"
    )
    assert task.gen_kwargs["until"] == [HY4_FLASH_EOS]
