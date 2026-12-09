# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Qwen4-35B-A3B dev entries (llm.yaml, vlm.yaml) against launch.py (tt-metal models/demos/blackhole/qwen4_35b_a3b/ttnn/server/launch.py)."""

import json

import yaml

from workflows.utils import get_repo_root_path

BASE = [128, 256, 512, 1024, 2048, 4096]


def _entries():
    for f in ("llm", "vlm"):
        d = yaml.safe_load((get_repo_root_path() / f"workflows/model_specs/dev/{f}.yaml").read_text())
        for t in d["templates"]:
            if str(t.get("impl", "")).startswith("qwen4_"):
                yield t["impl"], t["device_model_specs"][0]


def test_width_buckets_fit_max_model_len_like_launch_py_width_buckets_for():
    # launch.py width_buckets_for: max_model_len 16000 adds the 3712 width (16000 - 3 * 4096); --vllm-override-args cannot set the env, so an entry at a tier must carry it itself
    n = 0
    for impl, e in _entries():
        mml = int(e["vllm_args"]["max_model_len"])
        extra = mml - 3 * 4096
        want = sorted(BASE + [extra]) if 0 < extra < 4096 and extra not in BASE else BASE
        assert [int(x) for x in e["env_vars"]["QWEN4_PF_WIDTH_BUCKETS"].split(",")] == want, impl
        assert mml == int(e["vllm_args"]["max_num_batched_tokens"]) == e["max_context"], impl
        n += 1
    assert n == 6  # qwen4_mtp_b4 b8 b16 + qwen4_vlm_b4 b8 b16


def test_only_the_b16_image_entry_carries_decode_interleave_prefill_steps_1():
    base = None
    for impl, e in _entries():
        tt = json.loads(e["vllm_args"]["additional_config"])["tt"]
        il = tt.pop("decode_interleave_prefill_steps", None)
        base = base or tt
        assert tt == base, impl  # nothing else differs between the entries
        assert il == (1 if impl == "qwen4_vlm_b16" else None), impl


def test_every_entry_reports_cached_tokens_in_the_usage_chunk():
    # AgentX reads its client-side hit from usage.prompt_tokens_details.cached_tokens; vLLM emits it only with --enable-prompt-tokens-details (default off), without it the hit reads 0 %
    for impl, e in _entries():
        assert e["vllm_args"]["enable_prompt_tokens_details"] is True, impl
