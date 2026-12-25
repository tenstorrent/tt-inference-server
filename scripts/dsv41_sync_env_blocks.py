#!/usr/bin/env python3
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Make device_model_spec.env_vars of the DeepSeek-V4.1-Flash release entries carry the same values as the entry's env_vars.

usage: dsv41_sync_env_blocks.py <in model_spec.json> <out model_spec.json> [--check]

The launcher applies {**device_model_spec.env_vars, **env_vars} when the server is started with `docker run <image> --model ... --impl ...`
(entry env_vars wins), but ModelSpec.from_json (the run.py --docker-server path) merges {env_vars, device_model_spec.env_vars} with the
device_model_spec block winning. A block that disagrees with env_vars therefore changes the effective environment between the two paths.
Per entry deepseek_v41_flash_b{4,8,16}_1m_pone_pb: every key of env_vars gets its value in device_model_spec.env_vars, except the keys that
the input already keeps out of that block (the launcher keys VLLM_CONFIGURE_LOGGING, VLLM_RPC_TIMEOUT, VLLM_TARGET_DEVICE,
TORCHDYNAMO_DISABLE: env_vars only). The host-side text pipeline keys of HOST_KEYS are first set to "1" in env_vars of every entry (they act on
the API server's tokenizer and detokenizer, not on the device). Nothing else changes.
--check: asserts that <out> equals the regenerated catalog and that the effective environment of the direct path equals the input's plus HOST_KEYS.
"""

import copy
import json
import sys

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
ENTRIES = [f"deepseek_v41_flash_b{b}_1m_pone_pb" for b in (4, 8, 16)]
HOST_KEYS = {"DSV41_PH_TOKPAR": "1", "DSV41_HP_DETOK_TAIL": "1", "DSV41_HP_OWN_IDS": "1"}
ENV_ONLY = {"VLLM_CONFIGURE_LOGGING", "VLLM_RPC_TIMEOUT", "VLLM_TARGET_DEVICE", "TORCHDYNAMO_DISABLE"}


def vllm(d):
    return d["model_specs"][MODEL]["BLACKHOLE_GALAXY"]["vLLM"]


def sync(d):
    d = copy.deepcopy(d)
    for name in ENTRIES:
        e = vllm(d)[name]
        e["env_vars"].update(HOST_KEYS)
        dms = e["device_model_spec"]["env_vars"]
        for k, v in e["env_vars"].items():
            if k in ENV_ONLY:
                assert k not in dms, f"{name}: {k} is expected to be env_vars only"
                continue
            dms[k] = v
    return d


def main():
    src, dst = sys.argv[1], sys.argv[2]
    d0 = json.load(open(src))
    d1 = sync(d0)
    if "--check" in sys.argv:
        assert json.load(open(dst)) == d1, f"{dst} differs from the regenerated catalog"
        for name in ENTRIES:
            a, b = vllm(d0)[name], vllm(d1)[name]
            assert {**a["env_vars"], **HOST_KEYS} == b["env_vars"]
            assert {**a["device_model_spec"]["env_vars"], **a["env_vars"], **HOST_KEYS} == {**b["device_model_spec"]["env_vars"], **b["env_vars"]}
        print("check ok")
        return
    with open(dst, "w") as f:
        json.dump(d1, f, indent=1)


if __name__ == "__main__":
    main()
