#!/usr/bin/env python3
"""Derive the DeepSeek-V4.1-Flash rel7 catalog from the rel6 (0.25.0) catalog.

usage: dsv41_make_rel7_catalog.py <in rel6 model_spec.json> <out model_spec.json>

Changes (everything else copied unchanged, same JSON formatting as rel6), on the B=8 and B=16 / 1M entries and their -bfp4 aliases,
both env blocks (entry level and device_model_spec level):
  DSV41_UNI_RS=hidden        unified prefill MoE reduce-scatter over the hidden dim (rel6 path; tokens corrupted 32-row blocks on this build, rel7/RESULT.md)
  DSV41_KX_FAST=1            fast key hand-off in flush_key_exports (one raw tile copy per key-owner layer)
  DSV41_KX_NOSYNC=1          no host wait after the key flush
  DSV41_APC_KT_CACHE=64      APC re-plan cache: key tokens per waiting request (code default, set explicitly)
  DSV41_APC_CHAIN_CACHE=128  APC re-plan cache: hashed chain per waiting request (code default, set explicitly)
"""
import json, sys

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
REL7 = {"DSV41_UNI_RS": "hidden", "DSV41_KX_FAST": "1", "DSV41_KX_NOSYNC": "1", "DSV41_APC_KT_CACHE": "64", "DSV41_APC_CHAIN_CACHE": "128"}
ENTRIES = ("deepseek_v41_flash_b8_1m", "deepseek_v41_flash_b8_1m_bfp4", "deepseek_v41_flash_b16_1m", "deepseek_v41_flash_b16_1m_bfp4")


def main(src, dst):
    d = json.load(open(src))
    entries = d["model_specs"][MODEL]["BLACKHOLE_GALAXY"]["vLLM"]
    for name in ENTRIES:
        spec = entries[name]
        for blk in (spec["env_vars"], spec["device_model_spec"]["env_vars"]):
            blk.update(REL7)
    with open(dst, "w") as f:
        json.dump(d, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
