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
B=4 entries (deepseek_v41_flash_b4_1m and its -bfp4 alias; never booted in rel6): the rel6 optimisation stack of the B=8/B=16 entries
(dsv41_make_rel6_catalog.py STACK: SAMP_EXACT, IDX_CS_PUSH, IDX_SEL3, KAPPEND, CCL_FULL_GRID, APC_PAGED_XROW_UP, SPLIT_TAIL, LAZY_DRAFT,
TT_MOE_MUX_L1_FIT_Q=32768, PREFILL_UP=1, APC_PAGED_UP=1, l1_small_size 20480) + the rel7 flags above. Their own B=4 values stay
(DSV41_VLLM_MAX_PARTIAL=4, FUSE_TAIL_SMALL, ATTN_FRONT_SMALL, HOME_ROW_HOLD_S, the t16 overlay); the B=8/B=16-tuned prefix-cache sizes
(KEYBLOCKS, HALO_A/B, XROW_MAX, XROW_D2D, ROW_MATCH_*, CONT_FIRST, SLIVER_EXTEND, PROTECT_PARTIAL) are NOT added. _nobfp4 is unchanged.
B=4 prefix-cache set (B4_PREFIX, user decision 12-02: the B=4 path carries every rel7 optimisation of the B=8 entry), values derived from B=8:
  DSV41_APC_PAGED_KEYBLOCKS=4096  key-store slots PER MESH ROW (one slot = one 512-token chunk of index keys, 40 KiB/chip). B=8 sizes it to 2 users x 1M per row;
                                  B=4 has 1 user per row and keeps the same per-row store (2M tokens of cached prefixes per row) - fits because B=4 frees half the
                                  per-row decode KV; MEMREPORT checked after the build.
  DSV41_APC_PAGED_HALO_A=192, DSV41_APC_PAGED_HALO_B=64  halo slots PER MESH ROW (part A layers 0-20 / part B 21-39 of a chunk-end window halo): B=8 per-row values
                                  kept (the per-row store size is what bounds the number of cached prefix tips, not the user count).
  DSV41_APC_PAGED_XROW_MAX=1048576, DSV41_XROW_D2D=1  cross-row prefix copy up to 1M tokens, device-to-device: as B=8 (per request, independent of users per row).
  DSV41_ROW_MATCH_K=8, _WAIT_S=60, _DELTA_S=0.3  row-matching admission over the first 8 waiting requests: as B=8 (at B=4 each row has one user, so matching
                                  decides which row's single free user a waiting conversation gets).
  DSV41_CONT_FIRST=1, DSV41_SLIVER_EXTEND=1, DSV41_PROTECT_PARTIAL=1  prefill-wave policies: as B=8 (no size parameter).
  Kept from the B=4 entry: DSV41_HOME_ROW_HOLD_S=120 (bounded home-row hold; the B=8 entry has no hold, both are scheduler admission rules and compose).
  Not added: DSV41_APC_PAGED_HALO_BUDGET / _HALO_TIP (B=16-only, not in the B=8 entry).
"""
import json, sys

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
REL7 = {"DSV41_UNI_RS": "hidden", "DSV41_KX_FAST": "1", "DSV41_KX_NOSYNC": "1", "DSV41_APC_KT_CACHE": "64", "DSV41_APC_CHAIN_CACHE": "128"}
ENTRIES = ("deepseek_v41_flash_b8_1m", "deepseek_v41_flash_b8_1m_bfp4", "deepseek_v41_flash_b16_1m", "deepseek_v41_flash_b16_1m_bfp4",
           "deepseek_v41_flash_b4_1m", "deepseek_v41_flash_b4_1m_bfp4")
B4 = ("deepseek_v41_flash_b4_1m", "deepseek_v41_flash_b4_1m_bfp4")
STACK = {"DSV41_SAMP_EXACT": "1", "DSV41_IDX_CS_PUSH": "1", "DSV41_IDX_SEL3": "1", "DSV41_KAPPEND": "1", "DSV41_CCL_FULL_GRID": "1",
         "DSV41_APC_PAGED_XROW_UP": "1", "DSV41_SPLIT_TAIL": "1", "DSV41_LAZY_DRAFT": "1", "TT_MOE_MUX_L1_FIT_Q": "32768",
         "DSV41_PREFILL_UP": "1", "DSV41_APC_PAGED_UP": "1"}  # = dsv41_make_rel6_catalog.py STACK
L1_SMALL = 20480
B4_PREFIX = {"DSV41_APC_PAGED_KEYBLOCKS": "4096", "DSV41_APC_PAGED_HALO_A": "192", "DSV41_APC_PAGED_HALO_B": "64",
             "DSV41_APC_PAGED_XROW_MAX": "1048576", "DSV41_XROW_D2D": "1", "DSV41_ROW_MATCH_K": "8", "DSV41_ROW_MATCH_WAIT_S": "60",
             "DSV41_ROW_MATCH_DELTA_S": "0.3", "DSV41_CONT_FIRST": "1", "DSV41_SLIVER_EXTEND": "1", "DSV41_PROTECT_PARTIAL": "1"}


def set_l1_small(spec):
    dm = spec["device_model_spec"]
    for cfg in (spec["override_tt_config"], dm["override_tt_config"]):
        cfg["l1_small_size"] = L1_SMALL
    ac = json.loads(dm["vllm_args"]["additional_config"])
    ac["tt"]["l1_small_size"] = L1_SMALL
    dm["vllm_args"]["additional_config"] = json.dumps(ac)


def main(src, dst):
    d = json.load(open(src))
    entries = d["model_specs"][MODEL]["BLACKHOLE_GALAXY"]["vLLM"]
    for name in ENTRIES:
        spec = entries[name]
        for blk in (spec["env_vars"], spec["device_model_spec"]["env_vars"]):
            if name in B4:
                blk.update(STACK)
                blk.update(B4_PREFIX)
            blk.update(REL7)
        if name in B4:
            set_l1_small(spec)
    with open(dst, "w") as f:
        json.dump(d, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
