#!/usr/bin/env python3
"""Derive the DeepSeek-V4.1-Flash 0.25.0 (rel6) release catalog from the 0.24.0 image-5 catalog.

usage: dsv41_make_rel6_catalog.py <in model_spec.json> <out model_spec.json>

Changes (all other models and entries are copied unchanged, same JSON formatting):
 1. Vision / prefix-cache fix flags on every DeepSeek-V4.1-Flash entry that has the paged prefix cache (DSV41_APC_PAGED=1) and image input (DSV41_VISION=1):
      DSV41_APC_LITERAL=1      a text prompt that contains the literal image token no longer bypasses the prefix cache
      DSV41_APC_IMG_KEYS=1     image prompts are cached in the paged tier with the standard vLLM image identifiers (+ cache_salt) as block keys
      TT_MM_PREFIX_KEYS=1      (plugin) hands image spans (offset, length, identifier) and cache_salt to the model prefix hook
 2. The optimisation stack on the B=8 and B=16 / 1M entries (the entry and its -bfp4 alias, identical content):
      DSV41_SAMP_EXACT=1 DSV41_IDX_CS_PUSH=1 DSV41_IDX_SEL3=1 DSV41_KAPPEND=1 DSV41_CCL_FULL_GRID=1 DSV41_APC_PAGED_XROW_UP=1
      DSV41_SPLIT_TAIL=1 DSV41_LAZY_DRAFT=1 TT_MOE_MUX_L1_FIT_Q=32768 (needs the MoE mux guard libraries of the image)
      DSV41_PREFILL_UP=1 (one prefill slot per mesh row), DSV41_APC_PAGED_UP=1,
      l1_small_size 20480 in additional_config / override_tt_config.
    The B=8 entries do NOT carry TT_METAL_KERNEL_PATH (the t16_kernels/final JIT overlay): the recorded 218.9 / 219.9 tok/s B=8 runs mounted the
    model dir over the image, which hid tt/t16_kernels/final, so they ran with the stock kernels. The B=16 entries KEEP the overlay path of the 0.24.0 catalog
    (TT_METAL_KERNEL_PATH=/home/container_app_user/tt-metal/models/demos/blackhole/deepseek_v41_flash/tt/t16_kernels/final): the overlay was measured faster at c16 (RESULT_OVERLAY_B16.md).
    B=16 additionally drops DSV41_PREFILL_SLOT_BUCKETS (the Up=4 slot-bucket windows do not apply at Up=1).
"""
import json, sys

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
VISION = {"DSV41_APC_LITERAL": "1", "DSV41_APC_IMG_KEYS": "1", "TT_MM_PREFIX_KEYS": "1"}
STACK = {"DSV41_SAMP_EXACT": "1", "DSV41_IDX_CS_PUSH": "1", "DSV41_IDX_SEL3": "1", "DSV41_KAPPEND": "1", "DSV41_CCL_FULL_GRID": "1",
         "DSV41_APC_PAGED_XROW_UP": "1", "DSV41_SPLIT_TAIL": "1", "DSV41_LAZY_DRAFT": "1", "TT_MOE_MUX_L1_FIT_Q": "32768",
         "DSV41_PREFILL_UP": "1", "DSV41_APC_PAGED_UP": "1"}
STACK_ENTRIES = {"deepseek_v41_flash_b8_1m": 8, "deepseek_v41_flash_b8_1m_bfp4": 8,
                 "deepseek_v41_flash_b16_1m": 16, "deepseek_v41_flash_b16_1m_bfp4": 16}
L1_SMALL = 20480


def env_blocks(spec):
    # the catalog carries the env twice (entry level and device_model_spec level); both are kept identical
    return [spec["env_vars"], spec["device_model_spec"]["env_vars"]]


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
    for name, spec in entries.items():
        e = spec["device_model_spec"]["env_vars"]
        if e.get("DSV41_VISION") == "1" and e.get("DSV41_APC_PAGED") == "1":
            for blk in env_blocks(spec):
                blk.update(VISION)
        if name in STACK_ENTRIES:
            for blk in env_blocks(spec):
                blk.update(STACK)
                if STACK_ENTRIES[name] == 8:
                    blk.pop("TT_METAL_KERNEL_PATH", None)
                if STACK_ENTRIES[name] == 16:
                    blk.pop("DSV41_PREFILL_SLOT_BUCKETS", None)
            set_l1_small(spec)
    with open(dst, "w") as f:
        json.dump(d, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
