#!/usr/bin/env python3
"""Add the B=4 P-only prefill entry (deepseek_v41_flash_b4_1m_pone_pb) to a pone input catalog, derived from its B=8 entry.

usage: dsv41_make_rel8_b4_input.py <in catalog> <out catalog> [--check]

B=4 is one user per mesh row (U = 1) on the 4x8 mesh. Every other key of the B=8 entry is copied unchanged; the changes are the table
ENV / DMS / VLLM_ARGS below (both env blocks: entry level and device_model_spec level). Kept from B=8 on purpose (U=1 evidence, file:line in
the tree 1aa381475fa, models/demos/blackhole/deepseek_v41_flash/tt/):
  APC stores DSV41_APC_PAGED_HALO_A 192 / HALO_B 64 / KEYBLOCKS 4096: per MESH ROW, independent of U (apc_paged_model.py store_mib_per_bank);
    the U=1 pool holds 8161 pages = 2040 key blocks a row (common.py:21), so 4096 key slots never evict before pages; rel7's B=4 entry used them too
  trace region 1.2e9 (B=8's; B=8 used 85 of 143 MiB/bank at the end of the boot, U=1 traces are smaller); l1_small 24576 (the 1024 lane needs it,
    pone_wire.py:552); max_num_batched_tokens 5120 = the P chunk (pone_driver.py:147 plugin_capabilities, batch independent)
  speculative k 5, DSV41_VLLM_SPEC_KS 3,5 = spec_policy.default_ks(1); DSV41_SPEC_MAX_CTX 1048832 = spec_policy.SPEC_MAX_CTX[1] (measured B=4 / 1M)
  DSV41_PREFILL_UP 1 (dsv41_model.py:183 asserts 1 <= Up <= U); DSV41_APC_PAGED_UP / XROW_UP inert at Up == U (apc_paged_model.py:62)
  cross-row hits on (XROW, XROW_MIN 2048, XROW_MAX 1048576, XROW_D2D): needed MORE at U=1 (one user per row: a busy home row is the common case)
  not taken from B=16: DSV41_LOAD_TRACES* (no bucket below U=1, generator_vllm.py:462), DSV41_DROP_LAST_ROUTING (load-trace runner views only,
    moe_block.py:358), DSV41_EMBED_SHARD (a B=16 DRAM lever), DSV41_APC_PAGED_HALO_BUDGET 16, trace region 1.0e9, DSV41_UNI_COPY_MAX 12 (inert:
    DSV41_UNI_COPY_LAYERS is empty, dsv41_model.py:406), DSV41_VLLM_STATS_EVERY (logging), DSV41_PF_SINGLE (resolved to 1 at boot anyway,
    prefill_single.py resolve_server_default)
--check: regenerates and compares with <out>, asserts <out> = <in> + exactly one new entry, and that the new entry differs from the B=8
entry in exactly the keys listed here.
"""
import copy
import json
import sys

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
SRC = "deepseek_v41_flash_b8_1m_pone_pb"
DST = "deepseek_v41_flash_b4_1m_pone_pb"
DST_IMPL = "deepseek-v41-flash-b4-1m-pone-pb"
B = 4

# env (both blocks): None = remove the key
ENV = {
    "DSV41_VLLM_MAX_PARTIAL": "4",  # B (8 at B=8, 16 at B=16); inert under pone (DSV41_PONE_MAX_PARTIAL decides)
    "DSV41_ATTN_FRONT_SMALL": "1",  # attention-front kernel at T = 4 / 6 (U=1: k=3 / k=5)
    "DSV41_FUSE_TAIL_SMALL": "1",  # fused tail at T = 4 / 6
    "DSV41_COPY_GUARD_AF_T": "4,6",  # DSV41_COPY_GUARD=1 builds the attention-front weight copy only for these verify rows (default 8,12: none at U=1)
    "DSV41_PONE_PLACEMENT": "ctx",  # B=16's placement: at U=1 = held users last, then the row with the most free APC pages
    "MAX_NUM_SEQS": "4",  # mirrors vllm_args.max_num_seqs (as the B=16 entry does)
    "MAX_MODEL_LENGTH": "1044480",  # mirrors vllm_args.max_model_len (as the B=16 entry does)
}
DMS = {"max_concurrency": B, "max_tokens_all_users_override": B * 1048576}
VLLM_ARGS = {"max_num_seqs": str(B)}


def vllm(d):
    return d["model_specs"][MODEL]["BLACKHOLE_GALAXY"]["vLLM"]


def derive(src):
    e = copy.deepcopy(src)
    assert e["impl"]["impl_id"] == SRC and e["device_model_spec"]["vllm_args"]["max_num_seqs"] == "8"
    e["impl"] = dict(e["impl"], impl_id=DST, impl_name=DST_IMPL)
    e["model_id"] = f"id_{DST_IMPL}_DeepSeek-V4.1-Flash_blackhole_galaxy"
    dms = e["device_model_spec"]
    for k, v in DMS.items():
        dms[k] = v
    for k, v in VLLM_ARGS.items():
        dms["vllm_args"][k] = v
    dms["default_impl"] = False
    for env in (e["env_vars"], dms["env_vars"]):
        for k, v in ENV.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    md = dict(e.get("metadata") or {})
    md.pop("pone", None)  # (the B=8 entry's draft note is not carried over; dsv41_make_rel8_catalog.py writes the release note)
    md["b4"] = f"derived from {SRC} by rel8/b4/make_b4_input.py: U=1 (one user per mesh row); changes: env {ENV}, {DMS}, vllm_args {VLLM_ARGS}"
    e["metadata"] = md
    return e


def build(inp):
    d = json.load(open(inp))
    v = vllm(d)
    assert DST not in v, f"{inp} already has {DST}"
    v[DST] = derive(v[SRC])
    return d


def check(inp, out, d):
    o = json.load(open(out))
    assert o == d, f"{out} is not the regeneration of {inp}"
    i, vo = json.load(open(inp)), vllm(o)
    vi = vllm(i)
    assert set(vo) - set(vi) == {DST} and set(vi) <= set(vo), "exactly one new entry"
    assert all(vo[k] == vi[k] for k in vi), "an input entry changed"
    assert {k: o[k] for k in o if k != "model_specs"} == {k: i[k] for k in i if k != "model_specs"}
    s, n = vi[SRC], vo[DST]
    for a, b in ((s["env_vars"], n["env_vars"]), (s["device_model_spec"]["env_vars"], n["device_model_spec"]["env_vars"])):
        diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
        assert diff == {k for k, v in ENV.items() if a.get(k) != v}, f"env diff {sorted(diff)}"
    sa, na = s["device_model_spec"]["vllm_args"], n["device_model_spec"]["vllm_args"]
    assert {k for k in set(sa) | set(na) if sa.get(k) != na.get(k)} == set(VLLM_ARGS)
    assert s["device_model_spec"]["override_tt_config"] == n["device_model_spec"]["override_tt_config"]
    assert s["override_tt_config"] == n["override_tt_config"]
    print(f"CHECK OK: {out} = {inp} + {DST} (from {SRC}; env {ENV}; {DMS}; vllm_args {VLLM_ARGS})")


def main():
    args = [a for a in sys.argv[1:] if a != "--check"]
    if len(args) != 2:
        sys.exit(__doc__)
    inp, out = args
    d = build(inp)
    if "--check" in sys.argv:
        check(inp, out, d)
        return
    with open(out, "w") as f:
        json.dump(d, f, indent=1)
        f.write("\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
