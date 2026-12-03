#!/usr/bin/env python3
"""Draft the DeepSeek-V4.1-Flash pone catalog (P-only prefill, relpf/pone/PLAN.md) from the rel7 catalog and the pone env files. NOT ACTIVE YET: the entries need the
P device backend (store / apc / tail tracks); with DSV41_PONE=1 and no backend the server fails at the first prefill (tt/pone_driver.NoBackend), it never falls back.

usage: dsv41_make_pone_catalog.py <rel7 model_spec.json> <env dir with pone_b8_1m.env, pone_b16_1m.env> <out model_spec.json> [--check]

Adds two entries next to the rel7 ones (everything else copied unchanged, same JSON formatting):
  deepseek_v41_flash_b8_1m_pone   from deepseek_v41_flash_b8_1m
  deepseek_v41_flash_b16_1m_pone  from deepseek_v41_flash_b16_1m
Per entry, both env blocks (entry level and device_model_spec level):
  1. the pone env file (audit-base's source of truth: the rel7 entry's own env + the pone deltas: optimized decode, MOE_COMPUTE_KERNEL=ring, B=16 t16 overlay dropped); keys of the rel7
     device_model_spec block that the env file dropped are dropped; keys only in the entry-level block (VLLM_* launcher keys) are kept;
  2. PONE (below): every prefill on P, the scheduler's step unit (one P chunk per prefill step, coordinator-approved defaults 12-03: rr, 1 request per step, 2 chunks in flight),
     the single-process D + P mesh (router payload 5184, UNI copy off);
  3. REL7_PREFILL_OFF: rel7-prefill switches set 0 (DSV41_PROTECT_PARTIAL changes the APC reservations of P mode; the others are inert there, set 0 so the env says what runs).
vllm_args: max_num_batched_tokens = long_prefill_token_threshold = 5120 (one P chunk: vLLM 0.31 applies the threshold only when several requests are eligible, so a lower threshold would
alternate 4096 / 5120 pieces). override_tt_config and additional_config.tt: num_command_queues 2. impl ids / names / model_id get the _pone / -pone suffix; default_impl false.
"""
import copy
import json
import os
import sys

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
BASES = {8: "deepseek_v41_flash_b8_1m", 16: "deepseek_v41_flash_b16_1m"}
CHUNK = 5120
PONE = {
    "DSV41_PONE": "1",
    "DSV41_PONE_CHUNK": str(CHUNK),
    "DSV41_PONE_STEP_USERS": "1",
    "DSV41_PONE_INFLIGHT": "2",
    "TT_PREFILL_STEP_PICK": "rr",
    "BRINGUP_FABRIC_PAYLOAD": "5184",
    "TT_NUM_COMMAND_QUEUES": "2",
    "DSV41_UNI_COPY_LAYERS": "",
}
REL7_PREFILL_OFF = ("DSV41_PROTECT_PARTIAL", "DSV41_PIECE_LAG", "DSV41_SLIVER_EXTEND", "DSV41_PREFILL_ROW_AWARE", "TT_PREFILL_ROW_AWARE", "DSV41_CONT_FIRST")
NCQ = 2


def read_env(path):
    out = {}
    for line in open(path):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        k, sep, v = line.partition("=")
        if not sep:
            raise ValueError(f"{path}: not KEY=VALUE: {line!r}")
        out[k] = v
    return out


def pone_env(block, dms_block, envf):
    new = {k: v for k, v in block.items() if k in envf or k not in dms_block}
    new.update(envf)
    new.update(PONE)
    for k in REL7_PREFILL_OFF:
        new[k] = "0"
    return new


def make_entry(base, B, envf):
    e = copy.deepcopy(base)
    dms = e["device_model_spec"]
    rel7_dms_env = dict(dms["env_vars"])
    e["env_vars"] = pone_env(e["env_vars"], rel7_dms_env, envf)
    dms["env_vars"] = pone_env(dms["env_vars"], rel7_dms_env, envf)
    e["impl"]["impl_id"] += "_pone"
    e["impl"]["impl_name"] += "-pone"
    e["model_id"] = e["model_id"].replace(f"b{B}-1m_", f"b{B}-1m-pone_")
    dms["default_impl"] = False
    va = dms["vllm_args"]
    va["max_num_batched_tokens"] = str(CHUNK)
    va["long_prefill_token_threshold"] = CHUNK
    ac = json.loads(va["additional_config"])
    ac["tt"]["num_command_queues"] = NCQ
    va["additional_config"] = json.dumps(ac)
    for cfg in (e["override_tt_config"], dms["override_tt_config"]):
        cfg["num_command_queues"] = NCQ
    e["status"] = "EXPERIMENTAL"
    e["metadata"] = dict(
        e.get("metadata") or {},
        pone="DRAFT, not active: P-only prefill (DSV41_PONE=1) needs the P device backend (relpf/pone store / apc / tail tracks) and the plugin with prefill_step_tokens "
        "(ssinghal/pone-sched-plugin); images refused until the vision track merges",
    )
    return e


def check(entries, envs):
    """the invariants of the drafted entries (also the CPU dry run of the launcher)"""
    for B, name in BASES.items():
        e = entries[name + "_pone"]
        base = entries[name]
        dms = e["device_model_spec"]
        for blk in (e["env_vars"], dms["env_vars"]):
            for k, v in envs[B].items():
                if k not in PONE and k not in REL7_PREFILL_OFF:
                    assert blk[k] == v, (name, k, blk.get(k), v)
            for k, v in PONE.items():
                assert blk[k] == v, (name, k)
            for k in REL7_PREFILL_OFF:
                assert blk[k] == "0", (name, k)
        assert set(e["env_vars"]) - set(dms["env_vars"]) == set(base["env_vars"]) - set(base["device_model_spec"]["env_vars"]), name
        assert "TT_METAL_KERNEL_PATH" not in dms["env_vars"], name  # (the B=16 t16 overlay is image-only, old tt-metal: dropped by the env file)
        va = dms["vllm_args"]
        assert va["max_num_batched_tokens"] == str(CHUNK) and int(va["long_prefill_token_threshold"]) == CHUNK, name
        assert json.loads(va["additional_config"])["tt"]["num_command_queues"] == NCQ and dms["override_tt_config"]["num_command_queues"] == NCQ
        assert e["impl"]["impl_id"] == name + "_pone" and not dms["default_impl"], name
        assert va["max_num_seqs"] == base["device_model_spec"]["vllm_args"]["max_num_seqs"] == str(B), name
        assert base["device_model_spec"]["env_vars"].get("DSV41_PONE") is None, name  # (the rel7 entries are untouched)
    return True


def main(src, env_dir, dst, do_check=False):
    d = json.load(open(src))
    entries = d["model_specs"][MODEL]["BLACKHOLE_GALAXY"]["vLLM"]
    envs = {B: read_env(os.path.join(env_dir, f"pone_b{B}_1m.env")) for B in BASES}
    for B, name in BASES.items():
        entries[name + "_pone"] = make_entry(entries[name], B, envs[B])
    if do_check:
        check(entries, envs)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    with open(dst, "w") as f:
        json.dump(d, f, indent=1)
    print(f"wrote {dst}: {', '.join(n + '_pone' for n in BASES.values())}" + (" (checked)" if do_check else ""))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(*a[:3], do_check="--check" in sys.argv)
