#!/usr/bin/env python3
"""Draft the DeepSeek-V4.1-Flash pone catalog (P-only prefill, relpf/pone/PLAN.md) from the rel7 catalog and the pone env files. NOT ACTIVE YET: the entries need the
P device backend (store / apc / tail tracks); with DSV41_PONE=1 and no backend the server fails at the first prefill (tt/pone_driver.NoBackend), it never falls back.

usage: dsv41_make_pone_catalog.py <rel7 model_spec.json> <env dir with pone_b8_1m.env, pone_b16_1m.env> <out model_spec.json> --composed <composed.json>
       [--composed-pb <composed_pb.json>] [--check]
  --composed-pb: wire's Phase B composition (dump_composed.py with PONE_WIRE_RESUME=1 DSV41_PONE_IMAGES=1); the _pone_pb entries layer it instead of --composed
  --pb-share-composed: keep wire's Engram sharing on the _pone_pb (image) entries (default: DSV41_PONE_ENGRAM_SHARE=0 there, option 2 of 12-04)
  composed.json: wire's DSV41_PONE=1 composition per env file (relpf/pone/audit_sched/drivers/dump_composed.py on the tt-metal tree the image carries)

Adds two entries next to the rel7 ones (everything else copied unchanged, same JSON formatting):
  deepseek_v41_flash_b8_1m_pone   from deepseek_v41_flash_b8_1m
  deepseek_v41_flash_b16_1m_pone  from deepseek_v41_flash_b16_1m
Per entry, both env blocks (entry level and device_model_spec level):
  1. the pone env file (audit-base's source of truth: the rel7 entry's own env + the pone deltas: optimized decode, MOE_COMPUTE_KERNEL=ring, B=16 t16 overlay dropped); keys of the rel7
     device_model_spec block that the env file dropped are dropped; keys only in the entry-level block (VLLM_* launcher keys) are kept;
  2. COMPOSED: wire's DSV41_PONE=1 composition (tt/pone_wire.composed_flags, the values compose_env sets with setdefault; keys the env file sets keep the
     env file's value) and its Phase A overrides (PHASE_A_FORCE), written out so the env says what runs; the source commit goes into metadata.pone;
  3. PONE (below): every prefill on P, the scheduler's step unit (one P chunk per prefill step, 1 request per step, 2 chunks in flight), Phase A's one P slot
     (wire C-2: DSV41_PONE_MAX_PARTIAL=1 + TT_PREFILL_STEP_PICK=fifo, partials first), the single-process D + P mesh (router payload 5184, UNI copy off);
     PONE_P: P's own runtime env as wire's G3 demo runs it (relpf/pone/wire/drivers/wire_run.sh: fabric, L1 small, Engram table; the spec path and P's
     art dir belong to the launch: the catalog's env overrides the container's, run_vllm_api_server.set_runtime_env_vars);
  4. REL7_PREFILL_OFF: rel7-prefill switches set 0 (DSV41_PROTECT_PARTIAL changes the APC reservations of P mode; the others are inert there, set 0 so the env says what runs).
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
    # Phase A (wire C-2 / F-W6): ONE P slot, one request in prefill at a time; fifo = partials first (rr would hand the step to a new request
    # while one is part-way: "no free P slot"). Back to rr / 0 once P reads the store (Phase B, D1's quantum pick)
    "DSV41_PONE_MAX_PARTIAL": "1",
    "TT_PREFILL_STEP_PICK": "fifo",
    "BRINGUP_FABRIC_PAYLOAD": "5184",
    "TT_NUM_COMMAND_QUEUES": "2",
    "DSV41_UNI_COPY_LAYERS": "",
}
# P's own runtime env, as wire's G3 demo (relpf/pone/wire/drivers/wire_run.sh). NOT here: BRINGUP_SPEC (a path in whichever tree the server runs: the image's or a
# mounted pone tree; run_vllm_api_server.py lets the catalog override the container env, so the launcher sets it: audit_sched/launcher/pone_launch.sh) and P's art
# dir (the spec's paths.art = /home/ttuser/ssinghal/tt-metal-cache/p7demo/art: a MOUNT of the launch)
PONE_P = {
    "BRINGUP_FABRIC": "FABRIC_1D_RING",
    "DS41_FABRIC_PAYLOAD": "5184",
    "DS41_L1_SMALL": "20480",
    "DS41_ENGRAM_TABLE": "resident",
}
# Phase B (coordinator 12-03 ~14:00Z: "resume_ok on, switch halos, rr with MAX_PARTIAL > 1 once store's g1_switch passes"): separate DRAFT entries
# <base>_pone_pb (impl -pone-pb). P reads the store's views, resumes at APC hits and switches between requests on its one P slot (D1: fifo -> rr with a quantum
# of 16 units, PONE_STORE_SWITCH_HALO's exact switches). Preconditions (metadata.pone): store g1_switch passes; wire's Phase B backend (PoneBackend.resume_ok ->
# store.resume_ok, the views / ring loader / switch halos attached before rel7's capture, the seed_history / put_carry / carry_restored forwards, the user switch at
# a chunk end, tail's zone_flag with the request's start); tail's row-6 G2 (PONE_TAIL_RESUME_B); the plugin with prefill_step_quantum.
PONE_PB = {
    # coordinator 12-03 ~17:20Z: the FIRST Phase B server keeps Phase A's one-request-in-prefill scheduling (fifo + MAX_PARTIAL 1): PoneBackend has no
    # park / unpark of a partial request yet, so rr / no partial cap raises "no free P slot" at the first P-slot switch. rr + MAX_PARTIAL 0 come back
    # once wire's park / unpark passes (the quantum below is inert with fifo and one partial; it is the switch bound for then)
    "DSV41_PONE_MAX_PARTIAL": "1",
    "TT_PREFILL_STEP_PICK": "fifo",
    "TT_PREFILL_STEP_QUANTUM": "16",  # (D1: a switch at most every 16 P chunks, once rr is back)
    # Phase B switch of wire's composition (PONE_WIRE_RESUME=1 composes DS41_HISTORY_SRC=view, DS41_INDEX_K_SOURCE=store, PONE_STORE_RESUME=1,
    # PONE_STORE_SWITCH_HALO=1, PONE_TAIL_RESUME_B=1: they come from --composed-pb; the always-on CARRY_BATCH / LOAD_BATCH / IDS_DATA / KEY_IDS too)
    "PONE_WIRE_RESUME": "1",
    # PONE_STORE_REBUILD_BATCH (coordinator 16:00Z: ON in the PONE composition) is NOT set here: it follows wire's composition (--composed-pb), which
    # adds it together with its boot warm-ups (kvcache.warm_rebuild_all() + kblock.warm_rebuild_all(), store eecd176d709) before rel7's capture. Not composed
    # at 90ad02712a0 (wire's pb4 runs without it): setting it here without the warm-ups would build the batched rebuild programs after the capture (F-S10)
    # images on P (tail, coordinator 12-03 ~16:00Z: the G4 vision gates run on this entry). DSV41_PONE_IMAGES=1 makes pone_wire compose P_VIS=1 inside the
    # process; P_VIS is ALSO written here because the launcher's VIS=auto reads the container env (docker exec env), which does not see the composition.
    # DSV41_VISION=1 and the image keys policy (TT_MM_PREFIX_KEYS / DSV41_APC_IMG_KEYS / DSV41_APC_IMAGES = 1, rel7 parity) come from the env file.
    "DSV41_PONE_IMAGES": "1",  # (pone_wire.check_env: refuses it without DSV41_VISION=1 or with P_VIS != 1; tail 7db3176eeaa + 999573efb05)
    "P_VIS": "1",
    "P_VIS_WAVE_SLOTS": "4",  # (coordinator 12-03 ~15:44Z: 4 (the default); B or more is the reserve: 0.625 MiB/bank a slot, audit_mem_b16.md)
    # coordinator 12-04 ~00:55Z (option 2): Engram sharing OFF on the image entries: P_VIS's Engram zero rows need the resident bfp8 table, and
    # sharing forces DS41_ENGRAM_TABLE=shared (g4c_b8_44b's boot: AssertionError in pone_wire._build). The catalog value wins over compose_env's setdefault.
    "DSV41_PONE_ENGRAM_SHARE": "0",
}
# (Phase A's DSV41_APC_PAGED_XROW=0 stays: cross-row hits need apc's d2d path composed by wire (PoneXrow; rel7's XrowD2D on PoneApc's stores is unverified,
# wire F-W5). Phase B v0 = same-row hits only; PB_DROP lists the Phase A overrides wire's Phase B composition lifts: TODO(wire))
PB_DROP = ()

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


def composed_for(comp, B, envf, phase="a", over=None):
    """wire's composition for this entry (pone_wire.compose_env): the composed flags the env file does not set (setdefault), then the forces:
    PHASE_A_FORCE minus the names Phase B drops (PHASE_B_DROPS_FORCE: cross-row hits on under PONE_WIRE_RESUME=1), and Engram sharing's own
    forces when the entry runs it (ENGRAM_SHARE_FORCE: DS41_ENGRAM_TABLE=shared; ENGRAM_PREPACK_FORCE with DSV41_PONE_ENGRAM_PREPACK=1)"""
    out = {k: v for k, v in comp["flags"][str(B)].items() if k not in envf}
    drop = set(comp.get("phase_b_drops_force", ())) if phase == "b" else set()
    out.update({k: v for k, v in comp["force"].items() if k not in drop})
    eff = dict(envf)
    eff.update(out)
    eff.update(over or {})  # (the entry's own overrides, e.g. PONE_PB's Engram sharing off: the forces follow the value that runs)
    if eff.get("DSV41_PONE_ENGRAM_SHARE") == "1":
        out.update(comp.get("engram_share_force", {}))
        if eff.get("DSV41_PONE_ENGRAM_PREPACK") == "1":
            out.update(comp.get("engram_prepack_force", {}))
    return out


def pone_env(block, dms_block, envf, composed):
    new = {k: v for k, v in block.items() if k in envf or k not in dms_block}
    new.update(envf)
    new.update(composed)
    new.update(PONE)
    new.update(PONE_P)
    for k in ("DS41_ENGRAM_TABLE", "DS41_ENGRAM_PREPACK"):  # (Engram sharing's runtime forces win over PONE_P's table mode, as compose_env does)
        if k in composed:
            new[k] = composed[k]
    for k in REL7_PREFILL_OFF:
        new[k] = "0"
    return new


# (coordinator / DECISIONS 12-03 ~21:30Z: audit-base's PLACEMENT rule for B=16 only: a new request's user on the mesh row with the least live context;
#  B=8 keeps count (rel7's claim_balanced). Needs tt-metal 6dac1546795 (pone_driver.placement); an older tree ignores the variable)
PONE_BY_B = {16: {"DSV41_PONE_PLACEMENT": "ctx"}}


def make_entry(base, B, envf, comp, phase="a", comp_pb=None):
    e = copy.deepcopy(base)
    dms = e["device_model_spec"]
    rel7_dms_env = dict(dms["env_vars"])
    composed = composed_for(comp_pb if (phase == "b" and comp_pb) else comp, B, envf, phase, PONE_PB if phase == "b" else None)
    if phase == "b":
        composed = {k: v for k, v in composed.items() if k not in PB_DROP}
    e["env_vars"] = pone_env(e["env_vars"], rel7_dms_env, envf, composed)
    dms["env_vars"] = pone_env(dms["env_vars"], rel7_dms_env, envf, composed)
    if phase == "b":
        for blk in (e["env_vars"], dms["env_vars"]):
            blk.update(PONE_PB)
            for k in PB_DROP:
                if k not in envf:
                    blk.pop(k, None)
                else:
                    blk[k] = envf[k]
    for blk in (e["env_vars"], dms["env_vars"]):
        blk.update(PONE_BY_B.get(B, {}))
    sfx = "_pone" if phase == "a" else "_pone_pb"
    e["impl"]["impl_id"] += sfx
    e["impl"]["impl_name"] += sfx.replace("_", "-")
    e["model_id"] = e["model_id"].replace(f"b{B}-1m_", f"b{B}-1m{sfx.replace('_', '-')}_")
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
        pone=("DRAFT, not active: P-only prefill (DSV41_PONE=1), Phase A (one P slot, no APC hits). Needs a tt-metal tree with the pone wire backend "
        f"({comp['source']}) and the plugin with prefill_step_tokens + prefill_zone_cut (ssinghal/pone-sched-plugin b5be303 or later); P's art dir mounted "
        "at the spec's paths.art; images refused (DSV41_PONE_IMAGES unset)") if phase == "a" else
        ("DRAFT, not active: P-only prefill Phase B (P reads the store's views, resumes at APC hits; images on P). Scheduling as Phase A (fifo, one "
         "request in prefill) until wire's park / unpark lands, then rr + quantum 16 + no partial cap. Done: store g1_switch4, tail row-6 G2. Pending: wire's Phase B demo pb4 (real hits); PONE_STORE_REBUILD_BATCH "
         "follows wire's composition (with its boot warm-ups, store eecd176d709). Plugin with prefill_step_quantum (ssinghal/pone-sched-plugin "
         "da5795a). Cross-row hits: Phase A forces DSV41_APC_PAGED_XROW=0, Phase B drops that force (PHASE_B_DROPS_FORCE). Composition: " + ((comp_pb or comp)["source"])),
    )
    return e


def check(entries, envs, comp, comp_pb=None):
    """the invariants of the drafted entries (also the CPU dry run of the launcher)"""
    for B, name in BASES.items():
        e = entries[name + "_pone"]
        base = entries[name]
        dms = e["device_model_spec"]
        composed = composed_for(comp, B, envs[B])
        for blk in (e["env_vars"], dms["env_vars"]):
            for k, v in envs[B].items():
                if k not in PONE and k not in PONE_P and k not in REL7_PREFILL_OFF and k not in composed:
                    assert blk[k] == v, (name, k, blk.get(k), v)
            want = dict(composed)
            want.update(PONE)
            want.update(PONE_P)
            want.update({k: composed[k] for k in ("DS41_ENGRAM_TABLE", "DS41_ENGRAM_PREPACK") if k in composed})  # (Engram sharing's forces)
            for k, v in want.items():
                assert blk[k] == v, (name, k, blk.get(k), v)
            for k, v in comp["required"].items():  # (pone_wire.check_env refuses any other value)
                assert blk[k] == v, (name, k, blk.get(k), v)
            assert blk.get("DSV41_APC_PAGED") != "1" or blk["DSV41_PONE_APC"] == "1", name  # (check_env: rel7's PagedApc cannot run next to P)
            assert blk.get("DS41_ROPE_SRC") != "rel7" or blk.get("DSV41_ROPE_SHARD") == "0", name
            assert blk.get("PONE_STORE_CARRY_SRC") != "ring", name
            assert "DSV41_PONE_IMAGES" not in blk and "P_VIS" not in blk, name  # (Phase A: images refused)
            assert "BRINGUP_SPEC" not in blk and "TT_METAL_HOME" not in blk, name  # (tree paths: the launch sets them; the catalog would override the container env)
            for k in REL7_PREFILL_OFF:
                assert blk[k] == "0", (name, k)
        assert set(e["env_vars"]) - set(dms["env_vars"]) == set(base["env_vars"]) - set(base["device_model_spec"]["env_vars"]), name
        assert "TT_METAL_KERNEL_PATH" not in dms["env_vars"], name  # (the B=16 t16 overlay is image-only, old tt-metal: dropped by the env file)
        va = dms["vllm_args"]
        assert va["max_num_batched_tokens"] == str(CHUNK) and int(va["long_prefill_token_threshold"]) == CHUNK, name
        assert json.loads(va["additional_config"])["tt"]["num_command_queues"] == NCQ and dms["override_tt_config"]["num_command_queues"] == NCQ
        assert e["impl"]["impl_id"] == name + "_pone" and not dms["default_impl"], name
        assert va["max_num_seqs"] == base["device_model_spec"]["vllm_args"]["max_num_seqs"] == str(B), name
        pb = entries[name + "_pone_pb"]
        composed_pb = composed_for(comp_pb or comp, B, envs[B], "b", PONE_PB)
        for blk in (pb["env_vars"], pb["device_model_spec"]["env_vars"]):
            for k, v in dict(composed_pb, **PONE_PB).items():
                assert blk[k] == v, (name, "pb", k, blk.get(k))
            if comp_pb:  # (the Phase B switches wire composes under PONE_WIRE_RESUME=1, and the always-on store flags)
                for k, v in (("DS41_HISTORY_SRC", "view"), ("DS41_INDEX_K_SOURCE", "store"), ("PONE_STORE_RESUME", "1"), ("PONE_STORE_SWITCH_HALO", "1"),
                             ("PONE_TAIL_RESUME_B", "1"), ("PONE_STORE_IDS_DATA", "1"), ("PONE_STORE_KEY_IDS", "refresh"),
                             ("PONE_STORE_CARRY_BATCH", "1"), ("PONE_STORE_LOAD_BATCH", "1"), ("DSV41_PONE_APC", "1")):
                    assert blk.get(k) == v, (name, "pb", k, blk.get(k))
            for k in PB_DROP:
                assert blk.get(k) == envs[B].get(k), (name, "pb", k, blk.get(k))
            for k, v in comp["required"].items():
                assert blk[k] == v, (name, "pb", k)
            assert blk["DSV41_PONE"] == "1" and blk["PONE_TAIL_STAIR"] == "split", name
            assert blk.get("DSV41_VISION") == "1" and blk["DSV41_PONE_IMAGES"] == "1" and blk["P_VIS"] == "1", name  # (images on P: check_env's rule)
        assert pb["impl"]["impl_id"] == name + "_pone_pb" and not pb["device_model_spec"]["default_impl"], name
        for ent in (e, pb):  # (placement: ctx at B=16, count (unset) at B=8)
            for blk in (ent["env_vars"], ent["device_model_spec"]["env_vars"]):
                assert blk.get("DSV41_PONE_PLACEMENT") == PONE_BY_B.get(B, {}).get("DSV41_PONE_PLACEMENT"), (name, blk.get("DSV41_PONE_PLACEMENT"))
        assert base["device_model_spec"]["env_vars"].get("DSV41_PONE") is None, name  # (the rel7 entries are untouched)
    return True


def main(src, env_dir, dst, composed, do_check=False, composed_pb=None):
    d = json.load(open(src))
    entries = d["model_specs"][MODEL]["BLACKHOLE_GALAXY"]["vLLM"]
    envs = {B: read_env(os.path.join(env_dir, f"pone_b{B}_1m.env")) for B in BASES}
    comp = json.load(open(composed))
    comp_pb = json.load(open(composed_pb)) if composed_pb else None
    for B, name in BASES.items():
        entries[name + "_pone"] = make_entry(entries[name], B, envs[B], comp)
        entries[name + "_pone_pb"] = make_entry(entries[name], B, envs[B], comp, phase="b", comp_pb=comp_pb)
    if do_check:
        check(entries, envs, comp, comp_pb)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    with open(dst, "w") as f:
        json.dump(d, f, indent=1)
    print(f"wrote {dst}: {', '.join(n + sfx for n in BASES.values() for sfx in ('_pone', '_pone_pb'))}" + (" (checked)" if do_check else ""))


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--composed" not in argv:
        sys.exit("--composed <composed.json> is required (relpf/pone/audit_sched/drivers/dump_composed.py)")
    i = argv.index("--composed")
    comp_path = argv[i + 1]
    del argv[i : i + 2]
    pb_path = None
    if "--composed-pb" in argv:
        j = argv.index("--composed-pb")
        pb_path = argv[j + 1]
        del argv[j : j + 2]
    if "--pb-share-composed" in argv:  # (Engram sharing on the image entries as wire composes it: a head where P_VIS works with the shared table)
        PONE_PB.pop("DSV41_PONE_ENGRAM_SHARE", None)
    a = [x for x in argv if not x.startswith("--")]
    main(*a[:3], comp_path, do_check="--check" in argv, composed_pb=pb_path)
