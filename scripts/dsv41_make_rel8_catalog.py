#!/usr/bin/env python3
"""Derive the DeepSeek-V4.1-Flash rel8 catalog (P-only prefill inside rel7, "pone") from the pone share-composed catalog.

usage: dsv41_make_rel8_catalog.py <in catalog (share-composed)> <in catalog with Engram share off, or - (no fallback entry)> <out model_spec.json> [--check]

Release entries (the production configs, 1M context per user):
  deepseek_v41_flash_b8_1m_pone_pb   (--impl deepseek-v41-flash-b8-1m-pone-pb)   Engram sharing ON (from the share catalog)
  deepseek_v41_flash_b16_1m_pone_pb  (--impl deepseek-v41-flash-b16-1m-pone-pb)  Engram sharing ON (from the share catalog)
  deepseek_v41_flash_b4_1m_pone_pb   (--impl deepseek-v41-flash-b4-1m-pone-pb)   only when the input has it (scripts/dsv41_make_rel8_b4_input.py adds it to a copy
                                     of the input, derived from the B=8 entry: one user per mesh row)
Changes on those entries, both env blocks (entry level and device_model_spec level), everything else copied unchanged:
  PONE_RESUME_ALIGN=1   resume alignment (default off in code): the validated served runs (g4c_b16_44) passed it as container env; the baked
                        image must run it from the catalog
  BRINGUP_SPEC=<image tree>/models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec_p7pfab_4x8.yaml
                        P's spec inside the image (the served runs pointed it at the mounted tree; the tree is baked now)
  BRINGUP_RESULTS_DIR=/tmp/bringup_results
                        where P's bringup metrics (core/metrics.record, called by batch.shared_model at model load) are written. The default is
                        <tree>/generated/bringup_adhoc, which is owned by container_app_user (uid 15863) in the image; the server runs as
                        --user $(id -u):$(id -g) (GETTING_STARTED), so the first boot of the baked tree (rel8 b8, 12-05 10:59Z) died at load with
                        PermissionError on generated/bringup_adhoc/adhoc.<pid>.tmp. /tmp is writable for any uid
  metadata.pone         replaced by the one-line description of what rel8 runs (DESCRIPTION; the input's note was the pone draft's)
  metadata.rel8         one-line note (how the entry was made)
release_version: REL_VERSION (0.27.2, the rel8 image tag's version; 0.27.0 was the first rel8 push, whose catalog still carried the older entries). The input carries the repo's VERSION file (0.25.0, the version every other
model's catalog entry and unpinned image tag is synthesized from: workflows/model_spec.py VERSION / export_model_specs_json); only this catalog
says 0.27.2, the repo's VERSION file is not touched.
A key the input entry already sets to the rel8 value (e.g. PONE_RESUME_ALIGN=1 in sched's c9 catalogs) is left as it is.
  TT_METAL_CACHE=/cache/kernels  OVERRIDDEN (coordinator 12-04): the shipped value rel7 used; sched's run catalogs carry a per-tree JIT dir
                        (/cache/kernels_<tree>) that must not ship
Fallback entry (optional, second argument not '-'; coordinator 12-04: if a B=8 gate fails because of Engram sharing, boot the share-off B=8 entry):
  deepseek_v41_flash_b8_1m_pone_pb_noshare (--impl deepseek-v41-flash-b8-1m-pone-pb-noshare) = the B=8 _pone_pb entry of the share-off catalog,
  which differs from the share entry ONLY in DS41_ENGRAM_TABLE (resident) and DSV41_PONE_ENGRAM_SHARE (0) (asserted), + the rel8 env above.
  Needs ~430-440 GB host RAM (no container memory cap below that).
Prune + default (user 12-06, "Prune + rel8 default"): the DeepSeek-V4.1-Flash entries of the output are the release entries (+ the fallback when
asked) only; every other DeepSeek-V4.1-Flash entry of the input (rel7 and earlier configs, sched / pone drafts) is dropped, so the image offers what
rel8 verified and nothing else. device_model_spec.default_impl = True on DEFAULT (B=8 _pone_pb: a launch without --impl boots it, see
vllm-tt-metal/src/run_vllm_api_server.py find_default_impl), False on the other kept entries. Other models are copied unchanged.
--check: regenerates and compares with <out>, and asserts the rules above (no other env difference to the input entries).
"""
import copy
import json
import sys

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
IMAGE_TREE = "/home/container_app_user/tt-metal"
REL8 = {
    "PONE_RESUME_ALIGN": "1",
    "BRINGUP_SPEC": IMAGE_TREE + "/models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec_p7pfab_4x8.yaml",
    "BRINGUP_RESULTS_DIR": "/tmp/bringup_results",
}
REQUIRED = ("deepseek_v41_flash_b8_1m_pone_pb", "deepseek_v41_flash_b16_1m_pone_pb")
OPTIONAL = ("deepseek_v41_flash_b4_1m_pone_pb",)  # (released when the input has it)
REL_VERSION = "0.27.2"
FB_SRC = "deepseek_v41_flash_b8_1m_pone_pb"
DEFAULT = "deepseek_v41_flash_b8_1m_pone_pb"  # (default_impl True: the launch without --impl)
OVERRIDE = {"TT_METAL_CACHE": "/cache/kernels"}  # (replaces the input's value whatever it is)
FB = "deepseek_v41_flash_b8_1m_pone_pb_noshare"
FB_IMPL = "deepseek-v41-flash-b8-1m-pone-pb-noshare"
FB_DIFF = {"DS41_ENGRAM_TABLE", "DSV41_PONE_ENGRAM_SHARE"}
NOTE = (
    "rel8 release entry, generated by scripts/dsv41_make_rel8_catalog.py from the input catalog in release/dsv41_flash_rel8/INPUTS: "
    "adds PONE_RESUME_ALIGN=1, BRINGUP_SPEC (the image's tree), BRINGUP_RESULTS_DIR=/tmp/bringup_results, sets TT_METAL_CACHE=/cache/kernels"
)
DESCRIPTION = (
    "rel8 ({v}), B={b} ({u} per mesh row): P-only prefill in the served process (DSV41_PONE=1; 5120-token P chunks, 1024-token lane for short "
    "suffixes), APC on P's state (device paged prefix cache, cross-row hits), srpt prefill scheduling with one prefill slot, max_model_len 1,044,480"
)
FB_NOTE = "rel8 fallback (Engram sharing OFF, ~430-440 GB host RAM): the share-off B=8 _pone_pb entry + the rel8 env; use only if the share entry fails"


def entries(v):
    """the release entries of the input: REQUIRED + the OPTIONAL ones it has"""
    missing = [n for n in REQUIRED if n not in v]
    assert not missing, f"input lacks {missing}"
    return REQUIRED + tuple(n for n in OPTIONAL if n in v)


def description(e):
    b = int(e["device_model_spec"]["vllm_args"]["max_num_seqs"])
    u = b // 4
    return DESCRIPTION.format(v=REL_VERSION, b=b, u=f"{u} user" + ("s" if u > 1 else ""))


def vllm(d):
    return d["model_specs"][MODEL]["BLACKHOLE_GALAXY"]["vLLM"]


def add_rel8(e, note):
    for env in (e["env_vars"], e["device_model_spec"]["env_vars"]):
        for k, v in REL8.items():
            assert env.get(k) in (None, v), f"{e['impl']['impl_id']}: {k} already set to {env.get(k)!r}"
            env[k] = v
        for k, v in OVERRIDE.items():
            env[k] = v
    e["metadata"] = dict(e.get("metadata") or {}, pone=description(e), rel8=note)


def build(share_path, noshare_path):
    d = json.load(open(share_path))
    d["release_version"] = REL_VERSION
    v = vllm(d)
    keep = entries(v)
    for name in keep:
        add_rel8(v[name], NOTE)
    for name in [k for k in v if k not in keep]:
        del v[name]  # (prune: the image offers the release entries only)
    for name in keep:
        v[name]["device_model_spec"]["default_impl"] = name == DEFAULT
    if noshare_path == "-":
        return d
    vn = vllm(json.load(open(noshare_path)))
    # fallback: the share-off B=8 entry, checked to differ from the share entry only by the two Engram keys (both env blocks)
    src, fb = vllm(json.load(open(share_path)))[FB_SRC], copy.deepcopy(vn[FB_SRC])
    for blk in ("env_vars",):
        a, b = src[blk], fb[blk]
        diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
        assert diff == FB_DIFF, f"fallback source differs from the share entry in {sorted(diff)} (expected {sorted(FB_DIFF)})"
    a, b = src["device_model_spec"]["env_vars"], fb["device_model_spec"]["env_vars"]
    diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert diff == FB_DIFF, f"fallback device env differs in {sorted(diff)}"
    assert fb["env_vars"]["DSV41_PONE_ENGRAM_SHARE"] == "0" and fb["env_vars"]["DS41_ENGRAM_TABLE"] == "resident"
    fb["impl"] = dict(fb["impl"], impl_id=FB, impl_name=FB_IMPL)
    fb["model_id"] = f"id_{FB_IMPL}_DeepSeek-V4.1-Flash_blackhole_galaxy"
    fb["device_model_spec"]["default_impl"] = False
    add_rel8(fb, FB_NOTE)
    assert FB not in v
    v[FB] = fb
    return d


def check(share_path, noshare_path, out, d):
    o = json.load(open(out))
    assert o == d, f"{out} is not the regeneration of the inputs"
    assert o["release_version"] == REL_VERSION, o["release_version"]
    s = vllm(json.load(open(share_path)))
    ENTRIES = entries(s)
    assert set(ENTRIES) <= set(vllm(o)), "a release entry is missing"
    for name in ENTRIES:
        e = vllm(o)[name]
        assert e["metadata"]["pone"] == description(e) and e["metadata"]["rel8"] == NOTE, f"{name}: metadata"
        assert "DRAFT" not in json.dumps(e["metadata"]), f"{name}: a draft note survived"
        for blk in ("vllm_args", "override_tt_config"):
            assert e["device_model_spec"][blk] == s[name]["device_model_spec"][blk], f"{name}: device_model_spec.{blk} changed"
        assert e["override_tt_config"] == s[name]["override_tt_config"], f"{name}: override_tt_config changed"
        for blk, base in ((e["env_vars"], s[name]["env_vars"]), (e["device_model_spec"]["env_vars"], s[name]["device_model_spec"]["env_vars"])):
            want = dict(REL8, **OVERRIDE)
            assert all(blk[k] == val for k, val in want.items())
            extra = {k for k in set(blk) | set(base) if blk.get(k) != base.get(k)}
            assert extra == {k for k in want if base.get(k) != want[k]}, f"{name}: unexpected env change {sorted(extra)}"
    kept = set(ENTRIES) | ({FB} if noshare_path != "-" else set())
    assert set(vllm(o)) == kept, f"DeepSeek-V4.1-Flash entries {sorted(vllm(o))} != the release entries {sorted(kept)} (prune)"
    dflt = sorted(k for k, e in vllm(o).items() if e["device_model_spec"].get("default_impl"))
    assert dflt == [DEFAULT], f"default_impl on {dflt}, expected [{DEFAULT}]"
    i = json.load(open(share_path))
    others = {m for m in set(o["model_specs"]) | set(i["model_specs"]) if m != MODEL and o["model_specs"].get(m) != i["model_specs"].get(m)}
    assert not others, f"models changed that rel8 does not touch: {sorted(others)}"
    od, idv = dict(o["model_specs"][MODEL]), dict(i["model_specs"][MODEL])
    od["BLACKHOLE_GALAXY"] = {k: x for k, x in od["BLACKHOLE_GALAXY"].items() if k != "vLLM"}
    idv["BLACKHOLE_GALAXY"] = {k: x for k, x in idv["BLACKHOLE_GALAXY"].items() if k != "vLLM"}
    assert od == idv, "DeepSeek-V4.1-Flash outside BLACKHOLE_GALAXY / vLLM changed"
    pruned = sorted(set(s) - kept)
    assert (FB in vllm(o)) == (noshare_path != "-"), "fallback entry presence does not match the arguments"
    print(
        f"CHECK OK: release_version {REL_VERSION}; {', '.join(ENTRIES)}{' + ' + FB if FB in vllm(o) else ' (no fallback entry)'}; rel8 env {REL8}, overridden {OVERRIDE}; "
        f"metadata.pone = DESCRIPTION; vllm_args / override_tt_config unchanged; default_impl {DEFAULT}; pruned {len(pruned)} input entries; other models unchanged"
    )


def main():
    args = [a for a in sys.argv[1:] if a != "--check"]
    if len(args) != 3:
        sys.exit(__doc__)
    share, noshare, out = args
    d = build(share, noshare)
    if "--check" in sys.argv:
        check(share, noshare, out, d)
        return
    with open(out, "w") as f:
        json.dump(d, f, indent=1)
        f.write("\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
