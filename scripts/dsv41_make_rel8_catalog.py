#!/usr/bin/env python3
"""Derive the DeepSeek-V4.1-Flash rel8 catalog (P-only prefill inside rel7, "pone") from the pone share-composed catalog.

usage: dsv41_make_rel8_catalog.py <in catalog (share-composed)> <in catalog with Engram share off, or - (no fallback entry)> <out model_spec.json> [--check]

Release entries (the two production configs, 1M context per user):
  deepseek_v41_flash_b8_1m_pone_pb   (--impl deepseek-v41-flash-b8-1m-pone-pb)   Engram sharing ON (from the share catalog)
  deepseek_v41_flash_b16_1m_pone_pb  (--impl deepseek-v41-flash-b16-1m-pone-pb)  Engram sharing ON (from the share catalog)
Changes on those two entries, both env blocks (entry level and device_model_spec level), everything else copied unchanged:
  PONE_RESUME_ALIGN=1   resume alignment (default off in code): the validated served runs (g4c_b16_44) passed it as container env; the baked
                        image must run it from the catalog
  BRINGUP_SPEC=<image tree>/models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec_p7pfab_4x8.yaml
                        P's spec inside the image (the served runs pointed it at the mounted tree; the tree is baked now)
  BRINGUP_RESULTS_DIR=/tmp/bringup_results
                        where P's bringup metrics (core/metrics.record, called by batch.shared_model at model load) are written. The default is
                        <tree>/generated/bringup_adhoc, which is owned by container_app_user (uid 15863) in the image; the server runs as
                        --user $(id -u):$(id -g) (GETTING_STARTED), so the first boot of the baked tree (rel8 b8, 12-05 10:59Z) died at load with
                        PermissionError on generated/bringup_adhoc/adhoc.<pid>.tmp. /tmp is writable for any uid
  metadata.rel8         one-line note
A key the input entry already sets to the rel8 value (e.g. PONE_RESUME_ALIGN=1 in sched's c9 catalogs) is left as it is.
  TT_METAL_CACHE=/cache/kernels  OVERRIDDEN (coordinator 12-04): the shipped value rel7 used; sched's run catalogs carry a per-tree JIT dir
                        (/cache/kernels_<tree>) that must not ship
Fallback entry (optional, second argument not '-'; coordinator 12-04: if a B=8 gate fails because of Engram sharing, boot the share-off B=8 entry):
  deepseek_v41_flash_b8_1m_pone_pb_noshare (--impl deepseek-v41-flash-b8-1m-pone-pb-noshare) = the B=8 _pone_pb entry of the share-off catalog,
  which differs from the share entry ONLY in DS41_ENGRAM_TABLE (resident) and DSV41_PONE_ENGRAM_SHARE (0) (asserted), + the rel8 env above.
  Needs ~430-440 GB host RAM (no container memory cap below that).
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
ENTRIES = ("deepseek_v41_flash_b8_1m_pone_pb", "deepseek_v41_flash_b16_1m_pone_pb")
FB_SRC = "deepseek_v41_flash_b8_1m_pone_pb"
OVERRIDE = {"TT_METAL_CACHE": "/cache/kernels"}  # (replaces the input's value whatever it is)
FB = "deepseek_v41_flash_b8_1m_pone_pb_noshare"
FB_IMPL = "deepseek-v41-flash-b8-1m-pone-pb-noshare"
FB_DIFF = {"DS41_ENGRAM_TABLE", "DSV41_PONE_ENGRAM_SHARE"}
NOTE = "rel8 release entry: P-only prefill inside rel7 (pone); PONE_RESUME_ALIGN=1 + BRINGUP_SPEC (image tree) + BRINGUP_RESULTS_DIR (/tmp) added by dsv41_make_rel8_catalog.py"
FB_NOTE = "rel8 fallback (Engram sharing OFF, ~430-440 GB host RAM): the share-off B=8 _pone_pb entry + the rel8 env; use only if the share entry fails"


def vllm(d):
    return d["model_specs"][MODEL]["BLACKHOLE_GALAXY"]["vLLM"]


def add_rel8(e, note):
    for env in (e["env_vars"], e["device_model_spec"]["env_vars"]):
        for k, v in REL8.items():
            assert env.get(k) in (None, v), f"{e['impl']['impl_id']}: {k} already set to {env.get(k)!r}"
            env[k] = v
        for k, v in OVERRIDE.items():
            env[k] = v
    e["metadata"] = dict(e.get("metadata") or {}, rel8=note)


def build(share_path, noshare_path):
    d = json.load(open(share_path))
    v = vllm(d)
    for name in ENTRIES:
        add_rel8(v[name], NOTE)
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
    s = vllm(json.load(open(share_path)))
    for name in ENTRIES:
        e = vllm(o)[name]
        for blk, base in ((e["env_vars"], s[name]["env_vars"]), (e["device_model_spec"]["env_vars"], s[name]["device_model_spec"]["env_vars"])):
            want = dict(REL8, **OVERRIDE)
            assert all(blk[k] == val for k, val in want.items())
            extra = {k for k in set(blk) | set(base) if blk.get(k) != base.get(k)}
            assert extra == {k for k in want if base.get(k) != want[k]}, f"{name}: unexpected env change {sorted(extra)}"
    others = {k for k in set(vllm(o)) | set(s) if k not in ENTRIES and k != FB and vllm(o).get(k) != s.get(k)}
    assert not others, f"entries changed that rel8 does not touch: {sorted(others)}"
    assert (FB in vllm(o)) == (noshare_path != "-"), "fallback entry presence does not match the arguments"
    print(f"CHECK OK: {', '.join(ENTRIES)}{' + ' + FB if FB in vllm(o) else ' (no fallback entry)'}; rel8 env {REL8}, overridden {OVERRIDE}")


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
