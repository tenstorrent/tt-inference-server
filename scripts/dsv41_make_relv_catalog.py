#!/usr/bin/env python3
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Derive the DeepSeek-V4.1-Flash opt-stack catalog from the rel8 catalog: the kept decode levers become the defaults of the release entries.

usage: dsv41_make_relv_catalog.py <rel8 catalog> <levers.json> <out model_spec.json> [--check]

levers.json: {"entries": {<entry name>: {<env key>: <value>, ...}, ...}, "note": <one line>, "files": {<repo path>: <sha256>, ...},
              "release_version": <optional: the catalog's release_version, e.g. "0.28.0" for rel9; absent = the rel8 catalog's>,
              "vllm_args": <optional: {<entry name>: {<vLLM arg>: <value>, ...}, ...}, e.g. the tool-call / reasoning parser names>}
Each listed key is set in the entry's env_vars and in device_model_spec.env_vars: the server's launcher merges both and applies them over the
container env, so a customer launch needs no -e flag. A "vllm_args" key is set in the entry's device_model_spec.vllm_args, which the launcher
turns into the vLLM server's command line. metadata.opt of each changed entry carries the note. Nothing else in the catalog changes,
except release_version when levers.json sets it.
An env value under /home/container_app_user/tt-inference-server/ names a file of this repo baked into the image (e.g. the MoE replica table): it
must be listed in "files" with its sha256, and the file here must have that sha256.
--check: regenerates and compares with <out>, and asserts that the only differences to the rel8 catalog are the listed keys (env and
vllm_args), metadata.opt and the optional release_version.
"""

import copy
import hashlib
import json
import os
import sys

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
TTIS_IN_IMAGE = "/home/container_app_user/tt-inference-server/"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def vllm(d):
    return d["model_specs"][MODEL]["BLACKHOLE_GALAXY"]["vLLM"]


def env_blocks(e):
    return e["env_vars"], e["device_model_spec"]["env_vars"]


def build(rel8_path, levers):
    d = json.load(open(rel8_path))
    if "release_version" in levers:
        d["release_version"] = levers["release_version"]
    v = vllm(d)
    for name, env in levers["entries"].items():
        assert name in v, f"{name} is not an entry of {rel8_path}"
        for blk in env_blocks(v[name]):
            for k, x in env.items():
                assert isinstance(x, str), f"{name}: {k} must be a string"
                blk[k] = x
        v[name]["metadata"] = dict(v[name].get("metadata") or {}, opt=levers["note"])
    for name, args in levers.get("vllm_args", {}).items():
        assert name in levers["entries"], (
            f"vllm_args of {name}: not an entry of levers.json"
        )
        for k, x in args.items():
            assert isinstance(x, str), f"{name}: vllm_args {k} must be a string"
            v[name]["device_model_spec"]["vllm_args"][k] = x
    return d


def check(rel8_path, levers, out, d):
    o = json.load(open(out))
    assert o == d, f"{out} is not the regeneration of {rel8_path} + the levers"
    base = json.load(open(rel8_path))
    a, b = copy.deepcopy(base), copy.deepcopy(o)
    if "release_version" in levers:
        assert b["release_version"] == levers["release_version"], (
            f"release_version {b['release_version']}, levers.json sets {levers['release_version']}"
        )
        b["release_version"] = a["release_version"]
    for name, env in levers["entries"].items():
        ea, eb = vllm(a)[name], vllm(b)[name]
        for ba, bb in zip(env_blocks(ea), env_blocks(eb)):
            changed = {k for k in set(ba) | set(bb) if ba.get(k) != bb.get(k)}
            assert changed <= set(env), (
                f"{name}: unexpected env change {sorted(changed - set(env))}"
            )
            assert all(bb[k] == x for k, x in env.items()), (
                f"{name}: a lever value is not applied"
            )
            for k in env:
                ba.pop(k, None)
                bb.pop(k, None)
        eb["metadata"].pop("opt")
        va, vb = (
            ea["device_model_spec"]["vllm_args"],
            eb["device_model_spec"]["vllm_args"],
        )
        want = levers.get("vllm_args", {}).get(name, {})
        changed = {k for k in set(va) | set(vb) if va.get(k) != vb.get(k)}
        assert changed <= set(want), (
            f"{name}: unexpected vllm_args change {sorted(changed - set(want))}"
        )
        assert all(vb[k] == x for k, x in want.items()), (
            f"{name}: a vllm_args value is not applied"
        )
        for k in want:
            va.pop(k, None)
            vb.pop(k, None)
    assert a == b, (
        "the catalog differs from the rel8 catalog outside the lever keys and metadata.opt"
    )
    files = levers.get("files", {})
    for name, env in levers["entries"].items():
        for k, x in env.items():
            if x.startswith(TTIS_IN_IMAGE):
                rel = x[len(TTIS_IN_IMAGE) :]
                assert os.path.isfile(os.path.join(REPO, rel)), (
                    f"{name}: {k}={x} is not a file of this repo"
                )
                assert rel in files, (
                    f"{name}: {k}={x} has no sha256 in levers.json files"
                )
    for rel, sha in files.items():
        with open(os.path.join(REPO, rel), "rb") as f:
            got = hashlib.sha256(f.read()).hexdigest()
        assert got == sha, f"{rel}: sha256 {got}, levers.json pins {sha}"
    n = {name: len(env) for name, env in levers["entries"].items()}
    nv = {name: len(x) for name, x in levers.get("vllm_args", {}).items()}
    print(
        f"RELV_CATALOG_OK {out}: release_version {o['release_version']}; lever keys per entry {n}; vllm_args per entry {nv}; pinned files {len(files)}"
    )


def main():
    args = [a for a in sys.argv[1:] if a != "--check"]
    rel8_path, levers_path, out = args
    levers = json.load(open(levers_path))
    d = build(rel8_path, levers)
    if "--check" in sys.argv:
        check(rel8_path, levers, out, d)
    else:
        with open(out, "w") as f:
            json.dump(d, f, indent=1)
            f.write("\n")
        check(rel8_path, levers, out, d)


if __name__ == "__main__":
    main()
