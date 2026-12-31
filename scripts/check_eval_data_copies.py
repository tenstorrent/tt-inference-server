#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Check that each eval dataset's public copy gives a run the same data as its
internal one, at the revisions CI pins (test_module/_test_common/eval_datasets.py).

Needs a Hugging Face token that reads both copies (HF_TOKEN or ``hf auth login``).

1. Files (always): every file both copies have is identical, by the hash
   Hugging Face records for it, so nothing is downloaded. A file only the
   internal copy has must be an input the public copy rebuilds (its
   ``cases/inputs.json``) or Wan's legacy COCO clips; a file only the public
   copy has must be its rebuild tooling or licensing.
2. ``--rebuild``: rebuild every input from GEdit-Bench and OmniContext, by
   index, and check each is byte-identical to the internal copy's file.
3. ``--load``: load every image model's dev, ci and all cases through
   image_eval_data.load_cases from each copy, and check the cases and every
   file the eval reads are the same.

    python3 scripts/check_eval_data_copies.py [--rebuild] [--load] [--model ID ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from test_module._test_common import eval_datasets, image_eval_data  # noqa: E402
from test_module._test_common.vbench_i2v import I2V_EVAL_DATA  # noqa: E402

WAN = "wan-ai/wan2.2-i2v-a14b"


# A copy's documentation and tools: a public copy has its own version, and no
# eval reads them.
def is_doc_or_tool(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return path.startswith("tools/") or name in (
        ".gitattributes",
        "README.md",
        "LICENSE",
        "LICENSE.md",
    )


PUBLIC_ONLY = {"cases/inputs.json", "pairs/image_sources.json"}
# Wan's legacy clips made from COCO photos, left out of the public copy.
INTERNAL_ONLY_PREFIXES = ("legacy/coco",)


def datasets() -> dict[str, eval_datasets.EvalDataset]:
    return {**image_eval_data.EVAL_DATA, WAN: I2V_EVAL_DATA}


def listing(copy: eval_datasets.DatasetCopy) -> dict[str, tuple[str, str]]:
    """Each file's content hash at the pinned revision: its LFS sha256, else its git blob id."""
    from huggingface_hub import HfApi
    from huggingface_hub.hf_api import RepoFile

    files = {}
    for entry in HfApi().list_repo_tree(
        copy.repo,
        repo_type="dataset",
        revision=copy.revision,
        recursive=True,
        expand=True,
        token=os.environ.get("HF_TOKEN") or None,
    ):
        if isinstance(entry, RepoFile):
            files[entry.path] = (
                ("sha256", entry.lfs.sha256) if entry.lfs else ("git", entry.blob_id)
            )
    return files


def git_blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def public_inputs(dataset: eval_datasets.EvalDataset) -> dict:
    if not dataset.rebuilds_inputs:
        return {"inputs": {}, "sources": {}}
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        dataset.public.repo,
        "cases/inputs.json",
        repo_type="dataset",
        revision=dataset.public.revision,
        token=os.environ.get("HF_TOKEN") or None,
    )
    return json.loads(Path(path).read_text())


def used_inputs(dataset: eval_datasets.EvalDataset) -> set[str] | None:
    """The inputs the internal copy's cases use, for an image dataset."""
    if not dataset.rebuilds_inputs:
        return None
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        dataset.internal.repo,
        "cases/manifest.json",
        repo_type="dataset",
        revision=dataset.internal.revision,
        token=os.environ.get("HF_TOKEN") or None,
    )
    manifest = json.loads(Path(path).read_text())
    manifest = manifest["cases"] if isinstance(manifest, dict) else manifest
    return {p for case in manifest for p in case.get("images") or []}


def check_files(
    name: str, dataset: eval_datasets.EvalDataset
) -> tuple[list[str], dict]:
    internal, public = listing(dataset.internal), listing(dataset.public)
    spec = public_inputs(dataset)
    rebuilt = set(spec["inputs"])
    used = used_inputs(dataset)
    problems = []
    common = {p for p in internal.keys() & public.keys() if not is_doc_or_tool(p)}
    differ = sorted(p for p in common if internal[p] != public[p])
    problems += [f"differs: {p}" for p in differ]
    only_internal = {
        p for p in internal.keys() - public.keys() if not is_doc_or_tool(p)
    }
    unused = {
        p
        for p in only_internal
        if used is not None and p.startswith("inputs/") and p not in used
    }
    legacy = {p for p in only_internal if p.startswith(INTERNAL_ONLY_PREFIXES)}
    lost = sorted(only_internal - rebuilt - unused - legacy)
    problems += [f"only internal, not rebuilt: {p}" for p in lost]
    if used is not None:
        problems += [
            f"a case's input is neither hosted nor rebuilt: {p}"
            for p in sorted(used - public.keys() - rebuilt)
        ]
    problems += [
        f"rebuilds an input the internal copy lacks: {p}"
        for p in sorted(rebuilt - internal.keys())
    ]
    extra = sorted(
        p
        for p in public.keys() - internal.keys()
        if not is_doc_or_tool(p) and p not in PUBLIC_ONLY
    )
    runs = sorted({"/".join(p.split("/")[:3]) for p in extra})
    print(
        f"{name}: {len(common)} shared data files, {len(common) - len(differ)} identical; "
        f"{len(rebuilt & only_internal)} inputs rebuilt instead of hosted; "
        f"{len(legacy)} legacy and {len(unused)} unused inputs left out; "
        f"{len(extra)} newer files only in the public copy"
        + (f" ({', '.join(runs[:6])})" if runs else "")
    )
    return problems, {"internal": internal, "spec": spec}


def check_rebuild(name: str, internal: dict, spec: dict) -> list[str]:
    if not spec["inputs"]:
        return []
    with tempfile.TemporaryDirectory() as out:
        paths = eval_datasets.rebuild_inputs(spec, spec["inputs"], Path(out))
        problems = []
        for path in paths:
            data = (Path(out) / path).read_bytes()
            kind, want = internal[path]
            got = (
                hashlib.sha256(data).hexdigest()
                if kind == "sha256"
                else git_blob_id(data)
            )
            if got != want:
                problems.append(f"rebuilt input not byte-identical: {path}")
    print(
        f"{name}: {len(paths)} inputs rebuilt, {len(paths) - len(problems)} byte-identical"
    )
    return problems


def loaded(model_id: str, subset: str, copy: str) -> tuple[list[dict], dict[str, str]]:
    os.environ[eval_datasets.COPY_ENV] = copy
    reference = image_eval_data.reference_for(model_id)
    root, cases = image_eval_data.load_cases(model_id, subset, reference)
    paths = {p for case in cases for p in case.get("images") or []}
    paths |= {f"{reference}/{case['case_id']}.png" for case in cases}
    paths |= {
        f"{reference}/{n}" for n in ("index.json", *image_eval_data.REFERENCE_SCORES)
    }
    paths |= {
        image_eval_data.frozen_caption_path(case)
        for case in cases
        if case.get("caption_key")
    }
    hashes = {
        p: hashlib.sha256((root / p).read_bytes()).hexdigest()
        for p in sorted(paths)
        if (root / p).is_file()
    }
    return cases, hashes


def check_load(model_id: str) -> list[str]:
    problems = []
    for subset in image_eval_data.SUBSETS:
        internal = loaded(model_id, subset, "internal")
        public = loaded(model_id, subset, "public")
        if internal[0] != public[0]:
            problems.append(f"{subset}: the cases differ")
        if internal[1] != public[1]:
            differ = sorted(
                p
                for p in internal[1].keys() | public[1].keys()
                if internal[1].get(p) != public[1].get(p)
            )
            problems += [f"{subset}: {p} differs" for p in differ]
        print(
            f"{model_id} {subset}: {len(internal[0])} cases, "
            f"{len(internal[1])} files read, same from both copies: "
            f"{internal == public}"
        )
    os.environ.pop(eval_datasets.COPY_ENV, None)
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--rebuild", action="store_true", help="rebuild every input and compare bytes"
    )
    parser.add_argument(
        "--load", action="store_true", help="load every subset from both copies"
    )
    parser.add_argument("--model", action="append", help="only these model ids")
    args = parser.parse_args(argv)
    problems = {}
    for name, dataset in datasets().items():
        if args.model and name not in args.model:
            continue
        found, data = check_files(name, dataset)
        if args.rebuild:
            found += check_rebuild(name, data["internal"], data["spec"])
        if args.load and name != WAN:
            found += check_load(name)
        if found:
            problems[name] = found
    for name, found in problems.items():
        print(f"\n{name}: {len(found)} problems")
        for problem in found[:50]:
            print(f"  {problem}")
    print("\nAll copies match." if not problems else "\nThe copies differ.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
