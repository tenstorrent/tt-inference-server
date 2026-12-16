# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# ruff: noqa: E401, E701, E702, E741  (vendored compact client, kept as ported)
"""Video-MME (lmms-lab/Video-MME at a pinned revision): the test parquet and the videos named in a sha256 list.
Downloads the video chunk zips given, extracts only the listed videos into ROOT/data/, deletes each zip, then the
caller checks ROOT/data against the list (sha256sum -c). Chunks whose listed videos are all present are skipped.
usage: vmme_fetch.py ROOT REVISION SHA256_LIST CHUNK...   (HF_TOKEN from the environment: the dataset is gated)"""

import os, sys, zipfile
from huggingface_hub import hf_hub_download

root, rev, lst, chunks = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
want = {l.split()[1] for l in open(lst) if l.strip()}
os.makedirs(f"{root}/data", exist_ok=True)
hf_hub_download(
    "lmms-lab/Video-MME",
    "videomme/test-00000-of-00001.parquet",
    repo_type="dataset",
    revision=rev,
    local_dir=root,
)
for c in chunks:
    missing = want - set(os.listdir(f"{root}/data"))
    if not missing:
        break
    st = os.statvfs(root)
    if (
        st.f_bavail * st.f_frsize
        < float(os.environ.get("VMME_MIN_FREE_GB", "30")) * 1e9
    ):
        sys.exit(f"STOP: free disk under {os.environ.get('VMME_MIN_FREE_GB', '30')} GB")
    z = hf_hub_download(
        "lmms-lab/Video-MME",
        f"videos_chunked_{c}.zip",
        repo_type="dataset",
        revision=rev,
        local_dir=root,
    )
    with zipfile.ZipFile(z) as zf:
        got = 0
        for n in zf.namelist():
            b = os.path.basename(n)
            if b in missing:  # flat into data/, whatever the zip's folder
                with zf.open(n) as src, open(f"{root}/data/{b}.part", "wb") as dst:
                    while ch := src.read(1 << 20):
                        dst.write(ch)
                os.replace(f"{root}/data/{b}.part", f"{root}/data/{b}")
                got += 1
    os.remove(z)
    print(f"chunk {c}: {got} listed videos extracted", flush=True)
left = want - set(os.listdir(f"{root}/data"))
print(f"{len(want) - len(left)} of {len(want)} listed videos present")
sys.exit(1 if left else 0)
