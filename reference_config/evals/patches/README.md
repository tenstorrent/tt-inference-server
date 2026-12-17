# Patches for pinned eval repositories

`workflows/workflow_venvs.py` pins each third-party eval repository to a revision and discards local edits on
every run. `DEFAULT_PINNED_REPO_PATCHES` in that file names the patch applied on top of the pinned revision by
default; `TT_PINNED_REPO_PATCH_<DIRNAME>` names another one (a relative path is taken from this repository's
root), and set to an empty value it applies none.

| Patch | Applies to | What it does | How to use |
|---|---|---|---|
| `harbor_exec_stream_ping_10s.patch` | Harbor (`tenstorrent/harbor`, branch `tt-inference-server`) | Pings an otherwise-silent Kubernetes exec stream every 10 s instead of 30 s, well inside the cluster route's 30 s idle timeout, so long agent commands keep their stream. | Applied by default. |
