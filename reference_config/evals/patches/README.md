# Patches for pinned eval repositories

`workflows/workflow_venvs.py` pins each third-party eval repository to a revision and discards local edits on
every run. `DEFAULT_PINNED_REPO_PATCHES` in that file names the patch applied on top of the pinned revision by
default; `TT_PINNED_REPO_PATCH_<DIRNAME>` names another one (a relative path is taken from this repository's
root), and set to an empty value it applies none.
