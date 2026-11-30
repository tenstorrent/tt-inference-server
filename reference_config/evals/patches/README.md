# Patches for pinned eval repositories

`workflows/workflow_venvs.py` pins each third-party eval repository to a revision and discards local edits on
every run. `DEFAULT_PINNED_REPO_PATCHES` in that file names the patch applied on top of the pinned revision by
default; `TT_PINNED_REPO_PATCH_<DIRNAME>` names another one (a relative path is taken from this repository's
root), and set to an empty value it applies none.

| Patch | Applies to | What it does | How to use |
|---|---|---|---|
| `harbor_tau3_preserve_reasoning.patch` | Harbor (`tenstorrent/harbor`, branch `tt-inference-server`) | The tau3 agent sends an assistant turn's `reasoning_content` back with the history when `TAU3_AGENT_PRESERVE_REASONING=1`, as Kimi K3 / K3.1 expect. Off by default, so other models' histories are unchanged. | Applied by default. The Kimi-K3.1 tau3 tasks set `TAU3_AGENT_PRESERVE_REASONING=1` in their `agent_env`; for another model, set it there or in the environment. |
