# DeepSeek-V4.1-Flash 0.25.0 (rel6) on a Blackhole Galaxy: build the image

The release image is a thin layer over the 0.24.0 release image. This guide reproduces that layer (route A, the route we built and verified) and describes the from-source alternative (route B, not run by us). To run the image follow [GETTING_STARTED.md](GETTING_STARTED.md) with `IMG` set to the image you build.

Release image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.25.0-b5fecba-c82da22`, tagged from the local build `dsv41-flash-local:rel6-b5fecbaade7-c82da22-5e13a0327` (image id `sha256:ddb441207b25f26fabccc164e0147d1d26ad680eaf81a6466a3cfd8498f6e9fe`). An earlier tag `dsv41-flash-local:rel6-b5fecbaade7-c82da22-f8f6c6048` (id `26e75552...`) differs from it only in the baked catalog (no kernel overlay in the B=16 entry); it is kept for the stock-kernel comparison measurements.

## 1. Repositories and commits (all local branches, nothing pushed)

| repo | branch | commit | what it contributes |
|---|---|---|---|
| tt-metal | `ssinghal/dsv4p1-release-0.25.0` | `b5fecbaade7` | the 0.24.0 release tree (`ssinghal/dsv4p1-release-0.24.0` `ae02574bb01`) + three C++ commits for the MoE combine mux L1 guard (`e836c698368`, `a534d5f6643`, `d97e92f91ab`, cherry-picked from `ssinghal/hy4-preview-b46`) + the model directory of `ssinghal/dsv4p1-dsP` `feaf5fff956` (tree-identical: `git rev-parse <dsP>:models/demos/blackhole/deepseek_v41_flash` equals the same path in `b5fecbaade7`) |
| vllm-tt-plugin | `ssinghal/dsv4p1-release-0.25.0` | `c82da22` | `src/vllm_tt_plugin` = the `wt/ds_dsP_plugin` tree `9e7d647` (= plugin `44b25a7` without the four tracked `__pycache__/*.pyc` files, removed in `9e7d647`) on top of `ssinghal/dsv4p1-release-0.24.0` `a8962b0` |
| tt-inference-server | `ssinghal/dsv4p1-release-0.25.0` | `5e13a0327` (image build input: catalog with the B=16 overlay; `f8f6c6048` was the earlier stock-kernel catalog), documents in the commits after it | catalog `release/dsv41_flash_rel6/model_spec.json`, generator `scripts/dsv41_make_rel6_catalog.py`, layer script `scripts/dsv41_build_rel6_layer.sh`, `agentx_metrics.py` as in the 0.24.0 image |

The `wt/ds_dsP` branch itself is untouched. A new tt-metal branch was used because `ssinghal/dsv4p1-dsP` is based on `7717738ffdb` and does not contain the release C++ (`c2f3ab1725c`, in `ae02574bb01`).

## 2. Route A: layer over the 0.24.0 release image (verified)

Requirements: Docker, git, the 0.24.0 release image (`ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.24.0-7717738-480cb72`, image id `9579b67b905a`; this is the image with the scheduler and `agentx_metrics.py` fixes. An older local image with id `13cc5087d5f7` carries the same tag on some of our hosts: do not use it as the base), and the prebuilt mux-guard libraries (section 3). No device needed.

```bash
export WORK=$HOME/dsv41-rel6 && mkdir -p $WORK && cd $WORK
git clone --branch ssinghal/dsv4p1-release-0.25.0 https://github.com/tenstorrent/tt-metal.git          # tt-metal b5fecbaade7
git clone --branch ssinghal/dsv4p1-release-0.25.0 https://github.com/tenstorrent/vllm-tt-plugin.git     # plugin c82da22
git clone --branch ssinghal/dsv4p1-release-0.25.0 https://github.com/tenstorrent/tt-inference-server.git # tt-inference-server (5e13a0327 + docs)
# (these branches are local only at the time of writing; use your local clones/worktrees)
export TT_METAL_DIR=$WORK/tt-metal PLUGIN_DIR=$WORK/vllm-tt-plugin TTIS_DIR=$WORK/tt-inference-server
git -C $TT_METAL_DIR rev-parse --short=11 HEAD   # b5fecbaade7
git -C $PLUGIN_DIR rev-parse --short=7 HEAD      # c82da22
export BASE=ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.24.0-7717738-480cb72
export LIBS_DIR=<directory with _ttnncpp.so and _ttnn.so of section 3>
cd $WORK && $TTIS_DIR/scripts/dsv41_build_rel6_layer.sh        # prints BUILT dsv41-flash-local:rel6-<tt-metal sha>-<plugin sha>-<tis sha>
```

The script exports the committed model directory and plugin source (`git ls-files`, no bytecode), copies the catalog `release/dsv41_flash_rel6/model_spec.json` to `/home/container_app_user/model_specs/model_spec.json`, writes `BUILD_INFO` and `GIT_SHA`, copies the mux-guard libraries over the base image's, rebuilds `tt/t16_kernels/final` (the `sdpa` and `state2` overlays, as in the 0.24.0 image; the B=16 catalog entries select it with `TT_METAL_KERNEL_PATH`, the B=8 entries do not, see RELEASE_NOTES.md) and tags the result. The tag carries the tt-inference-server commit that was checked out when you built (`5e13a0327` for our image; a later docs commit gives another tag but the same layer).

The catalog is generated, not hand-edited (B=8 entries: overlay path removed; B=16 entries: the overlay path of the 0.24.0 catalog is kept): `python3 scripts/dsv41_make_rel6_catalog.py release/dsv41_flash_img5/model_spec.json release/dsv41_flash_rel6/model_spec.json` reproduces it byte for byte.

## 3. The mux-guard libraries
The stack uses `TT_MOE_MUX_L1_FIT_Q=32768` (MoE combine fabric-mux L1 guard, C++). The libraries were built incrementally with ninja (about 40 s) in a tree extracted from the 0.24.0 image with the three guard commits applied (record: `program/product-integ/RESULT_B46.md`). They are valid only for this base image. Copies with checksums are in `libs_mux_guard/` next to this file:

```
94fe3c5f7023733521e15fbf...  _ttnncpp.so  (68,161,568 bytes)
3cb6080b7db0999414fc6dbd...  _ttnn.so     (21,793,600 bytes)
```
(full sha256 in `libs_mux_guard/SHA256SUMS`). In the image they sit at `/home/container_app_user/tt-metal/build_Release/lib/_ttnncpp.so` and `/home/container_app_user/tt-metal/ttnn/ttnn/_ttnn.so`.

## 4. Check the image

```bash
IMG=<the tag printed in step 2>
# 4.1 build record
docker run --rm --entrypoint cat $IMG /home/container_app_user/BUILD_INFO
# 4.2 every tracked model file and plugin source file equals the repo (sha256 list made from the clones, verified inside the image)
M=models/demos/blackhole/deepseek_v41_flash
( cd $TT_METAL_DIR && git ls-files $M | xargs sha256sum ) > $WORK/model.sha
( cd $PLUGIN_DIR && git ls-files src/vllm_tt_plugin | xargs sha256sum ) > $WORK/plugin.sha
docker run --rm -v $WORK:/chk:ro --entrypoint bash $IMG -c '
cd /home/container_app_user/tt-metal && sha256sum -c --quiet /chk/model.sha && echo MODEL_FILES_MATCH
cd /home/container_app_user/vllm-tt-plugin && sha256sum -c --quiet /chk/plugin.sha && echo PLUGIN_FILES_MATCH
cd /home/container_app_user/tt-metal && sha256sum build_Release/lib/_ttnncpp.so ttnn/ttnn/_ttnn.so'
# 4.3 the catalog is the release catalog
docker run --rm --entrypoint cat $IMG /home/container_app_user/model_specs/model_spec.json | cmp - $TTIS_DIR/release/dsv41_flash_rel6/model_spec.json && echo CATALOG_MATCH
# 4.4 client environment and imports
docker run --rm --entrypoint bash $IMG -c 'cd /home/container_app_user/tt-inference-server && ls -A .workflow_venvs && .workflow_venvs/.venv_agentic_traces/bin/python -c "import aiperf; print(aiperf.__version__)"; source $PYTHON_ENV_DIR/bin/activate && python -c "import ttnn, vllm; print(vllm.__version__)"'
```
Expected: `MODEL_FILES_MATCH`, `PLUGIN_FILES_MATCH` (the model directory in the image has 9 more files than the git list: the `t16_kernels/final` overlay, selected by the B=16 catalog entries), `CATALOG_MATCH`, the two library hashes starting `94fe3c5f70237335` and `3cb6080b7db09994`, aiperf `0.12.0`, vllm `0.31.0`.

## 5. Route B: build everything from source (not run by us)
Clone the three branches above and follow the 0.24.0 guide (`image5_release/BUILD_FROM_SOURCE.md`, steps 1 to 5: `scripts/build_local_dsv41_image.sh` builds the toolchain image, compiles tt-metal and ttnn from the 0.25.0 branch, which includes the mux guard, and installs the plugin; step 4 there adds the AgentX client environment), then run the layer script of route A with `BASE` set to that image and without `LIBS_DIR` (the guard is then compiled in). The catalog step of the old guide is replaced by the layer script. The libraries of such a build are functionally equivalent to, but not byte-identical with, the ones in `libs_mux_guard/`; we did not verify this route.
