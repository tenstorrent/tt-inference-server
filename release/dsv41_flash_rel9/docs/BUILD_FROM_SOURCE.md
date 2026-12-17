# DeepSeek-V4.1-Flash 0.28.1 (rel9.1) on a Blackhole Galaxy: build the image from source

Build the server image from the three release branches, then run it with [GETTING_STARTED.md](GETTING_STARTED.md).

## 1. Branches

All three repositories are on GitHub under `tenstorrent`. tt-metal and tt-inference-server use branch `ssinghal/dsv4.1-rel9.1`; the plugin is unchanged since 0.28.0 and stays on `ssinghal/dsv4.1-rel9`:

| repo | branch |
|---|---|
| [tt-metal](https://github.com/tenstorrent/tt-metal) | `ssinghal/dsv4.1-rel9.1` |
| [vllm-tt-plugin](https://github.com/tenstorrent/vllm-tt-plugin) | `ssinghal/dsv4.1-rel9` |
| [tt-inference-server](https://github.com/tenstorrent/tt-inference-server) | `ssinghal/dsv4.1-rel9.1` |

## 2. Build the image

The published 0.28.1 image was made by replacing the changed files in the 0.28.0 image (0.28.0's build inputs were gone); the source tree it holds is the same as these branches, so a build from source gives the same files under a different image id.

Requirements:
- A Linux x86-64 host with Docker (with the buildx plugin), git and python3. The build needs no Tenstorrent device.
- Network access to github.com, ghcr.io, PyPI and download.pytorch.org.
- At least 150 GB free under Docker's data root [E]. Docker keeps the toolchain image, the build layers and the final image.

```bash
SRC=$HOME/dsv41-src
mkdir -p $SRC && cd $SRC
git clone --recurse-submodules -b ssinghal/dsv4.1-rel9.1 https://github.com/tenstorrent/tt-metal.git
git clone -b ssinghal/dsv4.1-rel9 https://github.com/tenstorrent/vllm-tt-plugin.git
git clone -b ssinghal/dsv4.1-rel9.1 https://github.com/tenstorrent/tt-inference-server.git

cd $SRC/tt-inference-server
TT_METAL_DIR=$SRC/tt-metal PLUGIN_DIR=$SRC/vllm-tt-plugin TTIS_DIR=$SRC/tt-inference-server CTX_ROOT=$SRC/ctx \
MODEL_SPEC_JSON=release/dsv41_flash_rel9/model_spec.json \
  scripts/build_local_dsv41_image.sh
```

The script runs three steps:
1. It exports the committed files of the three checkouts into a build context under `$CTX_ROOT`. Uncommitted changes are not included.
2. It builds the toolchain image from tt-metal's `dockerfile/` as `tt-metalium-ci-build:local-<tt-metal sha>`. This step is skipped when that image already exists.
3. It builds the server image with `vllm-tt-metal/vllm.tt-metal.local.Dockerfile`:
   - compiles tt-metal and ttnn;
   - installs vLLM and the plugin;
   - bakes in the release catalog `release/dsv41_flash_rel9/model_spec.json`, which holds the `--impl` entries for B=4, B=8 and B=16;
   - bakes in the AgentX client environment.

The last line it prints is `BUILT dsv41-flash-local:<tag>`. The tag is made of the three commits: tt-metal (11 characters), tt-inference-server (8) and the plugin (7). The image records the full commits in `/home/container_app_user/BUILD_INFO`.

Optional settings:
- `BUILD_JOBS`: compile jobs, default 16.
- `BASE_TAG`: reuse a toolchain image you already have.
- `REUSE_CTX=1`: reuse the exported context to resume after a failed build.

## 3. Run the image

Follow [GETTING_STARTED.md](GETTING_STARTED.md) with `IMG` set to the image you built:

```bash
IMG=dsv41-flash-local:<tag>      # the tag printed on the BUILT line
```

The server command, the AgentX client and the operations notes there apply unchanged.
