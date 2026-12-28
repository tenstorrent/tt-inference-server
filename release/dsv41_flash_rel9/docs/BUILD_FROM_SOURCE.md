# DeepSeek-V4.1-Flash 0.30.1 (rel11.1) on a Blackhole Galaxy: build the image from source

Build the server image from the three release branches, then run it with [GETTING_STARTED.md](GETTING_STARTED.md).

## 1. Branches

All three repositories are on GitHub under `tenstorrent`:

| repo | branch |
|---|---|
| [tt-metal](https://github.com/tenstorrent/tt-metal) | `ssinghal/dsv4.1-rel11.1` |
| [vllm-tt-plugin](https://github.com/tenstorrent/vllm-tt-plugin) | `ssinghal/dsv4.1-rel11.1` |
| [tt-inference-server](https://github.com/tenstorrent/tt-inference-server) | `ssinghal/dsv4.1-rel11.1` |

## 2. Build the image

Requirements:
- A Linux x86-64 host with Docker (with the buildx plugin), git and python3. The build needs no Tenstorrent device.
- Network access to github.com, ghcr.io, PyPI and download.pytorch.org.
- At least 150 GB free under Docker's data root. Docker keeps the toolchain image, the build layers and the final image.

```bash
SRC=$HOME/dsv41-src
mkdir -p $SRC && cd $SRC
git clone --recurse-submodules -b ssinghal/dsv4.1-rel11.1 https://github.com/tenstorrent/tt-metal.git
git clone -b ssinghal/dsv4.1-rel11.1 https://github.com/tenstorrent/vllm-tt-plugin.git
git clone -b ssinghal/dsv4.1-rel11.1 https://github.com/tenstorrent/tt-inference-server.git

cd $SRC/tt-inference-server
TT_METAL_DIR=$SRC/tt-metal PLUGIN_DIR=$SRC/vllm-tt-plugin TTIS_DIR=$SRC/tt-inference-server CTX_ROOT=$SRC/ctx \
MODEL_SPEC_JSON=release/dsv41_flash_rel11/model_spec.json \
  scripts/build_local_dsv41_image.sh
```

The script runs three steps:
1. It exports the committed files of the three checkouts into a build context under `$CTX_ROOT`. Uncommitted changes are not included.
2. It builds the toolchain image from tt-metal's `dockerfile/` as `tt-metalium-ci-build:local-<tt-metal sha>`. This step is skipped when that image already exists.
3. It builds the server image with `vllm-tt-metal/vllm.tt-metal.local.Dockerfile`:
   - compiles tt-metal and ttnn;
   - installs vLLM and the plugin;
   - bakes in the release catalog `release/dsv41_flash_rel11/model_spec.json`, which holds the `--impl` entries for B=4, B=8 and B=16;
   - bakes in the AgentX client environment.

The last line it prints is `BUILT dsv41-flash-local:<tag>`. The tag is made of the three commits: tt-metal (11 characters), tt-inference-server (8) and the plugin (7). The image records the full commits in `/home/container_app_user/BUILD_INFO`.

Optional settings:
- `BUILD_JOBS`: compile jobs, default 16.
- `BASE_TAG`: reuse a toolchain image you already have.
- `REUSE_CTX=1`: reuse the exported context to resume after a failed build.

### The Engram library
`scripts/build_local_dsv41_image.sh` does not build `libdsv41_engram.so`. The release image has it, added in one layer on top of the built image (the layer only builds the library, no catalog or code changes):

```bash
mkdir -p $SRC/engram_layer && cat > $SRC/engram_layer/Dockerfile <<'EOF'
FROM dsv41-flash-local:<tag>
USER root
RUN /bin/bash -euo pipefail -c "cd /home/container_app_user/tt-metal && . \$PYTHON_ENV_DIR/bin/activate && PYTHONDONTWRITEBYTECODE=1 python -m models.demos.blackhole.deepseek_v41_flash.tt.engram_native --build && test -s /home/container_app_user/tt-metal/models/demos/blackhole/deepseek_v41_flash/tt/libdsv41_engram.so && chown container_app_user:container_app_user /home/container_app_user/tt-metal/models/demos/blackhole/deepseek_v41_flash/tt/libdsv41_engram.so"
LABEL relv.engram_native=built
USER container_app_user
EOF
docker build -t dsv41-flash-local:<tag>-engram $SRC/engram_layer
```

Use `dsv41-flash-local:<tag>-engram` as `IMG` below. The layer needs no Tenstorrent device.

## 3. Run the image

Follow [GETTING_STARTED.md](GETTING_STARTED.md) with `IMG` set to the image you built:

```bash
IMG=dsv41-flash-local:<tag>-engram      # the tag printed on the BUILT line, plus the Engram layer
```

The server command, the AgentX client and the operations notes there apply unchanged.
