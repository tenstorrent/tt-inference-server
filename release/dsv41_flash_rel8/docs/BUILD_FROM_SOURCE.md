# DeepSeek-V4.1-Flash 0.27.2 (rel8) on a Blackhole Galaxy: build the image

The release image is one layer over the rel7 (0.26.0) image. This guide reproduces that layer from the three release branches: route A is the one we built and verified; route B is a full-from-source alternative we did not run. To run the image, follow [GETTING_STARTED.md](GETTING_STARTED.md) with `IMG` set to the image you build.

Release image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.27.2-5eadda7-103727c` (digest `sha256:8c68137ab1f623ff76778f51b9f0c7ea9cef43381745d4db26dadbfafd7dcbe9`), built locally as `dsv41-flash-local:rel8-5eadda70cbe-103727c-3cb9cc30a` on 2026-12-07 (created 15:18:34Z). Get it with `docker pull <that tag>` (if the pull is refused, `docker login ghcr.io` with an account that has read access to the tenstorrent package). You do not need this guide to run the published image.

Tags: [M] measured, [E] estimate, [code] read from code or the scripts.

## 1. Repositories and commits

All three are branch `ssinghal/dsv4.1-rel8` on GitHub (tenstorrent).

| repo | commit | what it contributes |
|---|---|---|
| tt-metal | `5eadda70cbe28c3c439d3a5fb1f3c0c64111355a` | The served decode model (`models/demos/blackhole/deepseek_v41_flash`), the prefill model P (`models/demos/deepseek_v41_flash_d_p`), the slot-fit fix (`1aa381475fa`) and the CPU tests updated to the release code (this commit, tests only). Every tracked file of the tree goes into the image. |
| tt-metal (build commit) | `de4b9d158c64321fec2e032a389993592713b3a9` | The commit the host libraries (`_ttnncpp.so`, `_ttnn.so`) were compiled at. It is an ancestor of `5eadda70cbe`. No file compiled into the host libraries changes between the two commits, and the submodules are identical [code]. |
| vllm-tt-plugin | `103727c4358f1d71acaabf1ca5bf7299dd9d8569` | Scheduler: one P chunk per prefill step, the srpt pick, pre-bind, zone cut, the prefix-cache hooks (`70dac9c`), plus one updated test (this commit). The image gets the plain source tree (`git archive`). |
| tt-inference-server | `3cb9cc30aee25a2dc56ffb1413f62d4a8e51c052` | The catalog `release/dsv41_flash_rel8/model_spec.json` (release_version 0.27.2; entries B=4, B=8, B=16), its inputs (`release/dsv41_flash_rel8/INPUTS`, `release/dsv41_flash_rel8/inputs/`) and its generator `scripts/dsv41_make_rel8_catalog.py`. The files of this commit that differ from the base image's tree, among them the AgentX client `scripts/dsv41_agentx/run_agentx.sh`, go into the image. Also the rel7 layer script (`scripts/dsv41_build_rel7_layer.sh`) for the base image. |

## 2. What the layer does
The Dockerfile (section 5.6) starts from the rel7 image and:
- deletes everything under `/home/container_app_user/tt-metal` except `python_env`, then copies in the staged tree `tm/`: the built tree at the build commit with every tracked file of `5eadda70cbe` copied over it;
- replaces `/home/container_app_user/vllm-tt-plugin` with the plugin source at `103727c`;
- writes the catalog to `/home/container_app_user/model_specs/model_spec.json`, plus `BUILD_INFO`, the tt-inference-server `GIT_SHA` and a sha256 manifest of every baked file (`/home/container_app_user/REL8_MANIFEST.sha256`);
- copies into `/home/container_app_user/tt-inference-server/` every file that differs between the base image's tree (`e0aa6a155`) and `3cb9cc30a` (21 files, none removed), and the two of them under `reference_config/` also into `/home/container_app_user/app/`, the server's copy;
- writes 0.27.2 into `/home/container_app_user/app/VERSION` and `/home/container_app_user/tt-inference-server/VERSION`;
- makes `tt-metal/generated` writable for any uid, because the server runs with `--user $(id -u):$(id -g)`;
- sets `PYTHONPATH`, `TORCH_EXTENSIONS_DIR` (under the mounted `cache_root`) and `TT_METAL_COMMIT_SHA_OR_TAG`; sets `DSV41_CKPT`, `DSV41_WEIGHT_CACHE`, `DSV41_UNIFIED_CACHE` and `TT_METAL_CACHE` to the container paths `/ckpt`, `/cache/weights`, `/cache/unified`, `/cache/kernels` (the catalog sets them again at start-up); adds labels with the four commits and the version.

Everything else comes from the base image unchanged: the OS, the toolchain, the Python environment (vLLM 0.31.0), the server entry point (`run_vllm_api_server.py`), the rest of the tt-inference-server tree and the AgentX virtualenv.

## 3. Requirements
- Docker, git, rsync, python3 and coreutils (`sha256sum`) on the build host. The layer build needs no device and no network.
- **The base image** `dsv41-flash-local:rel7-1edb833b70f-c82da22-e0aa6a155` (rel7, 0.26.0; our build used image id `sha256:e523c550ed26...`, 23.8 GB). It is not on any registry. To make it:
  1. Build the 0.25.0 image with `release/dsv41_flash_rel6/docs/BUILD_FROM_SOURCE.md`. Its branches are `ssinghal/dsv4p1-release-0.25.0`; the commits are also in the rel8 branches.
  2. Run `$TTIS_DIR/scripts/dsv41_build_rel7_layer.sh` from a tt-inference-server checkout at `e0aa6a155` (`TTIS_DIR`), with a tt-metal checkout at `1edb833b70f` (`TT_METAL_DIR`). Both commits are in the rel8 branches' history. Its default `BASE` is `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.25.0-b5fecba-c82da22`; set `BASE` if your 0.25.0 image has another tag. Use that checkout's copy of the script, not the one at `3cb9cc30a`: the later copy adds a `run_agentx.sh` layer that our base does not have. It prints `BUILT dsv41-flash-local:rel7-1edb833b70f-c82da22-e0aa6a155 ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.26.0-1edb833-c82da22`.
- **A built tt-metal tree at the build commit** `de4b9d158c64` (section 4).
- Disk: the staged tree is about 3 GB (the build context transferred 2.89 GB [M]). Keep the stage and the context on one filesystem, or reuse one directory as below. Docker's root needs at least 15 GB free. The image takes 27.8 GB on disk, of which 6.93 GB is not shared with the base [M].

## 4. A built tt-metal at the build commit
The image needs a Release build of tt-metal at `de4b9d158c64`, compiled with the base image's toolchain and Python environment. It must include `build_Release/` with `build_Release/lib/_ttnncpp.so`, `ttnn/ttnn/_ttnn.so`, `runtime/` and the submodules. Those are the paths where the image loads the libraries [M, import smoke].

Why the build commit and not the release commit: the build is only for the host libraries. Between `de4b9d158c64` and `5eadda70cbe` no host-library C++ changed. The 101 changed files are 94 Python files, 2 Markdown files and 5 C++ files compiled at run time: 4 device kernel sources (JIT) and the torch extension `models/demos/deepseek_v41_flash_d_p/tt/csrc/engram_host.cpp`, which is built at first use into `TORCH_EXTENSIONS_DIR`. All of them come from the release commit in step 5.3. This command prints nothing:

```bash
git -C tt-metal diff --name-only de4b9d158c64 5eadda70cbe \
  | grep -E '\.(cpp|cc|c|hpp|h|hh|inl|cmake)$|CMakeLists\.txt$|\.cmake\.in$' \
  | grep -v -E '^models/|/kernels?/|^tt_metal/hw/|^tt_metal/include/compute_kernel_api|/device/kernels/'
```

The libraries in our image come from a tree built at that commit; its `_ttnncpp.so` sha256 starts with `cedc2d32c92f843c` [M]. We recorded the commit and the library hash, not the exact build command. A rebuild gives functionally equal libraries, but not byte-identical ones (build ids and version stamps differ) [E]. Two ways to get such a tree; we did not run either for this release:
- **From the base image.** Copy the tt-metal tree out of the base image (`docker create` + `docker cp /home/container_app_user/tt-metal`). It holds `build_Release/` with its CMake/ninja state. Replace its sources with tt-metal at `de4b9d158c64`, submodules included. Then rebuild inside the base image, as your user, with the tree mounted at its image path (`/home/container_app_user/tt-metal`) so the absolute paths match, for example `cmake --build build_Release --target install`. Check that the two libraries end up at the paths above.
- **Route B** (section 7): build a full image at that commit with `scripts/build_local_dsv41_image.sh` and copy its tt-metal tree out.

## 5. Build the layer (route A, the route we ran)

### 5.1 Sources
```bash
export WORK=$HOME/dsv41-rel8 && mkdir -p $WORK && cd $WORK
for r in tt-metal vllm-tt-plugin tt-inference-server; do
  git clone --branch ssinghal/dsv4.1-rel8 https://github.com/tenstorrent/$r.git
done
export TM=$WORK/tt-metal PL=$WORK/vllm-tt-plugin TTIS=$WORK/tt-inference-server
export TM_COMMIT=5eadda70cbe28c3c439d3a5fb1f3c0c64111355a BUILD_COMMIT=de4b9d158c64321fec2e032a389993592713b3a9
export PL_COMMIT=103727c4358f1d71acaabf1ca5bf7299dd9d8569 TTIS_COMMIT=3cb9cc30aee25a2dc56ffb1413f62d4a8e51c052
git -C $TM checkout -q $TM_COMMIT && git -C $PL checkout -q $PL_COMMIT && git -C $TTIS checkout -q $TTIS_COMMIT
export BUILD_SRC=/path/to/built/tt-metal      # section 4
export BASE=dsv41-flash-local:rel7-1edb833b70f-c82da22-e0aa6a155
export TAG=dsv41-flash-local:rel8-5eadda70cbe-103727c-3cb9cc30a
export GTAG=ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.27.2-5eadda7-103727c
export CTX=$WORK/ctx && mkdir -p $CTX/tm $CTX/plugin $CTX/ttis $CTX/app
```

### 5.2 Check the inputs
```bash
[ -z "$(git -C $TM status --short --untracked-files=no)" ] || echo "STOP: tt-metal checkout not clean"
test -f $BUILD_SRC/build_Release/lib/_ttnncpp.so -a -f $BUILD_SRC/ttnn/ttnn/_ttnn.so || echo "STOP: BUILD_SRC is not a built tree"
# the host-C++ check of section 4 must print nothing
```

### 5.3 Stage the tree: the build tree, then every tracked file of the release commit over it
```bash
rsync -a --exclude=.git --exclude=__pycache__ $BUILD_SRC/ $CTX/tm/
( cd $TM && git ls-files -z ) > $CTX/tracked.z
rsync -a --checksum --from0 --files-from=$CTX/tracked.z $TM/ $CTX/tm/
echo $TM_COMMIT > $CTX/tm/.rel8_tree_commit; echo $BUILD_COMMIT > $CTX/tm/.rel8_build_commit
```
No file is deleted between the build commit and the release commit, so nothing has to be removed from the staged tree [code].

Check the stage before you build. It is clean only if all three counts are 0:
```bash
cd $WORK
git -C $TM ls-files | sort > $WORK/tracked.lst
# 1. files that differ from the build tree must be tracked files (the overlay)
rsync -n -a --checksum --itemize-changes --exclude=.git --exclude=__pycache__ --exclude='/.rel8_*' $BUILD_SRC/ $CTX/tm/ \
  | grep -v '/$' | awk '{print $2}' | sort | comm -23 - $WORK/tracked.lst | wc -l
# 2. every tracked file equals the release checkout
rsync -n -a --checksum --itemize-changes --files-from=$WORK/tracked.lst $TM/ $CTX/tm/ | grep -v '/$' | grep -c .
# 3. the compiled files are unchanged
( cd $BUILD_SRC && { find build_Release/lib runtime -type f; ls ttnn/ttnn/*.so; } | sort ) > $WORK/bin.lst
cmp <(cd $BUILD_SRC && sha256sum $(cat $WORK/bin.lst)) <(cd $CTX/tm && sha256sum $(cat $WORK/bin.lst)) && echo 0
```
Our stage gave 0 / 0 / 1,609 compiled files equal (`VERIFY_STAGE_OK`) [M]. It was checked against an earlier verified stage of the same build; that chain goes back to one stage checked directly against the build tree.

### 5.4 Plugin
```bash
git -C $PL archive $PL_COMMIT | tar -x -C $CTX/plugin
```

### 5.5 Catalog
The catalog is generated, not hand-edited. `INPUTS` names the validated served-run catalog and `-` (no share-off fallback entry). The generator adds `PONE_RESUME_ALIGN=1`, `BRINGUP_SPEC` (P's spec inside the image) and `BRINGUP_RESULTS_DIR=/tmp/bringup_results` to the three release entries, in every env block. It also sets `TT_METAL_CACHE=/cache/kernels`, and `--check` asserts that nothing else changed.
```bash
cd $TTIS
python3 scripts/dsv41_make_rel8_catalog.py $(sed -n 1p release/dsv41_flash_rel8/INPUTS) - $WORK/model_spec.json
python3 scripts/dsv41_make_rel8_catalog.py $(sed -n 1p release/dsv41_flash_rel8/INPUTS) - release/dsv41_flash_rel8/model_spec.json --check
cmp $WORK/model_spec.json release/dsv41_flash_rel8/model_spec.json && echo CATALOG_REPRODUCED
cp release/dsv41_flash_rel8/model_spec.json $CTX/model_spec.json
git rev-parse HEAD > $CTX/GIT_SHA
```
Expected output: `wrote .../model_spec.json`, then `CHECK OK: release_version 0.27.2; deepseek_v41_flash_b8_1m_pone_pb, deepseek_v41_flash_b16_1m_pone_pb, deepseek_v41_flash_b4_1m_pone_pb (no fallback entry); rel8 env {...}, overridden {'TT_METAL_CACHE': '/cache/kernels'}`, then `CATALOG_REPRODUCED` (re-checked 2026-12-07 [M]).

### 5.5b tt-inference-server files that differ from the base image's tree
The base image holds tt-inference-server `e0aa6a155`. Every file that differs at the release commit is copied over it; the server's own copy under `app/` gets the ones under `workflows/`, `reference_config/`, `report_module/`, `utils/`, `workflow_module/` and `vllm-tt-metal/src/`.
```bash
cd $TTIS
BASE_TTIS=e0aa6a1550a9d4b94b62f55378f6b02fafab6259
docker run --rm --network none --entrypoint cat $BASE /home/container_app_user/tt-inference-server/GIT_SHA   # must print $BASE_TTIS
git diff --no-renames --name-only --diff-filter=AM $BASE_TTIS $TTIS_COMMIT > $CTX/ttis_overlay.txt
git diff --no-renames --name-only --diff-filter=D $BASE_TTIS $TTIS_COMMIT    # must print nothing (no file removed)
tr '\n' '\0' < $CTX/ttis_overlay.txt | xargs -0 git archive --format=tar $TTIS_COMMIT -- | tar -x -C $CTX/ttis
appmap(){ case $1 in workflows/*|reference_config/*|report_module/*|utils/*|workflow_module/*) echo $1;; vllm-tt-metal/src/*) echo src/${1#vllm-tt-metal/src/};; esac; }
while read -r f; do a=$(appmap "$f"); [ -n "$a" ] || continue; mkdir -p "$CTX/app/$(dirname "$a")"; cp -p "$CTX/ttis/$f" "$CTX/app/$a"; done < $CTX/ttis_overlay.txt
```
Our context: 21 files in `ttis_overlay.txt`, 2 of them also in `app/`, 0 removed [M].

### 5.6 Context: Dockerfile, build record, manifest
```bash
cd $CTX
cat > BUILD_INFO_rel8 <<E
DeepSeek-V4.1-Flash rel8 0.27.2 (P-only prefill in the served process, "pone"), code baked in; base image $BASE
tt-metal $TM_COMMIT (branch ssinghal/dsv4.1-rel8): host libraries built at $BUILD_COMMIT + every tracked file of the tree
vllm-tt-plugin $PL_COMMIT (branch ssinghal/dsv4.1-rel8)
tt-inference-server $TTIS_COMMIT (branch ssinghal/dsv4.1-rel8): catalog release/dsv41_flash_rel8/model_spec.json (release_version 0.27.2); tree = base tree $BASE_TTIS + the $(wc -l < ttis_overlay.txt) files that differ in this commit (0 removed)
image tags: $GTAG, $TAG
E
IT=/home/container_app_user/tt-metal IP=/home/container_app_user/vllm-tt-plugin
cat > Dockerfile <<D
FROM $BASE
USER root
RUN cd $IT && find . -mindepth 1 -maxdepth 1 ! -name python_env -exec rm -rf {} + && rm -rf $IP && mkdir -p $IP && chown container_app_user:container_app_user $IP
COPY --chown=container_app_user:container_app_user tm/ $IT/
COPY --chown=container_app_user:container_app_user plugin/ $IP/
COPY --chown=container_app_user:container_app_user model_spec.json /home/container_app_user/model_specs/model_spec.json
COPY --chown=container_app_user:container_app_user ttis/ /home/container_app_user/tt-inference-server/
COPY --chown=container_app_user:container_app_user app/ /home/container_app_user/app/
COPY --chown=container_app_user:container_app_user GIT_SHA /home/container_app_user/tt-inference-server/GIT_SHA
COPY --chown=container_app_user:container_app_user BUILD_INFO_rel8 /home/container_app_user/BUILD_INFO
COPY --chown=container_app_user:container_app_user MANIFEST.sha256 /home/container_app_user/REL8_MANIFEST.sha256
RUN mkdir -p $IT/generated && chmod -R a+rwX $IT/generated && find $IT/generated -type d -exec chmod +t {} +
RUN for f in /home/container_app_user/app/VERSION /home/container_app_user/tt-inference-server/VERSION; do test -f \$f && printf '%s\n' 0.27.2 > \$f || exit 1; done
ENV PYTHONPATH=$IT:$IT/ttnn:/home/container_app_user/app TORCH_EXTENSIONS_DIR=/home/container_app_user/cache_root/torch_ext TT_METAL_COMMIT_SHA_OR_TAG=$TM_COMMIT
ENV DSV41_CKPT=/ckpt DSV41_WEIGHT_CACHE=/cache/weights DSV41_UNIFIED_CACHE=/cache/unified TT_METAL_CACHE=/cache/kernels
LABEL rel8.tt_metal=$TM_COMMIT rel8.build_commit=$BUILD_COMMIT rel8.plugin=${PL_COMMIT:0:7} rel8.ttis=$TTIS_COMMIT rel8.version=0.27.2
LABEL org.opencontainers.image.version="0.27.2" org.opencontainers.image.description="DeepSeek-V4.1-Flash rel8 0.27.2 on Blackhole Galaxy: tt-metal ${TM_COMMIT:0:11}, vllm-tt-plugin ${PL_COMMIT:0:7}, tt-inference-server ${TTIS_COMMIT:0:9} (branch ssinghal/dsv4.1-rel8)"
USER container_app_user
D
printf '%s\n' .git '**/__pycache__' > .dockerignore
# manifest: every file of tm/ outside build_Release/, build_Release/lib, every plugin file, the catalog, the tt-inference-server and app/ files (paths as in the image)
( cd tm && find . \( -path ./build_Release -prune \) -o -type f -print | sort | xargs -d '\n' sha256sum | sed "s#  \./#  $IT/#" ) > MANIFEST.sha256
( cd tm && find ./build_Release/lib -type f | sort | xargs -d '\n' sha256sum | sed "s#  \./#  $IT/#" ) >> MANIFEST.sha256
( cd plugin && find . -type f | sort | xargs -d '\n' sha256sum | sed "s#  \./#  $IP/#" ) >> MANIFEST.sha256
echo "$(sha256sum model_spec.json | cut -d' ' -f1)  /home/container_app_user/model_specs/model_spec.json" >> MANIFEST.sha256
( cd ttis && find . -type f | sort | xargs -r -d '\n' sha256sum | sed "s#  \./#  /home/container_app_user/tt-inference-server/#" ) >> MANIFEST.sha256
( cd app && find . -type f | sort | xargs -r -d '\n' sha256sum | sed "s#  \./#  /home/container_app_user/app/#" ) >> MANIFEST.sha256
rm -f tracked.z
```

### 5.7 Build
```bash
docker build --network host -t $TAG $CTX && docker tag $TAG $GTAG
```
The tag scheme is `rel8-<tt-metal 11>-<plugin 7>-<tt-inference-server 9>` (local) and `0.27.2-<tt-metal 7>-<plugin 7>` (registry style). A rebuild gets a new image id: the libraries, file timestamps and `BUILD_INFO` differ.

## 6. Check the image
```bash
IMG=$TAG
# 6.1 build record and labels
docker run --rm --entrypoint cat $IMG /home/container_app_user/BUILD_INFO
docker image inspect $IMG --format '{{json .Config.Labels}}'
# 6.2 every baked file equals the context
docker run --rm --network none --user $(id -u):$(id -g) -e HOME=/tmp -v /etc/passwd:/etc/passwd:ro --entrypoint bash $IMG \
  -c 'sha256sum -c --quiet /home/container_app_user/REL8_MANIFEST.sha256 && echo MANIFEST_OK $(wc -l < /home/container_app_user/REL8_MANIFEST.sha256) files'
# 6.3 the catalog is the release catalog
docker run --rm --entrypoint cat $IMG /home/container_app_user/model_specs/model_spec.json | cmp - $TTIS/release/dsv41_flash_rel8/model_spec.json && echo CATALOG_MATCH
# 6.4 import smoke with the B=8 entry's env, no device, no network
python3 -c "
import json; v = json.load(open('$TTIS/release/dsv41_flash_rel8/model_spec.json'))['model_specs']['deepseek-ai/DeepSeek-V4.1-Flash']['BLACKHOLE_GALAXY']['vLLM']['deepseek_v41_flash_b8_1m_pone_pb']
print('\n'.join(f'{k}={x}' for k, x in v['env_vars'].items()))" > $WORK/b8.env
mkdir -p $WORK/smoke_traces $WORK/smoke_logs
docker run --rm --network none --user $(id -u):$(id -g) -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -v /etc/passwd:/etc/passwd:ro \
  -v $WORK/smoke_traces:/home/container_app_user/tt-metal/build/profiler/build_wasm/traces -v $WORK/smoke_logs:/home/container_app_user/logs \
  --env-file $WORK/b8.env --entrypoint bash $IMG -c 'source $PYTHON_ENV_DIR/bin/activate && python -c "
import run_vllm_api_server, vllm, ttnn, vllm_tt_plugin.scheduler as S
from models.demos.blackhole.deepseek_v41_flash.tt import generator_vllm as G
c = G.DeepseekV41ForCausalLM.model_capabilities
so = sorted({l.split()[-1] for l in open(\"/proc/self/maps\") if \"_ttnn\" in l and l.rstrip().endswith(\".so\")})
assert hasattr(S, \"zone_cut_piece_end\") and c.get(\"prefill_step_tokens\") and c.get(\"prefill_zone_cut\")
print(\"IMPORT_SMOKE_OK vllm\", vllm.__version__, \"| so\", so, \"| step\", c[\"prefill_step_tokens\"], \"| zone cut\", c[\"prefill_zone_cut\"], \"| max_partial\", c.get(\"max_partial_prefills\"))
"'
```
Expected (our image) [M]:
- `MANIFEST_OK 37719 files`;
- `CATALOG_MATCH`;
- `IMPORT_SMOKE_OK vllm 0.31.0 | so ['/home/container_app_user/tt-metal/build_Release/lib/_ttnncpp.so', '/home/container_app_user/tt-metal/ttnn/ttnn/_ttnn.so'] | step 5120 | zone cut {'rows': 3072, 'unit': 5120, 'grid': 512, 'align': 1} | max_partial 0`;
- `docker run --rm --entrypoint cat $IMG /home/container_app_user/tt-inference-server/VERSION` prints `0.27.2`.

A rebuilt image has a different number of manifest files only if your build tree has a different file set. Our verification ran the smoke with the scripts in `relpf/pone/rel8/drivers/` (`build_rel8_image_v4.sh verify`, `launcher/import_smoke.py`); it printed the lines above on the release image on 2026-12-07 [M]. The snippet above makes the same checks.

Then boot it with GETTING_STARTED.md. The verified boots reached `Application startup complete` in 1,379 to 1,965 s with warm caches [M].

## 7. Route B: build everything from source (not run by us)
1. Check out the three repositories at the commits of section 1, but put tt-metal at the build commit `de4b9d158c64`.
2. Run tt-inference-server's `scripts/build_local_dsv41_image.sh` (`TT_METAL_DIR`, `TTIS_DIR`, `PLUGIN_DIR`). It builds the toolchain image and compiles tt-metal and ttnn; it needs network (PyPI, GitHub, ghcr.io, download.pytorch.org) and no device.
3. Copy the built `/home/container_app_user/tt-metal` out of that image and use it as `BUILD_SRC` in route A, with `BASE` still the rel7 image.

The libraries from such a build should be functionally equal to ours, but not byte-identical. We did not verify this route, nor whether the toolchain image of that script matches the rel7 base image's Python environment.

## Sources
- Build and verify scripts of our build: `/mnt/tt-data/ssinghal/dsv4-logs/program/relpf/pone/rel8/drivers/build_rel8_image_v4.sh` (stage, ctx, build, verify), `rel8_start_v4.sh` (inputs: plugin export equals `git archive`, catalog generation with `--check`), `verify_stage.sh`, `rel8_img_0272.sh` (the 0.27.2 build: stage check, context, build, image check, CPU tests, manifest diff against 0.27.1).
- Our context: `/mnt/tt-data/ssinghal/dsv4-docker-ctx-rel8/rel8-5eadda70cbe-103727c-3cb9cc30a/` (Dockerfile, BUILD_INFO_rel8, MANIFEST.sha256, ttis_overlay.txt), stage check `.../stage_tm_5eadda70cbe/verify_stage.txt`.
- Build and image check: `relpf/pone/rel8/runs/img0272/` (`build.out`, `verify.out` with `VERIFY_OK`, `MANIFEST_OK 37719 files` and `IMPORT_SMOKE_OK`, `manifest_diff.txt`), status lines in `state/pone_rel8.status.md` (`img0272:`).
