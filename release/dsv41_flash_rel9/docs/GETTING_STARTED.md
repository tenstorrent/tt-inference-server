# DeepSeek-V4.1-Flash on a Blackhole Galaxy: getting started (0.28.0, rel9)

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.28.0-637c81e-0bddb60` (digest `sha256:1a613c348b982fb7cea0b69dc6a7e4b7ddbe12259d5eac95b8a91d6ac77ad9cc`). Get it with `docker pull <that tag>`. The package belongs to the tenstorrent organization on ghcr.io; if the pull is refused, run `docker login ghcr.io` with an account that has read access. The same image was built locally as `dsv41-flash-local:rel9-637c81e34d5-0bddb60-6a2d01f5d` (image id `sha256:1a613c348b982fb7cea0b69dc6a7e4b7ddbe12259d5eac95b8a91d6ac77ad9cc`); to build it yourself, see [BUILD_FROM_SOURCE.md](BUILD_FROM_SOURCE.md).

Tags: [M] measured, [C] computed from measured values, [E] estimate, [code] read from code or the catalog. RESULTS.md names the run directory behind every [M] value.

Server and benchmark client both run on the same host; everything below assumes that.

## 1. Requirements
- Blackhole Galaxy host (32 chips; `tt-smi -ls` shows 64 lines), 1G hugepages at `/dev/hugepages-1G`, Docker.
- Every Ethernet link up after a board reset. On our rel8 test host, a reset that left one channel down once made the server refuse the mesh at boot (`... is not a direct link`); a second reset fixed it. Every final rel9 run started after a reset with every link live [M].
- At least 250 GB of free RAM (`MemAvailable`) before each boot. This is a recommended minimum: the server's peak host RAM use was not measured for this release [E]. Every final rel9 boot started with about 328 GB available [M].
- A fast local NVMe for the cache (below: `$CACHE`). It holds `weights/`, `unified/` and `kernels/`. On one of our hosts, the rel9 kernel cache held about 9.5 GB during a B=16 run [M]. Board resets (`tt-smi -glx_reset`) can detach the NVMe: remount it and check before booting.
- The DeepSeek-V4.1-Flash checkpoint directory (`$CKPT`, with `config.json`, `tokenizer.json`, `tokenizer_config.json`).

## 2. Start the server
Pick the entry by batch size: `deepseek-v41-flash-b4-1m-pone-pb` (4 users), `deepseek-v41-flash-b8-1m-pone-pb` (8 users) or `deepseek-v41-flash-b16-1m-pone-pb` (16 users). A request (prompt plus requested output) can be up to 1,044,480 tokens. All three entries carry every switch in the catalog baked into the image (P-only prefill, prefix cache, images, scheduler, decode settings and the decode optimizations of this release; see RELEASE_NOTES.md), so no extra flags or env are needed.

```bash
IMG=ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.28.0-637c81e-0bddb60   # or your local build
IMPL=deepseek-v41-flash-b8-1m-pone-pb                     # or deepseek-v41-flash-b4-1m-pone-pb / deepseek-v41-flash-b16-1m-pone-pb
CKPT=/path/to/DeepSeek-V4.1-Flash
CACHE=/path/to/nvme/cache      # TT cache (weights/, unified/, kernels/): empty on a new host, the first boot fills it; reuse it for later boots
STATE=$CACHE/serve_state
mkdir -p $STATE/{hf,cache_root,logs,traces,p_art} $CACHE/kernels
R=$STATE/hf/hub/models--deepseek-ai--DeepSeek-V4.1-Flash
mkdir -p $R/refs $R/snapshots/local && echo -n local > $R/refs/main
cp $CKPT/{config.json,tokenizer.json,tokenizer_config.json} $R/snapshots/local/

docker run -d --name dsv41 --network host --ipc host \
  --user $(id -u):$(id -g) --ulimit memlock=-1 \
  --device /dev/tenstorrent:/dev/tenstorrent \
  --mount type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G \
  -v $CKPT:/ckpt:ro -v $CACHE:/cache -v /etc/passwd:/etc/passwd:ro -v $STATE/hf:/hf \
  -v $STATE/cache_root:/home/container_app_user/cache_root \
  -v $STATE/logs:/home/container_app_user/logs \
  -v $STATE/traces:/home/container_app_user/tt-metal/build/profiler/build_wasm/traces \
  -v $STATE/p_art:/home/ttuser/ssinghal/tt-metal-cache/p7demo/art \
  -e MODEL_WEIGHTS_DIR=/ckpt -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 \
  -e HOME=/tmp -e USER=$(id -un) -e LOGNAME=$(id -un) \
  $IMG --model deepseek-ai/DeepSeek-V4.1-Flash --tt-device blackhole_galaxy --no-auth --impl $IMPL
```

Keep the `$STATE/p_art` mount. The prefill model's spec inside the image names `/home/ttuser/ssinghal/tt-metal-cache/p7demo/art` as its artifact directory. Every verified boot had a host directory mounted there [M]. A boot without that mount was not tested.

Our verification launches used this command with additions you should **not** copy. They are for our test hosts only and are not in the catalog. Every final boot (one per batch size, which ran AgentX, the regression checks and the evals) used all of them [M]:
- `--init` on the server and client containers.
- `-v <state>/jit_rel9:/cache/kernels`: a separate, already-warm kernel cache where the catalog's `TT_METAL_CACHE=/cache/kernels` points. The same directory was also mounted at its own host path.
- `-v <state>/scratch_<run>/tmp:/tmp` and `-v <state>/scratch_<run>/generated:/home/container_app_user/tt-metal/generated`: they keep the container's scratch files on the cache NVMe instead of our hosts' small root disks. The image makes `tt-metal/generated` writable for any user [code], and the 0.27.2 boots ran without these mounts. A 0.28.0 boot without them was not tested.
- `-v <patched inspector_data.py>:/home/container_app_user/tt-metal/tools/triage/inspector_data.py:ro`: a triage reader that copes with large program data. Triage runs only after a device timeout; none happened in these runs [M].
- The AgentX client (section 3) also had its `/tmp` on the cache NVMe and named the server by the host's IP address in `--server-url`. It passed `--duration 3600` and `--concurrency <batch size>`, which are the defaults.

No final boot added any `-e` setting: the server ran with the catalog env only [M].

Boot to ready took 1,227 s (20 min) at B=4, 1,496 s (25 min) at B=8 and 1,507 s (25 min) at B=16 in the final runs, one boot each, on hosts that had already booted the same code [M]. Three more B=16 boots of the same image, without a board reset before them, took 1,441 to 1,932 s (24 to 32 min) [M]. A first boot on a new host also builds the weight cache and compiles the kernels; it was not timed for this release and takes much longer than a warm boot. Wait for `Application startup complete` in `docker logs dsv41` (or `curl localhost:8000/health` returning 200), then test:

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":32}'
```

The server log should show these lines once at start-up, from the model and the scheduler [M]:
- `pone ON: every prefill runs on P (ApcBackend); step 5120 tokens, sizes (1024, 5120), 1 request(s) per step, 2 chunk(s) in flight`
- `TT scheduler: one prefill unit per prefill step: at most 5120 tokens and 1 request(s) per step, pick srpt (quantum 1), decode interleave (True, 2, 1)`

A request longer than 1,044,480 tokens (prompt plus `max_tokens`) gets HTTP 400 with "This model's maximum context length is 1044480 tokens ...", and the server keeps serving [M].

The server uses `--network host`, so a client on the same host reaches it at `localhost:8000`. A remote client uses the same server command.

## 3. Run AgentX
AgentX runs from the same image, as a second container next to the server. The default is the full run: the full trace corpus for 3,600 s, with sessions equal to the batch size (4, 8 or 16).

```bash
OUT=$HOME/agentx_out          # results; keep this OFF the cache NVMe (a board reset detaches it)
HFC=$HOME/agentx_hf           # downloaded trace dataset, reused between runs
mkdir -p $OUT $HFC

docker run --rm --network host --user $(id -u):$(id -g) -e HOME=/tmp -v /etc/passwd:/etc/passwd:ro \
  -v $OUT:/agentx_out -v $HFC:/agentx_hf \
  --entrypoint /home/container_app_user/tt-inference-server/scripts/dsv41_agentx/run_agentx.sh \
  $IMG 8                       # the server's batch size: 4, 8 or 16
```

Options after the batch size: `--duration SECONDS` (default 3600, minimum 900), `--server-url URL` (default `http://localhost:8000`), `--concurrency N` (default = batch size), `--mode full|ci`, `--cache-salt STR`.

About the client:
- Our AgentX numbers (RESULTS.md) come from this command with `4`, `8` and `16`, run from the 0.28.0 image itself [M].
- The client is the same as in 0.27.2. Since 0.27.2, tt-inference-server changed only the catalog, its generator, the expert replica table and the docs [code].
- The client takes its settings from the release entry of the batch size (`deepseek_v41_flash_b4_1m_pone_pb`, `..._b8_...`, `..._b16_...`), whose context is the server's 1,044,480. A trace request above it would get HTTP 400 and count as an error. None did in our runs: the largest prompts were 600,518 tokens (B=4), 558,481 (B=8) and 743,583 (B=16) [C].
- The first run downloads the public trace dataset (about 2 GB, `huggingface.co`, no token) into `$HFC`; later runs are offline, and `$HFC` then holds about 3.5 GB (measured for 0.27.2 [M]). Everything else (tokenizer, InferenceX with aiperf 0.12.0, the metrics script) is in the image.

When it finishes, it prints the headline metrics (TTFT p50/p90, ITL, interactivity, aggregate tok/s, request counts) and saves them in `$OUT/agentx_summary.txt`. The full aiperf output is under `$OUT/workflow_logs`. RESULTS.md takes output tok/s and per-user tok/s (average and median) from aiperf's `profile_export_aiperf.json` there (`output_token_throughput`, `output_token_throughput_per_user`). At B=4 the per-user average is much higher than the median; RESULTS.md explains why.

After the run, check the server log (`docker logs dsv41`): no `Traceback` or `TT_FATAL`; the cache hit in `agentx_summary.txt` should be above 95 %.

Stop the server when you are done: `docker stop dsv41 && docker rm dsv41`. Pinned host RAM is only released by a host reboot, so check `MemAvailable` before the next boot.

## 4. Operations
- Before every boot after a reset: cache mounted, 64 `tt-smi -ls` lines, Ethernet links up, `MemAvailable` at least 250 GB.
- Host RAM may not be fully returned when the server stops. On our rel8 test host, `MemAvailable` before boot fell from 536 to 524 GB over consecutive boots without a host reboot [M]. Reboot the host when it drops below 250 GB.
- One server per board; no other device process while it runs.
- Size client concurrency to the batch size. Requests beyond the user count queue, and only one request is prefilled at a time, so a burst of long cold prompts waits in line.
- Logs: `$STATE/logs` and `docker logs dsv41`.
