# DeepSeek-V4.1-Flash on a Blackhole Galaxy: getting started (0.27.2, rel8)

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.27.2-5eadda7-103727c` (digest `sha256:8c68137ab1f623ff76778f51b9f0c7ea9cef43381745d4db26dadbfafd7dcbe9`, 27.8 GB). Get it with `docker pull <that tag>`. The package belongs to the tenstorrent organization on ghcr.io; if the pull is refused, run `docker login ghcr.io` with an account that has read access. The same image was built locally as `dsv41-flash-local:rel8-5eadda70cbe-103727c-3cb9cc30a`; to build it yourself, see [BUILD_FROM_SOURCE.md](BUILD_FROM_SOURCE.md).

Tags: [M] measured, [E] estimate, [code] read from code or the catalog.

Server and benchmark client both run on the same host; everything below assumes that.

## 1. Requirements
- Blackhole Galaxy host (32 chips; `tt-smi -ls` shows 64 lines), 1G hugepages at `/dev/hugepages-1G`, Docker.
- Every Ethernet link up after a board reset. On our test host, a reset that left one channel down once made the server refuse the mesh at boot (`... is not a direct link`); a second reset fixed it.
- At least 250 GB of free RAM (`MemAvailable`) before each boot. This is a recommended minimum: the server's peak host RAM use was not measured for this release [E]. Every verified boot started with 488 to 536 GB available [M].
- A fast local NVMe for the cache (below: `$CACHE`). It holds `weights/`, `unified/` and `kernels/`. Our verification's kernel cache directory, shared by several rel8 builds, held about 15 GB [M]. Board resets (`tt-smi -glx_reset`) can detach the NVMe: remount it and check before booting.
- The DeepSeek-V4.1-Flash checkpoint directory (`$CKPT`, with `config.json`, `tokenizer.json`, `tokenizer_config.json`).

## 2. Start the server
Pick the entry by batch size: `deepseek-v41-flash-b4-1m-pone-pb` (4 users), `deepseek-v41-flash-b8-1m-pone-pb` (8 users) or `deepseek-v41-flash-b16-1m-pone-pb` (16 users). A request (prompt plus requested output) can be up to 1,044,480 tokens. All three entries carry every switch in the catalog baked into the image (P-only prefill, prefix cache, images, scheduler, decode settings; see RELEASE_NOTES.md), so no extra flags or env are needed.

```bash
IMG=ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.27.2-5eadda7-103727c   # or your local build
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

Keep the `$STATE/p_art` mount. The prefill model's spec inside the image names `/home/ttuser/ssinghal/tt-metal-cache/p7demo/art` as its artifact directory. Every verified boot had an empty host directory mounted there, and it was still empty after all our runs [M]. A boot without that mount was not tested.

Our verification launches used this command with additions you should **not** copy. They are diagnostics for the verification only and are not in the catalog. The B=8 and B=16 eval boots used all of them; the final AgentX and test boots at B=4, B=8 and B=16 used only the warm kernel cache:
- `-e DSV41_PONE_IDLE_CHECK=1` checks the prefix-cache store after the last live request ends. It runs on the engine thread, so the next request waits for it (the cost per event was not logged).
- `-e TT_METAL_TRACE_ALLOC_TRACKING=1 -e DSV41_TRACE_ALLOC_LOG=1 -e DSV41_TRACE_ID_LOG=1 -e DSV41_TRACE_ALLOC_NOGC=1 -e DSV41_TRACE_ALLOC_OFF_FILE=... -e DSV41_TRACE_ALLOC_EXEMPT=store` (trace-allocation tracker).
- `-e P_VIS_REPLICA_CHECK=1` (an image-path check).
- `-v <state>/jit:/cache/kernels`: a separate, already-warm kernel cache where the catalog's `TT_METAL_CACHE=/cache/kernels` points. The eval launches also passed `-e TT_METAL_CACHE=<state>/jit`, which the catalog value overrides at start-up.
- `-e BRINGUP_SPEC=...`, the same value the catalog already sets (the catalog value overrides it at start-up).

Boot to ready took 1,535 to 1,657 s (26 to 28 min) at B=4 over two boots, 1,379 to 1,749 s (23 to 29 min) at B=8 and 1,595 to 1,965 s (27 to 33 min) at B=16 over four boots each, on a host that had run the model before [M]. The final runs took 1,535 s, 1,749 s and 1,965 s. A first boot on a new host also builds the weight cache and compiles the kernels; it was not timed for this release and takes much longer than a warm boot. Wait for `Application startup complete` in `docker logs dsv41` (or `curl localhost:8000/health` returning 200), then test:

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":32}'
```

The server log should show these lines once at start-up, from the model and the scheduler:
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
- Our AgentX numbers (RESULTS.md) come from this command with `4`, `8` and `16`, run from the 0.27.1 image [M]. 0.27.2 has the same client files (`runs/img0272/manifest_diff.txt`).
- The client takes its settings from the release entry of the batch size (`deepseek_v41_flash_b4_1m_pone_pb`, `..._b8_...`, `..._b16_...`), whose context is the server's 1,044,480. A trace request above it would get HTTP 400 and count as an error. None did in our runs: the largest prompts were 580,272 tokens (B=4), 552,131 (B=8) and 734,028 (B=16) [C].
- The first run downloads the public trace dataset (about 2 GB, `huggingface.co`, no token) into `$HFC`; later runs are offline, and `$HFC` then holds about 3.5 GB [M]. Everything else (tokenizer, InferenceX with aiperf 0.12.0, the metrics script) is in the image.

When it finishes, it prints the headline metrics (TTFT p50/p90, ITL, interactivity, aggregate tok/s, request counts) and saves them in `$OUT/agentx_summary.txt`. The full aiperf output is under `$OUT/workflow_logs`; RESULTS.md takes output tok/s and per-user tok/s from aiperf's `profile_export_aiperf.json` there (`output_token_throughput`, `output_token_throughput_per_user`).

After the run, check the server log (`docker logs dsv41`): no `Traceback` or `TT_FATAL`; the cache hit in `agentx_summary.txt` should be above 95 %.

Stop the server when you are done: `docker stop dsv41 && docker rm dsv41`. Pinned host RAM is only released by a host reboot, so check `MemAvailable` before the next boot.

## 4. Operations
- Before every boot after a reset: cache mounted, 64 `tt-smi -ls` lines, Ethernet links up, `MemAvailable` at least 250 GB.
- Host RAM is not fully returned when the server stops: `MemAvailable` before boot fell from 536 to 524 GB over consecutive boots without a host reboot [M]. Reboot the host when it drops below 250 GB.
- One server per board; no other device process while it runs.
- Size client concurrency to the batch size. Requests beyond the user count queue, and only one request is prefilled at a time, so a burst of long cold prompts waits in line.
- Logs: `$STATE/logs` and `docker logs dsv41`.
