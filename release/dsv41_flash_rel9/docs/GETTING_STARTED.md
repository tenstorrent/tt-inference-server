# DeepSeek-V4.1-Flash on a Blackhole Galaxy: getting started (0.30.0, rel11)

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.30.0-cca9f3f-eb9f39a-132c394` (digest `sha256:39be7581ea161249a74ae51455acbdf289ea692892954b873660c51032184e9e`). Get it with `docker pull <that tag>`. The package belongs to the tenstorrent organization on ghcr.io; if the pull is refused, run `docker login ghcr.io` with an account that has read access. The same image was built locally as `dsv41-flash-local:rel11-cca9f3f08da-eb9f39a-132c394b8` (image id `sha256:39be7581ea161249a74ae51455acbdf289ea692892954b873660c51032184e9e`); to build it yourself, see [BUILD_FROM_SOURCE.md](BUILD_FROM_SOURCE.md).

Server and benchmark client both run on the same host; everything below assumes that.

## 1. Requirements
- Blackhole Galaxy host (32 chips; `tt-smi -ls` shows 64 lines), 1G hugepages at `/dev/hugepages-1G`, Docker.
- Every Ethernet link up after a board reset.
- At least 250 GB of free RAM (`MemAvailable`) before each boot. Every final boot started with 549 to 551 GB available.
- A fast local NVMe for the cache (below: `$CACHE`). It holds `weights/`, `unified/` and `kernels/`. Board resets (`tt-smi -glx_reset`) can detach the NVMe: remount it and check before booting.
- The DeepSeek-V4.1-Flash-1214 checkpoint directory (`$CKPT`, with `config.json`, `tokenizer.json`, `tokenizer_config.json`).

## 2. Start the server
Pick the entry by batch size: `deepseek-v41-flash-b4-1m-pone-pb` (4 users), `deepseek-v41-flash-b8-1m-pone-pb` (8 users) or `deepseek-v41-flash-b16-1m-pone-pb` (16 users). A request (prompt plus requested output) can be up to 1,044,480 tokens. All three entries carry every switch in the catalog baked into the image (P-only prefill, prefix cache, images, scheduler, decode settings and the decode, prefill and host optimizations of this release; see RELEASE_NOTES.md), so no extra flags or env are needed.

```bash
IMG=ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.30.0-cca9f3f-eb9f39a-132c394   # or your local build
IMPL=deepseek-v41-flash-b8-1m-pone-pb                     # or deepseek-v41-flash-b4-1m-pone-pb / deepseek-v41-flash-b16-1m-pone-pb
CKPT=/path/to/DeepSeek-V4.1-Flash-1214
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

Keep the `$STATE/p_art` mount. The prefill model's spec inside the image names `/home/ttuser/ssinghal/tt-metal-cache/p7demo/art` as its artifact directory. Every verified boot had a host directory mounted there.

Our verification launches used this command with additions you should **not** copy. They are for our test hosts only and are not in the catalog. Every final boot used all of them:
- `--init` on the server and client containers, and `--memory M --memory-swap M` on both (`M` = the host's `MemAvailable` minus 40 GiB at launch), a rule of our shared test hosts.
- `-v <state>/scratch/tmp:/tmp` and `-v <state>/scratch/generated:/home/container_app_user/tt-metal/generated`: they keep the container's scratch files on the cache NVMe instead of our hosts' small root disks. The image makes `tt-metal/generated` writable for any user.
- `-v <patched inspector_data.py>:/home/container_app_user/tt-metal/tools/triage/inspector_data.py:ro`: a triage reader that copes with large program data. Triage runs only after a device timeout; none happened in these runs.
- The AgentX client (section 3) also had its `/tmp` on a local NVMe and passed `--server-url http://<host address>:8000` (the same server as the default), `--duration 3600` and `--concurrency <batch size>` (the defaults).

The one `-e` setting added to the final server boots was `DSV41_VLLM_SPEC_KFILE=/home/container_app_user/logs/kfile`, a live switch that pins the speculation depth. Its file held `0` (adaptive k, the default) except during an exactness probe, before the AgentX run, that pinned k=3. The server ran with the catalog env otherwise.

Boot to ready took 2,282 s (38 min) at B=4, 3,243 s (54 min) at B=8 and 2,283 s (38 min) at B=16 in the final runs, on hosts whose cache earlier boots had filled. A first boot on a new host also builds the weight cache and compiles the kernels. Wait for `Application startup complete` in `docker logs dsv41` (or `curl localhost:8000/health` returning 200), then test:

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":32}'
```

The server log should show these lines once at start-up, from the model and the scheduler:
- `pone ON: every prefill runs on P (ApcBackend); step 5120 tokens, sizes (1024, 5120), 1 request(s) per step, 2 chunk(s) in flight` (`sizes (1024, 3072, 5120)` at B=8)
- `TT scheduler: one prefill unit per prefill step: at most 5120 tokens and 1 request(s) per step, pick srpt (quantum 1), decode interleave (True, 2, 1)`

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
- Our AgentX numbers (RESULTS.md) come from this command with `4`, `8` and `16`.
- The client takes its settings from the release entry of the batch size (`deepseek_v41_flash_b4_1m_pone_pb`, `..._b8_...`, `..._b16_...`), whose context is the server's 1,044,480. A trace request above it would get HTTP 400 and count as an error. None did in our runs: the largest prompts were 615,255 tokens (B=4), 575,202 (B=8) and 755,776 (B=16).
- The first run downloads the public trace dataset (about 2 GB, `huggingface.co`, no token) into `$HFC`; later runs are offline. Everything else (tokenizer, InferenceX with aiperf 0.12.0, the metrics script) is in the image.

When it finishes, it prints the headline metrics (TTFT p50/p90, ITL, interactivity, aggregate tok/s, request counts) and saves them in `$OUT/agentx_summary.txt`. The full aiperf output is under `$OUT/workflow_logs`. RESULTS.md takes output tok/s and per-user tok/s (average without replies above 300 tok/s, and median) from aiperf's `profile_export_aiperf.json` there (`output_token_throughput`, `output_token_throughput_per_user`).

After the run, check the server log (`docker logs dsv41`): no `Traceback` or `TT_FATAL`; the cache hit in `agentx_summary.txt` should be above 95 %.

Stop the server when you are done: `docker stop dsv41 && docker rm dsv41`.

## 4. Operations
- Before every boot after a reset: cache mounted, 64 `tt-smi -ls` lines, Ethernet links up, `MemAvailable` at least 250 GB.
- One server per board; no other device process while it runs.
- Size client concurrency to the batch size. Requests beyond the user count queue, and only one request is prefilled at a time, so a burst of long cold prompts waits in line.
- Logs: `$STATE/logs` and `docker logs dsv41`.

## 5. Prefix retention (host DRAM and SSD tiers, on by default)
The prefix cache has three tiers: the device pool, a host DRAM arena and an SSD directory. A prompt whose prefix is no longer on the device but is in a tier is restored before its prefill resumes (128K tokens in 0.25-0.28 s from the SSD after a restart, TTFT 0.49-0.55 s), and `cached_tokens` counts it. Defaults (the keys are in both env blocks of all three entries):

| tier | default | key |
|---|---|---|
| host DRAM arena | 96 GiB (80 GiB blocks + 16 GiB halo records), kept 1.5 h from the last use | `DSV41_TIER_HOST_GIB`, `DSV41_TIER_RETENTION_H` |
| SSD | 1 TiB at `/cache/apc_tier` (= `$CACHE/apc_tier`), kept 4 h from the last use, written 120 s after the commit | `DSV41_TIER_SSD_GIB`, `DSV41_TIER_SSD_PATH`, `DSV41_TIER_SSD_TTL_H`, `DSV41_TIER_SSD_DELAY_S` |
| pins | 2 % of a mesh row's pool; a request pins its prefix with `"vllm_xargs": {"tt_pin": "3h"}` (`1` = 1 h, or seconds) | `DSV41_TIER_DEV_PIN_FRAC` |

Disk and memory to plan for. The arena counts against the container memory cap (`docker run --memory`): the engine uses about 272 GiB at ready (277.6 GiB measured at B=4), so the full arena needs a cap of at least 384 GiB (272 + 96 + 16 GiB slack); with a smaller cap the arena shrinks to cap - engine - 16 GiB, and it never exceeds host `MemAvailable` - 40 - 16 GiB. A clipped arena is logged at start-up in one line, for example `tier: host budget 96.00 GiB does not fit: container cap room 48.00 GiB (cap 336.0 - engine 272.0 (estimate 272, anon now 5.0) - slack 16) -> using 48.00 GiB (holds about 2.4 h of B=8 traffic at 19.9 GiB/h: expect retention_shortfall beyond that)`: it names the cap, the engine size used, the host figure and how many hours of traffic the clipped arena holds. The `pone APC:` line then reports `host <used>/<capacity> GiB` and `retention_shortfall` (blocks dropped from the host tier before their time). The first decode step logs `APC tier memory at the first decode step` with the cap, the anonymous memory and the room left. **Leave at least 20 GiB of margin under the cap on a capped host:** the engine keeps growing after the tier is built (55 GiB at B=4 on a 336 GiB cap), and the arena is sized from an estimate. A runtime guard watches the room under the cap (cap minus anonymous, shared and kernel memory): below `DSV41_TIER_MEM_GUARD_GIB` (3 GiB) the tier turns read-only (it serves hits and admits no new block, the write-through queue waits) and the log says `tier READ-ONLY`; it admits blocks again 2 GiB above that. The tier line shows `memguard N trips` and `READ-ONLY` while it is on. The SSD budget is clipped to the free space of the filesystem minus 1 GiB. Committed prefix state at B=8 was 16.4 GiB per hour of AgentX (12,729 blocks and 2,692 halo records in 3,600 s, 4.9 MB/s), so the host arena holds 5.8 hours and the SSD default holds more than 24 hours; B=4 commits about half and B=16 about twice that (not measured at those batch sizes). Needed GiB = rate x retention hours.

The SSD directory must be on persistent storage: it is what survives a server restart and a board reset. It is part of the cache mount (`-v $CACHE:/cache`), so use the cache NVMe, and check that it is mounted after a reset (a reset can detach it; the directory is empty while it is unmounted and the entries return when it is mounted again). Files are mode 0600 under `<path>/<build fingerprint>/`; entries of another build or checkpoint are never read. `reset_prefix_cache` wipes all tiers. After a restart the server scans the directory at boot and serves hits from it at once; the host arena refills on use.

Faults never change an answer: an unreadable or full SSD pauses SSD writes for 300 s and resumes (log line `SSD writes paused for 300 s`), a corrupt or truncated file is dropped with its descendants (`corrupt SSD entry ... dropped`) and the request recomputes, and a failed restore is a plain recompute. The `pone APC:` line reports `tier: hits ... (host / ssd), restored MiB, failed, demoted blocks + records (queued, forced evictions, unpersisted), pins, retention_shortfall, host / ssd GiB, flush ticks ...`. `halo-first N blocks` counts blocks read back ahead of the queue because they carry a halo record (the resume point) the tier lacked (`DSV41_TIER_HALO_FIRST`, on by default); `halo evicted before persist a/b` counts halo A / B records that left their device slot before the tier had them (a resume point the tier will never hold: a later prompt then resumes at the previous record and recomputes the gap); `lookups partial on halo a/b N/M (tok)` counts prefix lookups whose deepest block had no halo A / B record and the tokens lost to it. `forced evictions` counts blocks dropped from the device before they were written: a burst of prefills commits faster than the write-through drains (about 25 blocks/s at most); it was 365 of about 13,100 blocks in an AgentX hour at B=8.

