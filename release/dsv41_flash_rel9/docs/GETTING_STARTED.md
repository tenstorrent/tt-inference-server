# DeepSeek-V4.1-Flash on a Blackhole Galaxy: getting started (0.30.1, rel11.1)

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.30.1-b4b9c4-5b62c07-9beee95` (digest `sha256:6a6f4e8a9272c0e23d65b656f17b75754d3195b7976658b2c9cd65aab5652483`). Get it with `docker pull <that tag>`. The package belongs to the tenstorrent organization on ghcr.io; if the pull is refused, run `docker login ghcr.io` with an account that has read access. The same image was built locally as `dsv41-flash-local:rel11.1-b4b9c463a33-5b62c07-9beee950c` (image id `sha256:6a6f4e8a9272c0e23d65b656f17b75754d3195b7976658b2c9cd65aab5652483`); to build it yourself, see [BUILD_FROM_SOURCE.md](BUILD_FROM_SOURCE.md).

Server and benchmark client both run on the same host; everything below assumes that.

## 1. Requirements
- Blackhole Galaxy host (32 chips; `tt-smi -ls` shows 64 lines), 1G hugepages at `/dev/hugepages-1G`, Docker.
- Every Ethernet link up after a board reset.
- At least 300 GB of free RAM (`MemAvailable`) before each boot, plus the host arena of the prefix cache if you want its default size (section 5). Free RAM at the start of the final boots: 524 GiB at B=4, 522 GiB at B=8 and 525 GiB at B=16.
- A fast local NVMe for the cache (below: `$CACHE`). It holds `weights/`, `unified/`, `kernels/` and the prefix cache's SSD tier `apc_tier/` (section 5). Board resets (`tt-smi -glx_reset`) can detach the NVMe: remount it and check before booting.
- The DeepSeek-V4.1-Flash-1214 checkpoint directory (`$CKPT`, with `config.json`, `tokenizer.json`, `tokenizer_config.json`).

## 2. Start the server
Pick the entry by batch size: `deepseek-v41-flash-b4-1m-pone-pb` (4 users), `deepseek-v41-flash-b8-1m-pone-pb` (8 users) or `deepseek-v41-flash-b16-1m-pone-pb` (16 users). A request (prompt plus requested output) can be up to 1,044,480 tokens. All three entries carry every switch in the catalog baked into the image (P-only prefill, the tiered prefix cache, images, scheduler, decode settings and the decode, prefill and host optimizations of this release; see RELEASE_NOTES.md), so no extra flags or env are needed.

```bash
IMG=ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.30.1-b4b9c4-5b62c07-9beee95   # or your local build
IMPL=deepseek-v41-flash-b8-1m-pone-pb                     # or deepseek-v41-flash-b4-1m-pone-pb / deepseek-v41-flash-b16-1m-pone-pb
CKPT=/path/to/DeepSeek-V4.1-Flash-1214
CACHE=/path/to/nvme/cache      # TT cache (weights/, unified/, kernels/, apc_tier/): empty on a new host, the first boot fills it; reuse it for later boots; must be a persistent mount (section 5)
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

The `-e` settings added to the final server boots are live-switch hooks for our gates, none of them a catalog key: `DSV41_VLLM_SPEC_KFILE` (pins the speculation depth; its file holds `0`, adaptive k, the default, except during the exactness probes that pin k=3), `DSV41_PH_LIVE_DIR`, `DSV41_TIER_LIVE_DIR`, `VLLM_SERVER_DEV_MODE=1` (the `/reset_prefix_cache` endpoint) and `DSV41_PFINT_CUTTRACE_FILE`. The server ran with the catalog env otherwise.

Boot to ready took 2,613 s (44 min) at B=4, 3,484 s (58 min) at B=8 and 2,253 s (38 min) at B=16 in the final runs, on hosts whose cache earlier boots had filled. A first boot on a new host also builds the weight cache and compiles the kernels. Wait for `Application startup complete` in `docker logs dsv41` (or `curl localhost:8000/health` returning 200), then test:

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":32}'
```

The server log should show these lines once at start-up, from the model, the prefix cache and the scheduler:
- `pone ON: every prefill runs on P (ApcBackend); step 5120 tokens, sizes (1024, 5120), 1 request(s) per step, 2 chunk(s) in flight` (`sizes (1024, 3072, 5120)` at B=8)
- `APC tier ON: ...` (the prefix cache's tiers; `APC tier OFF` means the device cache runs alone, and the line before it says why)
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
- The client takes its settings from the release entry of the batch size (`deepseek_v41_flash_b4_1m_pone_pb`, `..._b8_...`, `..._b16_...`), whose context is the server's 1,044,480. A trace request above it would get HTTP 400 and count as an error. None did in our runs: the largest prompts were 616,791 tokens (B=4), 575,206 (B=8) and 755,775 (B=16).
- The first run downloads the public trace dataset (about 2 GB, `huggingface.co`, no token) into `$HFC`; later runs are offline. Everything else (tokenizer, InferenceX with aiperf 0.12.0, the metrics script) is in the image.

When it finishes, it prints the headline metrics (TTFT p50/p90, ITL, interactivity, aggregate tok/s, request counts) and saves them in `$OUT/agentx_summary.txt`. The full aiperf output is under `$OUT/workflow_logs`. RESULTS.md takes output tok/s and per-user tok/s (average without replies above 300 tok/s, and median) from aiperf's `profile_export_aiperf.json` there (`output_token_throughput`, `output_token_throughput_per_user`).

After the run, check the server log (`docker logs dsv41`): no `Traceback` or `TT_FATAL`; the cache hit in `agentx_summary.txt` should be above 95 %.

Stop the server when you are done: `docker stop dsv41 && docker rm dsv41`.

## 4. Operations
- Before every boot after a reset: cache mounted (it holds the SSD tier), 64 `tt-smi -ls` lines, Ethernet links up, `MemAvailable` at least 300 GB.
- One server per board; no other device process while it runs.
- Size client concurrency to the batch size. Requests beyond the user count queue, and only one request is prefilled at a time, so a burst of long cold prompts waits in line.
- Logs: `$STATE/logs` and `docker logs dsv41`.

## 5. Prefix retention: data retention and disk space
The prefix cache has three tiers, on by default in all three entries (`DSV41_TIER=1`; the keys are in both env blocks):

| tier | holds | default budget | kept from the last use |
|---|---|---|---|
| device DRAM | hot blocks, pinned prefixes | the existing pool (a pin may take 2 % of a mesh row's pool: `DSV41_TIER_DEV_PIN_FRAC`) | LRU; a pin until its deadline |
| host DRAM arena | every committed block and halo record, written through | 96 GiB (80 GiB blocks + 16 GiB halo records): `DSV41_TIER_HOST_GIB` | 1.5 h: `DSV41_TIER_RETENTION_H` |
| SSD | everything written behind the host tier; survives a restart | 1 TiB at `/cache/apc_tier` (= `$CACHE/apc_tier`): `DSV41_TIER_SSD_GIB`, `DSV41_TIER_SSD_PATH` | 4 h: `DSV41_TIER_SSD_TTL_H`; a block is written 120 s after its commit: `DSV41_TIER_SSD_DELAY_S` |

A prompt whose prefix is no longer on the device but is in a tier is restored to the device before its prefill resumes, and `cached_tokens` counts it. A hit renews the time of the whole chain. Eviction is leaf first LRU. The blocks of prompts with images are not written to the host and SSD tiers.

### Disk and memory to plan for
Write rate, measured over 3,600 s of AgentX (blocks plus halo records, from the server's `device-to-host` counters; the second B=8 figure comes from replaying the trace with halo records counted at their full size):

| | B=4 | B=8 | B=16 |
|---|---|---|---|
| Committed prefix state, GiB per hour | 8.28 | 16.4 to 19.9 | 34.1 to 34.3 |
| Needed for the default 1.5 h in host DRAM, GiB | 12.4 | 24.6 to 29.8 | 51.1 to 51.5 |
| Needed for the default 4 h on the SSD, GiB | 33.1 | 65.6 to 79.6 | 136.2 to 137.2 |
| Hours the default 96 GiB arena holds | 11.6 | 4.8 to 5.9 | 2.8 |
| Hours the default 1 TiB SSD budget holds | 123.7 | 51.5 to 62.4 | 29.8 to 30.1 |

Needed GiB = rate x retention hours (the three lower rows are that arithmetic). Real traffic with longer or shorter prompts commits more or less. If the arena or the SSD budget is smaller than the hours you need, the oldest entries leave early.

- **Host memory.** The arena counts against the container memory cap (`docker run --memory`). The engine uses about 272 GiB at ready, so the full arena needs a cap of at least 384 GiB (272 + 96 + 16 GiB slack). With a smaller cap the arena shrinks to cap - engine - 16 GiB, and it never exceeds host `MemAvailable` - 40 - 16 GiB. A clipped arena is logged at start-up in one line that names the cap, the engine size used, the size chosen and the hours of traffic it holds, for example `tier: host budget 96.00 GiB does not fit: container cap room 48.00 GiB (cap 336.0 - engine 272.0 (estimate 272, anon now 5.0) - slack 16) -> using 48.00 GiB (holds about 2.4 h of B=8 traffic at 19.9 GiB/h: expect retention_shortfall beyond that)`. The first decode step logs `APC tier memory at the first decode step` with the cap, the anonymous memory and the room left. Leave at least 20 GiB of margin under the cap: the engine keeps growing after the tier is built (55 GiB at B=4 in one gate on a 336 GiB cap). Below `DSV41_TIER_MEM_GUARD_GIB` (3 GiB) of room the tier turns read-only (it serves hits and admits no new block; the log says `tier READ-ONLY`) and admits blocks again 2 GiB above that.
- **SSD directory.** `/cache/apc_tier` is inside the cache mount (`-v $CACHE:/cache`). **It must be a persistent mount**: the SSD tier is what survives a server restart and a board reset, and a directory inside the container is lost with the container. After a reset, check that the cache NVMe is mounted before booting (a reset can detach it; the directory is empty while it is unmounted, and the entries return when it is mounted again). The SSD budget is clipped to the free space of its filesystem minus 1 GiB. Layout `<path>/<fingerprint>/<digest[:2]>/<digest>.blk|.ha|.hb`, files mode 0600; entries of another build or checkpoint are never read, and files of other fingerprints older than 24 h are removed when the directory is scanned. The tier needs room for one block in the arena at least; if it cannot hold one it turns itself off and the device cache continues.
- **After a restart** the server scans the SSD directory at boot and serves hits from it at once; the host arena is empty and refills on use.
- **Wiping.** `reset_prefix_cache` (`POST /reset_prefix_cache`, available with `VLLM_SERVER_DEV_MODE=1`) wipes all three tiers and unlinks the files. Otherwise entries go with their retention time; delete `$CACHE/apc_tier` to remove them earlier.
- **Faults never change an answer.** An unreadable or full SSD pauses SSD writes for 300 s and resumes (log line `SSD writes paused for 300 s`); a corrupt or truncated file is dropped with its descendants (`corrupt SSD entry ... dropped`) and the request recomputes; a failed restore is a plain recompute.

### Pinning a prefix
Send `"vllm_xargs": {"tt_pin": "3h"}` with the request that computes the prefix (the system prompt). `1` (or `true`) pins for 1 h; a duration (`"30m"`, `"3h"`, `"7d"`) or a number of seconds pins for that long, at most 7 days. The block-aligned prefix stays on the device and in the tiers until the deadline; a pin beyond the 2 % cap pins nothing (counted as `pin refused`). An invalid hint is ignored. Other requests and the idle time do not evict a pinned prefix before its deadline.

### Reading the eviction counters
The `pone APC:` line in the server log carries a `tier:` part:
- `hits N (tok; host x ssd y)`, `restored MiB`, `failed`, `partial`: what the tiers served.
- `demoted N blocks + M records (queued Q, forced evictions F, unpersisted U)`: the write-through. `forced evictions` counts blocks dropped from the device before they were written, because a burst of prefills commits faster than the write-through drains; `unpersisted` counts device evictions of blocks the tier did not hold.
- `retention_shortfall`: blocks dropped from the host tier before their retention time, because the arena was full.
- `host used/capacity GiB`, `ssd GiB`: the fill of the two tiers.
- `pins N refused R`, `memguard N trips` (and `READ-ONLY` while it is on).
- `halo evicted before persist a/b`, `lookups partial on halo a/b`: halo records that left the device before the tier had them, and the lookups that lost tokens to it (the next prompt resumes at the previous record and recomputes the gap).
- `flush ticks ... blocks ... ms ... queue`: the write-through's work and its backlog.

`DSV41_TIER_LIVE_DIR` lets an operator change the flush knobs and `DSV41_TIER_RETENTION_H` on a running server (one file per knob, first line).
