# DeepSeek-V4.1-Flash on a Blackhole Galaxy: getting started

Image `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.25.0-b5fecba-c82da22` (release 0.25.0, image id `ddb441207b25`; local build tag `dsv41-flash-local:rel6-b5fecbaade7-c82da22-5e13a0327` is the same image)

Server and benchmark client both run on the same host; everything below assumes that.

## 1. Requirements
- Blackhole Galaxy host (32 chips, `tt-smi -ls` shows 64 lines), 1G hugepages at `/dev/hugepages-1G`, Docker.
- At least 250 GB of free RAM (`MemAvailable`) before each boot.
- A fast local NVMe mounted for the cache (below: `$CACHE`). Board resets (`tt-smi -glx_reset`) can detach it: remount and check before booting.
- The DeepSeek-V4.1-Flash checkpoint directory (`$CKPT`, with `config.json`, `tokenizer.json`, `tokenizer_config.json`).

## 2. Start the server
Pick the entry by batch size: `deepseek-v41-flash-b8-1m` (8 users) or `deepseek-v41-flash-b16-1m` (16 users). Both give 1M context per user. Both entries carry the optimisation stack and the image/prefix-cache fix flags (see RELEASE_NOTES.md); no extra flags are needed. The `b16-1m` entry selects the `t16_kernels/final` JIT kernel overlay (`TT_METAL_KERNEL_PATH` in the catalog); the 9 overlay files are already inside the image (`/home/container_app_user/tt-metal/models/demos/blackhole/deepseek_v41_flash/tt/t16_kernels/final`, sha256-identical to the 0.24.0 image's) and nothing has to be mounted. The `b8-1m` entry runs on the stock kernels (no `TT_METAL_KERNEL_PATH`).

```bash
IMG=ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.25.0-b5fecba-c82da22
IMPL=deepseek-v41-flash-b8-1m                      # or deepseek-v41-flash-b16-1m
CKPT=/path/to/DeepSeek-V4.1-Flash
CACHE=/path/to/nvme/cache      # directory on the NVMe that holds the TT cache (weights/, unified/, kernels/); empty on a new host, the first boot fills it, reuse the same directory for later boots
STATE=$CACHE/serve_state
mkdir -p $STATE/{hf,cache_root,logs,traces} $CACHE/kernels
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
  -e MODEL_WEIGHTS_DIR=/ckpt -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 \
  -e HOME=/tmp -e USER=$(id -un) -e LOGNAME=$(id -un) \
  $IMG --model deepseek-ai/DeepSeek-V4.1-Flash --tt-device blackhole_galaxy --no-auth --impl $IMPL
```

Boot took 27 to 37 minutes at B=8 (1,640 to 2,191 s) and 34 to 42 minutes at B=16 (2,054 to 2,515 s) on hosts that had run it before (measured with this image family; the B=16 first boot on a host with a partly empty cache took 61 minutes); the first boot on a new host builds the weight cache and took about 2 hours at B=8 on our slowest host (91 minutes just to build the model). Wait for `Application startup complete` in `docker logs dsv41` (or `curl localhost:8000/health` returning 200), then test:

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":32}'
```

The server uses `--network host`, so the client on the same host reaches it at `localhost:8000`; the docker command is the same as for a remote client.

## 3. Run AgentX
AgentX runs from the same image, as a second container next to the server (server and client on the same host). The default is the full run: the full trace corpus for 3600 s, with sessions equal to the batch size (8 for B=8, 16 for B=16).

```bash
OUT=$HOME/agentx_out          # results; keep this OFF the cache NVMe (a board reset detaches it)
HFC=$HOME/agentx_hf           # downloaded trace dataset, reused between runs
mkdir -p $OUT $HFC

docker run --rm --network host --user $(id -u):$(id -g) -e HOME=/tmp -v /etc/passwd:/etc/passwd:ro \
  -v $OUT:/agentx_out -v $HFC:/agentx_hf \
  --entrypoint /home/container_app_user/tt-inference-server/scripts/dsv41_agentx/run_agentx.sh \
  $IMG 8                       # 8 for the B=8 server, 16 for the B=16 server
```

Options after the batch size: `--duration SECONDS` (default 3600, minimum 900), `--server-url URL` (default `http://localhost:8000`), `--concurrency N` (default = batch size).

What it needs:
- The first run downloads the public trace dataset (about 2 GB, `huggingface.co`, no token) into `$HFC`; later runs are offline.
- Everything else (tokenizer, InferenceX with aiperf 0.12.0, the metrics script) is in the image.

When it finishes it prints the headline metrics (TTFT p50/p90, ITL, interactivity, aggregate tok/s, request counts) and keeps them in `$OUT/agentx_summary.txt`; the full aiperf output is under `$OUT/workflow_logs`.

After the run, check the server log (`docker logs dsv41`): no `Traceback`, `TT_FATAL` or `no prefill slot`; no `d2d fallback`; cache hit above 95%.

Client and server share the host CPUs; we ran our benchmarks with the client on a separate host.

Disk: the trace dataset cache in `$HFC` is about 3.5 GB; keep `$OUT` and `$HFC` on a disk with free space. The cache hit rate in `agentx_summary.txt` is measured from prompt tokens at the client; the server log's rolling counter reads a few points lower.

Stop the server when you are done: `docker stop dsv41 && docker rm dsv41`. Pinned host RAM is only released by a host reboot, so check `MemAvailable` (at least 250 GB) before the next boot.

## 4. Operations
- Before every boot after a reset: cache mounted, 64 `tt-smi -ls` lines, `MemAvailable` at least 250 GB.
- Pinned RAM leaks over repeated server runs; reboot the host when `MemAvailable` drops under 250 GB between runs.
- One server per board; no other device process while it runs.
- Logs: `$STATE/logs` and `docker logs dsv41`.
