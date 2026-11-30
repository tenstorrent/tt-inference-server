## 3. Run AgentX (from inside the image, no other files needed)

Image with the AgentX client: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.25.0-b5fecba-c82da22`. The AgentX client tree and baked client environment are those of the 0.24.0 release image (scripts/dsv41_agentx/agentx_metrics.py only has a clearer import error).

The default is the full run: full trace corpus, 3600 s, sessions = batch size (8 or 16). Start the client in a second container on the same host as the server (server uses `--network host`):

```bash
IMG=ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.25.0-b5fecba-c82da22
OUT=$HOME/agentx_out/b8_$(date -u +%m%d_%H%M)     # NOT on the cache NVMe (a board reset can detach it)
HFC=$HOME/agentx_hf                              # keeps the trace dataset between runs
mkdir -p $OUT $HFC
docker run --rm --network host --user $(id -u):$(id -g) -e HOME=/tmp -v /etc/passwd:/etc/passwd:ro \
  -v $OUT:/agentx_out -v $HFC:/agentx_hf \
  --entrypoint /home/container_app_user/tt-inference-server/scripts/dsv41_agentx/run_agentx.sh \
  $IMG 8                       # 8 for the B=8 server, 16 for the B=16 server
```

Options after the batch size: `--duration SECONDS` (default 3600, minimum 900), `--server-url URL` (default `http://localhost:8000`, use this for a client on another host), `--mode full|ci`, `--concurrency N` (default = batch size), `--cache-salt STR`. The same script can be run in the server container: `docker exec -e OUT_DIR=<mounted dir> -e HF_HOME=<mounted dir> dsv41 .../run_agentx.sh 8`.

What the command does: seeds the HF cache with the baked tokenizer, downloads the trace dataset on the first run, takes the server's own entry from the baked catalog, runs `run.py --workflow agentic_traces` (tt-inference-server inside the image, aiperf 0.12.0 from InferenceX at the pinned ref), then prints the InferenceX metrics summary (TTFT p50/p90, ITL, interactivity, aggregate tok/s) and writes it to `$OUT/agentx_summary.txt` and `ix_metrics.json`. Results, logs and the report are under `$OUT/workflow_logs/`. A run takes the profiling duration plus about 10 to 20 minutes for dataset load and warmup.

Baked in the image: tt-inference-server with the DeepSeek-V4.1-Flash AgentX entries (b8/b16 1M, concurrency = batch size, full corpus), the AGENTIC_TRACES virtualenv (Python 3.12, aiperf fork, InferenceX at the pinned ref `8f12037728d6`), the tokenizer files, the aggregation code.
Needs network on the first run only: the public trace dataset `semianalysisai/cc-traces-weka-062126` (about 2 GB, huggingface.co, no token) into `$HFC`; later runs with the same `$HFC` are offline. Nothing else is fetched (no PyPI, no GitHub, no tokenizer download).

Same-host notes: client and server share host CPUs (we measured B=8, 900 s: 180 requests, 0 errors, TTFT p50/p90 1.9/5.2 s, ITL p90 37 ms, 97% cache hit); the server prints no `SERVER_READY`, readiness is `GET /health` = 200 / "Application startup complete". A cold boot with empty kernel/weight caches took about 2 hours on one host (27 min with warm caches).
