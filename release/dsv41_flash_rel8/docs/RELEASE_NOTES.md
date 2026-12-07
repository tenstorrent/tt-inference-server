# DeepSeek-V4.1-Flash on Blackhole Galaxy: release notes (0.27.2, rel8)

Start-up and benchmark commands: `GETTING_STARTED.md`. Build: `BUILD_FROM_SOURCE.md`. Measurements and the run directory behind every number: `RESULTS.md`.

Tags: [M] measured, [C] computed from measured values, [E] estimate, [code] read from code or the catalog.

The release is branch `ssinghal/dsv4.1-rel8` in three repositories: tenstorrent/tt-metal `5eadda70cbe`, tenstorrent/vllm-tt-plugin `103727c`, tenstorrent/tt-inference-server `3cb9cc30a`.

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.27.2-5eadda7-103727c` (digest `sha256:8c68137ab1f623ff76778f51b9f0c7ea9cef43381745d4db26dadbfafd7dcbe9`, 27.8 GB). Get it with `docker pull <that tag>`. The package belongs to the tenstorrent organization on ghcr.io; if the pull is refused, run `docker login ghcr.io` with an account that has read access. The same image was built locally as `dsv41-flash-local:rel8-5eadda70cbe-103727c-3cb9cc30a`; to build it yourself, see BUILD_FROM_SOURCE.md.

The tt-metal tree, the vllm-tt-plugin and the catalog are baked into the image. Nothing is mounted except the usual weight, cache and state directories (one exception: see Known issues). The image passed its manifest check (37,719 files), the import smoke and the in-image CPU tests on our test host [M].

## What is supported

| | B=4 | B=8 | B=16 |
|---|---|---|---|
| Users | 4 | 8 | 16 |
| Max request length (prompt + requested output) | 1,044,480 tokens [code]. Longer requests get HTTP 400 and the server keeps running [M] | same | same |
| Launch | `--impl deepseek-v41-flash-b4-1m-pone-pb` | `--impl deepseek-v41-flash-b8-1m-pone-pb` | `--impl deepseek-v41-flash-b16-1m-pone-pb` |
| Start-up (warm caches, one host) | 1,535 to 1,657 s (26 to 28 min) over two boots [M] | 1,379 to 1,749 s (23 to 29 min) over four boots [M] | 1,595 to 1,965 s (27 to 33 min) over four boots [M] |

Serving features:
- OpenAI-compatible API (chat, completions, streaming). Requests beyond the user count queue.
- Image input in all three entries (`DSV41_VISION=1`). Images are prefilled on P (below).
- Speculative decoding with the model's MTP drafter (adaptive k in {3, 5}), lossless.
- On-device sampling (temperature, top-k, top-p, per-request seed).
- Prefix caching (APC), on by default and kept on P's state (below). Cross-row hits are on. Row-match admission is off (`DSV41_ROW_MATCH_K=0`).
- Chunked prefill interleaved with decode: 2 prefill steps to 1 decode step, one 5,120-token P chunk per prefill step.

## What is new in 0.27.2
- **CPU tests brought up to date with the release code**: 6 test files of the decode model (tt-metal `5eadda70cbe`) and 1 of the plugin (`103727c`). The in-image CPU tests now pass with no list of known failures.
- The catalog's `release_version` is 0.27.2 (tt-inference-server `3cb9cc30a`). Nothing else in the catalog changed.
- The served code, every catalog setting and the AgentX client are those of 0.27.1: the file manifests of the two images differ only in the test files, the catalog's version text and the build script's record of the tree commit [M]. The 0.27.1 measurements therefore stand for 0.27.2.

Since 0.27.0 (new in 0.27.1):
- **B=4 entry** `deepseek-v41-flash-b4-1m-pone-pb` (4 users, 1 per mesh row) with the same P-only prefill, prefix cache and image settings as B=8 and B=16. Measured: AgentX and the regression checks, no evals (below).
- **The catalog holds only the three release entries** (`release_version` 0.27.1). The B=8 entry is the default when `--impl` is not given (`default_impl`). Every other value of the B=8 and B=16 entries is unchanged from 0.27.0 [code].
- **AgentX client:** `run_agentx.sh` accepts batch size 4 and takes its client settings from the rel8 entry of the batch size.
- **Benchmark client options** `TT_BENCH_NO_MIN_PROMPTS` and `TT_BENCH_C1_PROMPTS` (tt-inference-server `fd7435f9d`).
- tt-metal and vllm-tt-plugin were the same commits as in 0.27.0.

## What rel8 brings (since 0.27.0)

### 1. Every prefill runs on P inside the served process ("P-only prefill")
- P is a separate DeepSeek-V4.1-Flash prefill model (`models/demos/deepseek_v41_flash_d_p`). It runs inside the decode model's process, on the same 4x8 mesh (FABRIC_1D_RING, 2 command queues), and handles every prefill: text, images, cold prompts, and the short suffix after a prefix-cache hit. The decode model's own prefill path is not used.
- Each chunk uses the whole machine. The main chunk is 5,120 tokens; requests whose new suffix fits in 1,024 tokens use a 1,024-token lane. Layers 21 to 39 run only on the last 3,072 rows of a prompt (the tail zone). Chunks are traced. Layers 21 to 39 and every routed expert reuse the decode model's weights, so there is one copy.
- P reads and writes the server's own state: the paged KV pool, key slabs, window rings and prefix-cache stores. A request with a prefix-cache hit starts on P at the hit, with no replay.
- Scheduling: one request in prefill at a time, picked by shortest remaining prefill (`TT_PREFILL_STEP_PICK=srpt`). At most 2 chunks are in flight. A step with no final chunk returns as soon as its chunks are enqueued.
- The decode model and P share one host copy of the Engram (n-gram) tables (`DSV41_PONE_ENGRAM_SHARE=1`).
- Measured [M]: a cold 1,044,224-token needle prompt (24 output tokens) completed in 21.7 s at B=4, 21.8 s at B=8 and 21.9 s at B=16.

### 2. Prefix-cache resume that stays inside P's slot (tt-metal `1aa381475fa`)
P's slot is 1,044,480 tokens (204 x 5,120). A prefix-cache hit is planned only where every resumed chunk ends inside the slot. Verified on all three entries [M]: a 1,044,224-token needle prompt, run cold and then repeated (prefix hit), finds the needle and gives the same answer both times.

### 3. `max_model_len` = 1,044,480
The catalog caps the context at P's slot (`max_context`, `max_model_len` and, at B=4 and B=16, `MAX_MODEL_LENGTH`). vLLM refuses longer requests with HTTP 400 before they reach the engine. Verified on all three entries [M]: a 1,046,000-token prompt got HTTP 400 in 0.1 s; after it, `/health` returned 200 and a short request returned 200.

### 4. Catalog settings of the release entries [code]
- The full P-only prefill flag set is written out in every env block: `DSV41_PONE=1` plus the composed keys. These include `PONE_RESUME_ALIGN=1`, `BRINGUP_SPEC` (P's spec inside the image) and `BRINGUP_RESULTS_DIR=/tmp/bringup_results` (writable for `--user`).
- Decode settings: `DSV41_SDPAOUT_L1=1`, `DSV41_ROPE_SHARD=0`, `DSV41_ENGRAM_RAM_BG=1`, `TT_METAL_MOE_COMPUTE_KERNEL=ring`, `TT_NUM_COMMAND_QUEUES=2`, `DSV41_L1_ACT=0`, `DSV41_QKH_L1=0`, `DSV41_RC_L1=0`. B=4 and B=16 also set `DSV41_ATTN_FRONT_SMALL=1` and `DSV41_FUSE_TAIL_SMALL=1`; B=4 sets `DSV41_COPY_GUARD_AF_T=4,6`.
- Placement: at B=4 and B=16, new requests go to the mesh row with the least live context (`DSV41_PONE_PLACEMENT=ctx`).
- Prefix-cache stores: halo stores 192/64 (B=4, B=8) and 240/64 (B=16); key blocks 4,096 (B=4, B=8) and 8,192 (B=16).
- Switches of the decode model's own prefill path are set to 0: `DSV41_CONT_FIRST`, `DSV41_PIECE_LAG`, `DSV41_PREFILL_ROW_AWARE`, `TT_PREFILL_ROW_AWARE`, `DSV41_PROTECT_PARTIAL`, `DSV41_SLIVER_EXTEND`, `DSV41_ROW_MATCH_K`.
- vLLM / device: `max_num_batched_tokens` 5,120, `long_prefill_token_threshold` 5,120 (one P chunk), `l1_small_size` 24,576, `num_command_queues` 2, `trace_region_size` 1.2e9 (B=4, B=8) / 1.0e9 (B=16; see Known issues).
- Every entry runs the kernels of the release tree (no kernel overlay).

## Benchmark results

### AgentX (InferenceX agentic trace replay)
3,600 s, closed loop, sessions equal to the batch size, fresh boot, the catalog's default settings. Values are aiperf's own [M] unless tagged. All three ran on the 0.27.1 image, whose served code and settings 0.27.2 keeps unchanged (RESULTS.md, Provenance).

| | B=4 (4 sessions) | B=8 (8 sessions) | B=16 (16 sessions) |
|---|---|---|---|
| Verdict (gate report) | PASS | PASS | PASS |
| Requests completed (client errors) | 449 (0) | 972 (0) | 1,444 (0) |
| Output tok/s | 152.0 | 276.1 | 416.7 |
| Per-user output tok/s (average / median) | 145.3 / 100.7 (a) | 79.8 / 71.4 (a) | 48.9 / 46.2 (a) |
| TTFT p50 / p90 / p99 | 0.73 / 1.92 / 8.43 s | 0.72 / 1.83 / 4.69 s | 0.75 / 1.68 / 3.32 s |
| ITL mean / p50 / p90 / p99 | 10.6 / 9.9 / 14.2 / 21.1 ms | 15.4 / 14.0 / 21.7 / 32.8 ms | 24.0 / 21.6 / 32.0 / 64.1 ms |
| Cache hit (prompt tokens) | 97.23 % | 96.68 % | 96.39 % |
| Prompts over 200k tokens: TTFT p50 / max | 1.64 s / 16.89 s (n=119) [C] | 1.36 s / 4.71 s (n=114) [C] | 1.60 s / 6.63 s (n=166) [C] |
| Server error lines | 0 | 0 | 0 |

(a) aiperf's average includes a few records it timed only up to an early chunk of the response (rates above 300 tok/s; their full responses ran at 38 to 88 tok/s) and, at B=4, a 2-token reply. Without the records above 300 tok/s the averages are 100.3, 70.7 and 46.4 [C] (RESULTS.md, Summary).

### Evals
| 0.27.0 image | B=8 | B=16 | gate |
|---|---|---|---|
| GSM8K (flexible-extract, 1,319 problems) | **0.9568 ± 0.0056: below the gate** (1,262 correct; the gate needs 1,264) [M] | 0.9583 ± 0.0055 (1,264 correct, the minimum that meets the gate) [M] | 0.9577 |
| GPQA diamond, thinking on (198) | 0.9040 ± 0.0210 [M] | 0.8939 ± 0.0219 [M] | 0.76 |
| tau3 airline (50 tasks) | 0.76 (38 of 50, 0 errored trials) [M] | 0.78 (39 of 50, 0 errored trials) [M] | 0.60 |

These notes report no B=4 evals. The evals ran on the 0.27.0 image, which serves the same code (RESULTS.md, Provenance).

## Known issues
- **B=8 GSM8K misses its gate by 2 problems.** It scored 0.9568 (1,262 of 1,319); the gate 0.9577 needs 1,264. GSM8K is sampled (8-shot chain of thought, temperature 1.0, top-p 0.95, seed 42), and the binomial standard error is 0.0056, about 7 problems [C]. B=16 scored exactly 1,264, the minimum that meets the gate.
- **Request length.** A request (prompt plus requested output) above 1,044,480 tokens gets HTTP 400, although the model context is 1,048,576. A 1,044,224-token prompt leaves room for 256 output tokens.
- **One request in prefill at a time.** Long cold prompts that arrive together are prefilled one after another, so the last one waits for all the others. Because the next prefill is picked by shortest remaining prefill, short requests can pass long ones.
- **The B=8 and B=16 evals were measured with verification-only diagnostics on** (RESULTS.md, Provenance). One of them, `DSV41_PONE_IDLE_CHECK=1`, runs on the engine thread when the last live request ends, so the next request waits; the cost per event was not logged. The AgentX runs and the regression checks had none of them.
- **Greedy output of a cold prompt and of its prefix-hit repeat can differ.** On a 200,000-token prompt with 128 greedy tokens, the first different token was at index 10 (B=4), 18 (B=8) and 10 (B=16) [M].
- **The server launch mounts an empty directory at a developer path.** P's spec (`BRINGUP_SPEC`) names its artifact root as `/home/ttuser/ssinghal/tt-metal-cache/p7demo/art`. Every verified boot mounted an empty host directory there, as GETTING_STARTED.md does. On our host that directory was still empty after every run [M]. A boot without the mount was not tested.
- **B=16 trace region.** The B=16 entry sets `trace_region_size` to 1.0e9 in its `device_model_spec` block and in `DSV41_TRACE_REGION`, but to 1.2e9 in its entry-level `override_tt_config` [code]. tt-inference-server passes the `device_model_spec` values to vLLM, so the B=16 server runs with 1.0e9, and every B=16 number here was measured with 1.0e9 [M, server log]. B=4 and B=8 use 1.2e9 in both places.
- **The decode model's own prefill path is still in the tree** (`DSV41_PONE=0`). The release entries never run it.
- **Stale text in the catalog and the image.**
  - Catalog: the release entries carry `status` EXPERIMENTAL. The B=16 `model_id` contains "vlm".
  - None of this changes what runs.
- **Ethernet links on our test host.** After several audited board resets, the links on our host came up degraded: one Ethernet channel down on one or two chips. One B=8 boot failed with `sparse_all_gather_2d: (0, 0) -> (3, 0) is not a direct link`; a retry after another reset passed. The B=16 eval boot ran with one channel down on two chips and passed. The final AgentX runs started with every link live. This is a lab and hardware note, not a product defect. Check the link state after a reset.
- Host RAM use of the server was not measured. Our host had 488 to 536 GB available before each boot [M].
- These features are not supported with speculative decoding and return HTTP 400: `logprobs`, structured output, `logit_bias`, `bad_words`, `allowed_token_ids`, `min_tokens`, `min_p`. Size client concurrency to the batch size: with more sessions than users, requests queue and the cache hit rate drops.

## Sources
Run directories under `/mnt/tt-data/ssinghal/dsv4-logs/program/relpf/pone/rel8/runs/` (our test host, 2026-12-05 to 07):
- `r2t8`, `r2t16`: evals on 0.27.0 (`ev/evals.txt`, `vis/`).
- `r7f4`, `r7f8`, `r7f16` (0.27.1): AgentX, regression checks, vision gates (`report.md`, `gate_report.json`, `ax_art/profile_export_aiperf.json`, `ax_art/profile_export.jsonl`, `extra/summary.txt`, `vis/`).
- `img0272` (0.27.2): image check, CPU tests, manifest diff against 0.27.1 (`verify.out`, `manifest_diff.txt`; `cpu_image_img0272.txt`).
