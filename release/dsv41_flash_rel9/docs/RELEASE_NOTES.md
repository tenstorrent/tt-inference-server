# DeepSeek-V4.1-Flash on Blackhole Galaxy: release notes (0.28.1, rel9.1)

Start-up and benchmark commands: `GETTING_STARTED.md`. Build: `BUILD_FROM_SOURCE.md`. Measurements: `RESULTS.md`.

The release is branch `ssinghal/dsv4.1-rel9.1` in tenstorrent/tt-metal (`aa302590ae0`) and tenstorrent/tt-inference-server (`b5a1bdfd4`), and branch `ssinghal/dsv4.1-rel9` in tenstorrent/vllm-tt-plugin (`0bddb60`). The image holds tt-inference-server `b5a1bdfd4`; the branch adds these docs on top of it.

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.28.1-aa30259-0bddb60` (digest `sha256:e1050dc9cb0c2737535c645df8f180ae1d147e18788ff8d9dc6a11f8a4daa349`). Get it with `docker pull <that tag>`. The package belongs to the tenstorrent organization on ghcr.io; if the pull is refused, run `docker login ghcr.io` with an account that has read access. The same image was built locally as `dsv41-flash-local:rel9.1-aa302590ae0-0bddb60-b5a1bdfd4` (image id `sha256:e1050dc9cb0c2737535c645df8f180ae1d147e18788ff8d9dc6a11f8a4daa349`); to build it yourself, see BUILD_FROM_SOURCE.md.

The tt-metal tree, the vllm-tt-plugin and the catalog are baked into the image. Nothing is mounted except the usual weight, cache and state directories (one exception: see Known issues). The image passed its manifest check (37,867 files), the import smoke of all three entries and the in-image CPU tests. Its version files and the catalog's `release_version` read 0.28.1.

## What is supported

| | B=4 | B=8 | B=16 |
|---|---|---|---|
| Users | 4 | 8 | 16 |
| Max request length (prompt + requested output) | 1,044,480 tokens | same | same |
| Launch | `--impl deepseek-v41-flash-b4-1m-pone-pb` | `--impl deepseek-v41-flash-b8-1m-pone-pb` | `--impl deepseek-v41-flash-b16-1m-pone-pb` |
| Start-up (host and cache used before) | 1,742 s (29 min) and 1,141 s (19 min), two boots | 1,292 s (22 min), one boot | 1,412 s (24 min), one boot |

The B=8 entry is the default when `--impl` is not given.

Serving features:
- OpenAI-compatible API (chat, completions, streaming). Requests beyond the user count queue.
- Image input in all three entries (`DSV41_VISION=1`). Images are prefilled on P, the prefill model.
- Speculative decoding with the model's MTP drafter (adaptive k in {3, 5}), lossless.
- On-device sampling (temperature, top-k, top-p, per-request seed).
- Prefix caching (APC), on by default and kept on P's state. Cross-row hits are on. Row-match admission is off (`DSV41_ROW_MATCH_K=0`).
- Chunked prefill interleaved with decode: 2 prefill steps to 1 decode step, one 5,120-token P chunk per prefill step.
- Every prefill runs on P inside the served process ("P-only prefill"), one request in prefill at a time.

## What is new in 0.28.1
- **Fix for pre-bound users** (tt-metal `aa302590ae0`, `DSV41_ADMIT_PREBIND_PARK=1`). A request with a prefix-cache hit no longer reads cached state that a speculative verify round overwrote, so its output follows the model (next section).
- **Unchanged from 0.28.0:** the decode optimizations, the plugin (`0bddb60`), P-only prefill, the prefix cache, images, the request length limit and the prefill scheduling. In each release entry, only `DSV41_ADMIT_PREBIND_PARK` changed; the catalog's `release_version` reads 0.28.1.

## What changed: the pre-bind fix
The key below is set in both env blocks of each release entry (`env_vars` and `device_model_spec.env_vars`), so a launch needs no extra env. tt-metal `aa302590ae0` reads it; it is off by default in code.

| group | keys | B | what it does |
|---|---|---|---|
| Pre-bind park | `DSV41_ADMIT_PREBIND_PARK=1` | all | a user that is bound to its slot but not live in a speculative verify round runs that round at its bound position (its prefix-cache hit) instead of position 0, so the round's writes land on positions that its first prefill chunk rewrites |

**The bug it fixes.** The release entries pre-bind a request with a prefix-cache hit to its user's slot at a decode step, before its first prefill chunk (`TT_PREFILL_PREBIND=1`). Without the fix, a verify round in which that user is not live runs the user's row at position 0. The row's writes land on positions 0 to k of the user's cached state: the key slab that the bind has just restored (the indexer key slab of layer 14, rows 0 to 32, in our device test), its pages and its ring. The request then reads that state, and the prefix-cache records saved from it carry it to later requests. Outputs drift from the model. In a device test, only the pre-bind order changed the request's prefill logits (all 129,280 of them). In a 64-session greedy replay, the path without the fix picked tokens that a CPU reference forward of the checkpoint rejects by 1.4 to 1.7 logits, at three of three confident decision points.

**With the fix,** pre-binds stay on. Live rows and the plain decode step are unchanged (CPU test). In the greedy replay at B=8 and B=16, 0.28.1 picks the CPU reference's token where the path without the fix did not; at B=4 the replay output is the same with and without the fix.

## Benchmark results

### AgentX (InferenceX agentic trace replay)
3,600 s, closed loop, sessions equal to the batch size, fresh boot after a board reset, the catalog's default settings, one run per batch size. Values are aiperf's own.

| | B=4 (4 sessions) | B=8 (8 sessions) | B=16 (16 sessions) |
|---|---|---|---|
| Requests completed (client errors) | 491 (0) | 1,037 (0) | 1,696 (0) |
| Output tok/s | 166.3 | 305.2 | 460.1 |
| Per-user output tok/s (median / average) | 138.9 / 395.5 (a) | 94.8 / 108.9 (a) | 55.7 / 63.1 (a) |
| TTFT p50 / p90 / p99 | 0.73 / 1.88 / 3.21 s | 0.71 / 1.67 / 4.13 s | 0.73 / 1.62 / 3.42 s |
| ITL mean / p50 / p90 / p99 | 7.70 / 7.20 / 10.24 / 15.66 ms | 11.42 / 10.54 / 15.96 / 24.76 ms | 19.71 / 17.96 / 27.48 / 46.12 ms |
| Decode round p50 (server log) | 20.7 ms | 25.9 ms | 35.6 ms |
| Cache hit (prompt tokens) | 97.25 % | 96.75 % | 96.43 % |
| Prompts over 200k tokens: TTFT p50 / max | 1.60 s / 3.13 s (n=128) | 1.27 s / 6.45 s (n=156) | 1.56 s / 5.98 s (n=183) |
| Server error lines | 0 | 0 | 0 |

(a) Without the replies that aiperf scores above 300 tok/s, the averages are 136.1 (B=4), 94.3 (B=8) and 56.1 (B=16).

### Evals
All evals ran with the catalog env only.

| 0.28.1 image | B=4 | B=8 | B=16 | gate |
|---|---|---|---|---|
| GSM8K (flexible-extract, 1,319 problems) | 0.9613 ± 0.0053 (1,268 correct) | 0.9621 ± 0.0053 (1,269) | 0.9598 ± 0.0054 (1,266) | 0.9577 (1,264 correct) |
| GPQA diamond, thinking on (198) | 0.9293 ± 0.0183 (184) | 0.9141 ± 0.0200 (181) | 0.9091 ± 0.0205 (180) | 0.76 |
| tau3 airline (50 tasks) | 0.74 (37 of 50, 0 errored trials) | 0.70 (35, 0 errored) | 0.70 (35, 0 errored) | 0.60 |

## Known issues
- **Request length.** The limit is 1,044,480 tokens (prompt plus requested output); the model context is 1,048,576. A 1,044,224-token prompt leaves room for 256 output tokens.
- **One request in prefill at a time.** Long cold prompts that arrive together are prefilled one after another, so the last one waits for all the others. Because the next prefill is picked by shortest remaining prefill, short requests can pass long ones.
- **The server launch mounts a directory at a developer path.** P's spec (`BRINGUP_SPEC`) names its artifact root as `/home/ttuser/ssinghal/tt-metal-cache/p7demo/art`. Every verified boot mounted a host directory there, as GETTING_STARTED.md does.
- **B=16 trace region.** The B=16 entry sets `trace_region_size` to 1.0e9 in its `device_model_spec` block and in `DSV41_TRACE_REGION`, but to 1.2e9 in its entry-level `override_tt_config`. The B=16 server runs with 1.0e9, and every B=16 number here was measured with it. B=4 and B=8 use 1.2e9 in both places.
- **The decode model's own prefill path is still in the tree** (`DSV41_PONE=0`). The release entries never run it.
- **Stale text in the catalog and the image.**
  - Catalog: the release entries carry `status` EXPERIMENTAL. The B=16 `model_id` contains "vlm". The entries' `metadata.opt` text says "rel9 (local, not pushed)", and `metadata.pone` still says "rel8 (0.27.2)".
  - Image: the catalog sits under `release/dsv41_flash_rel8/` in the image's tt-inference-server tree, and the replica table path names that directory. `BUILD_INFO` and the image's description label say "local, not pushed" and give pre-release branch names.
  - None of this changes what runs.
- Structured output (`json_schema`, `json_object`, `tool_choice="required"` or a named tool) is accepted (HTTP 200) and runs without speculative drafts, one token per round.

## Sources
The 0.28.1 runs are from 2026-12-16 to 2026-12-18 (UTC).
