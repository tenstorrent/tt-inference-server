# DeepSeek-V4.1-Flash on Blackhole Galaxy: release notes (0.25.0)

Start-up and benchmark commands: `GETTING_STARTED.md`. Build: `BUILD_FROM_SOURCE.md`. Measurements: `RESULTS.md`. Raw files behind every number: `RAW_DATA.md`.

Image `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.25.0-b5fecba-c82da22` (image id `ddb441207b25`, the same image as the local build tag `dsv41-flash-local:rel6-b5fecbaade7-c82da22-5e13a0327`), a thin layer over the 0.24.0 release image. The B=16 entry selects the `t16_kernels/final` kernel overlay (files are inside the image, nothing to mount); the B=8 entry runs on stock kernels.

## What is supported

| | B=8 | B=16 |
|---|---|---|
| Users | 8 | 16 |
| Max context | 1,048,576 tokens per user | 1,048,576 tokens per user |
| Launch | `--impl deepseek-v41-flash-b8-1m` | `--impl deepseek-v41-flash-b16-1m` |
| Start-up (measured, warm cache) | 1,640 to 2,191 s (27 to 37 min) over five boots | 2,054 to 2,515 s (34 to 42 min) over three boots with the final image; 3,672 s on a host with a partly empty cache |

Serving features, as in 0.24.0:
- OpenAI-compatible API (chat, completions, streaming); requests beyond the user count queue.
- Image input is enabled in every entry (`DSV41_VISION=1`): verified on `deepseek-v41-flash-b8-1m` and `deepseek-v41-flash-b16-1m` (RESULTS.md, vision section); `deepseek-v41-flash-vlm-b8-1m` (8 users, 1M), `deepseek-v41-flash-vlm` (16 users, 262,144 context) and the B=4 entries were not booted in this release. The 0.24.0 notes said the B=16 / 1M entry is text only: it is not, images work on it.
- Speculative decoding with the model's MTP drafter (adaptive k in {3, 5}), lossless.
- On-device sampling: temperature, top-k (clamped to 32), top-p, per-request seed.
- Routed experts in bfp4 by default.
- Prefix caching (APC) on paged prefill, on by default; cross-row prefix copy on device and row-match admission on (`DSV41_XROW_D2D=1`, `DSV41_ROW_MATCH_K=8`).
- Chunked prefill interleaved with decode (default 2 prefill steps to 1 decode step).

## What is new in 0.25.0

### 1. Vision / prefix-cache fix (image and literal prompts)
Problem fixed: prompts that carry images or the literal text `<｜deepseek_image｜>` were not handled by the paged prefix cache in the standard vLLM way. A text prompt containing the literal image token bypassed the cache (the paged cache refused any prompt with the image token id), and image prompts never hit the paged tier (the plugin skipped the cache for requests with multimodal features and the model refused them). A prompt with the literal text and a real image could also fail to locate its image spans.

Fix, three flags that are ON in the catalog entries (all default off in code):

| flag | where | effect |
|---|---|---|
| `DSV41_APC_LITERAL=1` | model | bypass the prefix cache only when the request really has images; a text prompt with the literal is cached like any other text; Engram dead-marks come from the real image spans, not from token equality |
| `DSV41_APC_IMG_KEYS=1` | model | image prompts are cached in the paged tier with the standard vLLM image identifiers (and `cache_salt`) as block keys; a hit never ends inside an image |
| `TT_MM_PREFIX_KEYS=1` | plugin | hands the image spans (offset, length, identifier) and the cache salt to the model's prefix hook and no longer skips the prefix cache for multimodal requests |

Catalog entries that carry the three flags: every DeepSeek-V4.1-Flash entry with image input and the paged prefix cache: `deepseek_v41_flash_b8_1m` (and `_bfp4`, `_nobfp4`), `deepseek_v41_flash_b16_1m` (and `_bfp4`, `_nobfp4`, `_bfp4_lt35`, `_bfp4_halo`), `deepseek_v41_flash_vlm_b8_1m`, `deepseek_v41_flash_vlm_1m`, `deepseek_v41_flash_1m`, `deepseek_v41_flash_b4_1m` (and `_bfp4`, `_nobfp4`). The two entries without the paged cache (`deepseek_v41_flash`, `deepseek_v41_flash_vlm`) are unchanged. The fix was verified on the `b8-1m` and `b16-1m` entries (RESULTS.md, vision section); the other entries carry the same flags but were not booted.

### 2. Optimisation stack on the B=8 and B=16 entries
Flags in `deepseek_v41_flash_b8_1m`, `deepseek_v41_flash_b16_1m` and their `_bfp4` aliases (same flags at both batch sizes; the only difference besides the batch size is the kernel overlay path, which only the B=16 entry carries, see below):

| flag | what it does |
|---|---|
| `DSV41_PREFILL_UP=1`, `DSV41_APC_PAGED_UP=1`, `DSV41_APC_PAGED_XROW_UP=1` | one prefill slot per mesh row (cheaper prefill per token); cross-row prefix-hit copies with one prefill slot per row, so cache hits survive. B=16 drops the Up=4 slot-bucket windows (`DSV41_PREFILL_SLOT_BUCKETS`) |
| `DSV41_SPLIT_TAIL=1`, `DSV41_LAZY_DRAFT=1` | decode trace split into accept/commit and drafter; the drafter's first tokens are proposed lazily (needs the plugin's accept walk for model-provided drafts) |
| `DSV41_SAMP_EXACT=1` | exact inverse-CDF sampling with cumsum |
| `DSV41_IDX_CS_PUSH=1`, `DSV41_IDX_SEL3=1`, `DSV41_KAPPEND=1`, `DSV41_CCL_FULL_GRID=1` | indexer merge push-gather, key append, CCL semaphores on the full grid |
| `TT_MOE_MUX_L1_FIT_Q=32768` | MoE combine mux L1 guard (C++, prebuilt libraries in the image) |
| `l1_small_size` 20480 | in `additional_config` / `override_tt_config` (required by the stack) |

Kernel overlay (`TT_METAL_KERNEL_PATH`): the `deepseek_v41_flash_b16_1m` entry (and its `_bfp4` alias) sets `TT_METAL_KERNEL_PATH=/home/container_app_user/tt-metal/models/demos/blackhole/deepseek_v41_flash/tt/t16_kernels/final` (JIT kernel overlay: sparse-SDPA K-row cache / dedup readers and the unified routed-expert-FFN reader/writer). It is part of the image (9 files, identical to the 0.24.0 image's) and part of the baked catalog, so the server starts with it from the GETTING_STARTED.md command. **The B=8 entry does NOT select the overlay** (the measured B=8 stack of 220.2 tok/s ran on the stock kernels; the overlay was not tested at B=8). At B=16 the overlay measured faster at c16 than the stock kernels (AgentX 282.0 vs 264.7 tok/s, a single pair of runs inside the ~10% boot-to-boot spread; large-context c16 cells better; RESULT_OVERLAY_B16.md).

Not in the release: bfp4 attention weights (`AF_WDT`) and the shared/router merge (`DSV41_MERGE_SHARED_ROUTER` stays off).

Measured effect, AgentX 3600 s, same method (RESULTS.md, `vs previous release` table): B=8 (stock kernels) 184.4 to 220.2 tok/s (+19.4%), B=16 (overlay) 227.5 to 282.0 tok/s (+24.0%; 264.7 tok/s on stock kernels), TTFT p99 36.2 to 15.6 s (B=8) and 66.4 to 25.1 s (B=16), cache hit unchanged (96.7% and 95.7%). Recorded earlier (BASELINES.md, B=8, not measured in this release): control 184.65 / 184.99, stack 206.4 / 207.0, stack plus lazy draft 218.9 / 219.9, noise ±2.3%; the Up=1 setting with cross-row copy is the main part of the gain (+11.8%), the lazy draft adds about 5.8%.

## Benchmark results

### Grid
Random prompts, cold, one request per user slot. TTFT is the time to first token with 128 output tokens; decode speed is tok/s per user with 4,096 output tokens. "Single" is one request at a time; "full" is all users at once (8 at B=8, 16 at B=16).

**B=8**

| Input tokens | TTFT single (s) | TTFT full (s) | Decode single (tok/s/user) | Decode full (tok/s/user) |
|---|---|---|---|---|
| 128 | 0.3 | 0.4 | 113 | 106 |
| 1,024 | 0.7 | 1.0 | 130 | 108 |
| 4,096 | 1.6 | 2.8 | 104 | 116 |
| 8,192 | 2.4 | 4.9 | 135 | 114 |
| 32,768 | 7.4 | 16.7 | 134 | 117 |
| 131,072 | 28.2 | 58.6 | 112 | 105 |
| 262,144 | 55.7 | 110.8 | 141 | 108 |
| 524,288 | 112.7 | 217.6 | 62 | 82 |
| 1,044,224 | 229.0 | 444.2 | 108 | 91 |

**B=16**

| Input tokens | TTFT single (s) | TTFT full (s) | Decode single (tok/s/user) | Decode full (tok/s/user) |
|---|---|---|---|---|
| 128 | 0.2 | 0.5 | 124 | 69 |
| 1,024 | 0.7 | 1.4 | 130 | 68 |
| 4,096 | 1.5 | 3.8 | 119 | 70 |
| 8,192 | 2.3 | 7.7 | 69 | 69 |
| 32,768 | 7.0 | 41.3 | 126 | 80 |
| 131,072 | 27.0 | 95.4 | 49 | 75 |
| 262,144 | 58.8 | 226.4 | 124 | 70 |
| 524,288 | 119.9 | 460.1 | 118 | 63 |
| 1,044,224 | 242.3 | 901.1 | 111 | 65 |

### AgentX (InferenceX agentic trace replay)
3600 s, closed loop, sessions equal to the batch size.

| | B=8 (8 sessions, stock kernels) | B=16 (16 sessions, overlay) |
|---|---|---|
| Requests completed | 875 | 959 |
| Output tok/s | 220.2 | 282.0 |
| TTFT p50 / p90 / p99 | 1.8 / 6.0 / 15.6 s | 2.2 / 9.1 / 25.1 s |
| ITL mean / p50 / p90 / p99 | 26 / 20 / 41 / 113 ms | 48 / 32 / 77 / 240 ms |
| Cache hit (prompt tokens) | 96.7% | 95.7% |
| Prompts over 200k tokens: TTFT p50 / max | 3 s / 13 s | 3 s / 154 s |

### Evals
| | B=8 | B=16 | gate |
|---|---|---|---|
| GSM8K (flexible-extract) | 0.9636 | 0.9613 | 0.9577 |
| GPQA diamond, thinking on | 0.9141 | 0.9141 | 0.76 |
| tau3 airline | 0.680 | 0.680 | 0.60 |

## Known issues

- Grid B (4,096 output tokens) at full batch with 524,288 to 1,044,224-token prompts is not better than in 0.24.0: B=16 (overlay) 1,044,224 tokens E2EL 1,972 s vs 1,886 s, output 32.8 vs 34.4 tok/s (on stock kernels it was 2,357 s and 26.9 tok/s); B=8 (stock kernels) 1,044,224 tokens E2EL 772 s vs 608 s, output 41.7 vs 50.3 tok/s. The overlay was not tested at B=8. The same prompts with short outputs are faster than in 0.24.0 at both batch sizes.
- B=16 GSM8K: the measured 0.9613 (overlay; 0.9598 on stock kernels) is above the 0.9577 gate, but the recorded history of the B=16 stack is noisier than B=8: an earlier B=16 combination that additionally used bfp4 attention weights scored GSM8K 0.9409 in one run and produced garbage in a probe (that combination is NOT in this release). Binomial standard error at 1,319 questions is about 0.5 points, so single runs scatter by about one point.
- Two slow requests at c1 in the B=16 Grid B (ISL 8,192 and ISL 131,072: one request each with TPOT about 22 to 25 ms instead of 8 to 9 ms) were not repeated; it is unknown whether that is noise.
- B=16 GPQA (0.9141) and tau3 (0.680) with the overlay have lower point estimates than the stock-kernel run (0.9444 and 0.760); both pass the gates and the differences are inside the standard error of single runs (GPQA about 2 points, tau3 about 6 points), so no quality difference can be claimed either way.
- B=8 tau3 airline scored 0.680 (34 of 50); one trial was lost to a pip download timeout inside the task container (infrastructure, counted as 0), so the model-side score is 34 of 49 at most. With the 8-user server shared with GPQA at concurrency 16 the tau3 trials time out (a first attempt scored 0.56 with 10 errored trials and is not used): run tau3 alone on the server.
- A single user prefills at about 4,000 to 5,000 tokens per second, so TTFT for prompts of hundreds of thousands of tokens is minutes (B=16 with 16 simultaneous 1M-token prompts: mean TTFT 16 to 19 minutes, the last prompt up to 39 minutes).
- With more concurrent sessions than users (more than 8 at B=8, more than 16 at B=16) requests queue and the prefix-cache hit rate collapses; size client concurrency to the batch size.
- A few very long prompts can lose their cached prefix under load; those requests then pay a full prefill.
- Cold versus prefix-hit decoding of the same 200k-token prompt can diverge after some tokens (greedy, B=8: first different token at index 51 of 128; B=16: identical): greedy identity between a cold and a cached run is not guaranteed. This was already the case in 0.24.0.
- Not supported with speculative decoding (HTTP 400): `logprobs`, structured output, `logit_bias`, `bad_words`, `allowed_token_ids`, `min_tokens`, `min_p`.
- `DSV41_XROW_D2D_MODE=p2p` must not be used at B=16 (the server fails to boot); the default mode is correct.
- Hosts: the benchmark runs showed that a first boot on a host with an empty weight/unified cache is slower (B=16 first boot with a partly empty cache: 3672 s); a device lock held by a foreign process blocks the server before it opens a device.
