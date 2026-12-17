# DeepSeek-V4.1-Flash on Blackhole Galaxy: release notes (0.28.1, rel9.1)

Start-up and benchmark commands: `GETTING_STARTED.md`. Build: `BUILD_FROM_SOURCE.md`. Measurements and the run directory behind every number: `RESULTS.md`.

Tags: [M] measured, [C] computed from measured values, [E] estimate, [code] read from code or the catalog.

## 0.28.1 (rel9.1): correctness fix for pre-bound users

0.28.1 is 0.28.0 with one fix. Everything else is unchanged: the decode settings, the plugin (`0bddb60`), the prefill path, the request length limit and the AgentX client.

**The bug (0.28.0).** The release entries pre-bind a request with a prefix-cache hit to its user's slot at a decode step, before its first prefill chunk (`TT_PREFILL_PREBIND=1`). If that user is not live in a speculative verify round in the meantime, the round runs the user's row at position 0. The row's writes then land on positions 0 to k of the user's cached state: the key slab that the bind has just restored (the indexer key slab of layer 14, rows 0 to 32, in our device test), its pages and its ring [M]. The request then reads that state, and the prefix-cache records saved from it carry it to later requests.
- Effect: outputs drift from the model. In a device test, only the pre-bind order changed the request's prefill logits (all 129,280 of them) [M]. In a 64-session greedy replay, the 0.28.0 path picked tokens that a CPU reference forward of the checkpoint rejects by 1.4 to 1.7 logits at three of three confident decision points [M].
- The 0.28.0 evals passed their gates with the bug.

**The fix.** `DSV41_ADMIT_PREBIND_PARK=1`, now set in the B=4, B=8 and B=16 entries (both env blocks). A pre-bound user that is not live in a verify round runs at its bound position (its prefix-cache hit) instead of 0, so the round's writes land on positions its first prefill chunk rewrites [code]. Pre-binds stay on. Live rows and the plain decode step are unchanged [code, CPU test]. With the flag on and pre-binds on, the greedy replay lands with the CPU reference [M]. The flag is read by tt-metal branch `ssinghal/dsv4.1-rel9.1` and is off by default in code.

**Image and branches.** Image `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.28.1-aa30259-0bddb60` (digest `sha256:e1050dc9cb0c2737535c645df8f180ae1d147e18788ff8d9dc6a11f8a4daa349`). It is the 0.28.0 image with only the changed files replaced (the 0.28.0 build inputs no longer exist); the image passed the full manifest check (37,867 files), the import smoke of all three entries and the in-image CPU tests, and its version files and the catalog's `release_version` read 0.28.1 [M]. Branch `ssinghal/dsv4.1-rel9.1`: tenstorrent/tt-metal `aa302590ae0` and tenstorrent/tt-inference-server (this branch); vllm-tt-plugin is unchanged at `0bddb60` (branch `ssinghal/dsv4.1-rel9`).

**Gates of 0.28.1** (same floors and drivers as 0.28.0) [M]:

| | B=4 | B=8 | B=16 |
|---|---|---|---|
| GSM8K flexible (>= 0.9577) | 0.9629 | 0.9629 | 0.9651 |
| GPQA diamond (>= 0.76) | 0.9192 | 0.8737 | 0.9141 |
| tau3 airline (>= 0.60) | 0.760 | 0.700 | 0.740 |
| vision 13/13, needles 131k and 1M | pass | pass | pass |
| AgentX 1200 s client errors | 0 | 0 | 0 |

Speed against 0.28.0 on the same host, paired per-user decode on the common requests: B=4 +3.3 % (interleaved old/new/new/old), B=16 equal (59.15 vs 59.03 tok/s/user) [M].

The 0.28.0 sections below are kept as released.

The release is branch `ssinghal/dsv4.1-rel9` in three repositories: tenstorrent/tt-metal `637c81e34d5`, tenstorrent/vllm-tt-plugin `0bddb60`, tenstorrent/tt-inference-server `6a2d01f5d`. The image holds tt-inference-server `6a2d01f5d`; the branch adds these docs and the from-source build changes on top of it.

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.28.0-637c81e-0bddb60` (digest `sha256:1a613c348b982fb7cea0b69dc6a7e4b7ddbe12259d5eac95b8a91d6ac77ad9cc`). Get it with `docker pull <that tag>`. The package belongs to the tenstorrent organization on ghcr.io; if the pull is refused, run `docker login ghcr.io` with an account that has read access. The same image was built locally as `dsv41-flash-local:rel9-637c81e34d5-0bddb60-6a2d01f5d` (image id `sha256:1a613c348b982fb7cea0b69dc6a7e4b7ddbe12259d5eac95b8a91d6ac77ad9cc`); to build it yourself, see BUILD_FROM_SOURCE.md.

The tt-metal tree, the vllm-tt-plugin and the catalog are baked into the image. Nothing is mounted except the usual weight, cache and state directories (one exception: see Known issues). The image passed its manifest check (37,859 files), the import smoke of all three entries and the in-image CPU tests [M]. Its version files and the catalog's `release_version` read 0.28.0 [M].

## What is supported

| | B=4 | B=8 | B=16 |
|---|---|---|---|
| Users | 4 | 8 | 16 |
| Max request length (prompt + requested output) | 1,044,480 tokens [code]. Longer requests get HTTP 400 and the server keeps running [M] | same | same |
| Launch | `--impl deepseek-v41-flash-b4-1m-pone-pb` | `--impl deepseek-v41-flash-b8-1m-pone-pb` | `--impl deepseek-v41-flash-b16-1m-pone-pb` |
| Start-up (host and cache used before) | 1,227 s (20 min), one boot [M] | 1,496 s (25 min), one boot [M] | 1,507 s (25 min) in the final run; three more boots without a board reset: 1,441 to 1,932 s (24 to 32 min) [M] |

The B=8 entry is the default when `--impl` is not given [code].

Serving features (unchanged from 0.27.2):
- OpenAI-compatible API (chat, completions, streaming). Requests beyond the user count queue.
- Image input in all three entries (`DSV41_VISION=1`). Images are prefilled on P, the prefill model.
- Speculative decoding with the model's MTP drafter (adaptive k in {3, 5}), lossless.
- On-device sampling (temperature, top-k, top-p, per-request seed).
- Prefix caching (APC), on by default and kept on P's state. Cross-row hits are on. Row-match admission is off (`DSV41_ROW_MATCH_K=0`).
- Chunked prefill interleaved with decode: 2 prefill steps to 1 decode step, one 5,120-token P chunk per prefill step.
- Every prefill runs on P inside the served process ("P-only prefill"), one request in prefill at a time.

## What is new in 0.28.0
- **Faster decode at every batch size.** Bit-exact decode optimizations are on by default in all three entries (next section). The median decode round in the server log is 27 % shorter at B=4 and B=8 and 23 % shorter at B=16 than in 0.27.2 [C]. AgentX output is 9 to 11 % higher, and the median per-user rate 19 to 38 % higher [C].
- **Scheduler fix** (vllm-tt-plugin `0bddb60`, `DSV41_SCHED_KEEP_PREV=1`). When the batch is full and a request waits, the scheduler no longer copies every running request's whole token history at each step. The TT model runner never reads that copy [code].
- **Kernel fix for a device hang** (tt-metal). Kernels that end with a non-posted NOC write or atomic now wait for its ack before they exit (17 kernel files) [code]. Without the wait, the next kernel can wait forever for that ack. We saw this hang once while testing the decode optimizations, 49 minutes into a B=8 AgentX run [M].
- **Evals at B=4.** GSM8K, GPQA diamond and tau3 now ran at B=4 as well (below).
- **Unchanged from 0.27.2:** P-only prefill, the prefix cache, images, the request length limit, the prefill scheduling and the AgentX client. In each release entry, only the decode keys listed below and one metadata text changed [code, catalog diff].

### Gain against 0.27.2 (AgentX, 3,600 s, sessions equal to the batch size)

| | B=4 | B=8 | B=16 |
|---|---|---|---|
| Output tok/s | 152.0 → 168.3 (+10.7 %) | 276.1 → 301.6 (+9.2 %) | 416.7 → 459.1 (+10.2 %) |
| Per-user output tok/s, median | 100.7 → 139.0 (+38 %) | 71.4 → 95.7 (+34 %) | 46.2 → 54.9 (+19 %) |
| Per-user output tok/s, average | 145.3 → 487.1 (a) | 79.8 → 97.0 (+21 %) | 48.9 → 57.0 (+17 %) |
| Decode round p50 (server log) | 28.1 → 20.6 ms (-27 %) | 35.5 → 25.9 ms (-27 %) | 45.8 → 35.2 ms (-23 %) |
| ITL p50 | 9.93 → 7.19 ms | 14.02 → 10.45 ms | 21.64 → 18.23 ms |
| TTFT p50 | 0.73 → 0.71 s | 0.72 → 0.71 s | 0.75 → 0.75 s |

Values are aiperf's own and the server log's [M]; changes are [C]. The 0.27.2 values are the published rel8 results, measured on another Blackhole Galaxy (RESULTS.md, Provenance). AgentX replays agent sessions in a closed loop, so output tok/s rises less than the round time falls [E].

(a) aiperf times a few replies over only part of their stream (an early chunk of a reply that keeps streaming, or a short reply whose tokens arrive in one burst): 14 of the 494 B=4 replies score 333 to 67,493 tok/s, and 8 of them hold 72 % of the per-user sum [C]. At B=4 the median describes a typical reply better (RESULTS.md, Summary).

## What changed: the decode optimizations
Each key below is set in both env blocks of each release entry (`env_vars` and `device_model_spec.env_vars`), so a launch needs no extra env [code]. Per entry, 67 keys changed against 0.27.2: 66 new keys, and `MOE_COMPUTE_PIN_EAST_X` went from 7 to 8. B=4 and B=8 have the same 67 keys. B=16 sets `DSV41_MOE_RC=1` with `DSV41_MOE_RC_LAYERS` instead of `DSV41_MOE_RC=2`, and has no `DSV41_MOE_RC_MINMAX` [code, catalog diff].

**All of them are bit-exact.** With a group on, a 40-layer decode round gives the same logits and draft tokens as with it off. This was checked on the device for each group, for the first group as a set against the 0.27.2 settings, and for the second group as a set on top of the first, at B=4, 8 and 16 and at k=3 and 5 [M]. The scheduler fix hands the model runner the same schedule at every step [M, CPU lockstep test]. So these changes alter speed, not tokens. Output can still change between runs for the reasons 0.27.2 shares: the adaptive draft length follows the round times, batch composition changes tokens, and at B=16 so does a request's seat (RESULTS.md, Notes).

Values are 1 unless shown. "All" means B=4, B=8 and B=16.

**First group: decode levers measured together on top of 0.27.2**

| group | keys | B | what it does |
|---|---|---|---|
| Decode tiny-op fusions | `DSV41_FUSE_SWIGLU_GLUE`, `DSV41_FUSE_STEP_STATE=2`, `DSV41_FUSE_OWNER_CMP`, `DSV41_FUSE_OWNER_CMP_EXACT`, `DSV41_FUSE_KEY_CHAIN`, `DSV41_FUSE_KEY_CHAIN_EXACT`, `DSV41_FUSE_ENGRAM_GATE=2`, `DSV41_KVSTEP_PTPREFIX`, `DSV41_L4_KVSPLIT=8`, `DSV41_L4_KVFAST`, `DSV41_OL_POSTBCAST`, `DSV41_L4_QKH`, `DSV41_L4_RANGES`, `DSV41_SDPA2_NORTA`, `DSV41_L4_IDSF` | all | runs chains of small decode-layer ops as fewer device programs |
| MoE expert kernel | `MZ_FLAGS=1882203139`, `MOE_COMPUTE_WSLOTS=16`, `MOE_COMPUTE_PIN_EAST_X=8` (was 7) | all | streams the routed experts' weights closer to the DRAM limit (credited ring, 16 weight slots) |
| Drafter and verify-head fusions | `DSV41_DRAFT_POSTFUSE`, `_QKPOST`, `_KVW`, `_WMROWS`, `_ARGPACK`, `_STATEFUSE`, `_PAIRSEL_TILE`, `_NORMS`, `_STREAM4`, `_MADD`, `_CONFBF`, `_CONFQ`, `_ROUTER_PRE` (all `DSV41_DRAFT_*`), `DSV41_HEAD_ARGPACK`, `DSV41_HEAD_STREAM4`, `DSV41_HEAD_NORMAPPLY`, `DSV41_HEAD_COLLFUSE`, `DSV41_SPEC_ACCEPT_FUSE`, `DSV41_SPEC_TAPMEAN` | all | runs the MTP drafter and the verify head as fewer device programs |
| Dense ops at the DRAM limit | `DSV41_DENSE_PLACE`, `DSV41_DENSE_RECT`, `DSV41_MHC_COMB_DEFER`, `DSV41_ROUTER_SHARED`, `DSV41_ROUTER_SHARED_SEQ`, `DSV41_ROUTER_T24_S=5`, `DSV41_ROUTER_T24_CHAIN` | all; the T24 pair acts only at B=16 with k=5 [code] | places and shapes the dense decode ops (attention front, router with shared expert, mHC combine) so they read their weights at close to DRAM speed |
| In-column expert replicas | `DSV41_MOE_RC=2`, `DSV41_MOE_RC_TABLE=<baked replica table>`, `DSV41_MOE_RC_CHOICE=tilize`, `DSV41_MOE_RC_DISPATCH=sparse`; at B=16 `DSV41_MOE_RC=1` and `DSV41_MOE_RC_LAYERS=0,5,7,10,12,14,17-19,21-22,27,29,31,35-36` | B=4 and B=8: 2 replica slots in every layer; B=16: 1 slot in 16 layers [code] | adds copies of busy experts inside each mesh column, so the busiest chip computes fewer experts. moe_compute's tilize picks the copy. At B=16, replicas in 37 layers ran out of device DRAM at boot, so B=16 uses 16 layers [M] |

**Second group: the rel9 round**

| group | keys | B | what it does |
|---|---|---|---|
| Drafter, sampler and round glue | `DSV41_DRAFT_MCHAIN` | all | runs the drafter's Markov chain as one program per step |
| | `DSV41_SAMP_ARGPACK`, `DSV41_SAMP_FIN` | all | runs the served sampler's glue as fewer programs |
| | `DSV41_SPLIT_TAIL_WM2=2` | all | moves the drafter's main-row write from trace B1 to trace B2 |
| | `DSV41_SPLIT_B1FUSE` | all | runs trace B1's glue as one program |
| | `DSV41_CTRL_SPLIT` | all | reads the round's tokens and positions from the control buffer in one program, not a slice and typecast chain |
| | `DSV41_XMM_CONF` | all | uses a bit-exact DRAM-streaming matmul for the drafter's confidence matmul |
| | `DSV41_HEAD_MEANPAD` | all | computes the verify head's mean as one reduce program |
| | `DSV41_SPLIT_LATE_PARAMS` | all | sets the sampler parameters, grammar mask and token caps after trace A is enqueued, so that host work overlaps the device |
| Engram rows on the host | `DSV41_HOSTOPT_ROWS_NT` | set at all B; acts only at B=16 [code] | a faster host path for the Engram row lookup when a round has more than 48 tokens [code] |
| Fused tail and attention glue | `DSV41_FT_ER_FAST`, `DSV41_FT_RED_FAST=2` | all | speeds up the fused tail's expand reader and reduce |
| | `DSV41_QKH_KVFUSE` | all; acts where qk_heads runs (16 tokens or fewer per round) [code] | runs qk_heads and the KV-cache step as one program |
| | `DSV41_S2_POST` | all; acts at 8 tokens or fewer per round, or a multiple of 8 [code] | folds the rope concat into sdpa2's merge |
| Router layout and min-byte attention front | `DSV41_ROUTER_LAYOUT=wide_lo` | all; acts at 8 tokens or fewer per round [code] | a faster weight-stream layout for the merged router and shared-expert program |
| | `DSV41_AF_MINBYTE`, `DSV41_AF_MINBYTE_FUSED` | all | the attention front reads each `wqkv` byte once per mesh row: each chip streams 1/8 of it and shares it over the row, in one program per chip. It holds one more copy of part of `wqkv`, about 60 MB of device DRAM per chip [C] |
| Replica copy choice | `DSV41_MOE_RC_MINMAX` | B=4 and B=8 only | picks the replica copies that give the busiest chip the least work, instead of the greedy pick. At B=16 it gains nothing, so it is off there [M] |
| Scheduler | `DSV41_SCHED_KEEP_PREV` | all | the scheduler fix above (vllm-tt-plugin) |

## Benchmark results

### AgentX (InferenceX agentic trace replay)
3,600 s, closed loop, sessions equal to the batch size, fresh boot after a board reset, the catalog's default settings, one run per batch size. Values are aiperf's own [M] unless tagged.

| | B=4 (4 sessions) | B=8 (8 sessions) | B=16 (16 sessions) |
|---|---|---|---|
| Verdict (gate report) | PASS | PASS | PASS |
| Requests completed (client errors) | 495 (0) | 1,035 (0) | 1,718 (0) |
| Output tok/s | 168.3 | 301.6 | 459.1 |
| Per-user output tok/s (median / average) | 139.0 / 487.1 (a) | 95.7 / 97.0 | 54.9 / 57.0 |
| TTFT p50 / p90 / p99 | 0.71 / 1.95 / 3.82 s | 0.71 / 1.72 / 4.97 s | 0.75 / 1.69 / 3.46 s |
| ITL mean / p50 / p90 / p99 | 7.62 / 7.19 / 10.42 / 14.66 ms | 11.46 / 10.45 / 16.32 / 23.90 ms | 20.31 / 18.23 / 28.73 / 53.59 ms |
| Decode round p50 (server log) | 20.6 ms | 25.9 ms | 35.2 ms |
| Cache hit (prompt tokens) | 97.26 % | 96.79 % | 96.35 % |
| Prompts over 200k tokens: TTFT p50 / max | 1.66 s / 3.13 s (n=129) [C] | 1.24 s / 6.36 s (n=154) [C] | 1.57 s / 7.11 s (n=179) [C] |
| Server error lines | 0 | 0 | 0 |

(a) See the note under the gain table. Without the replies that aiperf scores above 300 tok/s, the averages are 136.2 (B=4), 94.8 (B=8) and 55.8 (B=16) [C].

### Evals
All evals ran in the same boots as AgentX, after it, with the catalog env only.

| 0.28.0 image | B=4 | B=8 | B=16 | gate |
|---|---|---|---|---|
| GSM8K (flexible-extract, 1,319 problems) | 0.9651 ± 0.0051 (1,273 correct) [M] | 0.9598 ± 0.0054 (1,266) [M] | **0.9538 ± 0.0058 (1,258): below the gate** [M]; two reruns: 1,268 and 1,269 [M] | 0.9577 (1,264 correct) |
| GPQA diamond, thinking on (198) | 0.9192 ± 0.0194 (182) [M] | 0.9141 ± 0.0200 (181) [M] | 0.8990 ± 0.0215 (178) [M] | 0.76 |
| tau3 airline (50 tasks) | 0.72 (36 of 50, 0 errored trials) [M] | 0.72 (36, 0 errored) [M] | 0.60 (30, 0 errored) [M] | 0.60 |

For comparison, 0.27.0 scored at B=8 / B=16: GSM8K 1,262 / 1,264, GPQA 0.9040 / 0.8939, tau3 0.76 / 0.78 (rel8 RESULTS.md).

## Known issues
- **B=16 GSM8K missed its gate in the release run.** It scored 0.9538 (1,258 of 1,319); the gate 0.9577 needs 1,264. Two reruns on the same server scored 1,268 and 1,269, and the mean of the three runs is 1,265 [C]. GSM8K is sampled (8-shot chain of thought, temperature 1.0, top-p 0.95, seed 42), and its standard error is 0.0058, about 8 problems [C]. An earlier build with the same served code scored 1,264 at B=16 (RESULTS.md, Summary).
- **B=16 tau3 varies from run to run: 30 to 39 of 50 over the nine B=16 runs we compare** (five of this code, four of 0.27.x) [M]. The release run scored 30 (0.60, the gate). Over its five runs, this code scored 169 of 250 (0.676) at B=16. 0.27.2 scored 101 of 150 (0.673) on the same day, on the host of three of those five runs. A per-task exact test finds no difference (two-sided p = 1.00) [C]. So B=16 tau3 is the same as in 0.27.2.
- **B=16: a seeded sampled request after a cold two-chunk prefill does not repeat on a running server.** In a test at B=16, requests with temperature 1.0 and a fixed seed, whose prompts (8,926 and 9,116 tokens) needed a cold prefill of two chunks, gave different tokens on every repeat, from token 0 to 5 [M]. Their tokens follow the server's round history: two fresh servers with the same request history gave the same tokens until their round counts first differed [M]. Requests with a one-chunk prefill or a prefix-cache hit, and every batched phase of the test, repeated exactly [M]. The second group of optimizations and the scheduler fix do not cause it: the result was the same with `DSV41_SPLIT_LATE_PARAMS`, `DSV41_SAMP_ARGPACK`, `DSV41_SAMP_FIN` and `DSV41_CTRL_SPLIT` off, and on an earlier build without the second group and the scheduler fix [M]. Whether 0.27.2 shows it was not tested. Only B=16 was tested. Details: RESULTS.md, B=16.
- **Request length.** A request (prompt plus requested output) above 1,044,480 tokens gets HTTP 400, although the model context is 1,048,576. A 1,044,224-token prompt leaves room for 256 output tokens.
- **One request in prefill at a time.** Long cold prompts that arrive together are prefilled one after another, so the last one waits for all the others. Because the next prefill is picked by shortest remaining prefill, short requests can pass long ones.
- **Greedy output of a cold prompt and of its prefix-hit repeat can differ.** On a 200,000-token prompt with 128 greedy tokens, the first different token was at index 10 (B=4), 18 (B=8) and 10 (B=16) [M], the same indices as in rel8.
- **The server launch mounts a directory at a developer path.** P's spec (`BRINGUP_SPEC`) names its artifact root as `/home/ttuser/ssinghal/tt-metal-cache/p7demo/art`. Every verified boot mounted a host directory there, as GETTING_STARTED.md does [M]. A boot without the mount was not tested.
- **B=16 trace region.** The B=16 entry sets `trace_region_size` to 1.0e9 in its `device_model_spec` block and in `DSV41_TRACE_REGION`, but to 1.2e9 in its entry-level `override_tt_config` [code]. The B=16 server runs with 1.0e9, and every B=16 number here was measured with it [M, server log]. B=4 and B=8 use 1.2e9 in both places.
- **The decode model's own prefill path is still in the tree** (`DSV41_PONE=0`). The release entries never run it.
- **Stale text in the catalog and the image.**
  - Catalog: the release entries carry `status` EXPERIMENTAL. The B=16 `model_id` contains "vlm". The entries' `metadata.opt` text says "rel9 (local, not pushed)", and `metadata.pone` still says "rel8 (0.27.2)".
  - Image: the catalog sits under `release/dsv41_flash_rel8/` in the image's tt-inference-server tree, and the replica table path names that directory. `BUILD_INFO` and the image's description label say "local, not pushed" and give pre-release branch names.
  - None of this changes what runs.
- **Ethernet links on our test hosts.** Each final run started after an audited reset with every Ethernet channel live (32/32) [M]. Later B=16 runs booted without a reset while the link check read some channels down on each chip it listed; they booted and served normally [M]. This is a lab note, not a product defect. Check the link state after a reset.
- Host RAM use of the server was not measured. Our hosts had about 328 GB available before each final boot [M].
- These features are not supported with speculative decoding and return HTTP 400: `logprobs`, structured output, `logit_bias`, `bad_words`, `allowed_token_ids`, `min_tokens`, `min_p`. Size client concurrency to the batch size: with more sessions than users, requests queue and the cache hit rate drops.

## Sources
RESULTS.md lists the run directory and file behind every number above, under the same headings. The 0.28.0 runs are from 2026-12-09 and 2026-12-10.
