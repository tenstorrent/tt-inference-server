# DeepSeek-V4.1-Flash on Blackhole Galaxy: release notes (0.29.1, rel10.1)

Start-up and benchmark commands: `GETTING_STARTED.md`. Build: `BUILD_FROM_SOURCE.md`. Measurements: `RESULTS.md`.

The release is branch `ssinghal/dsv4.1-rel10.1` in tenstorrent/tt-metal (`65427b4ce90`), tenstorrent/tt-inference-server (`64aa04d52`) and tenstorrent/vllm-tt-plugin (`210149b`). The image holds tt-inference-server `64aa04d52`; the branch adds these docs on top of it.

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.29.1-65427b4-210149b-64aa04d` (digest `sha256:ebc4bfce4cd8e0ee485b5ed82e52c9ff6871abb35f9327a07b94d34cfacf562a`). Get it with `docker pull <that tag>`. The package belongs to the tenstorrent organization on ghcr.io; if the pull is refused, run `docker login ghcr.io` with an account that has read access. The same image was built locally as `dsv41-flash-local:rel10.1-65427b4ce90-210149b-64aa04d52` (image id `sha256:ebc4bfce4cd8e0ee485b5ed82e52c9ff6871abb35f9327a07b94d34cfacf562a`); to build it yourself, see BUILD_FROM_SOURCE.md.

The tt-metal tree, the vllm-tt-plugin and the catalog are baked into the image. Nothing is mounted except the usual weight, cache and state directories (one exception: see Known issues). The image passed its manifest check (37,941 files) and the import smoke of all three entries. Its version files and the catalog's `release_version` read 0.29.1.

## What is supported

| | B=4 | B=8 | B=16 |
|---|---|---|---|
| Users | 4 | 8 | 16 |
| Max request length (prompt + requested output) | 1,044,480 tokens | same | same |
| Launch | `--impl deepseek-v41-flash-b4-1m-pone-pb` | `--impl deepseek-v41-flash-b8-1m-pone-pb` | `--impl deepseek-v41-flash-b16-1m-pone-pb` |
| Start-up (host and cache used before) | 1,535 s (26 min), one boot | 1,565 s (26 min), one boot | 1,778 s (30 min), one boot |

The B=8 entry is the default when `--impl` is not given.

Serving features:
- OpenAI-compatible API (chat, completions, streaming). Requests beyond the user count queue.
- Image input in all three entries (`DSV41_VISION=1`). Images are prefilled on P, the prefill model.
- Speculative decoding with the model's MTP drafter (adaptive k in {3, 5}), lossless.
- On-device sampling (temperature, top-k, top-p, per-request seed).
- Prefix caching (APC), on by default and kept on P's state. Cross-row hits are on. Row-match admission is off (`DSV41_ROW_MATCH_K=0`).
- Chunked prefill interleaved with decode: 2 prefill steps to 1 decode step, one 5,120-token P chunk per prefill step.
- Every prefill runs on P inside the served process ("P-only prefill"), one request in prefill at a time; two new prompts of up to 1,024 tokens can share a prefill step.

## What is new in 0.29.1
- **Decode optimizations per batch size** (tt-metal `65427b4ce90`): fused attention and tail programs, a faster mHC front, Engram hashing and rows in C, a fused draft step, and blockwise verification of sampled rows at B=8 and B=16 (next section).
- **Host and prefill work off the critical path:** trace A in parts at the Engram layers, a GC freeze after warm-up, host-loop changes after the drafter, admission hashing during the decode round, prefill traces for prefix-cache hits and short prompts, and paired short prefills (next section).
- **DSML tool-call parser `deepseek_v41_rel10`** (vllm-tt-plugin `210149b`): a tool call exists only once its invoke is complete, tool-call arguments stream as they are written, and DSML in a request without tools is text.
- **Unchanged from 0.28.2:** the DeepSeek-V4.1-Flash-1214 weights (served as `deepseek-ai/DeepSeek-V4.1-Flash`), structured outputs with speculative decoding (`DSV41_SPECSO=1`), the pre-bind fix, P-only prefill, the prefix cache, images and the request length limit. The catalog's `release_version` reads 0.29.1.

## What changed: decode, host and prefill optimizations
The keys below are set in both env blocks of each release entry (`env_vars` and `device_model_spec.env_vars`), so a launch needs no extra env. tt-metal `65427b4ce90` and vllm-tt-plugin `210149b` read them; each is off by default in code. The parser names are vLLM arguments of the entries.

| group | keys | B | what it does |
|---|---|---|---|
| Fused tail prefetch | `DSV41_KF_TAIL_FPF=1` | all | while the all-reduce runs, the fused tail streams the next mHC front's projection weights into L1; the front reads them from L1 instead of DRAM |
| Router prefetch | `DSV41_KF_TAIL_RPF=1`, `DSV41_ROUTER_LAYOUT=wide` | 4, 8 | the attention-side tail also prefetches the router's weight slices into L1, so the router reads no DRAM and the shared expert starts at once; the router runs on the wide core layout this needs |
| Fused attention | `DSV41_KF_ATTN_QKS=1` | 4, 8 | the q/k heads + KV step and the sparse SDPA run as one program on the layer kinds where that is faster; each producer reads its DRAM writes back before it signals the SDPA cores |
| Fused index chains | `DSV41_KF_ATTN_P4=1` | 4 | in the index layers, qpost + fp4 and key_rows + key_append run as one program each |
| mHC front post chain | `DSV41_MHCPOST_XCH=2`, `DSV41_MHCPOST_SFR=1`, `DSV41_MHCPOST_CNC=1`, `DSV41_MHCPOST_RMU=1` | 8, 16 | partial sums exchanged as rows, rsqrt and sigmoid on the valid token rows only, compute inits hoisted, the FFN front's row-major copy untilized by the collapse compute |
| Comb defer | `DSV41_MHC_COMB_DEFER_MAX=16` | 16 | the comb Sinkhorn is deferred at 16 token rows too |
| Engram native | `DSV41_ENGRAM_NATIVE=1` | 8, 16 | the n-gram hash and the Engram rows are computed by a C library built into the image, with the same values as the numpy code |
| Fused draft step | `DSV41_DRAFTF_CHAIN=1` | 8, 16 | one draft program per step serves all users: the argmax for greedy users, a draw from the drafter's law for sampled users |
| Sampled verification | `DSV41_SPEC2_SAMPLED=1` | 8, 16 | sampled rows draw their drafts from the drafter's law and are verified blockwise against the target's law; greedy rows keep the argmax path |
| Trace A in parts | `DSV41_HOST1_SPLIT_A=1` | all | the verify trace is cut before each Engram layer, so the host's n-gram hash and Engram row uploads run while the first layers execute |
| GC freeze | `DSV41_HOST1_GC_FREEZE=1` | all | Python's garbage collector is frozen after warm-up and collects only at the round's safe point; the one-time freeze pause is kept out of the adaptive-k round times |
| Host loop | `DSV41_HOSTLOOP_PREWAIT=1`, `DSV41_HOSTLOOP_TABLE=1`, `DSV41_HOSTLOOP_PARSE=1`, `DSV41_HOSTLOOP_VPRE=1`, `DSV41_HOSTLOOP_PROMPT_NP=1` | all | page growth and page-table upload before the drafter wait, a user's page-table row rebuilt only when its pages change, the drafter read-back parsed with numpy, verify rows written with indexed copies, the prompt copied from a kept int32 array |
| Admission | `DSV41_ADMIT_PEEK_CACHE=1`, `DSV41_ADMIT_PREHASH=1`, `DSV41_ADMIT_RESUME_SYNC=1` | all | a waiting request's prefix-cache hashing runs during the decode round's device wait and is cached; a resumed request drops output tokens the scheduler did not commit |
| Prefill | `DSV41_PFOPT_DRAIN_GATE=1`, `DSV41_PFOPT_HIT_TRACES=1` (B=16 also `DSV41_PFOPT_HIT_CLASSES`, `DSV41_PFOPT_HIT_PREFIX_CAPTURE=0`) | all | a prefill step without images does not wait for P's in-flight chunks; prefix-cache-hit chunks at the 5,120 size run from traces captured at boot |
| Short prompts | `DSV41_PFSHORT_TRACE=1`, `DSV41_PFSHORT_BATCH=2`, `DSV41_PFSHORT_SCALAR_CACHE=1` | all | cold prompts under 128 tokens prefill from traces; two new prompts of up to 1,024 tokens (no cached prefix, no images) share a prefill step; chunk scalars that do not change are not rewritten |
| Tool-call parser | `tool-call-parser` and `reasoning-parser` `deepseek_v41_rel10`, `DSV41_PARSER_LITERAL_TEXT=1` | all | a call exists only once its invoke is closed and its body parses; the calls marker is markup only at a line start; arguments stream per parameter, strings character by character; DSML in a request without tools is text; prompts use the 1214 encoding, so control-token spellings in user text stay text |
| HTTP keep-alive | `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=60` | all | the server keeps idle client connections open for 60 s |

**What it does.** The decode changes merge small, latency-bound programs into fewer programs and move weight reads under the all-reduce, so a decode round spends less time on program launches and DRAM waits. The host changes move work out of the time the device waits for the host: the Engram feed runs under the first layers, the page table and verify inputs are ready before the drafter finishes, and admission hashing runs during the decode round. The prefill changes replace eager prefill calls (prefix-cache hits, short prompts) with trace replays and drop a device sync on text-only steps.

**With these keys,** the decode, host and prefill changes give the device the same values as with the keys off: the fused programs keep the stock kernels' arithmetic. The two speculative-decoding changes at B=8 and B=16 keep the sampling law: greedy rows are unchanged, and sampled rows draw from the same distribution, so a fixed-seed sampled request can return other tokens than with the keys off.

## Benchmark results

### AgentX (InferenceX agentic trace replay)
3,600 s, closed loop, sessions equal to the batch size, fresh boot after a board reset, the catalog's default settings, one run per batch size. Values are aiperf's own. B=16 ran on a local build of tt-metal `c1618413a54`, the same tree without the `DSV41_KF_ATTN_QKS` read-back fix; the B=16 entry does not set that key.

| | B=4 (4 sessions) | B=8 (8 sessions) | B=16 (16 sessions) |
|---|---|---|---|
| Requests completed (client errors) | 484 (0) | 1,061 (0) | 1,895 (0) |
| Output tok/s | 164.6 | 318.4 | 493.3 |
| Per-user output tok/s (median / average) | 147.3 / 190.3 (a) | 113.7 / 218.3 (a) | 64.4 / 71.6 (a) |
| TTFT p50 / p90 / p99 | 0.68 / 1.69 / 2.76 s | 0.67 / 1.52 / 3.02 s | 0.73 / 1.75 / 3.60 s |
| ITL mean / p50 / p90 / p99 | 8.47 / 6.79 / 9.50 / 13.91 ms | 10.13 / 8.80 / 13.01 / 22.64 ms | 17.04 / 15.51 / 23.02 / 44.70 ms |
| Decode round p50 (server log) | 19.4 ms | 23.6 ms | 32.0 ms |
| Cache hit (prompt tokens) | 97.34 % | 96.69 % | 96.46 % |
| Prompts over 200k tokens: TTFT p50 / max | 1.45 s / 2.75 s (n=129) | 1.16 s / 11.92 s (n=180) | 1.62 s / 7.56 s (n=197) |
| Server error lines | 0 | 0 | 0 |

(a) Without the replies that aiperf scores above 300 tok/s, the averages are 148.1 (B=4), 111.9 (B=8) and 65.9 (B=16).

### Evals
All evals ran with the catalog env only.

| 0.29.1 image | B=4 | B=8 | B=16 | gate |
|---|---|---|---|---|
| GSM8K (flexible-extract, 1,319 problems) | 0.9606 ± 0.0054 (1,267 correct) | 0.9568 ± 0.0056 (1,262) | 0.9606 ± 0.0054 (1,267) | 0.9577 (1,264 correct) |
| GPQA diamond, thinking on (198) | 0.9293 ± 0.0183 (184) | 0.9343 ± 0.0176 (185) | 0.9242 ± 0.0189 (183) | 0.76 |
| tau3 airline (50 tasks) | 0.80 (40 of 50, 0 errored trials) | 0.76 (38, 0 errored) | 0.74 (37, 0 errored) | 0.60 |

## Known issues
- **Request length.** The limit is 1,044,480 tokens (prompt plus requested output); the model context is 1,048,576. A 1,044,224-token prompt leaves room for 256 output tokens.
- **One request in prefill at a time.** Long cold prompts that arrive together are prefilled one after another, so the last one waits for all the others. Because the next prefill is picked by shortest remaining prefill, short requests can pass long ones.
- **The server launch mounts a directory at a developer path.** P's spec (`BRINGUP_SPEC`) names its artifact root as `/home/ttuser/ssinghal/tt-metal-cache/p7demo/art`. Every verified boot mounted a host directory there, as GETTING_STARTED.md does.
- **B=16 trace region.** The B=16 entry sets `trace_region_size` to 1.0e9 in its `device_model_spec` block and in `DSV41_TRACE_REGION`, but to 1.2e9 in its entry-level `override_tt_config`. The B=16 server runs with 1.0e9, and every B=16 number here was measured with it. B=4 and B=8 use 1.2e9 in both places.
- **Images built from source compute the Engram hash and rows in numpy.** `scripts/build_local_dsv41_image.sh` does not build `libdsv41_engram.so`, so at B=8 and B=16 `DSV41_ENGRAM_NATIVE=1` falls back to the numpy code (one log line). The values are the same; the host feed is slower. The pushed image has the library.
- **The decode model's own prefill path is still in the tree** (`DSV41_PONE=0`). The release entries never run it.
- **Stale text in the catalog and the image.**
  - Catalog: the release entries carry `status` EXPERIMENTAL. The B=16 `model_id` contains "vlm". The entries' `metadata.opt` text says "rel10.1 / 0.29.1 (local, not pushed; ...)", and `metadata.pone` still says "rel8 (0.27.2)".
  - Image: the catalog sits under `release/dsv41_flash_rel8/` in the image's tt-inference-server tree, and the replica table path names that directory. `BUILD_INFO` and the image's description label say "local, not pushed" and give pre-release branch names.
  - None of this changes what runs.
- Structured output (`json_schema`, `json_object`, `tool_choice="required"` or a named tool) is accepted (HTTP 200) and speculates. Its rounds run without drafts until the plugin's copy of its grammar has compiled (the first round of a new schema).

## Sources
The 0.29.1 runs are from 2026-12-19 (UTC).
