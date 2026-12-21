# DeepSeek-V4.1-Flash on Blackhole Galaxy: release notes (0.29.2, rel10.2)

Start-up and benchmark commands: `GETTING_STARTED.md`. Build: `BUILD_FROM_SOURCE.md`. Measurements: `RESULTS.md`.

The release is branch `ssinghal/dsv4.1-rel10.2` in tenstorrent/tt-metal (`26d798331f7`), tenstorrent/tt-inference-server (`a5300a215`) and tenstorrent/vllm-tt-plugin (`50b8a9c`). The image holds tt-inference-server `a5300a215`; the branch adds these docs on top of it.

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.29.2-26d7983-50b8a9c-a5300a2` (digest `sha256:0460a6342d848b931c7896cb39fcc5095a871afd8595f13ccb6ef00c7abbef53`). Get it with `docker pull <that tag>`. The package belongs to the tenstorrent organization on ghcr.io; if the pull is refused, run `docker login ghcr.io` with an account that has read access. The same image was built locally as `dsv41-flash-local:rel10.2-26d798331f7-50b8a9c-a5300a215` (image id `sha256:0460a6342d848b931c7896cb39fcc5095a871afd8595f13ccb6ef00c7abbef53`); to build it yourself, see BUILD_FROM_SOURCE.md.

The tt-metal tree, the vllm-tt-plugin and the catalog are baked into the image. Nothing is mounted except the usual weight, cache and state directories (one exception: see Known issues). The image passed its manifest check (37,982 files) and the import smoke of all three entries. Its version files and the catalog's `release_version` read 0.29.2.

## What is supported

| | B=4 | B=8 | B=16 |
|---|---|---|---|
| Users | 4 | 8 | 16 |
| Max request length (prompt + requested output) | 1,044,480 tokens | same | same |
| Launch | `--impl deepseek-v41-flash-b4-1m-pone-pb` | `--impl deepseek-v41-flash-b8-1m-pone-pb` | `--impl deepseek-v41-flash-b16-1m-pone-pb` |
| Start-up (host and cache used before) | 2,393 s (40 min), one boot | 3,156 s (53 min), one boot | 1,840 s (31 min), one boot |

The B=8 entry is the default when `--impl` is not given.

Serving features:
- OpenAI-compatible API (chat, completions, streaming). Requests beyond the user count queue.
- Image input in all three entries (`DSV41_VISION=1`). Images are prefilled on P, the prefill model.
- Speculative decoding with the model's MTP drafter (adaptive k in {3, 5}), lossless.
- On-device sampling (temperature, top-k, top-p, per-request seed).
- Prefix caching (APC), on by default and kept on P's state. Cross-row hits are on. Row-match admission is off (`DSV41_ROW_MATCH_K=0`).
- Chunked prefill interleaved with decode: 2 prefill steps to 1 decode step, one 5,120-token P chunk per prefill step.
- Every prefill runs on P inside the served process ("P-only prefill"), one request in prefill at a time; two new prompts of up to 1,024 tokens can share a prefill step.

## What is new in 0.29.2
- **Image prompts across prefill chunk boundaries** (tt-metal `26d798331f7`): vLLM can end a prefill piece inside an image's token span and roll it back to the span's first token, off P's 512-token grid; P's store then asserted and stopped the engine. A non-final piece now ends on the grid, and a start that is still off the grid is handed back so the request restarts from token 0. The release gates include `serving_long_image_roll.py` (vision gate V6, 12 cases per batch size, prompts of about 9,000, 125,000 and 362,775 tokens with one image at chunk boundaries).
- **Decode, host and prefill optimizations per batch size** (tt-metal `26d798331f7`, vllm-tt-plugin `50b8a9c`; next section).
- **Unchanged from 0.29.1:** the DeepSeek-V4.1-Flash-1214 weights (served as `deepseek-ai/DeepSeek-V4.1-Flash`), the DSML tool-call parser `deepseek_v41_rel10`, structured outputs with speculative decoding (`DSV41_SPECSO=1`), the pre-bind fix, P-only prefill, the prefix cache, images and the request length limit. The catalog's `release_version` reads 0.29.2.

## What changed: decode, host and prefill optimizations
The keys below are set in both env blocks of each release entry (`env_vars` and `device_model_spec.env_vars`), so a launch needs no extra env. tt-metal `26d798331f7` and vllm-tt-plugin `50b8a9c` read them; each is off by default in code. The parser names are vLLM arguments of the entries.

| group | keys | B | what it does |
|---|---|---|---|
| Fused programs | `DSV41_FZMHC=1`, `DSV41_FZD=1`, `DSV41_FZ_SDPA_CANDPK=1`, `DSV41_FZ_SDPA_SEL3N=1`, `DSV41_FZTAIL_DSPO=1` | all | the mHC fronts, the drafter stage's independent programs, the sparse-attention index candidate pick and the MoE dispatch (joined with the router + shared-expert program) run as fewer, merged programs |
| Router prefetch, index chains | `DSV41_FZTAIL_RPFS=1`, `DSV41_KF_ATTN_P4=1` | 8, 16 / 8 | the one-program router prefetches its weight slices on the wide cores; qpost + fp4 and key_rows + key_append run as one program each (B=4 had `KF_ATTN_P4` in 0.29.1) |
| Skinny shared expert | `DSV41_SKINNY_SHARED_T16=1` | 8 | at 16 token rows the shared expert runs as a skinny matmul chain; its numerics differ from the stock shared expert |
| Load-based decode traces | `DSV41_LOAD_TRACES=1`, `DSV41_LOAD_TRACE_BUCKETS=1`, `DSV41_LOAD_TRACE_KS=3`, `DSV41_DROP_LAST_ROUTING=1`, `DSV41_FUSE_TAIL_SMALL=1`, `DSV41_ATTN_FRONT_SMALL=1`; `DSV41_QW292_PLACE=1` | 8; 8, 16 | a round in which only the first user of each mesh row is active replays a trace built for those users (3 drafts); a new request takes the lowest free slot so that happens more often |
| Host | `DSV41_SRV292_GSPLIT=1`, `DSV41_HOSTLOOP_PREFEED=1`, `DSV41_SRV292_PREP=1`, `DSV41_SRV292_TOKCACHE=1` | all | an all-greedy verify round uses the greedy sampler config; a device program writes the next round's control block; decode steps reuse one zero page table; the API server keeps chat token ids between turns |
| B=4 decode | `DSV41_ENGRAM_NATIVE=1`, `DSV41_OVL_PFHOST=1`, `DSV41_OVL_PF_DELAY_NS=6000` | 4 | the Engram rows come from the C library in the image (B=8 and B=16 had it in 0.29.1); idle cores of the attention front host the FFN-front and router prefetch jobs |
| Spec capture warm-up | `DSV41_SPEC_PRECAPTURE_WARM_N=2` | 8 | two eager warm passes before the speculative trace capture |
| Prefill | `DSV41_PF2_CARRY_IDS=1`, `DSV41_PF2_HEAD_DEFER=1`, `DSV41_PFINT_EPAR=1`, `DSV41_PFINT_EEARLY=1` | all | id tables are carried as tensor ops; a hit's k_head rebuilds run after its first chunk is enqueued; each Engram layer's host job runs on its own worker and the first chunk's Engram rows are prepared right after the request is bound |
| Prefill hit traces | `DSV41_PFINT_CUTTRACE=1`, `DSV41_PFOPT_HIT_SUFFIX=2000,3300`, `DSV41_PFINT_HIT_NOB_SUFFIX=3300` | 4 | prefix-cache hits with a suffix of 2,000 or 3,300 tokens, and the partial chunk in front of a zone, replay traces captured at boot |
| Trace region | `DSV41_TRACE_REGION` and `trace_region_size` | 4, 8 | 1.6e9 at B=4 and 1.3e9 at B=8 (1.2e9 in 0.29.1), for the traces above |

**What it does.** The decode changes merge programs and, at B=8, replay a trace sized to the active users when few are active. The host changes shorten the per-round host work. The prefill changes remove host work from prefix-cache hits and first chunks.

**With these keys,** every key except `DSV41_SKINNY_SHARED_T16` gives the device the same values as with the keys off (logits of every chip and the served greedy and sampled rounds, compared with the 0.29.1 catalog's on the full-model ring). `DSV41_SKINNY_SHARED_T16` (B=8) is not bit-equal to the stock shared expert; the B=8 evals below ran with it.

## Benchmark results

### AgentX (InferenceX agentic trace replay)
3,600 s, closed loop, sessions equal to the batch size, fresh boot after a board reset, the catalog's default settings, one run per batch size. Values are aiperf's own.

| | B=4 (4 sessions) | B=8 (8 sessions) | B=16 (16 sessions) |
|---|---|---|---|
| Requests completed (client errors) | 507 (0) | 1,091 (0) | 1,966 (0) |
| Output tok/s | 181.4 | 328.9 | 506.3 |
| Per-user output tok/s (median / average) | 160.4 / 641.7 (a) | 121.7 / 493.0 (a) | 66.2 / 70.8 (a) |
| TTFT p50 / p90 / p99 | 0.45 / 1.04 / 6.24 s | 0.52 / 0.99 / 2.76 s | 0.54 / 1.06 / 2.71 s |
| ITL mean / p50 / p90 / p99 | 6.66 / 6.23 / 8.98 / 13.18 ms | 9.28 / 8.22 / 12.78 / 22.29 ms | 16.59 / 15.11 / 22.91 / 40.71 ms |
| Decode round p50 (server log) | 18.3 ms | 20.0 ms | 30.9 ms |
| Cache hit (prompt tokens) | 97.24 % | 96.74 % | 96.45 % |
| Prompts over 200k tokens: TTFT p50 / max | 0.85 s / 6.30 s (n=137) | 0.68 s / 14.43 s (n=206) | 0.95 s / 7.46 s (n=200) |
| Server error lines | 0 | 0 | 0 |

(a) Without the replies that aiperf scores above 300 tok/s, the averages are 156.8 (B=4), 118.7 (B=8) and 68.1 (B=16).

### Evals
All evals ran with the catalog env only.

| 0.29.2 image | B=4 | B=8 | B=16 | gate |
|---|---|---|---|---|
| GSM8K (flexible-extract, 1,319 problems) | 0.9583 ± 0.0055 (1,264 correct) | 0.9613 ± 0.0053 (1,268) | 0.9583 ± 0.0055 (1,264) | 0.9577 (1,264 correct) |
| GPQA diamond, thinking on (198) | 0.9343 ± 0.0176 (185) | 0.9091 ± 0.0205 (180) | 0.8990 ± 0.0215 (178) | 0.76 |
| tau3 airline (50 tasks) | 0.84 (42 of 50, 0 errored trials) | 0.82 (41, 0 errored) | 0.78 (39, 0 errored) | 0.60 |

## Known issues
- **Request length.** The limit is 1,044,480 tokens (prompt plus requested output); the model context is 1,048,576. A 1,044,224-token prompt leaves room for 256 output tokens.
- **One request in prefill at a time.** Long cold prompts that arrive together are prefilled one after another, so the last one waits for all the others. Because the next prefill is picked by shortest remaining prefill, short requests can pass long ones.
- **The server launch mounts a directory at a developer path.** P's spec (`BRINGUP_SPEC`) names its artifact root as `/home/ttuser/ssinghal/tt-metal-cache/p7demo/art`. Every verified boot mounted a host directory there, as GETTING_STARTED.md does.
- **Trace region.** Each entry sets `trace_region_size` in its `device_model_spec` block and in `DSV41_TRACE_REGION` (1.6e9 at B=4, 1.3e9 at B=8, 1.0e9 at B=16), but its entry-level `override_tt_config` says 1.2e9 in all three. The servers run with the `device_model_spec` values, and every number here was measured with them.
- **Images built from source compute the Engram hash and rows in numpy.** `scripts/build_local_dsv41_image.sh` does not build `libdsv41_engram.so`, so at B=4, B=8 and B=16 `DSV41_ENGRAM_NATIVE=1` falls back to the numpy code (one log line). The values are the same; the host feed is slower. The pushed image has the library.
- **The decode model's own prefill path is still in the tree** (`DSV41_PONE=0`). The release entries never run it.
- **Stale text in the catalog and the image.**
  - Catalog: the release entries carry `status` EXPERIMENTAL. The B=16 `model_id` contains "vlm". The entries' `metadata.opt` text says "0.29.2 candidate levers (stack292): ...", and `metadata.pone` still says "rel8 (0.27.2)".
  - Image: the catalog sits under `release/dsv41_flash_rel8/` in the image's tt-inference-server tree, and the replica table path names that directory. `BUILD_INFO` and the image's description label say "local, not pushed" and give pre-release branch names.
  - None of this changes what runs.
- Structured output (`json_schema`, `json_object`, `tool_choice="required"` or a named tool) is accepted (HTTP 200) and speculates. Its rounds run without drafts until the plugin's copy of its grammar has compiled (the first round of a new schema).

## Sources
The 0.29.2 runs are from 2026-12-21 (UTC).
