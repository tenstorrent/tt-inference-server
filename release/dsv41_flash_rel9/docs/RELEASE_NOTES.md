# DeepSeek-V4.1-Flash on Blackhole Galaxy: release notes (0.30.0, rel11)

Start-up and benchmark commands: `GETTING_STARTED.md`. Build: `BUILD_FROM_SOURCE.md`. Measurements: `RESULTS.md`.

The release is branch `ssinghal/dsv4.1-rel11` in tenstorrent/tt-metal (`cca9f3f08da`), tenstorrent/tt-inference-server (`132c394b8`) and tenstorrent/vllm-tt-plugin (`eb9f39a`). The image holds tt-inference-server `132c394b8`; the branch adds these docs on top of it.

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.30.0-cca9f3f-eb9f39a-132c394` (digest `sha256:39be7581ea161249a74ae51455acbdf289ea692892954b873660c51032184e9e`). Get it with `docker pull <that tag>`. The package belongs to the tenstorrent organization on ghcr.io; if the pull is refused, run `docker login ghcr.io` with an account that has read access. The same image was built locally as `dsv41-flash-local:rel11-cca9f3f08da-eb9f39a-132c394b8` (image id `sha256:39be7581ea161249a74ae51455acbdf289ea692892954b873660c51032184e9e`); to build it yourself, see BUILD_FROM_SOURCE.md.

The tt-metal tree, the vllm-tt-plugin and the catalog are baked into the image. Nothing is mounted except the usual weight, cache and state directories (one exception: see Known issues). The image passed the import smoke of all three entries (every plugin module, `ttnn`, the replica tables the entries name, and the baked catalog equal to the committed file). It carries the native Engram library (`libdsv41_engram.so`, image label `relv.engram_native=built`). Its baked catalog's `release_version` reads 0.30.0.

## What is supported

| | B=4 | B=8 | B=16 |
|---|---|---|---|
| Users | 4 | 8 | 16 |
| Max request length (prompt + requested output) | 1,044,480 tokens | same | same |
| Launch | `--impl deepseek-v41-flash-b4-1m-pone-pb` | `--impl deepseek-v41-flash-b8-1m-pone-pb` | `--impl deepseek-v41-flash-b16-1m-pone-pb` |
| Start-up (host and cache used before) | 2,282 s (38 min), one boot | 3,243 s (54 min), one boot | 2,283 s (38 min), one boot |

The B=8 entry is the default when `--impl` is not given.

Serving features:
- OpenAI-compatible API (chat, completions, streaming). Requests beyond the user count queue.
- Image input in all three entries (`DSV41_VISION=1`). Images are prefilled on P, the prefill model.
- Speculative decoding with the model's MTP drafter (adaptive k in {3, 5}), lossless.
- On-device sampling (temperature, top-k, top-p, per-request seed).
- Prefix caching (APC), on by default and kept on P's state. Cross-row hits are on. Row-match admission is off (`DSV41_ROW_MATCH_K=0`).
- Chunked prefill interleaved with decode: 2 prefill steps to 1 decode step, one 5,120-token P chunk per prefill step.
- Every prefill runs on P inside the served process ("P-only prefill"), one request in prefill at a time.

## What is new in 0.30.0
- **Decode optimizations per batch size** (tt-metal `cca9f3f08da`; next section): merged programs, a deferred combine barrier, replica tables joined with P, and at B=16 the 17 to 24 token-row rounds.
- **Prefill (P) optimizations** (tt-metal `cca9f3f08da`): the P step's programs are fewer and faster, P routes into the decode replica slots, and at B=8 a third P size (3,072 tokens) serves finals with a suffix of 1,025 to 3,072 tokens.
- **Prefill host work and boot-time prefill traces** (tt-metal `cca9f3f08da`, vllm-tt-plugin `eb9f39a`): a prefix-cache hit rebuilds only the part of its view that changed, the next request's host tables are prepared while the current prefill runs, more prefill pieces replay traces captured at boot, and the API server tokenizes and detokenizes long prompts with less work.
- **Engine host memory no longer grows per request** (tt-metal `cca9f3f08da`, `DSV41_PH_STAGE=1` in all three entries): P's Engram staging set is built once per chunk size and reused. Without the key, every switch between the 1,024-token lane and the 5,120-token chunk rebuilt the set and the old sets were never released; on a B=8 server under a BFCL multi-turn and memory load (thinking on), the engine's anonymous memory grew 69.7 GiB over 4,971 requests (about 14 MiB a request). With the key, a B=8 server under a BFCL multi-turn and memory load with prompts of about 10 to 12k tokens (3,534 requests) grew it by 150 MiB (43 MiB per 1,000 requests). In the gate boots the log showed at most 6 kept staging sets at B=8 and at most 4 at B=4 and B=16 (the cap is 8).
- **Also in this release:** the DeepSeek-V4.1-Flash-1214 weights (served as `deepseek-ai/DeepSeek-V4.1-Flash`), the DSML tool-call parser `deepseek_v41_rel10`, structured outputs with speculative decoding (`DSV41_SPECSO=1`), P-only prefill, the prefix cache, images and the request length limit. The catalog's `release_version` reads 0.30.0.

## What changed: decode, prefill and host optimizations
The keys below are set in both env blocks of each release entry (`env_vars` and `device_model_spec.env_vars`), so a launch needs no extra env. tt-metal `cca9f3f08da` and vllm-tt-plugin `eb9f39a` read them; each is off by default in code. 

| group | keys | B | what it does |
|---|---|---|---|
| Decode: merged programs and barriers | `DSV41_RFL_AGPUSH=1`, `DSV41_RFL_COMB_DEFER=1`, `MZ_FLAGS` (`1882203139` to `1882203651`) | all | small all-gathers are pushed with shared semaphores; the combine barrier is deferred onto the link-sync cores; `moe_compute` stops reading padding rows |
| Decode: idle users | `DSV41_RFL_IDLEMASK=1`, `DSV41_RFL_IDLEMASK_D=1` | all | in the router, the rows of idle users take the first live row's picks; the drafter remaps its idle rows |
| Decode: attention front, tail | `DSV41_ATTN_FRONT_RING=480`; `DSV41_KF_TAIL_RS_PAR_T=1` | 4, 8; 4 | the attention front's stage-B ring is 480; the tail reduce-scatter runs in parallel |
| Decode: replica tables | `DSV41_MOE_RC_TABLE`; `DSV41_MOE_RC_LAYERS`, `DSV41_MOE_RC_MINMAX=1` | all; 16 | joint decode and P replica tables (`rc_joint_b4.npz`, `rc_joint_b8.npz`, `rc_joint_b16_r1_18.npz`, under `tt-metal/models/demos/blackhole/deepseek_v41_flash/tables/` in the image); at B=16 they cover 18 layers and the replica is chosen by min-max at run time |
| Decode: drafter, indexer | `DSV41_RFL_FSTEP_SORTASC=1`; `DSV41_RFL_FSTEP_ROOTS=1`; `DSV41_RFL_S2IDX=1` | 8, 16; 16; 8, 16 | the drafter's fstep sorts ascending (and at B=16 uses roots); the indexer's s2 path is used at 12 or more token rows with k=5 |
| Decode: B=16 rounds of 17 to 24 token rows | `DSV41_RFL_T24QK=1`, `DSV41_RFL_T24KR=1`, `DSV41_RFL_T24QP=1`, `DSV41_RFL_CP24ONE=1`, `DSV41_RFL_CP24PF=1`, `DSV41_RFD_MHC24=1`, `DSV41_KF_ATTN_QKS=1`, `DSV41_KF_ATTN_QKS_GATE=r16`, `MOE_COMPUTE_PAIR=1` | 16 | the attention front, key rows, index qpost, call_post and the mHC front run as fewer programs at up to 24 token rows (k=5); sparse-SDPA QKS; `moe_compute` in pair mode |
| Decode: B=16 host overlap | `DSV41_OVL_PFHOST=1`, `DSV41_OVL_PF_DELAY_NS=6000`, `DSV41_RFL_OVLRPFS=1` | 16 | idle cores of the attention front host the FFN-front and router prefetch jobs; the router prefetch starts overlapped with them |
| P step programs | `DSV41_RFP_WO_ROWS=1`, `DSV41_RFP_HEAD_INTERLEAVE=1`, `DSV41_RFP2_IDX_BIAS=1`, `DSV41_RFP2_SNAP_ML=1`, `DSV41_RFP2_TAIL_LOCAL=1`, `DSV41_RFP2_DISPATCH_BAL=1`, `PONE_STORE_SCATTER_CORES=110` | all | the wo_a matmul is split by rows; the moe_head ports are interleaved; the indexer's candidate bias is shared across layers; the snapshot send is one fused program; the tail's tilize and add are one program; the sparse dispatch spans are balanced; the P store scatters on 110 cores |
| P: prefix-cache commit | `DSV41_RFP2_APC_HALO=2` | all | a prefix-cache record's halo rows come from one owner-only send per layer instead of a gather |
| P into the replica slots | `DSV41_RFP_P_RC=1`; `DSV41_RFP_P_RC_CHUNKS=5120`, `DSV41_RFP_P_DRAM_SHARE=1` | all; 16 | P routes into the decode replica slots; at B=16 with 5,120-token chunks and a shared DRAM scratch |
| P: L1 arena | `DSV41_RFP2_ARENA_BYTES=1288192` | 8 | pins the size of the arena for P's own rows |
| P: 3,072-token size | `DSV41_RFP2_FINAL_SIZES=3072`, `DSV41_RFP2_SIZE_HIT_CLASSES=1024/pin,0/pin,2048/pin,2560/pin,512/pin,1536/pin`, `DSV41_RFP2_SIZE_WORDS_SLAB=auto`, `DSV41_RFP2_LANE_WORDS_SLAB=auto`, `DSV41_RFP2_SIZE_HEAD_SHARE=1`, `DSV41_RFP2_LANE_HEAD_SHARE=1`, `DSV41_RFP2_SIZE_ALIAS=1`, `DSV41_RFP2_LANE_ALIAS=1` | 8 | a final with a suffix of 1,025 to 3,072 tokens runs as a traced 3,072-token chunk (the P sizes are 1,024, 3,072 and 5,120); the hit shapes named are captured at boot; the L1 slabs are sized automatically; the 3,072 size and the 1,024 lane share the 5,120 size's MoE-head weights and scratch buffers |
| Prefill host: staging, commit | `DSV41_PH_STAGE=1`, `DSV41_PH_POSTQ=1` | all | one Engram staging set per chunk size (above); the prefix-cache commit of an eager final runs in the next decode round's shadow |
| Prefill host: view lineage | `DSV41_PH_VLIN=1` | 4, 8 | a prefix-cache hit keeps the part of P's store view that already holds its prefix and rebuilds only the rest |
| Prefill host: budget capture | `DSV41_PH_HIT_BUDGET=1`, `DSV41_PH_DRAM_MARGIN=66` | 4, 8 | at boot, P captures the traces of prefix-cache hits in the order of their share of served requests, until the trace region or the DRAM margin (66 MiB per bank) is used |
| Prefill host: one-key set | `DSV41_PH_ONE_KEYS=bsel` | 16 | the continued chunk past 522,240 tokens, where the indexer's block select turns on, replays a trace captured at boot |
| Prefill host: cut-piece traces | `DSV41_PFINT_CUTTRACE=1` | 8 | the partial chunk in front of a zone replays a trace captured at boot |
| Prefill host: next-request prep | `DSV41_PH_L4=1`, `DSV41_PH_PREP=1` | 8 | while a prefill's final chunk runs on the device, the host prepares the store-rebuild tables of the next waiting requests; it writes no device state |
| API server: tokenization | `DSV41_PH_TOKPAR=1`; `DSV41_HP_DETOK_TAIL=1`, `DSV41_HP_OWN_IDS=1` | all | texts of 16,384 characters or more are cut after a line break, encoded as pieces on the tokenizer's thread pool, and the pieces' ids kept in a 256 MiB cache; the detokenizer starts its stream within the last 32 prompt tokens, and the vocabulary range check is skipped for the server tokenizer's own id list |
| Trace region | `DSV41_TRACE_REGION` and `trace_region_size` | all | 1.9e9 at B=4, 1.25e9 at B=8, 1.01e9 at B=16, for the traces above |

**What it does.** The decode changes merge programs and remove waits inside the round. The prefill changes shorten the P step and the host work around it, and let more prefill pieces replay boot-time traces. The API-server changes shorten the host work on long prompts.

**With these keys,** the served probe (greedy and sampled text of eight request classes: cold and prefix-cache hit, long and short prompts, second turns) was ALL_EQUAL at all three batch sizes, and `DSV41_PH_TOKPAR` gives the same token ids as the stock tokenizer (its cuts never split a token or a pre-token of this tokenizer; it checks the tokenizer at start-up and falls back to the stock call otherwise).

## Benchmark results

### AgentX (InferenceX agentic trace replay)
3,600 s, closed loop, sessions equal to the batch size, fresh boot after a board reset, the catalog's default settings, one run per batch size. Values are aiperf's own.

| | B=4 (4 sessions) | B=8 (8 sessions) | B=16 (16 sessions) |
|---|---|---|---|
| Requests completed (client errors) | 506 (0) | 1,108 (0) | 2,044 (0) |
| Output tok/s | 177.6 | 337.5 | 524.6 |
| Per-user output tok/s (median / average (a)) | 159.6 / 157.2 | 127.6 / 124.3 | 70.5 / 71.0 |
| TTFT p50 / p90 / p99 | 0.32 / 0.77 / 2.42 s | 0.31 / 0.69 / 1.99 s | 0.41 / 0.86 / 2.44 s |
| ITL mean / p50 / p90 / p99 | 6.86 / 6.27 / 9.09 / 20.60 ms | 8.64 / 7.84 / 11.70 / 21.37 ms | 15.68 / 14.19 / 22.12 / 38.79 ms |
| Decode round p50 (server log) | 17.4 ms | 19.0 ms | 32.3 ms |
| Cache hit (prompt tokens) | 97.34 % | 96.81 % | 96.48 % |
| Prompts over 200k tokens: TTFT p50 / max | 0.62 s / 1.83 s (n=134) | 0.45 s / 11.56 s (n=216) | 0.70 s / 6.62 s (n=220) |
| Server error lines | 0 | 0 | 0 |

(a) Average without the replies that aiperf scores above 300 tok/s: none at B=4, B=8 or B=16.

### Evals
All evals ran with the catalog env only. GSM8K ran on the shipped image. GPQA diamond and tau3 ran on earlier builds of the same commits that lack the native Engram library (the Engram hash and rows ran in numpy) and, at B=4 and B=16, the three API-server keys `DSV41_PH_TOKPAR`, `DSV41_HP_DETOK_TAIL` and `DSV41_HP_OWN_IDS`; the served probe was ALL_EQUAL on every build at every batch size.

| 0.30.0 image | B=4 | B=8 | B=16 | gate |
|---|---|---|---|---|
| GSM8K (flexible-extract, 1,319 problems) | 0.9591 ± 0.0055 (1,265 correct) | 0.9629 ± 0.0052 (1,270) | 0.9629 ± 0.0052 (1,270) | 0.95 |
| GPQA diamond, thinking on (198) | 0.9293 ± 0.0183 (184) | 0.9192 ± 0.0194 (182) | 0.9242 ± 0.0189 (183) | 0.88 |
| tau3 airline (50 tasks) | 0.74 (37 of 50, 0 errored trials) | 0.74 (37, 0 errored) | 0.78 (39, 0 errored) | 0.60 |

## Known issues
- **Request length.** The limit is 1,044,480 tokens (prompt plus requested output); the model context is 1,048,576. A 1,044,224-token prompt leaves room for 256 output tokens.
- **One request in prefill at a time.** Long cold prompts that arrive together are prefilled one after another, so the last one waits for all the others. Because the next prefill is picked by shortest remaining prefill, short requests can pass long ones.
- **The server launch mounts a directory at a developer path.** P's spec (`BRINGUP_SPEC`) names its artifact root as `/home/ttuser/ssinghal/tt-metal-cache/p7demo/art`. Every verified boot mounted a host directory there, as GETTING_STARTED.md does.
- **Trace region.** Each entry sets `trace_region_size` in its `device_model_spec` block and `DSV41_TRACE_REGION` in its `env_vars` (1.9e9 at B=4, 1.25e9 at B=8, 1.01e9 at B=16), but its entry-level `override_tt_config` says 1.2e9 in all three. The servers run with the `device_model_spec` and `env_vars` values (the log shows `DSV41_TRACE_REGION` overridden to them), and every number here was measured with them.
- **Not enough DRAM for P's traces (B=4 and B=8).** If the free DRAM at P's capture pass is below `DSV41_PH_DRAM_MARGIN` (66 MiB per bank), P captures no chunk traces and every prefill runs without them for the life of the server. The boot logs an ERROR line naming the free DRAM and the margin, and every `pone wire stats` line carries `ptrace_skipped_low_dram`. The gate boots had 226.2 MiB per bank free after P's traces at B=4 and 98.8 at B=8 (76.6 at B=16, which has no margin key).
- **The decode model's own prefill path is still in the tree** (`DSV41_PONE=0`). The release entries never run it.
- **Stale text in the catalog and the image.**
  - Catalog: the release entries carry `status` EXPERIMENTAL. The B=16 `model_id` contains "vlm". The entries' `metadata.opt` and `metadata.pone` hold build notes that do not describe this release (`metadata.pone` starts "rel8 (0.27.2)").
  - Image: the catalog the server reads is `model_specs/model_spec.json` (`release_version` 0.30.0); the catalogs under `release/dsv41_flash_rel8/` and `release/dsv41_flash_rel10/` in the image's tt-inference-server tree are other catalogs that the server does not read, and `tt-inference-server/VERSION` reads 0.25.0. The image's description label says it was built from local (unpushed) sources.
  - None of this changes what runs.
- Structured output (`json_schema`, `json_object`, `tool_choice="required"` or a named tool) is accepted (HTTP 200) and speculates. Its rounds run without drafts until the plugin's copy of its grammar has compiled (the first round of a new schema).

## Sources
The 0.30.0 runs are from 2026-12-25 (UTC).
