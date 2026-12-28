# DeepSeek-V4.1-Flash on Blackhole Galaxy: release notes (0.30.1, rel11.1)

Start-up and benchmark commands: `GETTING_STARTED.md`. Build: `BUILD_FROM_SOURCE.md`. Measurements: `RESULTS.md`.

The release is branch `ssinghal/dsv4.1-rel11.1` in tenstorrent/tt-metal (`b4b9c463a33`), tenstorrent/tt-inference-server (`9beee950c`) and tenstorrent/vllm-tt-plugin (`5b62c07`). The image holds tt-inference-server `9beee950c`; the branch adds these docs on top of it.

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.30.1-b4b9c4-5b62c07-9beee95` (digest `sha256:6a6f4e8a9272c0e23d65b656f17b75754d3195b7976658b2c9cd65aab5652483`). The same image was built locally as `dsv41-flash-local:rel11.1-b4b9c463a33-5b62c07-9beee950c` (image id `sha256:6a6f4e8a9272c0e23d65b656f17b75754d3195b7976658b2c9cd65aab5652483`); to build it yourself, see BUILD_FROM_SOURCE.md.

The tt-metal tree, the vllm-tt-plugin and the catalog are baked into the image. Nothing is mounted except the usual weight, cache and state directories (one exception: see Known issues). The build checks that need no device passed: the baked catalog is the committed file (sha256 prefix `d780ba80d`, `dsv41_sync_env_blocks.py --check` ok), the baked tt-metal, plugin and catalog trees equal the release commits, and the native Engram library (`libdsv41_engram.so`, image label `relv.engram_native=built`) loads. Its baked catalog's `release_version` reads 0.30.1.

## What is supported

| | B=4 | B=8 | B=16 |
|---|---|---|---|
| Users | 4 | 8 | 16 |
| Max request length (prompt + requested output) | 1,044,480 tokens | same | same |
| Launch | `--impl deepseek-v41-flash-b4-1m-pone-pb` | `--impl deepseek-v41-flash-b8-1m-pone-pb` | `--impl deepseek-v41-flash-b16-1m-pone-pb` |
| Start-up (host and cache used before) | 2,613 s (44 min), one boot | 3,484 s (58 min), one boot | 2,253 s (38 min), one boot |

The B=8 entry is the default when `--impl` is not given.

Serving features:
- OpenAI-compatible API (chat, completions, streaming). Requests beyond the user count queue.
- Image input in all three entries (`DSV41_VISION=1`). Images are prefilled on P, the prefill model.
- Speculative decoding with the model's MTP drafter (adaptive k in {3, 5}), lossless. Requests with temperature or top-p sampling are speculated too (`DSV41_SPEC2_SAMPLED=1`).
- On-device sampling (temperature, top-k, top-p, per-request seed).
- Prefix caching (APC) in three tiers, on by default: device DRAM (kept on P's state), a host DRAM arena and an SSD directory, written through, with retention of 1.5 h in host DRAM and 4 h on the SSD by default, rebuilt from the SSD at boot (`DSV41_TIER=1`). A request can pin its prefix with `vllm_xargs {"tt_pin": ...}`. Cross-row hits are on. Row-match admission is off (`DSV41_ROW_MATCH_K=0`). Disk and memory sizing: GETTING_STARTED.md section 5.
- Chunked prefill interleaved with decode: 2 prefill steps to 1 decode step, one 5,120-token P chunk per prefill step.
- Every prefill runs on P inside the served process ("P-only prefill"), one request in prefill at a time.

## What is new in 0.30.1
- **Tiered prefix cache** (tt-metal `b4b9c463a33`, vllm-tt-plugin `5b62c07`, `DSV41_TIER=1` and the `DSV41_TIER_*` keys in all three entries):
  - Tiers: device DRAM, a host DRAM arena (96 GiB by default, 80 GiB of blocks and 16 GiB of halo records) and a host SSD/NVMe directory (1 TiB at `/cache/apc_tier`). Every committed block and halo record is written through to the host arena, and from there to the SSD 120 s after the commit.
  - Retention from the last use: 1.5 h in host DRAM, 4 h on the SSD. A hit renews the time of the whole chain. Eviction is leaf first LRU.
  - A prompt whose prefix is on the host or the SSD is restored to the device before its prefill resumes, and `cached_tokens` counts it. A restored block is byte-identical to the one that was written.
  - After a restart the server scans the SSD directory at boot and serves hits from it at once. The SSD entries carry a build fingerprint (`DSV41_TIER_FINGERPRINT`); another build or checkpoint never reads them.
  - Device pin: a request keeps its prefix on the device, and in the tiers, until a deadline with `"vllm_xargs": {"tt_pin": "3h"}` (2 % of a mesh row's pool may be pinned).
  - `reset_prefix_cache` wipes all tiers. A full or unreadable SSD pauses SSD writes for 300 s and resumes; a corrupt file is dropped with its descendants and the request recomputes. A memory guard turns the tier read-only when the container memory cap runs out of room.
- **Decode optimizations per batch size** (tt-metal `b4b9c463a33`; next section): at B=4 sampled speculation, the one-chain drafter and the ascending sort of the drafter's fstep; at B=16 view lineage and boot-time cut-piece traces in the prefill host path, with trace region 1.02e9.
- **API-server hostpath keys** (vllm-tt-plugin `5b62c07`): with `DSV41_HP_DETOK_TAIL=1` only the detokenizer's start is replaced; its per-token `update` and `get_next_output_text` stay vLLM's own unless `DSV41_HP_DETOK_VERIFY=1` is set at boot (the shadow comparison for diagnostics).
- **Also in this release:** the DeepSeek-V4.1-Flash-1214 weights (served as `deepseek-ai/DeepSeek-V4.1-Flash`), the DSML tool-call parser `deepseek_v41_rel10`, structured outputs with speculative decoding (`DSV41_SPECSO=1`), P-only prefill, images, the request length limit, the engine host-memory fix (`DSV41_PH_STAGE=1`: P's Engram staging set is built once per chunk size and reused) and the decode, prefill and host optimizations below. The catalog's `release_version` reads 0.30.1.

## What changed: decode, prefill and host optimizations
The keys below are set in both env blocks of each release entry (`env_vars` and `device_model_spec.env_vars`), so a launch needs no extra env. tt-metal `b4b9c463a33` and vllm-tt-plugin `5b62c07` read them; each is off by default in code.

| group | keys | B | what it does |
|---|---|---|---|
| Tiered prefix cache | `DSV41_TIER=1`, `DSV41_TIER_HOST_GIB=96`, `DSV41_TIER_RETENTION_H=1.5`, `DSV41_TIER_SSD_GIB=1024`, `DSV41_TIER_SSD_PATH=/cache/apc_tier`, `DSV41_TIER_SSD_TTL_H=4`, `DSV41_TIER_SSD_DELAY_S=120`, `DSV41_TIER_DEV_PIN_FRAC=0.02`, `DSV41_TIER_MIN_GAIN=2048`, `DSV41_TIER_ENGINE_GIB=272`, `DSV41_TIER_MEM_GUARD_GIB=3`, `DSV41_TIER_PREFAULT=1`, `DSV41_TIER_FINGERPRINT`, `DSV41_TIER_BATCH` | all | host arena, SSD directory, retention, write-behind delay, pin share and memory rule of the tiers (GETTING_STARTED.md section 5); the tier is used for a hit that gains at least 2,048 tokens over the device hit; `DSV41_TIER_BATCH` (4, 8 or 16) is the batch size that the arena-hours line of the log uses |
| Tiered prefix cache: write-through, restore | `DSV41_TIER_FLUSH_BLOCKS=16`, `DSV41_TIER_FLUSH_BUDGET_MS=30`, `DSV41_TIER_FLUSH_DUTY=0.01`, `DSV41_TIER_FLUSH_DUTY_HI=0.04`, `DSV41_TIER_FLUSH_HIWATER=96`, `DSV41_TIER_FLUSH_IDLE_BLOCKS=64`; `DSV41_TIER_IO_RESTORE=sharded`, `DSV41_TIER_IO_RESTORE_BATCH` | all; 16 at B=4 and B=8, 8 at B=16 | the write-through reads at most 16 blocks per tick within 30 ms, at 1 % of the model thread's time (4 % when more than 96 blocks wait; 64 blocks per tick when no row is decoding); a restore uploads each chip one eighth of the batch and gathers it on device |
| Tiered prefix cache: persist worker | `DSV41_TIER_WORKER=1` | 16 | a separate thread does the copy to host DRAM and the writes to the SSD, so the model thread only queues blocks (code default 0; B=4 and B=8 write inline within the per-tick budget above) |
| Decode: merged programs and barriers | `DSV41_RFL_AGPUSH=1`, `DSV41_RFL_COMB_DEFER=1`, `MZ_FLAGS=1882203651` | all | small all-gathers are pushed with shared semaphores; the combine barrier is deferred onto the link-sync cores; `moe_compute` stops reading padding rows |
| Decode: idle users | `DSV41_RFL_IDLEMASK=1`, `DSV41_RFL_IDLEMASK_D=1` | all | in the router, the rows of idle users take the first live row's picks; the drafter remaps its idle rows |
| Decode: attention front, tail | `DSV41_ATTN_FRONT_RING`; `DSV41_KF_TAIL_RS_PAR_T=1` | 480 at 4 and 8, 320 at 16; 4 | the attention front's stage-B ring size; the tail reduce-scatter runs in parallel |
| Decode: replica tables | `DSV41_MOE_RC_TABLE`; `DSV41_MOE_RC_LAYERS`, `DSV41_MOE_RC_MINMAX=1` | all; 16 | joint decode and P replica tables (`rc_joint_b4.npz`, `rc_joint_b8.npz`, `rc_joint_b16_r1_18.npz`, under `tt-metal/models/demos/blackhole/deepseek_v41_flash/tables/` in the image); at B=16 they cover 18 layers and the replica is chosen by min-max at run time |
| Decode: sampled speculation, drafter, indexer | `DSV41_SPEC2_SAMPLED=1`, `DSV41_DRAFTF_CHAIN=1`, `DSV41_RFL_FSTEP_SORTASC=1`; `DSV41_RFL_FSTEP_ROOTS=1`; `DSV41_RFL_S2IDX=1` | all; 16; 8, 16 | requests with sampling get sampled drafts and a verification that keeps the target's sampling law; the drafter runs one chain of fstep programs for greedy and sampled users, and its fstep sorts ascending (at B=16 it also uses roots); the indexer's s2 path is used at 12 or more token rows with k=5 |
| Decode: B=16 rounds of 17 to 24 token rows | `DSV41_RFL_T24QK=1`, `DSV41_RFL_T24KR=1`, `DSV41_RFL_T24QP=1`, `DSV41_RFL_CP24ONE=1`, `DSV41_RFL_CP24PF=1`, `DSV41_RFD_MHC24=1`, `DSV41_KF_ATTN_QKS=1`, `DSV41_KF_ATTN_QKS_GATE=r16`, `MOE_COMPUTE_PAIR=1` | 16 | the attention front, key rows, index qpost, call_post and the mHC front run as fewer programs at up to 24 token rows (k=5); sparse-SDPA QKS (all B, gate `r16` at B=16); `moe_compute` in pair mode |
| Decode: host overlap | `DSV41_OVL_PFHOST=1`, `DSV41_OVL_PF_DELAY_NS=6000`; `DSV41_RFL_OVLRPFS=1` | 4, 16; 16 | idle cores of the attention front host the FFN-front and router prefetch jobs; at B=16 the router prefetch starts overlapped with them |
| P step programs | `DSV41_RFP_WO_ROWS=1`, `DSV41_RFP_HEAD_INTERLEAVE=1`, `DSV41_RFP2_IDX_BIAS=1`, `DSV41_RFP2_SNAP_ML=1`, `DSV41_RFP2_TAIL_LOCAL=1`, `DSV41_RFP2_DISPATCH_BAL=1`, `PONE_STORE_SCATTER_CORES=110` | all | the wo_a matmul is split by rows; the moe_head ports are interleaved; the indexer's candidate bias is shared across layers; the snapshot send is one fused program; the tail's tilize and add are one program; the sparse dispatch spans are balanced; the P store scatters on 110 cores |
| P: prefix-cache commit | `DSV41_RFP2_APC_HALO=2` | all | a prefix-cache record's halo rows come from one owner-only send per layer instead of a gather |
| P into the replica slots | `DSV41_RFP_P_RC=1`; `DSV41_RFP_P_RC_CHUNKS=5120`, `DSV41_RFP_P_DRAM_SHARE=1` | all; 16 | P routes into the decode replica slots; at B=16 with 5,120-token chunks and a shared DRAM scratch |
| P: L1 arena | `DSV41_RFP2_ARENA_BYTES=1288192` | 8 | pins the size of the arena for P's own rows |
| P: 3,072-token size | `DSV41_RFP2_FINAL_SIZES=3072`, `DSV41_RFP2_SIZE_HIT_CLASSES=1024/pin,0/pin,2048/pin,2560/pin,512/pin,1536/pin`, `DSV41_RFP2_SIZE_WORDS_SLAB=auto`, `DSV41_RFP2_LANE_WORDS_SLAB=auto`, `DSV41_RFP2_SIZE_HEAD_SHARE=1`, `DSV41_RFP2_LANE_HEAD_SHARE=1`, `DSV41_RFP2_SIZE_ALIAS=1`, `DSV41_RFP2_LANE_ALIAS=1` | 8 | a final with a suffix of 1,025 to 3,072 tokens runs as a traced 3,072-token chunk (the P sizes are 1,024, 3,072 and 5,120); the hit shapes named are captured at boot; the L1 slabs are sized automatically; the 3,072 size and the 1,024 lane share the 5,120 size's MoE-head weights and scratch buffers |
| Prefill host: staging, commit | `DSV41_PH_STAGE=1`, `DSV41_PH_POSTQ=1` | all | one Engram staging set per chunk size, reused; the prefix-cache commit of an eager final runs in the next decode round's shadow |
| Prefill host: view lineage | `DSV41_PH_VLIN=1` | all | a prefix-cache hit keeps the part of P's store view that already holds its prefix and rebuilds only the rest |
| Prefill host: budget capture | `DSV41_PH_HIT_BUDGET=1`, `DSV41_PH_DRAM_MARGIN=66` | 4, 8 | at boot, P captures the traces of prefix-cache hits in the order of their share of served requests, until the trace region or the DRAM margin (66 MiB per bank) is used |
| Prefill host: one-key set | `DSV41_PH_ONE_KEYS=bsel` | 16 | the continued chunk past 522,240 tokens, where the indexer's block select turns on, replays a trace captured at boot |
| Prefill host: cut-piece traces | `DSV41_PFINT_CUTTRACE=1` | all | the partial chunk in front of a zone replays a trace captured at boot (`DSV41_PFINT_CUTTRACE_FILE` is a live switch for tests; unset by default) |
| Prefill host: next-request prep | `DSV41_PH_L4=1`, `DSV41_PH_PREP=1` | 8 | while a prefill's final chunk runs on the device, the host prepares the store-rebuild tables of the next waiting requests; it writes no device state |
| API server: tokenization | `DSV41_PH_TOKPAR=1`; `DSV41_HP_DETOK_TAIL=1`, `DSV41_HP_OWN_IDS=1` | all | texts of 16,384 characters or more are cut after a line break, encoded as pieces on the tokenizer's thread pool, and the pieces' ids kept in a 256 MiB cache; the detokenizer starts its stream within the last 32 prompt tokens (its per-token update stays vLLM's own, see above), and the vocabulary range check is skipped for the server tokenizer's own id list |
| Trace region | `DSV41_TRACE_REGION` and `trace_region_size` | all | 1.9e9 at B=4, 1.25e9 at B=8, 1.02e9 at B=16, for the traces above |

**What it does.** The tiers keep a prefix for hours instead of until the device pool needs the space. The decode changes merge programs and remove waits inside the round. The prefill changes shorten the P step and the host work around it, and let more prefill pieces replay boot-time traces. The API-server changes shorten the host work on long prompts.

**With these keys,** the served probe (greedy and sampled text of eight request classes: cold and prefix-cache hit, long and short prompts, second turns) was ALL_EQUAL in the greedy classes at all three batch sizes and in the sampled classes at B=8 and B=16. At B=4 the two sampled classes differ, by design with `DSV41_SPEC2_SAMPLED=1`; the greedy classes must be equal.

## Benchmark results

### AgentX (InferenceX agentic trace replay)
3,600 s, closed loop, sessions equal to the batch size, fresh boot after a board reset, the catalog's default settings, one run per batch size. Values are aiperf's own.

| | B=4 (4 sessions) | B=8 (8 sessions) | B=16 (16 sessions) |
|---|---|---|---|
| Requests completed (client errors) | 511 (0) | 1,106 (0) | 2,021 (0) |
| Output tok/s | 182.5 | 335.9 | 517.3 |
| Per-user output tok/s (median / average (a)) | 168.6 / 165.0 | 122.1 / 121.0 | 67.6 / 68.5 |
| TTFT p50 / p90 / p99 | 0.32 / 0.79 / 2.01 s | 0.30 / 0.73 / 2.01 s | 0.42 / 0.84 / 2.40 s |
| ITL mean / p50 / p90 / p99 | 6.58 / 5.93 / 8.14 / 18.66 ms | 8.84 / 8.19 / 11.75 / 19.43 ms | 16.67 / 14.79 / 23.05 / 48.21 ms |
| Decode round p50 (server log) | 17.5 ms | 19.6 ms | 31.9 ms |
| Cache hit (prompt tokens) | 97.36 % | 97.03 % | 96.59 % |
| Prompts over 200k tokens: TTFT p50 / max | 0.64 s / 2.01 s (n=135) | 0.45 s / 5.32 s (n=214) | 0.71 s / 6.64 s (n=216) |
| Server error lines | 0 | 0 | 0 |

(a) Average without the replies that aiperf scores above 300 tok/s.

### Evals
All evals ran with the catalog env only.

| 0.30.1 image | B=4 | B=8 | B=16 | gate |
|---|---|---|---|---|
| GSM8K (flexible-extract, 1,319 problems) | 0.9644 | 0.9606 | 0.9553 | 0.95 |
| GPQA diamond, thinking on (198) | 0.9242 | 0.9343 | 0.9141 | 0.88 |
| tau3 airline (50 tasks) | 0.80 | 0.78 | 0.76 | 0.60 |

## Known issues
- **Request length.** The limit is 1,044,480 tokens (prompt plus requested output); the model context is 1,048,576. A 1,044,224-token prompt leaves room for 256 output tokens.
- **One request in prefill at a time.** Long cold prompts that arrive together are prefilled one after another, so the last one waits for all the others. Because the next prefill is picked by shortest remaining prefill, short requests can pass long ones.
- **The server launch mounts a directory at a developer path.** P's spec (`BRINGUP_SPEC`) names its artifact root as `/home/ttuser/ssinghal/tt-metal-cache/p7demo/art`. Every verified boot mounted a host directory there, as GETTING_STARTED.md does.
- **Trace region.** Each entry sets `trace_region_size` in its `device_model_spec` block and `DSV41_TRACE_REGION` in its `env_vars` (1.9e9 at B=4, 1.25e9 at B=8, 1.02e9 at B=16), but its entry-level `override_tt_config` says 1.2e9 in all three. The servers run with the `device_model_spec` and `env_vars` values, and every number here was measured with them.
- **Not enough DRAM for P's traces (B=4 and B=8).** If the free DRAM at P's capture pass is below `DSV41_PH_DRAM_MARGIN` (66 MiB per bank), P captures no chunk traces and every prefill runs without them for the life of the server. The boot logs an ERROR line naming the free DRAM and the margin, and every `pone wire stats` line carries `ptrace_skipped_low_dram`. The tier's restore staging comes out of the same DRAM. Free DRAM per bank after P's traces with the tier on, at the gate boots: 223.3 MiB at B=4, 96.0 MiB at B=8, 73.4 MiB at B=16 (which has no margin key).
- **The tier holds text prompts only.** The blocks of a prompt with images are never written to the host or SSD tier; they stay in the device cache.
- **The host arena counts against the container memory cap.** With a smaller cap than the sizing in GETTING_STARTED.md section 5 asks for, the arena shrinks (the log says so at start-up) and prefixes leave the host tier earlier than the retention time; the `pone APC:` line then reports `retention_shortfall`.
- **The decode model's own prefill path is still in the tree** (`DSV41_PONE=0`). The release entries never run it.
- **Stale text in the catalog and the image.**
  - Catalog: the release entries carry `status` EXPERIMENTAL. The B=16 `model_id` contains "vlm". The entries' `metadata.opt` and `metadata.pone` hold build notes that do not describe this release (`metadata.pone` starts "rel8 (0.27.2)").
  - Image: the catalog the server reads is `model_specs/model_spec.json` (`release_version` 0.30.1); the catalogs under `release/dsv41_flash_rel8/` and `release/dsv41_flash_rel10/` in the image's tt-inference-server tree are other catalogs that the server does not read, and `tt-inference-server/VERSION` reads 0.25.0. The image's description label says it was built from local (unpushed) sources.
  - None of this changes what runs.
- Structured output (`json_schema`, `json_object`, `tool_choice="required"` or a named tool) is accepted (HTTP 200) and speculates. Its rounds run without drafts until the plugin's copy of its grammar has compiled (the first round of a new schema).

## Sources
The 0.30.1 runs are from 2026-12-26 and 2026-12-27 (UTC).
