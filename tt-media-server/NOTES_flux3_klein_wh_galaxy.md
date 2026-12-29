# Notes: FLUX.3 Image klein on Wormhole Galaxy — flags, fixes, known issues

What the deployment sets and why, every fix made to get it stable, and how each was proven. How to deploy:
`RUNBOOK_flux3_klein_wh_galaxy.md`.

## Versions

| | |
|---|---|
| tt-metal | `tvardhineni/flux3-klein-wh-endpoint` @ `5f74cf91` = `tvardhineni/flux3-wh-upsampler` @ `999a9cf6` + 3 fixes below |
| tt-inference-server | `tvardhineni/flux3-klein-wh-galaxy` (Galaxy runner, warmups, JPEG, 4K step cache, `?wait=true`, deploy kit) |
| Image on GWH01 | `flux3-klein-wh-999a9cf-fixes2` (same code as a build of the two branches) |

## Flags (values.yaml)

| Env | Value | Why |
|---|---|---|
| `ARCH_NAME` / `MESH_DEVICE` | `wormhole_b0` / `TG` | Wormhole Galaxy, 4x8 mesh |
| `MODEL_RUNNER` | `tt-flux-3-image-klein` | the generations runner for this model |
| `FLUX3_PROMPT_UPSAMPLER_FROZEN` | `1` | prompt upsampler off. When resident it takes mesh memory and caps the size at 2K; off, 4K is served. Prompts go to the model as given |
| `FLUX3_4K_STEP_CACHE` | `1` | DBCache step skipping at 4K only: ~20% faster (4K no reference 35 -> 27 s) at ~31 dB vs uncached. 1K/2K would lose 2-3 dB, so they stay uncached. Needs the memory fix below, or 4K + reference runs out of DRAM |
| `TT_MM_THROTTLE_PERF` | `0` | the server image defaults to 5, which throttles matmuls |
| (none) | | streaming ring SDPA below 4096x4096 is built into tt-metal `999a9cf6` on Wormhole; the model spec's `KLEIN_SDPA_STREAMING` is no longer read |
| `TT_DIT_CACHE_DIR` | `cache_root/tt_dit_cache` | converted weights on the host mount (18 GB); first start converts, later starts load |
| `TT_METAL_CACHE` | `cache_root/kernel_cache` | compiled kernels on the host mount: restarts and new reference shapes do not recompile |
| `HF_HUB_OFFLINE` | `1` | serve the staged weights, never download at start |
| `MEDIA_URL_ALLOW_PUBLIC_HOSTS` | `true` | reference images by https URL from any public host |
| `MAX_WORKER_RESTART_COUNT` | `1000` | an in-place worker restart hangs the Galaxy without a chip reset; a failed request fails only that job |
| 4 KiB fabric packets, `FABRIC_1D_RING` | (runner config) | what the Wormhole pipeline is tuned with |

Chart: `hugepages.enabled` (32 x 1 GiB), `progressDeadlineSeconds: 7200` (first start), 16 CPU / 128 GiB requested.

## Fixes

### 1. 4K + reference ran out of DRAM with step caching (tt-metal `d93d3fab`)

- Symptom: with `FLUX3_4K_STEP_CACHE=1`, a 4K request with a reference failed with out of memory (so caching was
  turned off on Dec 23).
- Root cause: the CCL and VAE ping-pong buffers are cached by shape and stay allocated across requests: the 4K
  decode's (160 MiB a bank), the VAE encoder's for every reference canvas seen, and the DiT's for earlier shapes.
  With caching, the 4K + reference denoise no longer found a contiguous block.
- Fix: release both buffer caches before every request, and the encoder's right after the reference encode (Wormhole
  only; neither cache is traced, so this costs nothing).
- Proof: DRAM experiments outside the server (runs C, D, D2): ~105 requests over every size and reference with caching
  on, 0 OOM; before, the first 4K + reference request OOMed. Live: 18/18 checks.

### 2. 2K + large reference hung (tt-metal `627be38c`)

- Symptom: 2K with a reference in the 16384-token bucket (anything above ~1 MP) intermittently never finished.
- Root cause (tt-triage): the ring joint SDPA K/V chain deadlocked on the streaming path with a 160-row q chunk
  (`Sq_chunk_t=5`). Present before any of today's changes (run F).
- Fix: those lengths take the default (128, 512) chunks.
- Proof: baseline 3 hangs in ~22 such requests; with the fix 120/120 (X1). Non-streaming also passed (X2) but is
  ~25% slower. Live: 30/30 2K soak with large references, median 9.8 s.

### 3. 4K + large reference froze (tt-metal `5f74cf91`)

- Symptom: a 4K request with a reference above ~1 MP froze in the single blocks' `proj_out` (fused matmul +
  reduce-scatter, M=10304, K=3072, N=3072); the other chips wait in RingJointSDPA forever.
- Root cause: this was the one Wormhole shape without a tuned fused MM/RS config (its entry was `None`: it could not
  be swept before fix 1), so it fell to the generic default (M block 2, subblock 1x1, the log warns "No fused MM/RS
  config ... using default"). With it, one matmul core stops mid copy of its output block (all three TRISCs stalled in
  `copy_and_pack_block`), and the reduce-scatter ring waits on it.
- Fix: the same `_WH_PROJ_OUT_LARGE` (M8/K4/N8, subblock 2x2) every other size and reference already uses.
- Proof: the op looped alone on inputs captured from a real 4K + 4 MP request (`memexp/mmrs_loop.py`): default froze at
  42,450 calls with the same triage signature; `_WH_PROJ_OUT_LARGE` ran 150,000 calls clean, 3.7 ms vs 6.5 ms. Live:
  21/21 4K soak with large references (median 42.4 s), 18/18 checks.

### Earlier (Dec 21-23, already on the branches)

- 2x2 matmul subblocks on Wormhole (`a84258fd`, `5b237a85`): 1x4 / 4x1 subblocks froze the fused CCL matmul (the Dec 22
  hang, `hang-2101`).
- Long-prompt warmup (`f101789f`): the first long prompt of each size compiled during a request.
- JPEG output by default (`9697b6dd`): PNG took ~4 s to encode at 4K.
- 4K step caching (`d49cb19f`), `?wait=true` one-call API (`a10f8d4a`).

## Hangs: one weak core

All three matmul freezes seen (Dec 22 AGMM at 2K; Dec 29 fused MM/RS in production and in the isolated loop) stopped
on the same core: **device 7, logical core (7,4) (virtual 9-5)**, in the matmul output copy. A software race would land
on any of the 224 matmul cores; this looks like a marginal core on that chip, tripped by some matmul configs (1x4, 4x1,
1x1 subblocks) and not by 2x2. Worth reporting to Tenstorrent for this Galaxy (UF-EV-A11-GWH01). On another Galaxy it
may not exist, or another core may be weak in the same way: if a freeze shows up there, triage it as in the runbook.

## Known items

- Two small text-only shapes still use the default fused MM/RS config: (64, 3072, 3072) and (256, 3072, 3072). At these
  M only grid rows 0-3 get work, so core (7,4) is idle for them; they ran in every request without a freeze.
- A reference shape never seen before costs ~60 s once (the VAE encoder compiles per canvas). With `TT_METAL_CACHE`
  this is paid once per host, not after every restart. Encoding on fixed canvases and cropping was tested on CPU and
  dropped: the encoder's GroupNorm and mid-block attention see the whole canvas, so tokens moved 11-17% vs the 0.7-1.4%
  bf16 noise floor, interior ones too.
- Square only (1K/2K/4K), at most one reference image, one request at a time.
- Restarts need the chip reset (`restore.sh`); `MAX_WORKER_RESTART_COUNT=1000` keeps a failed request from restarting
  the worker.
