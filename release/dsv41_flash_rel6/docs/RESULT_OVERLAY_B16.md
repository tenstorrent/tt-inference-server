# RESULT_OVERLAY_B16: does the t16_kernels/final overlay help B=16? (overlay vs shipped release)

Question: the shipped 0.25.0 B=16 entry runs on the stock JIT kernels (no `TT_METAL_KERNEL_PATH`), because the recorded 218.9 / 219.9 tok/s B=8 runs were measured that way. The 0.24.0 release image had the overlay. Does the overlay help or hurt at B=16 (decode at c16, prefill, AgentX)?

**Verdict (measured, one run per cell, no repeats):** with the overlay B=16 was faster or equal in most cells and in AgentX, and GSM8K passes the gate. Output of AgentX 282.0 vs 264.7 tok/s (+6.6%, inside the ±10% boot-to-boot spread recorded for B=16, so this single number is not proof alone); mean TTFT is lower in 13 of 16 grid cells (mostly -4% to -12%), E2EL lower in 12 of 16, and the 524,288 / 1,044,224-token c16 decode cells that were worse than 0.24.0 in the shipped run are better with the overlay (E2EL -25% / -16%). Nothing measured here shows the overlay hurting, except one slow request in each of two c1 cells (below). The overlay was NOT tested at B=8 and the B=8 shipped number (220.2 tok/s) is a stock-kernel number.

## What was changed (one variable)
- Same image `dsv41-flash-local:rel6-b5fecbaade7-c82da22-f8f6c6048`, same `docker run` block of GETTING_STARTED.md (extracted and executed by `drivers/rel6_boot_ovl.sh`), same B=16 entry and flags (Up=1, lazy draft, stack). The only differences: (a) `TT_METAL_KERNEL_PATH=/home/container_app_user/tt-metal/models/demos/blackhole/deepseek_v41_flash/tt/t16_kernels/final` added to the `deepseek_v41_flash_b16_1m` entry (and `_bfp4` alias) env, entry level and device level, in a COPY of the catalog `model_spec_rel6_overlay_b16.json` (diff against `model_spec_rel6.json` is exactly those four insertions; verified by a script comparison); (b) that copy is bind-mounted read-only over `/home/container_app_user/model_specs/model_spec.json`, the one addition to the docker command (`runs/ovl_b16_a/start_server_from_doc.sh`). `model_spec_rel6.json` and the release docs were not touched.
- Hosts: .44 (cells up to 131,072 tokens, Grid A, AgentX, GSM8K) and .32 (524,288 / 1,044,224-token Grid B cells, the host where the shipped large cells ran). `.32` was claimed as task `rel6ovl` (same claim as .44).

## Proof that the overlay was set and used
- Env set: server log `setting env var` lines of the overlay boot (`runs/ovl_b16_a/proof/env_lines.txt`): `2026-11-26 03:06:35,954 - __main__ - INFO - setting env var: DSV41_PREFILL_UP=1; 2026-11-26 03:06:35,956 - __main__ - INFO - setting env var: DSV41_SPLIT_TAIL=1; 2026-11-26 03:06:35,956 - __main__ - INFO - setting env var: DSV41_LAZY_DRAFT=1; 2026-11-26 03:06:35,956 - __main__ - INFO - setting env var: TT_METAL_KERNEL_PATH=/home/container_app_user/tt-metal/models/demos/blackhole/deepseek_v41_flash/tt/t16_kernels/final; `.
- The 9 overlay files in the container are identical to the image's (`runs/ovl_b16_a/proof/overlay_in_container.txt` vs `overlay_in_image.txt`, sha256, `diff` shows only an ssh warning line).
- JIT used the overlay path: new JIT cache directories created during this boot (e.g. `/cache/kernels/tt-metal-cache13633100900747461284/kernels/sparse_sdpa_reader/10193417214737125631`, 03:31Z, boot started 03:06Z) contain `kernel_includes.hpp` with `#include ".../t16_kernels/final/ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/sparse_sdpa_reader.cpp"` and the compiled objects contain the overlay header paths (`sparse_sdpa_dedup.hpp`, `sparse_sdpa_gather.hpp`); older directories from the stock runs include the stock path (`runs/ovl_b16_a/proof/jit_overlay_proof.txt`). The file access times of the overlay files did not change (atime stays at the image build time), so atime is not usable as evidence; the JIT cache is.

## Comparability (same host or not)
| comparison | shipped run | overlay run | same host? |
|---|---|---|---|
| AgentX, Grid A and Grid B cells with ISL up to 131,072 | `runs/b16_boot1` on .44 | `runs/ovl_b16_a` on .44 | yes (same host, different boot) |
| Grid B cells 524,288 and 1,044,224 | `runs/b16_boot3` on .32 | `runs/ovl_b16_b` on .32 | yes (same host, different boot; both boots built part of the cache/JIT for the first time) |
| GSM8K | `runs/b16_boot1/ev` (.44) | `runs/ovl_b16_a/ev` (.44) | yes |
Single runs, no repeats. The overlay server had run the grid cells before its AgentX run (the shipped AgentX ran right after boot); the shipped Grid cells came after its AgentX and evals. The boot times were 2,053 s (.44) and 2,590 s (.32) for the overlay boots (the shipped boots were 2,162 s on .44 and 3,672 s on .32, the latter with a partly empty cache).

## AgentX 3600 s, c=16 (aiperf coverage 100% for both)
| metric | shipped (stock kernels, .44) | overlay (.44) | change |
|---|---|---|---|
| requests completed (client errors) | 920 (1) | 959 (0) | |
| output tok/s | 264.7 | 282.0 | +6.6% |
| TTFT p50 / p90 / p99 (s) | 2.4 / 11.1 / 27.7 | 2.2 / 9.1 / 25.1 | |
| ITL mean / p50 / p90 / p99 (ms) | 54/35/82/247 | 48/32/77/240 | |
| cache hit by prompt tokens (aiperf) | 95.5% | 95.7% | |
| prompts over 200k: TTFT p50 / max | n=87 p50 3 max 160 | n=94 p50 3 max 154 | |
| server time prefill / decode rounds | 46.6% / 42.7% | 44.4% / 44.6% | |
| cross-row copies; row-match moves; error lines | xrow_copies 246 total_s 67.1; row_match_moved 29; error_lines 0;  | xrow_copies 206 total_s 56.2; row_match_moved 21; error_lines 0;  | |
| server counter (cumulative since boot; the overlay boot also served the grid cells before AgentX) | lookups 1043, hits 781, lost 0, busy-row loss 275, halo loss 51 | lookups 1080, hits 861, lost 0, busy-row loss 235, halo loss 54 | |
Files: `runs/b16_boot1/ax/gate_report.json`, `ax/di_report.md`; `runs/ovl_b16_a/ax/gate_report.json`, `ax/di_report.md`, `ax/server_counts.txt`, `server_after_c16.log.gz` for both. Hit rate and losses read from the aiperf records and the server's `APC paged` counter lines (pfx loss: `lost 0` in both).
AgentX +6.6% is a single pair of runs; the recorded B=16 boot-to-boot spread is about 10% (BASELINES.md), so on its own it does not establish a gain; the direction agrees with the grid cells below.

## GSM8K (B=16, overlay server, same driver as the evals)
Overlay 0.9613 ± 0.0053 (strict-match 0.6391); shipped 0.9598 ± 0.0054. Gate 0.9577: passes (by 0.36 points). File `runs/ovl_b16_a/ev/gsm_results_*.json`. GPQA and tau3 were not run.

## Grid cells (per cell, Conc = 1 and 16; "change" for decode tok/s/user is the change of the decode speed, for the other rows the change of the value)
Decode-only ITL / decode tok/s/user use the definition of RESULTS.md (stalled chunks excluded); TTFT, TPOT, E2EL and output tok/s are the tool's own fields. Raw files: shipped `runs/b16_boot1/grid_raw_{A,B}`, `runs/b16_boot3/grid_raw_{A,B}`; overlay `runs/ovl_b16_a/grid_raw_{A,B}`, `runs/ovl_b16_b/grid_raw_B` (per-cell `benchmark_*_isl-*_osl-*_maxcon-*_n-*.json` under `out_all/workflow_logs/reports_output/benchmarks/`). Requests per cell as in RESULTS.md (c1: 4 requests up to ISL 16,384, 2 above; Grid A c1 ISL 128: 8, ISL 131,072: 1; c16: 16, Grid A ISL 128: 128).

## Grid B

| Conc | ISL | OSL | metric | shipped | overlay | change |
|---:|---:|---:|---|---:|---:|---:|
| 1 | 128 | 4,096 | decode tok/s/user | 123 | 124 | +0.8% |
| 1 | 128 | 4,096 | decode-only ITL (ms) | 8.1 | 8.0 | -0.8% |
| 1 | 128 | 4,096 | TTFT mean (ms) | 263.6 | 274.8 | +4.2% |
| 1 | 128 | 4,096 | output tok/s | 122.8 | 120.0 | -2.3% |
| 1 | 128 | 4,096 | E2EL mean (ms) | 33344.9 | 34144.8 | +2.4% |
| 1 | 128 | 4,096 | TPOT mean (ms) | 8.1 | 8.3 | +2.4% |
| 16 | 128 | 4,096 | decode tok/s/user | 72 | 69 | -4.2% |
| 16 | 128 | 4,096 | decode-only ITL (ms) | 13.9 | 14.6 | +4.4% |
| 16 | 128 | 4,096 | TTFT mean (ms) | 1554.1 | 1575.5 | +1.4% |
| 16 | 128 | 4,096 | output tok/s | 798.4 | 780.3 | -2.3% |
| 16 | 128 | 4,096 | E2EL mean (ms) | 58233.8 | 59993.9 | +3.0% |
| 16 | 128 | 4,096 | TPOT mean (ms) | 13.8 | 14.3 | +3.1% |
| 1 | 8,192 | 4,096 | decode tok/s/user | 115 | 69 | -40.3% |
| 1 | 8,192 | 4,096 | decode-only ITL (ms) | 8.7 | 14.5 | +67.4% |
| 1 | 8,192 | 4,096 | TTFT mean (ms) | 2432.9 | 2323.9 | -4.5% |
| 1 | 8,192 | 4,096 | output tok/s | 107.6 | 81.8 | -23.9% |
| 1 | 8,192 | 4,096 | E2EL mean (ms) | 38078.7 | 50045.2 | +31.4% |
| 1 | 8,192 | 4,096 | TPOT mean (ms) | 8.7 | 11.7 | +33.9% |
| 16 | 8,192 | 4,096 | decode tok/s/user | 60 | 69 | +13.9% |
| 16 | 8,192 | 4,096 | decode-only ITL (ms) | 16.6 | 14.6 | -12.2% |
| 16 | 8,192 | 4,096 | TTFT mean (ms) | 11442.5 | 10916.3 | -4.6% |
| 16 | 8,192 | 4,096 | output tok/s | 428.4 | 627.2 | +46.4% |
| 16 | 8,192 | 4,096 | E2EL mean (ms) | 82457.6 | 74430.8 | -9.7% |
| 16 | 8,192 | 4,096 | TPOT mean (ms) | 17.3 | 15.5 | -10.6% |
| 1 | 32,768 | 4,096 | decode tok/s/user | 112 | 126 | +12.7% |
| 1 | 32,768 | 4,096 | decode-only ITL (ms) | 8.9 | 7.9 | -11.3% |
| 1 | 32,768 | 4,096 | TTFT mean (ms) | 7460.9 | 7037.4 | -5.7% |
| 1 | 32,768 | 4,096 | output tok/s | 92.6 | 103.4 | +11.6% |
| 1 | 32,768 | 4,096 | E2EL mean (ms) | 44222.7 | 39625.3 | -10.4% |
| 1 | 32,768 | 4,096 | TPOT mean (ms) | 9.0 | 8.0 | -11.4% |
| 16 | 32,768 | 4,096 | decode tok/s/user | 78 | 80 | +3.5% |
| 16 | 32,768 | 4,096 | decode-only ITL (ms) | 12.9 | 12.5 | -3.4% |
| 16 | 32,768 | 4,096 | TTFT mean (ms) | 30294.6 | 28731.3 | -5.2% |
| 16 | 32,768 | 4,096 | output tok/s | 558.5 | 587.2 | +5.1% |
| 16 | 32,768 | 4,096 | E2EL mean (ms) | 102526.4 | 98613.8 | -3.8% |
| 16 | 32,768 | 4,096 | TPOT mean (ms) | 17.6 | 17.1 | -3.3% |
| 1 | 131,072 | 4,096 | decode tok/s/user | 117 | 49 | -58.1% |
| 1 | 131,072 | 4,096 | decode-only ITL (ms) | 8.6 | 20.4 | +138.5% |
| 1 | 131,072 | 4,096 | TTFT mean (ms) | 28408.9 | 27118.7 | -4.5% |
| 1 | 131,072 | 4,096 | output tok/s | 64.4 | 42.9 | -33.3% |
| 1 | 131,072 | 4,096 | E2EL mean (ms) | 63613.6 | 95371.9 | +49.9% |
| 1 | 131,072 | 4,096 | TPOT mean (ms) | 8.6 | 16.7 | +93.9% |
| 16 | 131,072 | 4,096 | decode tok/s/user | 80 | 75 | -6.0% |
| 16 | 131,072 | 4,096 | decode-only ITL (ms) | 12.5 | 13.3 | +6.4% |
| 16 | 131,072 | 4,096 | TTFT mean (ms) | 103582.1 | 95886.9 | -7.4% |
| 16 | 131,072 | 4,096 | output tok/s | 292.8 | 304.7 | +4.1% |
| 16 | 131,072 | 4,096 | E2EL mean (ms) | 216588.9 | 207130.1 | -4.4% |
| 16 | 131,072 | 4,096 | TPOT mean (ms) | 27.6 | 27.2 | -1.6% |
| 1 | 524,288 | 4,096 | decode tok/s/user | 109 | 118 | +8.0% |
| 1 | 524,288 | 4,096 | decode-only ITL (ms) | 9.1 | 8.5 | -7.4% |
| 1 | 524,288 | 4,096 | TTFT mean (ms) | 124715.1 | 119962.0 | -3.8% |
| 1 | 524,288 | 4,096 | output tok/s | 25.2 | 26.5 | +4.9% |
| 1 | 524,288 | 4,096 | E2EL mean (ms) | 162278.4 | 154759.8 | -4.6% |
| 1 | 524,288 | 4,096 | TPOT mean (ms) | 9.2 | 8.5 | -7.4% |
| 16 | 524,288 | 4,096 | decode tok/s/user | 52 | 63 | +21.5% |
| 16 | 524,288 | 4,096 | decode-only ITL (ms) | 19.2 | 15.8 | -17.7% |
| 16 | 524,288 | 4,096 | TTFT mean (ms) | 510766.8 | 451460.3 | -11.6% |
| 16 | 524,288 | 4,096 | output tok/s | 56.5 | 68.4 | +21.0% |
| 16 | 524,288 | 4,096 | E2EL mean (ms) | 1077810.2 | 807333.3 | -25.1% |
| 16 | 524,288 | 4,096 | TPOT mean (ms) | 138.5 | 86.9 | -37.2% |
| 1 | 1,044,224 | 4,096 | decode tok/s/user | 103 | 111 | +7.5% |
| 1 | 1,044,224 | 4,096 | decode-only ITL (ms) | 9.7 | 9.0 | -7.0% |
| 1 | 1,044,224 | 4,096 | TTFT mean (ms) | 250698.5 | 252131.6 | +0.6% |
| 1 | 1,044,224 | 4,096 | output tok/s | 14.1 | 14.1 | +0.6% |
| 1 | 1,044,224 | 4,096 | E2EL mean (ms) | 291198.9 | 289447.9 | -0.6% |
| 1 | 1,044,224 | 4,096 | TPOT mean (ms) | 9.9 | 9.1 | -7.9% |
| 16 | 1,044,224 | 4,096 | decode tok/s/user | 43 | 65 | +49.1% |
| 16 | 1,044,224 | 4,096 | decode-only ITL (ms) | 23.0 | 15.4 | -32.9% |
| 16 | 1,044,224 | 4,096 | TTFT mean (ms) | 1147705.2 | 1106985.2 | -3.5% |
| 16 | 1,044,224 | 4,096 | output tok/s | 26.9 | 32.8 | +22.2% |
| 16 | 1,044,224 | 4,096 | E2EL mean (ms) | 2357056.6 | 1972108.3 | -16.3% |
| 16 | 1,044,224 | 4,096 | TPOT mean (ms) | 295.3 | 211.3 | -28.5% |

## Grid A

| Conc | ISL | OSL | metric | shipped | overlay | change |
|---:|---:|---:|---|---:|---:|---:|
| 1 | 128 | 128 | decode tok/s/user | 82 | 85 | +3.7% |
| 1 | 128 | 128 | decode-only ITL (ms) | 12.2 | 11.8 | -3.5% |
| 1 | 128 | 128 | TTFT mean (ms) | 254.9 | 244.5 | -4.1% |
| 1 | 128 | 128 | output tok/s | 68.1 | 70.5 | +3.6% |
| 1 | 128 | 128 | E2EL mean (ms) | 1879.8 | 1813.8 | -3.5% |
| 1 | 128 | 128 | TPOT mean (ms) | 12.8 | 12.4 | -3.4% |
| 16 | 128 | 128 | decode tok/s/user | 49 | 49 | -0.3% |
| 16 | 128 | 128 | decode-only ITL (ms) | 20.3 | 20.4 | +0.3% |
| 16 | 128 | 128 | TTFT mean (ms) | 529.5 | 519.1 | -2.0% |
| 16 | 128 | 128 | output tok/s | 282.7 | 299.0 | +5.7% |
| 16 | 128 | 128 | E2EL mean (ms) | 7093.8 | 6636.8 | -6.4% |
| 16 | 128 | 128 | TPOT mean (ms) | 51.7 | 48.2 | -6.8% |
| 1 | 131,072 | 128 | decode tok/s/user | 78 | 78 | +0.3% |
| 1 | 131,072 | 128 | decode-only ITL (ms) | 12.8 | 12.8 | -0.3% |
| 1 | 131,072 | 128 | TTFT mean (ms) | 28445.4 | 26967.1 | -5.2% |
| 1 | 131,072 | 128 | output tok/s | 4.3 | 4.5 | +5.2% |
| 1 | 131,072 | 128 | E2EL mean (ms) | 30075.9 | 28593.3 | -4.9% |
| 1 | 131,072 | 128 | TPOT mean (ms) | 12.8 | 12.8 | -0.3% |
| 16 | 131,072 | 128 | decode tok/s/user | 45 | 46 | +1.7% |
| 16 | 131,072 | 128 | decode-only ITL (ms) | 22.1 | 21.7 | -1.7% |
| 16 | 131,072 | 128 | TTFT mean (ms) | 101619.3 | 95443.2 | -6.1% |
| 16 | 131,072 | 128 | output tok/s | 12.3 | 13.1 | +6.6% |
| 16 | 131,072 | 128 | E2EL mean (ms) | 164757.8 | 154678.1 | -6.1% |
| 16 | 131,072 | 128 | TPOT mean (ms) | 497.2 | 466.4 | -6.2% |


### Per-request TPOT in the c1 cells (ms; sum of inter-chunk times over output_len-1)
| ISL (OSL 4,096, c1) | shipped TPOT per request (ms) | overlay TPOT per request (ms) |
|---:|---|---|
| 128 | [7.2, 8.0, 8.0, 9.1] | [9.0, 8.6, 7.6, 7.9] |
| 8,192 | [9.3, 8.5, 8.5, 8.6] | [8.8, 7.8, 8.2, 21.7] |
| 32,768 | [8.9, 9.0] | [8.0, 8.0] |
| 131,072 | [9.1, 8.1] | [8.6, 24.7] |
| 524,288 | [8.6, 9.7] | [8.6, 8.4] |
| 1,044,224 | [9.7, 10.1] | [8.9, 9.3] |

Reading: in the c1 cells at ISL 8,192 and 131,072 the overlay run has ONE slow request each (last request of the cell: 21.7 ms and 24.7 ms against about 8 to 9 ms for all other requests, shipped and overlay), which is why the c1 decode tok/s/user of those two cells (and their E2EL, output tok/s) look much worse (-40%, -58%); the other requests of those cells are as fast as or faster than the shipped ones. The cause of the two slow requests is not known; the cells were not repeated. The other c1 cells move between 0% and +13% (decode tok/s/user: ISL 128 +0.8%, 32,768 +12.7%, 524,288 +8.0%, 1,044,224 +7.5%; Grid A +4% / +0.3%). At c16 decode tok/s/user (OSL 4,096): ISL 128 -4.2%, 8,192 +13.9%, 32,768 +3.5%, 131,072 -6.0%, 524,288 +21.5% (E2EL -25%), 1,044,224 +49.1% (decode-only ITL 15.4 vs 23.0 ms, E2EL -16%); Grid A c16 (OSL 128): ISL 128 -0.3%, 131,072 +1.7%. TTFT mean is higher with the overlay in only 3 of 16 cells (c1 and c16 ISL 128 OSL 4,096: +4.2% and +1.4%; c1 1,044,224 tokens: +0.6%).

## Caveats
- One run per cell and one AgentX pair; B=16 AgentX boot-to-boot spread is about 10%, Grid cells with 1 to 16 requests are noisy (c1 cells with 2 requests especially).
- The decode-only column rests on few unstalled chunks in the 524,288 / 1,044,224 c16 cells; TPOT and E2EL (tool fields) agree with it in direction.
- The overlay changes the sparse-SDPA reader/writer (K-row cache, dedup) and the unified routed-expert-FFN reader/writer kernels; GSM8K passes, but GPQA, tau3, long-context accuracy (needles) were not run with the overlay.
- Not tested at B=8.
