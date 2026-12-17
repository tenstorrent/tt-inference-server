# DeepSeek-V4.1-Flash on Blackhole Galaxy: results (releases 0.28.1 and 0.28.0, rel9)

A request can hold up to 1,044,480 tokens (prompt plus output). Every number here was measured on Blackhole Galaxies of our lab. The final runs used three of them, one per batch size. Each final run had its own fresh boot after an audited board reset with every Ethernet channel live. One run per cell, except the B=16 GSM8K and tau3 repeats. AgentX ran 3,600 s in full mode with sessions equal to the batch size.

Tags: [M] measured, [C] computed from measured values, [E] estimate, [code] read from code or the catalog. Unless a table says otherwise, its values are [M].

Paths: `runs/` is `/mnt/tt-data/ssinghal/dsv4-logs/program/decode_opt/relv/runs/`. `rel8 runs/` is `/mnt/tt-data/ssinghal/dsv4-logs/program/relpf/pone/rel8/runs/`. `rel9/` is `/mnt/tt-data/ssinghal/dsv4-logs/program/decode_opt/rel9/`. `STATUS_UPDATES.md` is `/mnt/tt-data/ssinghal/dsv4-logs/program/STATUS_UPDATES.md`.

## 0.28.1 (rel9.1)

0.28.1 is 0.28.0 with the pre-bind fix (RELEASE_NOTES.md). Image `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.28.1-aa30259-0bddb60` (digest `sha256:e1050dc9cb0c2737535c645df8f180ae1d147e18788ff8d9dc6a11f8a4daa349`). Run directories: `rel9/hotfix_0.28.1/runs/`; log: `rel9/HOTFIX_0.28.1.md`. Each run: audited board reset, boot of the release entry with catalog defaults, 1017 weights, AgentX 1,200 s (aiperf), then evals, vision and needles on the same server. 
### AgentX 1,200 s [M]

| B | host | run | output tok/s | per-user avg / p50 | TTFT avg / p50 / p99 ms | requests / errors |
|---|---|---|---|---|---|---|
| 4 | .44 | `r91new4` | 171.5 | 141.43 / 132.57 | 793 / 581 / 2500 | 219 / 0 |
| 4 | .44 | `r91new4b` | 176.5 | 132.78 / 131.83 | 911 / 607 / 4976 | 234 / 0 |
| 8 | .34 | `r91new8` | 239.0 | 107.49 / 101.68 | 768 / 605 / 2464 | 332 / 0 |
| 16 | .44 | `r91new16` | 444.5 | 61.15 / 55.09 | 970 / 757 / 4477 | 544 / 0 |

Per-user is aiperf's `output_token_throughput_per_user` (avg over requests of each request's own rate; p50 is the steadier figure). B=4 ran twice on the same host.

### Gates of 0.28.1 [M]

| | B=4 | B=8 | B=16 |
|---|---|---|---|
| GSM8K flexible (>= 0.9577) | 0.9629 | 0.9629 | 0.9651 |
| GPQA diamond (>= 0.76) | 0.9192 | 0.8737 | 0.9141 |
| tau3 airline (>= 0.60) | 0.760 | 0.700 | 0.740 |
| vision (image prefix keys 13/13) | pass | pass | pass |
| needles 131,072 and 1,044,224, cold and repeat | found | found | found |
| AgentX client errors | 0 | 0 | 0 |

Correctness of the fix [M]:
- 1214 greedy replay (64 sessions x 3 turns, B=8): 0.28.1 lands with the CPU-reference group (the 'Note' decision point 124 of 222 against 10 to 17 for the 0.28.0 path).
- 1017 greedy replay, same probe: 0.28.0 41 of 219 and 0.28.1 163 of 174 at B=8; 38 of 222 and 170 of 178 at B=16.
- In-image CPU tests: 0 failed (rel7 321, pone 1469, lever 310, plugin 2377 passed).

The sections below are the 0.28.0 release results, kept as published.

**Shipped configuration:** image `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.28.0-637c81e-0bddb60` (digest `sha256:1a613c348b982fb7cea0b69dc6a7e4b7ddbe12259d5eac95b8a91d6ac77ad9cc`; built locally as `dsv41-flash-local:rel9-637c81e34d5-0bddb60-6a2d01f5d`, image id `sha256:1a613c348b982fb7cea0b69dc6a7e4b7ddbe12259d5eac95b8a91d6ac77ad9cc`). Entries `deepseek-v41-flash-b4-1m-pone-pb`, `deepseek-v41-flash-b8-1m-pone-pb` and `deepseek-v41-flash-b16-1m-pone-pb`, run with the catalog's default settings. B=16 runs with `trace_region_size` 1.0e9 (see Known issues in RELEASE_NOTES.md) and no kernel overlay.

## Provenance (read this first)
- **Image.** Built 2026-12-10 04:13-04:18Z from tt-metal `637c81e34d5`, vllm-tt-plugin `0bddb60` and tt-inference-server `6a2d01f5d` [M, `rel9/status.md`]. Checks on the build host [M, `rel9/status.md` 04:18:49Z to 04:40:07Z]:
  - `MANIFEST_OK 37859 files`; the baked catalog equals the build context's; import smoke 3/3 (b4, b8, b16); 0 missing in-image paths.
  - Catalog env against 0.27.2: 402 differences, all decode keys. That is 67 keys x 2 env blocks x 3 entries [C].
  - `VERSION` 0.28.0 in both version files and `release_version` 0.28.0 in the catalog.
  - In-image CPU tests: G0 PASS (section "CPU tests in the image").
  - Copied to the other two hosts; same image id there [M, `rel9/status.md` 04:40:50Z, 05:12:49Z].
- **Final runs** `r9p4`, `r9p8b`, `r9p16` (2026-12-10 04:48Z to 08:47Z), one host each. Each: audited reset, `ETH_LIVE_OK 32/32`, boot, sanity, vision gates, AgentX 3,600 s, evals, regression checks, over-length prompt last (`boot.txt`, `chain.log`). Catalog env only (`CUSTOMER_ENV=1`): the server env held every catalog key with 0 mismatches, B=4 354 keys, B=8 348, B=16 360 (`proof_env_check.txt`). The first B=8 attempt, `r9p8`, stopped before boot at a host root-disk check; it used no device (`r9p8/FAILED`).
- **Launch.** Every boot used the GETTING_STARTED.md command plus the additions listed there: `--init`, a warm kernel cache, `/tmp` and `tt-metal/generated` on the cache NVMe, and a patched triage reader (`start_server.sh`). No `-e` additions.
- **First rel9 build, same served code.** The gate runs `r9g4`, `r9g8`, `r9g16` (2026-12-09 23:27Z to 2026-12-10 04:12Z) and the device check `rel9/runs/r9ab4`, `r9ab8`, `r9ab16` ran on `dsv41-flash-local:rel9-62518e3ca16-0bddb60-6c5843dc4` (id `480f6d84c7f8`). Its CPU tests failed in two stale test files [M, `rel9/status.md` 2026-12-09T23:50:22Z]; two test-only commits, `f9c82d9a140` and `637c81e34d5`, fixed them [code]. The 0.28.0 image differs from it in those 2 test files, a tree-commit marker and the catalog files [M, `rel9/logs/image_637c81e34d5_6a2d01f5d/manifest_diff_vs_480f6d84c7f8.txt`]. The catalogs differ only in `release_version` (0.27.2 in the first build) [code, `git diff 6c5843dc4 6a2d01f5d`]. Its eval results are extra samples below.
- **Extra B=16 runs on 2026-12-10**, all without a board reset before the boot; the link check read some channels down on each chip it listed (`ETH_LIVE_DEGRADED` in `boot.txt`). They booted and ran normally:
  - `t3s46`: 0.28.0, tau3 three times on one server.
  - `t3r8_46`: 0.27.2 (`dsv41-flash-local:rel8-5eadda70cbe-103727c-3cb9cc30a`), tau3 three times, same host as `t3s46`, same day.
  - `c4a45`, `c4b45`, `c4c45`: the cold-request determinism test (section B=16). `c4c45` ran an earlier internal build (not released) with the first group of decode optimizations and the kernel fix, but without the second group and the scheduler fix.
- **0.27.2 reference.** The 0.27.2 column of every comparison is rel8's published final run (`rel8 runs/r7f4`, `r7f8`, `r7f16`, 0.27.1 image, same served code as 0.27.2), measured on another Blackhole Galaxy. A 0.27.2 B=8 AgentX run on the host of `r9p4` gave 275.5 tok/s against the published 276.1 (0.998x) [M, `runs/va8/ax_art/profile_export_aiperf.json`]. The hosts of `r9p8b` and `r9p16` were not compared with that Galaxy.
- **AgentX client.** `run_agentx.sh 4`, `8` and `16` from the 0.28.0 image itself (client image id = the release image's id, `client_check.txt`) [M]. Dataset `semianalysisai/cc-traces-weka-062126`, revision `23f152f6f0f9` (`ax_client.log`). The over-200k counts, the largest prompt and the per-record rates come from the profiled client records (`ax_art/profile_export.jsonl`).
- **AgentX metrics are aiperf's own** (`ax_art/profile_export_aiperf.json`). Output tok/s is aiperf's `output_token_throughput`. Per-user output tok/s is its `output_token_throughput_per_user`: the average over requests of each request's own rate (output tokens after the first ÷ time after the first token), with the median beside it. The median equals 1000 ÷ the ITL median, but the average does not, so per-user figures here are never derived from ITL. The run verdicts (`verdict.txt`) gated on the harness's own output rate, 169.2 (B=4), 304.2 (B=8) and 462.6 (B=16) tok/s, which divides by the harness's own window (`report.md`).
- **Evals.** GSM8K (1,319 problems; sampled: 8-shot chain of thought, temperature 1.0, top-p 0.95, seed 42, up to 2,048 generated tokens, 8 concurrent) and GPQA diamond with thinking on (198 questions; seed 42, temperature 1.0, top-p 0.95, up to 64,500 generated tokens, 16 concurrent) ran with lm_eval (`ev/gsm_lm_eval.log`, `ev/gpqa.out`). tau3 airline: 50 tasks. Order (`ev/times.txt`): B=4 tau3, GPQA, GSM8K; B=8 and B=16 GPQA, GSM8K, tau3. All ran in the final boot, after AgentX.

| step | run dir | image | entry | boot to ready | what ran |
|---|---|---|---|---|---|
| final B=4 | `r9p4` | 0.28.0 | b4 | 1,227 s | sanity, vision V2-V5 and the log gates, AgentX 3,600 s with 4 sessions, evals, regressions, over-length prompt last |
| final B=8 | `r9p8b` | 0.28.0 | b8 | 1,496 s | same with 8 sessions |
| final B=16 | `r9p16` | 0.28.0 | b16 | 1,507 s | same with 16 sessions, plus two GSM8K reruns before the over-length prompt |
| gate B=4 / B=8 / B=16 | `r9g4`, `r9g8`, `r9g16` | first rel9 build | b4 / b8 / b16 | 1,871 / 2,166 / 2,176 s | as the final runs |
| B=16 tau3 x3 | `t3s46` | 0.28.0 | b16 | 1,932 s | tau3 three times |
| B=16 tau3 x3 | `t3r8_46` | 0.27.2 | b16 | 2,237 s | tau3 three times |
| B=16 determinism | `c4a45`, `c4b45`, `c4c45` | 0.28.0; 0.28.0 with 4 sampler keys off; earlier build | b16 | 1,441 / 1,471 / 1,563 s | the determinism test, two client runs each |

Every final-run server stopped cleanly with exit 0 (`stop.txt`).

## Summary

### AgentX (aiperf, 3,600 s, 0.28.0 image, catalog defaults)
| | B=4 | B=8 | B=16 | gate |
|---|---|---|---|---|
| Output tok/s | 168.3 | 301.6 | 459.1 | |
| Per-user output tok/s (median / average) | 139.0 / 487.1 (a) | 95.7 / 97.0 | 54.9 / 57.0 | |
| Decode round p50 (server log) | 20.6 ms | 25.9 ms | 35.2 ms | |
| ITL p50 / p99 | 7.19 / 14.66 ms | 10.45 / 23.90 ms | 18.23 / 53.59 ms | |
| TTFT p50 | 710 ms | 710 ms | 747 ms | |
| Cache hit (prompt tokens) | 97.26 % | 96.79 % | 96.35 % | above 95 % |
| Requests (client errors), verdict | 495 (0), PASS | 1,035 (0), PASS | 1,718 (0), PASS | 0 errors |

(a) aiperf times a few replies over only part of their stream (an early chunk of a reply that keeps streaming, or a short reply whose tokens arrive in one burst): 14 of the 494 B=4 replies score 333 to 67,493 tok/s, and 8 of them hold 72 % of the per-user sum [C].
- Of the 14, six are 2 to 15 tokens long. The other eight (146 to 9,543 tokens) ran at 72 to 202 tok/s over the full response [C].
- B=8 has two such replies (398 and 2,067 tok/s) and B=16 three (325 to 1,505 tok/s) [C].
- Without the replies above 300 tok/s, the averages are 136.2 (B=4), 94.8 (B=8) and 55.8 (B=16) [C]. The medians barely move.
- 494, not 495: one B=4 reply had a single token, so it has no per-user rate.
- Source: `ax_art/profile_export.jsonl` (`output_token_throughput_per_user`, `full_response_output_token_throughput_per_user`, `output_sequence_length` per profiled record).

### Against 0.27.2
| | B=4 | B=8 | B=16 |
|---|---|---|---|
| Output tok/s | 152.0 → 168.3 (+10.7 %) | 276.1 → 301.6 (+9.2 %) | 416.7 → 459.1 (+10.2 %) |
| Per-user output tok/s, median | 100.7 → 139.0 (+38.0 %) | 71.4 → 95.7 (+34.1 %) | 46.2 → 54.9 (+18.7 %) |
| Per-user output tok/s, average | 145.3 → 487.1 (a) | 79.8 → 97.0 (+21.5 %) | 48.9 → 57.0 (+16.6 %) |
| Decode round p50 (server log) | 28.1 → 20.6 ms (-26.7 %) | 35.5 → 25.9 ms (-27.0 %) | 45.8 → 35.2 ms (-23.1 %) |
| ITL p50 | 9.93 → 7.19 ms (-27.6 %) | 14.02 → 10.45 ms (-25.4 %) | 21.64 → 18.23 ms (-15.8 %) |
| TTFT p50 | 728 → 710 ms | 723 → 710 ms | 747 → 747 ms |
| Requests in the hour | 449 → 495 | 972 → 1,035 | 1,444 → 1,718 |

Values [M] from `rel8 runs/r7f*/ax_art/profile_export_aiperf.json` and `report.md` (0.27.2 column) and `runs/r9p4`, `r9p8b`, `r9p16` (0.28.0 column); changes [C]. AgentX replays agent sessions in a closed loop, so output tok/s rises less than the round time falls [E].

### Tests
| | B=4 | B=8 | B=16 | gate |
|---|---|---|---|---|
| GSM8K flexible-extract | 0.9651 (1,273) | 0.9598 (1,266) | **0.9538 (1,258): FAIL by 6 problems**; reruns 0.9613 (1,268), 0.9621 (1,269); mean of the three 1,265 [C] | at least 0.9577 (1,264 of 1,319) |
| GPQA diamond, thinking on | 0.9192 (182) | 0.9141 (181) | 0.8990 (178) | at least 0.76 |
| tau3 airline | 0.72 (36 of 50) | 0.72 (36) | 0.60 (30) | at least 0.60 |
| Vision gates V2-V5, image prefix-cache checks (13) | pass, 13/13 | pass, 13/13 | pass, 13/13 | all pass |
| Needles 131,072 and 1,044,224 tokens, cold and repeat | found 4/4 | found 4/4 | found 4/4 | all found |
| Over-length prompt (1,046,000 tokens) | HTTP 400, server healthy | HTTP 400, server healthy | HTTP 400, server healthy | 4xx and server alive |
| Server error lines (Traceback / TT_FATAL) | 0 | 0 | 0 | 0 |

Sources: `eval_gate.txt`, `ev/evals.txt`, `extra/summary.txt`, `vis/summary.txt` of each final run; reruns `runs/r9p16_gsm2/ev/evals.txt`, `runs/r9p16_gsm3/ev/evals.txt`.

### Evals of the first rel9 build (same served code)
| | B=4 (`r9g4`) | B=8 (`r9g8`) | B=16 (`r9g16`) |
|---|---|---|---|
| GSM8K flexible-extract (strict) | 0.9644 ± 0.0051 (0.6232), 1,272 | 0.9598 ± 0.0054 (0.6308), 1,266 | 0.9583 ± 0.0055 (0.7005), 1,264 |
| GPQA diamond, thinking on | 0.9091 ± 0.0205 (180) | 0.9394 ± 0.0170 (186) | 0.9091 ± 0.0205 (180) |
| tau3 airline | 0.72 (36) | 0.76 (38) | 0.66 (33) |
| gate | PASS | PASS | PASS |

Source: `runs/r9g*/eval_gate.txt`, `ev/evals.txt`.

## Notes
- **B=16 GSM8K is below its gate in the release run.** It scored 0.9538 ± 0.0058 (1,258 of 1,319; strict-match 0.7104). The 0.9577 gate needs 1,264, so the run is 6 problems short. Two reruns on the same server, after tau3 and the regression checks, scored 1,268 and 1,269. Over the four B=16 runs of this code (with `r9g16`) the mean is 1,264.75 [C]. GSM8K is sampled, and the binomial standard error is about 8 problems [C]. 0.27.0 scored 1,264 at B=16 (rel8 RESULTS.md).
- **B=16 tau3** varies from run to run (section B=16). The release run scored 30 of 50, exactly the gate.
- **Output differs with batch composition and, at B=16, with a request's seat, as in 0.27.2.** In the determinism test, the same requests run alone and in a batch matched in 0 of 22 cases [M, `STATUS_UPDATES.md` 2026-12-10T08:38:24Z]. At B=16 a request's greedy tokens depend on its seat (physical user slot); with the same seat, the first group of optimizations changes no token, and the 0.27.2 settings show the same seat dependence [M, `decode_opt/stack/RESULTS.md`, "Seat dependence at B=16"].
- **No client errors.** The three final AgentX runs had 0 client errors in the profiled requests. Of the 177 B=16 warm-up requests, one ended with aiperf's `InvalidInferenceResultError` (no content in the stream); warm-up records are dropped from every metric (`ax_art/ix_metrics.json`). Not investigated.
- **The slowest first tokens.** B=4: 16.8 s on a 2,957-token prompt with nothing cached. B=8: 12.0 s on an 85,790-token prompt with 82,944 tokens cached. B=16: 10.4 s on a 139,950-token prompt with 20,480 cached [C, `ax_art/profile_export.jsonl`]. Not investigated.
- **Host RAM and cache.** `MemAvailable` before the final boots was 327.7 to 328.3 GB (`preflight.txt`, kB ÷ 1e6) [M]. The rel9 kernel cache on the B=16 host held about 9.5 GB (9.5G as reported) during `r9g16` [M, `STATUS_UPDATES.md` 2026-12-10T01:25:56Z].

## Decode round on the device (40-layer round A/B)
These checks time one traced decode round of all 40 layers on the full mesh, with forced agent routes and k pinned per arm. They measure device time; host-side changes (scheduler, Engram rows on the host, sampler setup order) are not in them. Every arm was checked bit for bit: logits of every chip and both draft packs.

First group, on top of the 0.27.2 settings [M, `decode_opt/stack/RESULTS.md` section 0; runs `st4f`, `st8f`, `st16g` on the 0.27.2 tree plus the first group]:

| B | stock → all, k=3 | stock → all, k=5 | saving k=3 / k=5 (paired per-draw median) | bit-exact arms |
|---|---|---|---|---|
| 4 | 27.74 → 20.82 ms | 29.46 → 21.83 ms | 6.84 / 7.62 ms | 138/138 |
| 8 | 31.12 → 23.22 ms | 35.30 → 26.56 ms | 8.18 / 8.53 ms | 138/138 |
| 16 | 38.66 → 31.60 ms | 48.68 → 40.38 ms | 7.06 / 8.14 ms | 66/66 |

Second group, on top of the first, in the first rel9 build [M, `rel9/runs/r9ab4`, `r9ab8`, `r9ab16`, `gate.txt`; 2026-12-09 22:48Z to 23:33Z]:

| B | off → on, k=3 | off → on, k=5 | on = off, bit for bit |
|---|---|---|---|
| 4 | 20.531 → 19.364 ms (-1.167) | 21.799 → 20.720 ms (-1.079) | yes, 3 ON arms per k |
| 8 | 23.379 → 22.016 ms (-1.363) | 26.726 → 25.428 ms (-1.298) | yes, 3 ON arms per k |
| 16 | 30.745 → 29.724 ms (-1.021) | 40.293 → 39.427 ms (-0.866) | yes, 3 ON arms per k |

The second group cuts the traced programs per round from 917 to 818 (B=4, k=3) [M, `r9ab4/gate.txt`]. In service, the median round fell by 7.5 ms (B=4), 9.6 ms (B=8) and 10.6 ms (B=16) against 0.27.2 [C, server logs]. The scheduler fix is checked on the CPU: with the flag off and on, the model runner received the same scheduler output at every step of 16 random 400-step schedules with preemptions [M, `decode_opt/roofprof/sched_fix/out/kp_all.log`].

### Sources of the other facts in RELEASE_NOTES.md, "What changed"
- Keys per entry: 67 changed keys per entry against 0.27.2, the same in both env blocks; nothing else in the entries changed except `metadata.opt` [code, a key-by-key diff of `release/dsv41_flash_rel9/model_spec.json` against rel8's `release/dsv41_flash_rel8/model_spec.json`; the keys equal `release/dsv41_flash_rel8/opt/levers.json`].
- Where a key acts (the thresholds in 16, 8 and 48 tokens per round, the T24 pair at B=16 k=5): [code, `rel9/LANDING.md` and `decode_opt/stack/RESULTS.md` section 4].
- MoE expert kernel settings: credited ring and 16 weight slots [code, `decode_opt/moe_compute/RESULTS.md`, "Kept setting"].
- B=16 replicas in 16 layers: a boot with replicas in 37 layers ran out of device DRAM while capturing P's chunk traces [M, `decode_opt/stack/RESULTS.md`, `acc16rc`].
- Min-byte attention front: about 60 MB of extra device DRAM per chip [C, `rel9/LANDING.md`, dense2 entry].
- `DSV41_MOE_RC_MINMAX`: saves 0.171 / 0.114 ms per round at B=4 and 0.279 / 0.192 ms at B=8 (k=3 / k=5), and nothing at B=16 (-0.007 / -0.012 ms) [M, `rel9/LANDING.md`, moek2 entry].
- Kernel fix: the hang it fixes stopped a B=8 AgentX run at minute 49 on an internal build with the first group of optimizations [M, `runs/vf8/hang_analysis.md`]. The cause is in the tt-metal commit "dsv41 kernels: wait for in-flight NOC acks before kernel exit" (17 kernel files) [code].
- Scheduler fix: `vllm-tt-plugin` commit `0bddb60` (`src/vllm_tt_plugin/scheduler.py`, test `tests/test_sched_keep_prev.py`) [code].

## Regression checks (images, prefix cache, long context)
Checks run from a client on the server host, after AgentX and the evals in the same boot. Needle test: raw token ids, greedy, a 7-digit passcode at 50 % depth, tiled real-text filler, 24 output tokens. The 200,000-token prompt is built from real text.

| check | B=4 (`r9p4`) | B=8 (`r9p8b`) | B=16 (`r9p16`) |
|---|---|---|---|
| `serving_apc_img_keys.py` (13 checks) | 13/13 | 13/13 | 13/13 |
| same image repeated: cached tokens cold / warm / warm | 0 / 3,584 / 3,584 | 0 / 3,584 / 3,584 | 0 / 3,584 / 3,584 |
| different image, same text: cached tokens (must not reach past the image) | 0 | 0 | 0 |
| literal `<｜deepseek_image｜>` text prompt: same output cold / warm, cached | yes, 2,560 | yes, 2,560 | yes, 2,560 (cold and warm on different seats) |
| prompt cut at the image edge: cached | 3,072 of 3,351 | 3,072 of 3,351 | 3,072 of 3,351 |
| `cache_salt` isolation: cached | 0 | 0 | 0 |
| needle 131,072 tokens, cold / repeat | found, 2.5 s / 0.4 s | found, 2.8 s / 0.7 s | found, 2.5 s / 0.5 s |
| needle 1,044,224 tokens, cold / repeat | found, 21.6 s / 1.3 s | found, 21.4 s / 1.5 s | found, 21.9 s / 2.2 s |
| 200,000-token prompt, cold then prefix hit, 128 greedy tokens | cold 5 s, hit 1 s; first different token at index 10 | cold 5 s, hit 1 s; first different token at index 18 | cold 5 s, hit 1 s; first different token at index 10 |
| over-length prompt 1,046,000 tokens + 8 output tokens | HTTP 400 in 0.1 s, then `/health` 200, short request 200, container running, 0 restarts | same | same |
| server error lines during the checks | 0 | 0 | 0 |

In all six needle runs the repeat's text equals the cold run's. The HTTP 400 body says: "This model's maximum context length is 1044480 tokens. However, you requested 8 output tokens and your prompt contains 1046000 input tokens ...". Sources: `extra/summary.txt`, `extra/imgkeys.json`, `extra/needle_*/needle_*.json`, `extra/overlen.json`.

## Vision gates
| gate | check | final runs B=4 / B=8 / B=16 |
|---|---|---|
| V1 | P's image path replica checks | not measured (needs `P_VIS_REPLICA_CHECK`) |
| V2 | `serving_apc_image_repeat.py`: rows ok | 33 of 33 each |
| V3 | `serving_mixed_image_batch.py`, 30 iterations | 150 ok, 0 bad, each |
| V4 | image users seeded from the prefill taps; replays that cross image tokens | 230 / 221 / 218; 0 |
| V5 | synthetic image accuracy: number exact, both colours | 48/48, 48/48 each |
| P | image-prefix hits handed back | not measured (needs `P_VIS_REPLICA_CHECK`) |
| E | Traceback / TT_THROW / TT_FATAL in the vision window | 0 |

Sources: `vis/summary.txt`, `vis/v2.log`, `vis/v3.log`.

## CPU tests in the image (no device)
Run on the 0.28.0 image, one pytest process per file, with no list of known failures (the gate fails on any failure) [M, `runs/cpu_rel9p_637c81e34d5_6a2d01f5d.txt`]:
- Decode-model suite (26 files): 321 passed, 1 skipped, 0 failed.
- P-only prefill suites (36 files, ttnn stub): 1,420 passed, 20 skipped, 0 failed. Two files run with the image's real ttnn instead (`test_route_1d_cpu.py` 48 passed, `test_pone_warm_serving_cpu.py` 1 passed).
- Decode-optimization suite (11 files): 309 passed, 0 failed.
- vllm-tt-plugin suite (without `tests/tt`, which needs a live server): 2,377 passed, 1 skipped, 0 failed.

# B=4

## AgentX
InferenceX agentic trace replay, 3,600 s, closed loop, 4 sessions (`r9p4`, 0.28.0 image, catalog defaults, 2026-12-10 05:19Z to 06:20Z).

| Metric | Value |
|---|---|
| Requests completed | 495 (0 client errors; 44 warm-up records dropped, 0 errors among them) |
| Output throughput | 168.3 tok/s |
| Output per user, median / average / p90 / p99 | 139.0 / 487.1 / 176.5 / 4,937.4 tok/s (average and p99: see (a) under Summary) |
| TTFT p50 / p90 / p99 | 0.71 / 1.95 / 3.82 s |
| ITL mean / p50 / p90 / p99 | 7.62 / 7.19 / 10.42 / 14.66 ms |
| Cache hit (by prompt tokens) | 97.26 % |
| Prompts over 200k tokens: TTFT p50 / max | 1.66 / 3.13 s (n=129) [C] |
| Largest prompt in the hour | 600,518 tokens [C] |
| Effective concurrency | 1.34 |
| Prefix-cache lookups / hits / lost (server APC counters, AgentX window) | 507 / 478 / 0 |
| Cross-row prefix copies | 0 (27 cross-row plans) |
| P prefill chunks in the log window (padding) | 1,015 (25.6 %) |
| Decode round p50 (server log) | 20.6 ms |
| Where the 3,645 s server window went | decode rounds 64.2 %, P chunks 3.8 %, rest (host gaps, idle) 32.1 % [E: assumes 135 ms per P chunk] |
| Longest gap in model progress with requests pending | 16.7 s |
| Server log error lines | 0 |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (chain of thought, 1,319 problems) | 0.9651 ± 0.0051 | flexible-extract exact match | at least 0.9577 | 1,273 correct; strict-match 0.6308 |
| GPQA diamond, thinking on (198 questions) | 0.9192 ± 0.0194 | flexible-extract exact match | at least 0.76 | 182 correct; seed 42, temperature 1.0, top-p 0.95 |
| tau3 airline (50 tasks) | 0.72 | mean reward (a task scores 1 or 0) | at least 0.60 | 50 trials completed, 0 errored |

---

# B=8

## AgentX
InferenceX agentic trace replay, 3,600 s, closed loop, 8 sessions (`r9p8b`, 0.28.0 image, catalog defaults, 2026-12-10 06:00Z to 07:01Z).

| Metric | Value |
|---|---|
| Requests completed | 1,035 (0 client errors; 87 warm-up records dropped, 0 errors among them) |
| Output throughput | 301.6 tok/s |
| Output per user, median / average / p90 / p99 | 95.7 / 97.0 / 126.2 / 152.2 tok/s |
| TTFT p50 / p90 / p99 | 0.71 / 1.72 / 4.97 s |
| ITL mean / p50 / p90 / p99 | 11.46 / 10.45 / 16.32 / 23.90 ms |
| Cache hit (by prompt tokens) | 96.79 % |
| Prompts over 200k tokens: TTFT p50 / max | 1.24 / 6.36 s (n=154) [C] |
| Largest prompt in the hour | 558,481 tokens [C] |
| Effective concurrency | 3.33 |
| Prefix-cache lookups / hits / lost (server APC counters, AgentX window) | 1,090 / 968 / 0 |
| Cross-row prefix copies | 0 (113 cross-row plans) |
| P prefill chunks in the log window (padding) | 2,013 (26.7 %) |
| Decode round p50 (server log) | 25.9 ms |
| Where the 3,878 s server window went | decode rounds 71.3 %, P chunks 7.0 %, rest (host gaps, idle) 21.7 % [E: assumes 135 ms per P chunk] |
| Longest gap in model progress with requests pending | 9.5 s |
| Server log error lines | 0 |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (chain of thought, 1,319 problems) | 0.9598 ± 0.0054 | flexible-extract exact match | at least 0.9577 | 1,266 correct; strict-match 0.6209 |
| GPQA diamond, thinking on (198 questions) | 0.9141 ± 0.0200 | flexible-extract exact match | at least 0.76 | 181 correct; seed 42, temperature 1.0, top-p 0.95 |
| tau3 airline (50 tasks) | 0.72 | mean reward | at least 0.60 | 50 trials completed, 0 errored |

---

# B=16

## AgentX
InferenceX agentic trace replay, 3,600 s, closed loop, 16 sessions (`r9p16`, 0.28.0 image, catalog defaults, 2026-12-10 05:27Z to 06:28Z).

| Metric | Value |
|---|---|
| Requests completed | 1,718 (0 client errors; 177 warm-up records dropped, 1 error among them: no content in the stream) |
| Output throughput | 459.1 tok/s |
| Output per user, median / average / p90 / p99 | 54.9 / 57.0 / 77.3 / 104.4 tok/s |
| TTFT p50 / p90 / p99 | 0.75 / 1.69 / 3.46 s |
| ITL mean / p50 / p90 / p99 | 20.31 / 18.23 / 28.73 / 53.59 ms |
| Cache hit (by prompt tokens) | 96.35 % |
| Prompts over 200k tokens: TTFT p50 / max | 1.57 / 7.11 s (n=179) [C] |
| Largest prompt in the hour | 743,583 tokens [C] |
| Effective concurrency | 8.53 |
| Prefix-cache lookups / hits / lost (server APC counters, AgentX window) | 1,808 / 1,748 / 0 |
| Cross-row prefix copies | 0 (49 cross-row plans) |
| P prefill chunks in the log window (padding) | 4,027 (22.0 %) |
| Decode round p50 (server log) | 35.2 ms |
| Where the 3,993 s server window went | decode rounds 63.5 %, P chunks 13.6 %, rest (host gaps, idle) 22.8 % [E: assumes 135 ms per P chunk] |
| Longest gap in model progress with requests pending | 2.2 s |
| Server log error lines | 0 |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (chain of thought, 1,319 problems) | **0.9538 ± 0.0058** | flexible-extract exact match | at least 0.9577: **not met (6 problems short)** | 1,258 correct; strict-match 0.7104 |
| GSM8K rerun 2 (same server) | 0.9613 ± 0.0053 | flexible-extract exact match | met | 1,268 correct; strict-match 0.6748 (`runs/r9p16_gsm2`) |
| GSM8K rerun 3 (same server) | 0.9621 ± 0.0053 | flexible-extract exact match | met | 1,269 correct; strict-match 0.6732 (`runs/r9p16_gsm3`) |
| GPQA diamond, thinking on (198 questions) | 0.8990 ± 0.0215 | flexible-extract exact match | at least 0.76 | 178 correct; seed 42, temperature 1.0, top-p 0.95 |
| tau3 airline (50 tasks) | 0.60 | mean reward | at least 0.60 (met with 0 tasks to spare) | 50 trials completed, 0 errored |

## tau3 airline at B=16, every run
| run | image | boot | passed of 50 |
|---|---|---|---|
| `r9g16` | first rel9 build (same served code) | audited reset, links 32/32 | 33 |
| `r9p16` | 0.28.0 (release run) | audited reset, links 32/32 | 30 |
| `t3s46` runs 1 / 2 / 3 | 0.28.0, one server | no reset, links degraded | 38 / 33 / 35 |
| `t3r8_46` runs 1 / 2 / 3 | 0.27.2, one server, same host as `t3s46` | no reset, links degraded | 36 / 33 / 32 |
| `rel8 runs/r2t16` | 0.27.0 (rel8's published result) | eval boot of rel8 | 39 |

- 0.28.0 code: 169 of 250 (0.676) over five runs. 0.27.2 on the same day: 101 of 150 (0.673) [C].
- Stratified exact test per task (the passes of both groups are exchangeable under no difference): two-sided p = 1.00. Run-pair McNemar tests: p 0.070 to 1.000, 0 of 15 pairs below 0.05 [C, `runs/t3s46/t3cmp.py rel9=r9g16,r9p16,t3s46_t1,t3s46_t2,t3s46_t3 rel8=t3r8_46_t1,t3r8_46_t2,t3r8_46_t3`; `STATUS_UPDATES.md` 2026-12-10T12:20:16Z].
- Both groups score low against 14 earlier tau3 jobs of all batch sizes (expected 35.8 per run from per-task rates): P(sum ≤ observed) is 0.041 for the five 0.28.0-code runs and 0.082 for the three 0.27.2 runs [C, same script; `runs/t3s46/t3stats_5run.txt`].
- Per-task results: `runs/t3s46/t3stats_5run.txt`. Per-run files: `runs/t3s46_t*/ev/evals.txt`, `runs/t3r8_46_t*/ev/evals.txt`.

## Cold-request determinism at B=16
Test (`c4a45`, `c4b45`, `c4c45`, one host, 2026-12-10 08:09Z to 09:41Z):
- Each server booted fresh with the b16 entry, plus a fixed draft length k=3 (`DSV41_VLLM_SPEC_KFILE`), round logging and vLLM's dev mode, which the test client uses to reset the prefix cache between phases.
- Four requests taken from the B=16 tau3 run of `r9g16`: two agent turns (temperature 1.0, top-p 0.95, seed 626729) and two user-simulator turns (server-default sampling, same seed). 256 output tokens each, `ignore_eos`.
- Phases: P1 all four together; P2 one first, the other three join at token 64; P3 as P1 with the first request greedy. Each phase runs twice. Each repeat resets the prefix cache, runs every request alone (the solo pass), then runs the phase. Two client runs per server (`rel9/tau16dbg/conc4/conc4_client.py`).
- Arms: A = 0.28.0. B = 0.28.0 with `DSV41_SPLIT_LATE_PARAMS`, `DSV41_SAMP_ARGPACK`, `DSV41_SAMP_FIN` and `DSV41_CTRL_SPLIT` set to 0. C = the earlier internal build (first group and the kernel fix, without the second group and the scheduler fix).

| comparison | requests identical | the ones that differ |
|---|---|---|
| A, phase repeat inside each client run | 18 of 24, 18 of 24 | solo agent turns |
| A, client run 1 vs run 2 | 36 of 48 | solo agent turns |
| A vs B, run 1 | 42 of 48 | solo agent turns |
| A vs C, run 1 | 44 of 48 | solo agent turns |

- Every batched-phase request was identical in every comparison: 12 of 12 inside a client run, 24 of 24 between client runs and between arms [M].
- Identical as well: the solo user-simulator turns (cold, one-chunk prefill) and the agent turns inside the phases (prefix hit of 8,704 tokens) [M].
- Different every time: the solo agent turns, whose cold prefill (9,116 and 8,926 tokens) takes two 5,120-token chunks. The first different token is at index 0 to 5 [M].
- Round history: A and B gave identical solo agent turns in passes 1 to 3, whose decode windows had the same round counts (370, 116, 363, 116, 364). They differ from pass 4 on, after the first window whose round count differed (149 vs 151) [M]. A and C agree until their round counts first differ too [M]. So the output of a cold two-chunk seeded request depends on how many rounds the server ran before; a random-number stream or step counter shared across rows would explain it [E].
- Sources: `runs/c4a45/conc4/within_rep1.txt`, `within_rep2.txt`, `rep1_vs_rep2.txt`; `runs/c4b45/conc4/AvsB_rep1.txt`; `runs/c4c45/conc4/c4a45_vs_C_rep1.txt`; server logs `runs/c4*/server_full.log.gz`; `STATUS_UPDATES.md` 2026-12-10T08:38:24Z, 09:09:14Z, 09:40:50Z; `rel9/status.md` 09:03:32Z to 09:44:05Z.

## Sources
- Final runs (0.28.0): `runs/r9p4/`, `runs/r9p8b/`, `runs/r9p16/`: `boot.txt`, `preflight.txt`, `start_server.sh` (the exact launch), `proof_env_check.txt`, `client_check.txt`, `sanity.txt`, `vis/summary.txt`, `report.md`, `verdict.txt`, `gate_report.json`, `ax_art/profile_export_aiperf.json` (every AgentX value except the server-log rows), `ax_art/profile_export.jsonl` (over-200k counts, largest prompt, per-record rates), `ax_art/ix_metrics.json`, `eval_gate.txt`, `ev/evals.txt`, `ev/times.txt`, `extra/summary.txt` (+ `extra/imgkeys.json`, `extra/needle_*`, `extra/long200k.log`, `extra/overlen.json`), `stop.txt`. GSM8K reruns: `runs/r9p16_gsm2/`, `runs/r9p16_gsm3/`. Failed attempt: `runs/r9p8/FAILED`.
- First rel9 build: `runs/r9g4/`, `runs/r9g8/`, `runs/r9g16/`; device check `rel9/runs/r9ab4/`, `r9ab8/`, `r9ab16/` (`gate.txt`, `stack_ab.json`).
- Extra B=16 runs: `runs/t3s46/`, `runs/t3s46_t1/` to `_t3/`, `runs/t3r8_46/`, `runs/t3r8_46_t1/` to `_t3/`, `runs/c4a45/`, `runs/c4b45/`, `runs/c4c45/`.
- 0.27.2 reference: `rel8 runs/r7f4/`, `r7f8/`, `r7f16/`, `r2t16/` and rel8's RESULTS.md; host comparison `runs/va8/`.
- Image: `rel9/status.md` (build, verify, CPU G0, copies), `rel9/logs/image_637c81e34d5_6a2d01f5d/`, CPU tests `runs/cpu_rel9p_637c81e34d5_6a2d01f5d.txt`, build context `/mnt/tt-data/ssinghal/dsv4-docker-ctx-relv/rel9-637c81e34d5-0bddb60-6a2d01f5d/`.
- Catalog: `release/dsv41_flash_rel9/model_spec.json` (byte-identical to the baked `release/dsv41_flash_rel8/model_spec.json`, sha256 `afd91a51608f...`); the per-entry decode keys are in `release/dsv41_flash_rel8/opt/levers.json`.
