# DeepSeek-V4.1-Flash on Blackhole Galaxy: results (release 0.25.0)

1,048,576 tokens of context per user. Grid cells are cold random prompts. AgentX 3600 s full mode with sessions equal to the batch size; one run per cell, no repeats.

**Shipped configuration:** image `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.25.0-b5fecba-c82da22` (id `ddb44120...`). **B=16 entries select the `t16_kernels/final` kernel overlay** (`TT_METAL_KERNEL_PATH` in the catalog entry).

## Provenance of the B=16 numbers (read this first)
The B=16 results come from several boots; the configuration is the same (B=16 entry with the overlay, Up=1, lazy draft) in all of them:
- AgentX 282.0 tok/s and GSM8K 0.9613: boot `ovl_b16_a` on .44 with image `dsv41-flash-local:rel6-b5fecbaade7-c82da22-f8f6c6048` and the catalog copy `model_spec_rel6_overlay_b16.json` mounted over the image catalog. The final image bakes exactly that catalog (checked: dict-equal), so the entry env is identical; the final tag differs from the tag used there only by that catalog file.
- GPQA, tau3 and the full B=16 vision suite: boot `fin_b16_evals` on .44 with the FINAL image, started exactly as GETTING_STARTED.md says, no mounts.
- B=16 grid cells: ISL 128 / 8,192 / 32,768 / 131,072 (Grid B) and ISL 128 / 131,072 (Grid A): `ovl_b16_a` (.44); 524,288 and 1,044,224 Grid B: `ovl_b16_b` (.32); all other cells: final image, `fin_b16_small` (.45) and `fin_b16_large` (.32). Hosts per cell: RAW_DATA.md.

## Summary

| | B=8 | B=16 |
|---|---|---|
| AgentX output tok/s (3600 s) | 220.2 | 282.0 |
| GSM8K flexible-extract (gate 0.9577) | 0.9636 | 0.9613 |
| GPQA diamond, thinking on (gate 0.76) | 0.9141 | 0.9141 |
| tau3 airline (gate 0.60) | 0.680 | 0.680 |
| Cache hit in AgentX | 96.7% | 95.7% |
| Server log: Traceback / TT_FATAL / no prefill slot / d2d fallback | 0 | 0 |

## Notes
- **The two slow c1 requests (not repeated):** in the B=16 Grid B c1 cells at ISL 8,192 and ISL 131,072 one request each ran slowly (the last request of the cell: TPOT 21.7 ms and 24.7 ms against about 8 to 9 ms for all other requests). The c1 rows of those two cells show 69 and 49 tok/s/user (decode-only) because of that one request. Per the order of the user they were not repeated, so it is not known whether this is noise or real.
- B=8 tau3 0.680 includes one trial lost to a pip download timeout inside the task container (infrastructure, scored 0).
- Boot to ready (GETTING_STARTED.md command, warm cache): B=8 1,640 s to 2,191 s over five boots; B=16 2,054 s to 2,515 s (final image, .44 / .45 / .32) and 3,672 s on .32 for its first boot with a partly empty cache.

### Runs that were discarded and why (nothing hidden)
- B=8 tau3, first valid attempt: the evals were started concurrently with GPQA (concurrency 16) on the 8-user server, the Harbor environment of the tau3 client then failed twice (client worktree missing; a newer Harbor branch tip with broken compose mounts, pinned back to the commit of the earlier tau3 runs, 1da0bfd8), and in the third attempt my own driver TERM-stopped the server while the last trials ran: 10 of 50 trials errored, mean 0.56. Kept as `runs/b8_boot1/ev/tau3_result_INVALID_attempt3.json`, not used. The reported B=8 tau3 is a separate tau3-alone run on a fresh B=8 boot (`runs/b8_boot4`). B=16 tau3 ran concurrently with GPQA and had 0 errors.
- B=8 GSM8K: first attempt failed immediately (lm_eval task directory of a removed worktree); rerun with the byte-identical task file from the release branch.
- First B=8 Grid attempt failed at spec creation (client environment variable missing) before sending a request; no data. Rerun after a CPU test of the client.
- A B=16 boot on .33 was aborted after 52 min because another process held the device lock; no data.
- On .45 the boot driver once read a transient ssh failure as "server died" while the container was running; it was re-attached (`runs/fin_b16_small/boot.txt` says so) and no data was affected.

## Vision / prefix-cache fix verification

The release catalog sets `DSV41_APC_LITERAL=1`, `DSV41_APC_IMG_KEYS=1` and the plugin flag `TT_MM_PREFIX_KEYS=1` in the `b8-1m` and `b16-1m` entries (entry env and device env); the server log of every boot shows the three `setting env var` lines. Checks on the release image, run from a client on the server host with the tt-metal python environment (it has PIL). B=16 overlay: FINAL image, started per GETTING_STARTED.md, no mounts (`runs/fin_b16_evals/proof/container_image_mounts.txt` shows no catalog mount; `env_lines.txt` shows `TT_METAL_KERNEL_PATH=.../t16_kernels/final` from the baked catalog). B=8 short pass: final image too, showing the new layer did not change B=8.

| check | B=8 (.46) | B=8 FINAL image, short pass (.45) | **B=16 overlay, FINAL image (.44)** |
|---|---|---|---|
| `serving_apc_img_keys.py` (13 checks) | 13/13 | 13/13 | **13/13** |
| same image repeated: warm hit | cached 0 / 3584 / 3584, 1 hit line per warm repeat | same | **same** |
| different image, same text: no shared hit past the image | cached 512 | same | **same (512)** |
| literal `<｜deepseek_image｜>` text prompt: same output cold/warm, cache hit | equal, cached 2,560 tokens | same | **equal, cached 2,560 tokens** |
| literal in the text and a real image | 6305 twice | same | **6305 twice** |
| follow-up turn / prompt extending an image prompt / cut at the image edge | 3202, cached 3,584; edge cached 3,072 of 3,351 | same | **same** |
| `cache_salt` isolation | cached 0 | same | **cached 0** |
| server log clean | yes | yes | **yes** |
| `serving_apc_image_repeat.py` | 33 of 33 | 33 of 33 | **33 of 33** |
| `serving_mixed_image_batch.py` | 150 ok, 0 bad | not run (short pass) | **150 ok, 0 bad** |
| 200,000-token prompt, cold then prefix hit, 128 greedy tokens | cold 44 s, hit 2 s, identical up to token 51 | not run | **cold 43 s, hit 2 s, identical** |
| needle 131,072 tokens, cold / repeat | found, 27.9 s / 2.0 s | not run | **found, 27.2 s / 2.9 s** |
| needle 1,048,000 tokens, cold / repeat | found, 228.5 s / 1.4 s | not run | **found, 224.0 s / 1.4 s** |

Files: `runs/b8_boot2/vis`, `runs/fin_b8_vis/vis`, `runs/fin_b16_evals/vis`. Needle test: raw token ids, greedy, a 7-digit passcode at 50% depth, tiled real-text filler (weak distractor, single needle). The repeat answer equals the cold answer in all runs. No AgentX request used images; the AgentX runs show the three flags do not reduce the cache hit.

# B=8

## AgentX

InferenceX agentic trace replay, 3600 s, closed loop, 8 sessions.

| Metric | Value |
|---|---|
| Requests completed | 875 (0 client errors) |
| Output throughput | 220.2 tok/s |
| TTFT p50 / p90 / p99 | 1.8 / 6.0 / 15.6 s |
| ITL mean / p50 / p90 / p99 | 26 / 20 / 41 / 113 ms |
| TPOT p50 / p90 | 20 / 41 ms |
| Cache hit (by prompt tokens) | 96.7% |
| Prompts over 200k tokens: TTFT p50 / max | 3 s / 13 s (n=76) |
| Effective concurrency | 5.1 |
| Server time in prefill / in decode rounds | 33.0% / 55.0% |
| Cross-row prefix copies | 148 copies, 34 s in total |
| Admissions reordered by row matching | 7 |
| Server log: Traceback / TT_FATAL / no prefill slot / d2d fallback | 0 lines |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (chain of thought, 1,319 problems) | 0.9636 ± 0.0052 | flexible-extract exact match | at least 0.9577 | strict-match 0.6444 |
| GPQA diamond, thinking on (198 questions) | 0.9141 ± 0.0200 | flexible-extract exact match | at least 0.76 | seed 42, temperature 1.0, top-p 0.95 |
| tau3 airline (50 tasks) | 0.680 | mean reward (a task scores 1 or 0) | at least 0.60 | 50 trials completed, 1 errored; 1 trial lost to a pip download timeout in the task container (infrastructure) |

## Grid A (concurrency 1 and 8)

| Conc | Reqs | ISL | OSL | TTFT mean (ms) | TTFT p50 (ms) | TTFT p99 (ms) | TPOT (ms) | Decode-only ITL (ms) | Decode tok/s/user | E2EL (ms) | Input tok/s | Output tok/s | Total tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 128 | 128 | 259.6 | 255.7 | 272.2 | 13.1 | 12.7 | 78 | 1922.4 | 66.6 | 66.6 | 133.1 |
| 1 | 4 | 128 | 1,024 | 249.8 | 249.9 | 252.2 | 10.8 | 10.0 | 100 | 11286.3 | 11.3 | 90.7 | 102.1 |
| 1 | 4 | 1,024 | 128 | 666.3 | 669.0 | 673.4 | 14.9 | 13.5 | 74 | 2553.3 | 401.0 | 50.1 | 451.1 |
| 1 | 4 | 2,048 | 128 | 1057.2 | 1059.0 | 1064.6 | 14.2 | 13.6 | 73 | 2858.9 | 716.2 | 44.8 | 761.0 |
| 1 | 4 | 4,096 | 128 | 1560.1 | 1559.8 | 1570.0 | 14.2 | 13.6 | 73 | 3362.4 | 1218.0 | 38.1 | 1256.0 |
| 1 | 2 | 8,192 | 128 | 2415.9 | 2415.9 | 2422.4 | 14.0 | 13.5 | 74 | 4195.8 | 1952.1 | 30.5 | 1982.6 |
| 1 | 2 | 8,192 | 1,024 | 2374.8 | 2374.8 | 2379.7 | 10.5 | 10.3 | 97 | 13107.8 | 624.9 | 78.1 | 703.1 |
| 1 | 2 | 10,000 | 1,024 | 2704.1 | 2704.1 | 2704.9 | 10.1 | 9.9 | 101 | 12993.8 | 769.6 | 78.8 | 848.4 |
| 1 | 2 | 16,384 | 128 | 4011.3 | 4011.3 | 4015.1 | 12.9 | 12.7 | 79 | 5645.4 | 2901.8 | 22.7 | 2924.4 |
| 1 | 1 | 32,768 | 128 | 7379.5 | 7379.5 | 7379.5 | 15.5 | 15.0 | 67 | 9345.6 | 3505.8 | 13.7 | 3519.5 |
| 1 | 1 | 65,536 | 128 | 14137.5 | 14137.5 | 14137.5 | 12.9 | 12.4 | 81 | 15778.1 | 4153.2 | 8.1 | 4161.3 |
| 1 | 1 | 131,072 | 128 | 28214.6 | 28214.6 | 28214.6 | 14.1 | 13.0 | 77 | 30001.9 | 4368.4 | 4.3 | 4372.7 |
| 1 | 1 | 262,144 | 128 | 55700.3 | 55700.3 | 55700.3 | 19.9 | 18.9 | 53 | 58227.5 | 4501.8 | 2.2 | 4504.0 |
| 1 | 1 | 524,288 | 128 | 112729.7 | 112729.7 | 112729.7 | 15.6 | 15.6 | 64 | 114716.1 | 4569.9 | 1.1 | 4571.1 |
| 1 | 1 | 1,044,224 | 128 | 229047.7 | 229047.7 | 229047.7 | 32.9 |  |  | 233227.4 | 4476.7 | 0.5 | 4477.3 |
| 8 | 64 | 128 | 128 | 442.4 | 320.4 | 1318.8 | 29.5 | 16.0 | 63 | 4183.1 | 239.8 | 239.8 | 479.7 |
| 8 | 32 | 128 | 1,024 | 439.1 | 278.4 | 1277.5 | 14.3 | 12.6 | 79 | 15042.8 | 60.7 | 485.3 | 546.0 |
| 8 | 32 | 1,024 | 128 | 996.6 | 738.7 | 2163.4 | 40.9 | 16.4 | 61 | 6185.2 | 1300.6 | 162.6 | 1463.2 |
| 8 | 32 | 2,048 | 128 | 1598.7 | 1147.5 | 3062.4 | 57.0 | 16.6 | 60 | 8832.7 | 1832.2 | 114.5 | 1946.8 |
| 8 | 32 | 4,096 | 128 | 2834.0 | 2517.4 | 6350.7 | 77.9 | 17.1 | 58 | 12729.0 | 2548.0 | 79.6 | 2627.6 |
| 8 | 16 | 8,192 | 128 | 4911.4 | 4362.2 | 8390.0 | 66.3 | 16.3 | 61 | 13337.9 | 4836.3 | 75.6 | 4911.8 |
| 8 | 16 | 8,192 | 1,024 | 4309.2 | 3581.9 | 8021.4 | 22.1 | 13.3 | 75 | 26928.2 | 2305.3 | 288.2 | 2593.4 |
| 8 | 16 | 10,000 | 1,024 | 4143.1 | 3573.6 | 6951.7 | 22.0 | 12.2 | 82 | 26608.3 | 2794.7 | 286.2 | 3080.9 |
| 8 | 16 | 16,384 | 128 | 8405.1 | 8051.0 | 14573.0 | 106.1 | 17.0 | 59 | 21877.8 | 5968.5 | 46.6 | 6015.1 |
| 8 | 8 | 32,768 | 128 | 16706.7 | 16590.6 | 23082.3 | 67.0 | 17.6 | 57 | 25210.6 | 10029.8 | 39.2 | 10069.0 |
| 8 | 8 | 65,536 | 128 | 32851.3 | 30901.7 | 44397.1 | 106.8 | 17.6 | 57 | 46412.6 | 11200.9 | 21.9 | 11222.8 |
| 8 | 8 | 131,072 | 128 | 58621.5 | 56602.6 | 79313.5 | 177.4 | 17.5 | 57 | 81155.2 | 12830.6 | 12.5 | 12843.1 |
| 8 | 8 | 262,144 | 128 | 110792.5 | 108676.0 | 150629.9 | 324.5 | 16.2 | 62 | 151998.1 | 13725.9 | 6.7 | 13732.6 |
| 8 | 8 | 524,288 | 128 | 217587.6 | 215291.0 | 298085.5 | 530.5 | 12.9 | 78 | 284961.5 | 13984.3 | 3.4 | 13987.7 |
| 8 | 8 | 1,044,224 | 128 | 444228.8 | 442832.1 | 618312.3 | 719.9 | 17.9 | 56 | 535649.8 | 13443.6 | 1.6 | 13445.2 |

## Grid B (concurrency 1 and 8)

| Conc | Reqs | ISL | OSL | TTFT mean (ms) | TTFT p50 (ms) | TTFT p99 (ms) | TPOT (ms) | Decode-only ITL (ms) | Decode tok/s/user | E2EL (ms) | Input tok/s | Output tok/s | Total tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 128 | 4,096 | 253.9 | 253.3 | 259.7 | 8.7 | 8.9 | 113 | 35802.4 | 3.6 | 114.4 | 118.0 |
| 1 | 4 | 1,024 | 4,096 | 649.9 | 648.5 | 655.3 | 7.9 | 7.7 | 130 | 32977.4 | 31.1 | 124.2 | 155.3 |
| 1 | 4 | 4,096 | 4,096 | 1560.0 | 1560.8 | 1563.0 | 9.3 | 9.6 | 104 | 39731.9 | 103.1 | 103.1 | 206.2 |
| 1 | 4 | 8,192 | 4,096 | 2369.6 | 2375.8 | 2377.7 | 7.4 | 7.4 | 135 | 32750.9 | 250.1 | 125.1 | 375.2 |
| 1 | 4 | 16,384 | 4,096 | 3998.7 | 3998.8 | 4005.8 | 7.6 | 7.6 | 131 | 35112.9 | 466.6 | 116.6 | 583.2 |
| 1 | 2 | 32,768 | 4,096 | 7301.4 | 7301.4 | 7302.7 | 7.4 | 7.4 | 134 | 37765.2 | 867.6 | 108.5 | 976.1 |
| 1 | 2 | 65,536 | 4,096 | 14058.6 | 14058.6 | 14065.1 | 7.4 | 7.4 | 135 | 44497.9 | 1472.7 | 92.0 | 1564.8 |
| 1 | 2 | 131,072 | 4,096 | 27917.0 | 27917.0 | 27932.4 | 8.9 | 8.9 | 112 | 64426.7 | 2034.4 | 63.6 | 2097.9 |
| 1 | 2 | 262,144 | 4,096 | 56262.3 | 56262.3 | 56274.2 | 7.1 | 7.1 | 141 | 85368.4 | 3070.6 | 48.0 | 3118.6 |
| 1 | 2 | 524,288 | 4,096 | 112535.5 | 112535.5 | 112594.4 | 14.1 | 16.1 | 62 | 170354.2 | 3077.5 | 24.0 | 3101.6 |
| 1 | 2 | 1,044,224 | 4,096 | 228927.5 | 228927.5 | 228989.0 | 9.3 | 9.3 | 108 | 266825.4 | 3913.3 | 15.4 | 3928.7 |
| 8 | 8 | 128 | 4,096 | 846.7 | 721.2 | 1197.0 | 9.5 | 9.4 | 106 | 39621.6 | 22.6 | 721.9 | 744.4 |
| 8 | 8 | 1,024 | 4,096 | 1507.8 | 1507.8 | 1983.3 | 9.3 | 9.2 | 108 | 39720.3 | 176.0 | 704.0 | 880.0 |
| 8 | 8 | 4,096 | 4,096 | 4690.6 | 4763.1 | 6139.4 | 9.2 | 8.6 | 116 | 42557.7 | 676.1 | 676.1 | 1352.3 |
| 8 | 8 | 8,192 | 4,096 | 6054.3 | 6131.7 | 8168.7 | 9.3 | 8.7 | 114 | 44040.9 | 1406.9 | 703.5 | 2110.4 |
| 8 | 8 | 16,384 | 4,096 | 10330.1 | 10492.6 | 14620.4 | 18.2 | 16.8 | 60 | 84656.7 | 945.5 | 236.4 | 1181.9 |
| 8 | 8 | 32,768 | 4,096 | 18689.1 | 16534.1 | 25344.8 | 10.1 | 8.5 | 117 | 60201.8 | 4035.7 | 504.5 | 4540.1 |
| 8 | 8 | 65,536 | 4,096 | 33198.6 | 31283.0 | 44924.5 | 12.0 | 9.2 | 109 | 82244.5 | 6030.8 | 376.9 | 6407.7 |
| 8 | 8 | 131,072 | 4,096 | 58725.5 | 56692.8 | 79576.5 | 14.4 | 9.5 | 105 | 117893.5 | 8448.0 | 264.0 | 8712.0 |
| 8 | 8 | 262,144 | 4,096 | 110345.1 | 108266.8 | 149817.1 | 18.7 | 9.2 | 108 | 186729.6 | 10838.7 | 169.4 | 11008.0 |
| 8 | 8 | 524,288 | 4,096 | 218019.0 | 215629.4 | 299081.6 | 30.1 | 12.1 | 82 | 341158.6 | 11059.0 | 86.4 | 11145.4 |
| 8 | 8 | 1,044,224 | 4,096 | 500415.4 | 498939.8 | 729643.9 | 66.4 | 10.9 | 91 | 772272.7 | 10621.1 | 41.7 | 10662.7 |

---

# B=16 (t16_kernels/final overlay)

## AgentX

InferenceX agentic trace replay, 3600 s, closed loop, 16 sessions.

| Metric | Value |
|---|---|
| Requests completed | 959 (0 client errors) |
| Output throughput | 282.0 tok/s |
| TTFT p50 / p90 / p99 | 2.2 / 9.1 / 25.1 s |
| ITL mean / p50 / p90 / p99 | 48 / 32 / 77 / 240 ms |
| TPOT p50 / p90 | 32 / 77 ms |
| Cache hit (by prompt tokens) | 95.7% |
| Prompts over 200k tokens: TTFT p50 / max | 3 s / 154 s (n=94) |
| Effective concurrency | 11.3 |
| Server time in prefill / in decode rounds | 44.4% / 44.6% |
| Cross-row prefix copies | 206 copies, 56 s in total |
| Admissions reordered by row matching | 21 |
| Server log: Traceback / TT_FATAL / no prefill slot / d2d fallback | 0 lines |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (chain of thought, 1,319 problems) | 0.9613 ± 0.0053 | flexible-extract exact match | at least 0.9577 | strict-match 0.6391 |
| GPQA diamond, thinking on (198 questions) | 0.9141 ± 0.0200 | flexible-extract exact match | at least 0.76 | seed 42, temperature 1.0, top-p 0.95 |
| tau3 airline (50 tasks) | 0.680 | mean reward (a task scores 1 or 0) | at least 0.60 | 50 trials completed, 0 errored |

Notes: GSM8K from the overlay boot `ovl_b16_a`; GPQA and tau3 from the final-image boot `fin_b16_evals`.
## Grid A (concurrency 1 and 16)

| Conc | Reqs | ISL | OSL | TTFT mean (ms) | TTFT p50 (ms) | TTFT p99 (ms) | TPOT (ms) | Decode-only ITL (ms) | Decode tok/s/user | E2EL (ms) | Input tok/s | Output tok/s | Total tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 128 | 128 | 244.5 | 244.4 | 250.6 | 12.4 | 11.8 | 85 | 1813.8 | 70.5 | 70.5 | 141.1 |
| 1 | 4 | 128 | 1,024 | 246.2 | 246.2 | 249.2 | 10.0 | 9.4 | 106 | 10509.0 | 12.2 | 97.4 | 109.6 |
| 1 | 4 | 1,024 | 128 | 654.2 | 658.2 | 660.5 | 14.4 | 13.9 | 72 | 2483.1 | 412.3 | 51.5 | 463.8 |
| 1 | 4 | 2,048 | 128 | 1028.5 | 1028.0 | 1032.3 | 13.9 | 13.3 | 75 | 2797.1 | 732.0 | 45.8 | 777.8 |
| 1 | 4 | 4,096 | 128 | 1503.4 | 1503.1 | 1505.7 | 13.8 | 13.3 | 75 | 3261.9 | 1255.5 | 39.2 | 1294.7 |
| 1 | 2 | 8,192 | 128 | 2291.1 | 2291.1 | 2291.6 | 13.4 | 12.7 | 79 | 3988.2 | 2053.7 | 32.1 | 2085.8 |
| 1 | 2 | 8,192 | 1,024 | 2290.0 | 2290.0 | 2291.9 | 9.4 | 9.3 | 107 | 11953.4 | 685.3 | 85.7 | 770.9 |
| 1 | 2 | 10,000 | 1,024 | 2588.3 | 2588.3 | 2588.8 | 9.9 | 9.8 | 102 | 12683.4 | 788.4 | 80.7 | 869.1 |
| 1 | 2 | 16,384 | 128 | 3863.2 | 3863.2 | 3870.7 | 13.2 | 12.5 | 80 | 5545.2 | 2954.2 | 23.1 | 2977.3 |
| 1 | 1 | 32,768 | 128 | 7041.6 | 7041.6 | 7041.6 | 14.2 | 13.6 | 74 | 8847.9 | 3703.0 | 14.5 | 3717.5 |
| 1 | 1 | 65,536 | 128 | 13551.8 | 13551.8 | 13551.8 | 14.3 | 13.3 | 75 | 15372.0 | 4262.8 | 8.3 | 4271.2 |
| 1 | 1 | 131,072 | 128 | 26967.1 | 26967.1 | 26967.1 | 12.8 | 12.8 | 78 | 28593.3 | 4583.6 | 4.5 | 4588.0 |
| 1 | 1 | 262,144 | 128 | 58776.0 | 58776.0 | 58776.0 | 16.0 | 15.1 | 66 | 60807.1 | 4310.8 | 2.1 | 4312.9 |
| 1 | 1 | 524,288 | 128 | 119902.5 | 119902.5 | 119902.5 | 16.1 | 14.9 | 67 | 121953.2 | 4298.3 | 1.0 | 4299.3 |
| 1 | 1 | 1,044,224 | 128 | 242337.6 | 242337.6 | 242337.6 | 14.3 | 13.4 | 75 | 244151.1 | 4276.8 | 0.5 | 4277.3 |
| 16 | 128 | 128 | 128 | 519.1 | 328.1 | 2513.7 | 48.2 | 20.4 | 49 | 6636.8 | 299.0 | 299.0 | 598.0 |
| 16 | 64 | 128 | 1,024 | 602.8 | 280.7 | 2549.3 | 20.6 | 17.1 | 59 | 21687.4 | 86.0 | 687.6 | 773.6 |
| 16 | 64 | 1,024 | 128 | 1424.8 | 1113.8 | 4293.4 | 68.6 | 21.8 | 46 | 10134.3 | 1585.7 | 198.2 | 1783.9 |
| 16 | 64 | 2,048 | 128 | 2054.2 | 1567.3 | 6016.0 | 96.2 | 21.3 | 47 | 14271.5 | 2274.3 | 142.1 | 2416.4 |
| 16 | 64 | 4,096 | 128 | 3772.9 | 2913.7 | 13768.2 | 150.9 | 21.4 | 47 | 22931.9 | 2836.9 | 88.7 | 2925.6 |
| 16 | 32 | 8,192 | 128 | 7664.2 | 5602.6 | 17853.1 | 143.7 | 22.1 | 45 | 25911.3 | 5007.1 | 78.2 | 5085.3 |
| 16 | 32 | 8,192 | 1,024 | 6626.0 | 2756.0 | 17543.0 | 36.6 | 16.8 | 60 | 44035.3 | 2644.5 | 330.6 | 2975.0 |
| 16 | 32 | 10,000 | 1,024 | 5758.6 | 3599.3 | 13882.3 | 39.4 | 18.3 | 55 | 46050.2 | 3140.4 | 321.6 | 3462.0 |
| 16 | 32 | 16,384 | 128 | 13009.9 | 9609.4 | 30361.8 | 212.1 | 22.1 | 45 | 39951.3 | 6503.5 | 50.8 | 6554.3 |
| 16 | 16 | 32,768 | 128 | 41274.0 | 29051.2 | 111502.0 | 553.0 | 0.0 | 302043 | 111506.9 | 4701.3 | 18.4 | 4719.6 |
| 16 | 16 | 65,536 | 128 | 54194.9 | 51798.1 | 86305.7 | 269.4 | 21.9 | 46 | 88402.7 | 11755.2 | 23.0 | 11778.1 |
| 16 | 16 | 131,072 | 128 | 95443.2 | 92870.5 | 153489.5 | 466.4 | 21.7 | 46 | 154678.1 | 13412.5 | 13.1 | 13425.6 |
| 16 | 16 | 262,144 | 128 | 226399.3 | 224815.2 | 364620.6 | 811.4 | 17.5 | 57 | 329441.6 | 11426.3 | 5.6 | 11431.9 |
| 16 | 16 | 524,288 | 128 | 460099.7 | 456234.4 | 757402.8 | 1039.2 | 20.0 | 50 | 592073.0 | 11030.0 | 2.7 | 11032.7 |
| 16 | 16 | 1,044,224 | 128 | 901138.3 | 897063.7 | 1481260.3 | 1102.0 | 25.3 | 40 | 1041090.2 | 11242.6 | 1.4 | 11243.9 |

## Grid B (concurrency 1 and 16)

| Conc | Reqs | ISL | OSL | TTFT mean (ms) | TTFT p50 (ms) | TTFT p99 (ms) | TPOT (ms) | Decode-only ITL (ms) | Decode tok/s/user | E2EL (ms) | Input tok/s | Output tok/s | Total tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 128 | 4,096 | 274.8 | 266.8 | 305.9 | 8.3 | 8.0 | 124 | 34144.8 | 3.7 | 120.0 | 123.7 |
| 1 | 4 | 1,024 | 4,096 | 718.6 | 683.1 | 831.0 | 7.7 | 7.7 | 130 | 32444.6 | 31.6 | 126.2 | 157.8 |
| 1 | 4 | 4,096 | 4,096 | 1503.6 | 1504.4 | 1508.4 | 8.4 | 8.4 | 119 | 35937.4 | 114.0 | 114.0 | 227.9 |
| 1 | 4 | 8,192 | 4,096 | 2323.9 | 2320.5 | 2339.3 | 11.7 | 14.5 | 69 | 50045.2 | 163.7 | 81.8 | 245.5 |
| 1 | 4 | 16,384 | 4,096 | 3849.7 | 3848.9 | 3860.5 | 9.1 | 8.4 | 119 | 41183.7 | 397.8 | 99.5 | 497.3 |
| 1 | 2 | 32,768 | 4,096 | 7037.4 | 7037.4 | 7050.7 | 8.0 | 7.9 | 126 | 39625.3 | 826.9 | 103.4 | 930.3 |
| 1 | 2 | 65,536 | 4,096 | 13572.0 | 13572.0 | 13583.3 | 9.6 | 8.2 | 122 | 52858.2 | 1239.8 | 77.5 | 1317.3 |
| 1 | 2 | 131,072 | 4,096 | 27118.7 | 27118.7 | 27124.6 | 16.7 | 20.4 | 49 | 95371.9 | 1374.3 | 42.9 | 1417.2 |
| 1 | 2 | 262,144 | 4,096 | 58976.4 | 58976.4 | 58989.8 | 9.3 | 8.1 | 124 | 96889.9 | 2705.5 | 42.3 | 2747.7 |
| 1 | 2 | 524,288 | 4,096 | 119962.0 | 119962.0 | 120282.8 | 8.5 | 8.5 | 118 | 154759.8 | 3387.3 | 26.5 | 3413.7 |
| 1 | 2 | 1,044,224 | 4,096 | 252131.6 | 252131.6 | 260366.4 | 9.1 | 9.0 | 111 | 289447.9 | 3607.2 | 14.1 | 3621.3 |
| 16 | 16 | 128 | 4,096 | 1575.5 | 1404.1 | 2589.4 | 14.3 | 14.6 | 69 | 59993.9 | 24.4 | 780.3 | 804.7 |
| 16 | 16 | 1,024 | 4,096 | 2726.2 | 2725.8 | 4352.9 | 14.7 | 14.8 | 68 | 63026.1 | 158.8 | 635.2 | 794.1 |
| 16 | 16 | 4,096 | 4,096 | 8858.2 | 8659.2 | 13864.9 | 15.7 | 14.3 | 70 | 73348.5 | 617.2 | 617.2 | 1234.4 |
| 16 | 16 | 8,192 | 4,096 | 10916.3 | 10704.5 | 17565.9 | 15.5 | 14.6 | 69 | 74430.8 | 1254.3 | 627.2 | 1881.5 |
| 16 | 16 | 16,384 | 4,096 | 16357.6 | 16178.4 | 26321.2 | 16.5 | 14.4 | 69 | 84127.9 | 2647.0 | 661.8 | 3308.8 |
| 16 | 16 | 32,768 | 4,096 | 28731.3 | 28391.4 | 47000.0 | 17.1 | 12.5 | 80 | 98613.8 | 4697.3 | 587.2 | 5284.5 |
| 16 | 16 | 65,536 | 4,096 | 54236.0 | 51883.3 | 86310.5 | 21.5 | 13.3 | 75 | 142314.8 | 5153.3 | 322.1 | 5475.4 |
| 16 | 16 | 131,072 | 4,096 | 95886.9 | 93387.2 | 154154.3 | 27.2 | 13.3 | 75 | 207130.1 | 9751.7 | 304.7 | 10056.4 |
| 16 | 16 | 262,144 | 4,096 | 213363.3 | 209512.3 | 348692.1 | 46.0 | 14.3 | 70 | 401845.2 | 9649.7 | 150.8 | 9800.4 |
| 16 | 16 | 524,288 | 4,096 | 451460.3 | 447813.7 | 741434.4 | 86.9 | 15.8 | 63 | 807333.3 | 8751.7 | 68.4 | 8820.0 |
| 16 | 16 | 1,044,224 | 4,096 | 1106985.2 | 1092605.0 | 1916575.8 | 211.3 | 15.4 | 65 | 1972108.3 | 8365.7 | 32.8 | 8398.5 |

Grid columns: decode-only ITL is the mean per-token latency of the streamed decode chunks that were not stalled behind another user's prefill (per-token latency above 3x the 10th percentile of the cell counts as stalled; requests that delivered more than 6 tokens per chunk are left out). In the 524,288 and 1,044,224 token cells at concurrency B the decode-only value rests on few unstalled chunks. TTFT, TPOT and throughput columns are the benchmark tool's own fields. Grid A: OSL 128 (and 1,024 at a few lengths). Grid B: OSL 4,096.
