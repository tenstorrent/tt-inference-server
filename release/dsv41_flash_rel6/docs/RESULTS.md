# DeepSeek-V4.1-Flash on Blackhole Galaxy: results (release 0.25.0)

1,048,576 tokens of context per user. Grid cells are cold random prompts. Same method as the 0.24.0 results (RESULTS.md of image 5): AgentX 3600 s full mode with sessions equal to the batch size; evals with the same drivers; one run per cell, no repeats.

Image `dsv41-flash-local:rel6-b5fecbaade7-c82da22-f8f6c6048`, started with the `docker run` of GETTING_STARTED.md (no overlay mounts; the AgentX client is the second container of the same image). Hosts: B=8 AgentX and evals on .45 (tau3 rerun on .45), B=8 grids and the B=8 vision check on .46; B=16 AgentX, evals and the smaller Grid A / B cells on .44; B=16 vision check and the 524,288 / 1,044,224-token Grid A / B cells on a second B=16 server on .32. Raw files: RAW_DATA.md.

## Summary

| | B=8 | B=16 |
|---|---|---|
| AgentX output tok/s (3600 s) | 220.2 | 264.7 |
| GSM8K flexible-extract (gate 0.9577) | 0.9636 | 0.9598 |
| GPQA diamond, thinking on (gate 0.76) | 0.9141 | 0.9444 |
| tau3 airline (gate 0.60) | 0.680 | 0.760 |
| Cache hit in AgentX | 96.7% | 95.5% |
| Server log: Traceback / TT_FATAL / no prefill slot / d2d fallback | 0 | 0 |

## vs previous release (0.24.0, RESULTS.md of image 5)

Single runs on different hosts and boots, so differences inside the recorded noise are not real: AgentX tok/s run-to-run noise is about ±2.3% at B=8 and the boot-to-boot spread at B=16 is about 10% (BASELINES.md); the standard error of GSM8K is about 0.5 points, of GPQA about 2 points, of tau3 (50 tasks) about 6 points. Grid cells are single runs of 1 to 128 requests.

| Item | Previous release (0.24.0) | This release (0.25.0) | Change |
|---|---|---|---|
| B=8 AgentX output tok/s | 184.4 | 220.2 | +19.4% |
| B=8 AgentX TTFT p50 / p90 / p99 (s) | 2.4 / 9.5 / 36.2 | 1.8 / 6.0 / 15.6 | |
| B=8 AgentX ITL mean / p50 / p90 / p99 (ms) | 30 / 24 / 51 / 135 | 26 / 20 / 41 / 113 | |
| B=8 AgentX cache hit | 96.6% | 96.7% | |
| B=8 AgentX requests completed | 824 (3 client errors) | 875 (0 client errors) | |
| B=8 AgentX server time prefill / decode rounds | 40.4% / 49.7% | 33.0% / 55.0% | |
| B=8 AgentX prompts over 200k: TTFT p50 / max | 4 s / 65 s (n=69) | 3 s / 13 s (n=76) | |
| B=16 AgentX output tok/s | 227.5 | 264.7 | +16.3% |
| B=16 AgentX TTFT p50 / p90 / p99 (s) | 3.9 / 17.4 / 66.4 | 2.4 / 11.1 / 27.7 | |
| B=16 AgentX ITL mean / p50 / p90 / p99 (ms) | 70 / 46 / 117 / 342 | 54 / 35 / 82 / 247 | |
| B=16 AgentX cache hit | 95.4% | 95.5% | |
| B=16 AgentX requests completed | 783 (0 client errors) | 920 (1 client errors) | |
| B=16 AgentX server time prefill / decode rounds | 54.2% / 36.9% | 46.6% / 42.7% | |
| B=16 AgentX prompts over 200k: TTFT p50 / max | 6 s / 159 s (n=68) | 3 s / 160 s (n=87) | |
| B=8 GSM8K flexible-extract | 0.9629 ± 0.0052 | 0.9636 | gate 0.9577 |
| B=8 GPQA diamond thinking on | 0.9091 ± 0.0205 | 0.9141 | gate 0.76 |
| B=8 tau3 airline | 0.740 | 0.680 | gate 0.60 |
| B=16 GSM8K flexible-extract | 0.9629 ± 0.0052 | 0.9598 | gate 0.9577 |
| B=16 GPQA diamond thinking on | 0.9242 ± 0.0189 | 0.9444 | gate 0.76 |
| B=16 tau3 airline | 0.780 | 0.760 | gate 0.60 |
| B=8 Grid A c1 ISL 131,072 OSL 128: TTFT mean ms | 37879.1 | 28214.6 | -25.5% |
| B=8 Grid A c8 ISL 131,072 OSL 128: TTFT mean ms | 68917.5 | 58621.5 | -14.9% |
| B=8 Grid A c1 ISL 1,044,224 OSL 128: TTFT mean ms | 308975.8 | 229047.7 | -25.9% |
| B=8 Grid A c8 ISL 1,044,224 OSL 128: TTFT mean ms | 524124.3 | 444228.8 | -15.2% |
| B=8 Grid A c8 ISL 128 OSL 128: TTFT mean ms | 555.6 | 442.4 | -20.4% |
| B=8 Grid B c1 ISL 128 OSL 4,096: decode tok/s/user | 118 | 113 | -4.2% |
| B=8 Grid B c8 ISL 128 OSL 4,096: decode tok/s/user | 93 | 106 | +14.0% |
| B=8 Grid B c8 ISL 131,072 OSL 4,096: decode tok/s/user | 106 | 105 | -0.9% |
| B=16 Grid A c1 ISL 131,072 OSL 128: TTFT mean ms | 26967.2 | 28445.4 | +5.5% |
| B=16 Grid A c16 ISL 131,072 OSL 128: TTFT mean ms | 115984.1 | 101619.3 | -12.4% |
| B=16 Grid A c1 ISL 1,044,224 OSL 128: TTFT mean ms | 239639.3 | 251206.4 | +4.8% |
| B=16 Grid A c16 ISL 1,044,224 OSL 128: TTFT mean ms | 1112656.8 | 934520.4 | -16.0% |
| B=16 Grid A c16 ISL 128 OSL 128: TTFT mean ms | 771.4 | 529.5 | -31.4% |
| B=16 Grid B c1 ISL 128 OSL 4,096: decode tok/s/user | 123 | 123 | +0.0% |
| B=16 Grid B c16 ISL 128 OSL 4,096: decode tok/s/user | 83 | 72 | -13.3% |
| B=16 Grid B c16 ISL 131,072 OSL 4,096: decode tok/s/user | 77 | 80 | +3.9% |

Reading of the table, including regressions:
- AgentX throughput is up 19.4% at B=8 and 16.3% at B=16, with lower TTFT at every percentile and unchanged cache hit. B=8 is consistent with the recorded stack-plus-lazy-draft runs (218.9 and 219.9 tok/s, BASELINES.md); B=16 is above the recorded lazy-only run (243.1) and below the unvalidated combined bfp4-attention run (283.4) that is not part of this release.
- Cold TTFT at full batch (OSL 128 cells, Grid A) is lower: B=8 -15% at 131,072 and 1,044,224 tokens, -20% at 128 tokens; B=16 -12% at 131,072, -16% at 1,044,224, -31% at 128 tokens. Full-batch E2EL of the 1,044,224-token Grid A cell at B=16 is 1,089 s against 1,361 s.
- **Single-user TTFT at B=16 is slightly worse** for long prompts (131,072 tokens: 28.4 s vs 27.0 s, +5.5%; 1,044,224 tokens: 251 s vs 240 s, +4.8%; one request each, so close to the noise of a single run). At B=8 single-user TTFT is better (-25%).
- **B=16 Grid B (4,096 output tokens) at full batch with 262,144 to 1,044,224-token prompts is worse than 0.24.0**: at 1,044,224 tokens TPOT 295 ms vs 164 ms, TTFT p99 2,341 s vs 1,830 s, E2EL 2,357 s vs 1,886 s, output 26.9 vs 34.4 tok/s, decode-only 43 vs 71 tok/s/user; at 524,288 tokens E2EL 1,078 s vs 863 s, output 56.5 vs 71.7 tok/s, TTFT p99 1,066 s vs 800 s. The same prompts with 128 output tokens (Grid A) are faster than before, so the loss appears while earlier users are decoding 4,096 tokens and later users are still prefilling. These cells ran on a different host (.32, first boot there) from the other B=16 cells and were not repeated, so a host effect cannot be excluded; the cause is not established [E: the one-prefill-slot-per-row setting (`DSV41_PREFILL_UP=1`) schedules fewer concurrent prefills than 0.24.0's four, so the last prompts of a 16-prompt wave start later].
- Other Grid B decode-only cells move both ways (c=B: B=16 ISL 128 -13%, 1,024 -7%, 4,096 to 32,768 +20 to +37%; B=8 mostly +14 to +60% with 16,384 -9% and 524,288 -27%). These values rest on few unstalled chunks and the table of both releases was produced by slightly different bookkeeping, so only large moves should be read as real. The B=8 Grid B cell at ISL 524,288, concurrency 1 shows 62 tok/s/user (TPOT 14.1 ms with two requests) against 141 and 108 at 262,144 and 1,044,224 tokens: one slow request, reported as measured and not repeated.
- tau3 at B=8 is 0.680 against 0.740 and at B=16 0.760 against 0.780: both inside the standard error (about 0.06) and above the 0.60 gate. At B=8, 1 of the 50 trials ended with a pip download timeout inside the task container (infrastructure, scored 0); the server-side run before it was discarded, see below.
- B=16 GSM8K 0.9598 ± 0.0054 is above the 0.9577 gate and inside the noise of the previous 0.9629. The recorded history of the B=16 stack has seen lower single runs (0.9409 for an earlier combination that is not in this release, see RELEASE_NOTES.md known issues): treat B=16 GSM8K as passing the gate by 0.2 points, not with a margin.
- Boot to ready (GETTING_STARTED.md command, warm cache): B=8 1793 s (.45), 1747 s (.45, second boot), 2037 s and 2191 s (.46); B=16 2162 s (.44), 3672 s on .32 (first boot there, partly empty cache). Previous: about 27 min at B=8 and 36 to 42 min at B=16.

### Runs that were discarded and why (nothing hidden)
- B=8 tau3, first valid attempt: the evals were started concurrently with GPQA (concurrency 16) on the 8-user server, the Harbor environment of the tau3 client then failed twice (client worktree missing; a newer Harbor branch tip with broken compose mounts, pinned back to the commit of the earlier tau3 runs, 1da0bfd8), and in the third attempt my own driver TERM-stopped the server while the last trials ran: 10 of 50 trials errored (2 agent timeouts, 7 network errors from the stop, 1 agent exit), mean 0.56. That attempt is kept as `runs/b8_boot1/ev/tau3_result_INVALID_attempt3.json` and not used. The reported B=8 tau3 (0.680) is a separate run of the tau3 evals alone on a fresh B=8 boot (`runs/b8_boot4`). B=16 tau3 ran concurrently with GPQA as in the previous release's driver and had 0 errors.
- B=8 GSM8K: first attempt failed immediately (lm_eval task directory of a removed worktree); rerun with the byte-identical task file from the release branch.
- First B=8 Grid attempt failed at spec creation (client environment variable missing) before sending a request; no data. Rerun after a CPU test of the client.
- A B=16 boot on .33 was aborted after 52 min because another process held the device lock; no data.

## Vision / prefix-cache fix verification

The release catalog sets `DSV41_APC_LITERAL=1`, `DSV41_APC_IMG_KEYS=1` and the plugin flag `TT_MM_PREFIX_KEYS=1` in the `b8-1m` and `b16-1m` entries (entry env and device env), and the server log of every boot shows the three `setting env var` lines. Checks on the release image, run from a client on the server host with the tt-metal python environment (it has PIL):

| check | B=8 (.46) | B=16 (.32) | file |
|---|---|---|---|
| `serving_apc_img_keys.py` (13 checks) | 13/13 | 13/13 | `runs/b8_boot2/vis/suite.out`, `runs/b16_boot3/vis/suite.out` |
| same image repeated: correct answers, warm hit | 3201 x3, cached 0 / 3584 / 3584 tokens, 1 hit line per warm repeat | same | suite.out (`repeat_correct`, `repeat_warm_hit`) |
| different image, same text: right answer, no shared hit past the image | 1926, cached 512 tokens (the text block before the image) | same | `other_image_*` |
| text prompt with the literal `<｜deepseek_image｜>` (no image): same output cold and warm, cache hit | outputs equal, cached 2,560 tokens, 1 hit line | same | `literal_text_same_output`, `literal_text_hits` |
| literal in the text and a real image | 6305 twice | same | `literal_plus_image` |
| follow-up turn of an image conversation, prompt that extends an image prompt, cut at the image edge | 3202, cached 3,584; edge cached 3,072 of 3,351 | same | `followup_turn`, `edge_same_prompt_hits` |
| `cache_salt` isolation | cached 0, correct | same | `salt_isolated` |
| server log clean (no Traceback, "not contained", "lost its reservation") | yes | yes | `server_log_clean`, `server_live_errors.txt` = 0 |
| `serving_apc_image_repeat.py` | 33 of 33 cases pass | 33 of 33 | `repeat.out` |
| `serving_mixed_image_batch.py` (image + text users in one batch) | 150 ok requests, 30 iterations, 0 bad | same | `mixed.out` |
| 200,000-token real prompt, cold then prefix hit, 128 greedy tokens | cold 44 s, hit 2 s, tokens identical up to index 51, then different | cold 49 s, hit 2 s, identical | `long200k.log` |
| needle in a haystack, 131,072 tokens, cold / repeat | found, 27.9 s / 2.0 s | found, 31.1 s / 3.3 s | `needle_131072.log` |
| needle in a haystack, 1,048,000 tokens, cold / repeat | found, 228.5 s / 1.4 s | found, 253.8 / 1.5 s | `needle_1048000.log` |

Needle test: raw token ids, greedy, a 7-digit passcode at 50% depth, question at the end, tiled real-text filler (a weak distractor test; single needle). The repeat answer equals the cold answer in all four runs. No AgentX request in the vision checks used images (AgentX traces are text); the AgentX runs show the three flags do not reduce the cache hit (96.7% and 95.5%).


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
| tau3 airline (50 tasks) | 0.680 | mean reward (a task scores 1 or 0) | at least 0.60 | 50 trials completed, 1 errored |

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

# B=16

## AgentX

InferenceX agentic trace replay, 3600 s, closed loop, 16 sessions.

| Metric | Value |
|---|---|
| Requests completed | 920 (1 client errors) |
| Output throughput | 264.7 tok/s |
| TTFT p50 / p90 / p99 | 2.4 / 11.1 / 27.7 s |
| ITL mean / p50 / p90 / p99 | 54 / 35 / 82 / 247 ms |
| TPOT p50 / p90 | 35 / 82 ms |
| Cache hit (by prompt tokens) | 95.5% |
| Prompts over 200k tokens: TTFT p50 / max | 3 s / 160 s (n=87) |
| Effective concurrency | 11.6 |
| Server time in prefill / in decode rounds | 46.6% / 42.7% |
| Cross-row prefix copies | 246 copies, 67 s in total |
| Admissions reordered by row matching | 29 |
| Server log: Traceback / TT_FATAL / no prefill slot / d2d fallback | 0 lines |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (chain of thought, 1,319 problems) | 0.9598 ± 0.0054 | flexible-extract exact match | at least 0.9577 | strict-match 0.6376 |
| GPQA diamond, thinking on (198 questions) | 0.9444 ± 0.0163 | flexible-extract exact match | at least 0.76 | seed 42, temperature 1.0, top-p 0.95 |
| tau3 airline (50 tasks) | 0.760 | mean reward (a task scores 1 or 0) | at least 0.60 | 50 trials completed, 0 errored |

## Grid A (concurrency 1 and 16)

| Conc | Reqs | ISL | OSL | TTFT mean (ms) | TTFT p50 (ms) | TTFT p99 (ms) | TPOT (ms) | Decode-only ITL (ms) | Decode tok/s/user | E2EL (ms) | Input tok/s | Output tok/s | Total tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 128 | 128 | 254.9 | 253.8 | 261.7 | 12.8 | 12.2 | 82 | 1879.8 | 68.1 | 68.1 | 136.1 |
| 1 | 4 | 128 | 1,024 | 253.0 | 252.7 | 254.4 | 10.8 | 11.0 | 91 | 11262.3 | 11.4 | 90.9 | 102.3 |
| 1 | 4 | 1,024 | 128 | 673.7 | 678.9 | 681.1 | 14.3 | 13.7 | 73 | 2492.8 | 410.7 | 51.3 | 462.0 |
| 1 | 4 | 2,048 | 128 | 1084.7 | 1082.6 | 1100.7 | 13.8 | 13.1 | 76 | 2838.8 | 721.3 | 45.1 | 766.4 |
| 1 | 4 | 4,096 | 128 | 1587.3 | 1592.7 | 1594.7 | 13.5 | 13.0 | 77 | 3298.2 | 1241.6 | 38.8 | 1280.4 |
| 1 | 2 | 8,192 | 128 | 2419.8 | 2419.8 | 2437.6 | 14.2 | 13.7 | 73 | 4218.8 | 1941.4 | 30.3 | 1971.8 |
| 1 | 2 | 8,192 | 1,024 | 2422.5 | 2422.5 | 2440.4 | 10.4 | 10.3 | 97 | 13021.8 | 629.1 | 78.6 | 707.7 |
| 1 | 2 | 10,000 | 1,024 | 2739.0 | 2739.0 | 2739.0 | 11.5 | 11.8 | 85 | 14456.0 | 691.7 | 70.8 | 762.5 |
| 1 | 2 | 16,384 | 128 | 4087.2 | 4087.2 | 4119.5 | 12.5 | 11.9 | 84 | 5668.9 | 2889.6 | 22.6 | 2912.2 |
| 1 | 1 | 32,768 | 128 | 7441.0 | 7441.0 | 7441.0 | 13.3 | 12.6 | 79 | 9126.6 | 3589.8 | 14.0 | 3603.8 |
| 1 | 1 | 65,536 | 128 | 14343.7 | 14343.7 | 14343.7 | 14.4 | 14.4 | 69 | 16174.0 | 4051.4 | 7.9 | 4059.3 |
| 1 | 1 | 131,072 | 128 | 28445.4 | 28445.4 | 28445.4 | 12.8 | 12.8 | 78 | 30075.9 | 4357.6 | 4.3 | 4361.9 |
| 1 | 1 | 262,144 | 128 | 56824.6 | 56824.6 | 56824.6 | 13.9 | 13.9 | 72 | 58590.1 | 4473.8 | 2.2 | 4476.0 |
| 1 | 1 | 524,288 | 128 | 123437.2 | 123437.2 | 123437.2 | 13.5 | 12.7 | 79 | 125153.3 | 4188.0 | 1.0 | 4189.0 |
| 1 | 1 | 1,044,224 | 128 | 251206.4 | 251206.4 | 251206.4 | 16.3 | 14.4 | 69 | 253281.0 | 4122.5 | 0.5 | 4123.0 |
| 16 | 128 | 128 | 128 | 529.5 | 340.0 | 2779.5 | 51.7 | 20.3 | 49 | 7093.8 | 282.7 | 282.7 | 565.5 |
| 16 | 64 | 128 | 1,024 | 645.3 | 288.8 | 2793.1 | 20.6 | 16.8 | 60 | 21755.1 | 85.2 | 681.5 | 766.6 |
| 16 | 64 | 1,024 | 128 | 1449.8 | 1142.5 | 4499.5 | 72.7 | 21.3 | 47 | 10688.8 | 1505.0 | 188.1 | 1693.2 |
| 16 | 64 | 2,048 | 128 | 2102.7 | 1412.9 | 6333.0 | 109.0 | 21.1 | 47 | 15939.5 | 2036.1 | 127.3 | 2163.3 |
| 16 | 64 | 4,096 | 128 | 4257.7 | 3135.9 | 14377.4 | 135.5 | 21.7 | 46 | 21467.9 | 2998.3 | 93.7 | 3092.0 |
| 16 | 32 | 8,192 | 128 | 8553.4 | 7253.9 | 18643.4 | 151.3 | 21.8 | 46 | 27767.3 | 4670.4 | 73.0 | 4743.4 |
| 16 | 32 | 8,192 | 1,024 | 7091.7 | 3895.1 | 18606.9 | 39.1 | 17.9 | 56 | 47112.7 | 2418.4 | 302.3 | 2720.7 |
| 16 | 32 | 10,000 | 1,024 | 6128.8 | 3845.1 | 14825.2 | 40.7 | 17.8 | 56 | 47764.6 | 3004.8 | 307.7 | 3312.5 |
| 16 | 32 | 16,384 | 128 | 13146.4 | 11095.3 | 27449.8 | 169.1 | 21.6 | 46 | 34618.6 | 7508.4 | 58.7 | 7567.0 |
| 16 | 16 | 32,768 | 128 | 31123.7 | 30799.2 | 50824.5 | 175.0 | 22.4 | 45 | 53343.3 | 9665.4 | 37.8 | 9703.1 |
| 16 | 16 | 65,536 | 128 | 56457.0 | 53922.9 | 90019.5 | 282.7 | 24.2 | 41 | 92360.0 | 11132.9 | 21.7 | 11154.6 |
| 16 | 16 | 131,072 | 128 | 101619.3 | 98848.0 | 163582.7 | 497.2 | 22.1 | 45 | 164757.8 | 12579.4 | 12.3 | 12591.6 |
| 16 | 16 | 262,144 | 128 | 196826.8 | 194116.5 | 319125.6 | 699.8 | 16.3 | 61 | 285705.0 | 13050.8 | 6.4 | 13057.2 |
| 16 | 16 | 524,288 | 128 | 457704.4 | 454168.9 | 756527.6 | 998.8 | 19.0 | 53 | 584550.8 | 11048.9 | 2.7 | 11051.6 |
| 16 | 16 | 1,044,224 | 128 | 934520.4 | 930720.5 | 1537038.6 | 1218.2 | 21.2 | 47 | 1089229.2 | 10841.8 | 1.3 | 10843.1 |

## Grid B (concurrency 1 and 16)

| Conc | Reqs | ISL | OSL | TTFT mean (ms) | TTFT p50 (ms) | TTFT p99 (ms) | TPOT (ms) | Decode-only ITL (ms) | Decode tok/s/user | E2EL (ms) | Input tok/s | Output tok/s | Total tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 128 | 4,096 | 263.6 | 259.3 | 282.9 | 8.1 | 8.1 | 123 | 33344.9 | 3.8 | 122.8 | 126.7 |
| 1 | 4 | 1,024 | 4,096 | 663.2 | 657.0 | 682.3 | 8.3 | 8.0 | 125 | 34552.5 | 29.6 | 118.5 | 148.2 |
| 1 | 4 | 4,096 | 4,096 | 1589.0 | 1582.6 | 1615.6 | 8.5 | 8.5 | 118 | 36451.9 | 112.4 | 112.4 | 224.7 |
| 1 | 4 | 8,192 | 4,096 | 2432.9 | 2431.1 | 2465.0 | 8.7 | 8.7 | 115 | 38078.7 | 215.1 | 107.6 | 322.7 |
| 1 | 4 | 16,384 | 4,096 | 4104.8 | 4104.2 | 4114.6 | 8.3 | 8.2 | 121 | 37967.8 | 431.5 | 107.9 | 539.4 |
| 1 | 2 | 32,768 | 4,096 | 7460.9 | 7460.9 | 7471.6 | 9.0 | 8.9 | 112 | 44222.7 | 741.0 | 92.6 | 833.6 |
| 1 | 2 | 65,536 | 4,096 | 14331.2 | 14331.2 | 14332.3 | 8.5 | 8.4 | 119 | 49105.1 | 1334.6 | 83.4 | 1418.0 |
| 1 | 2 | 131,072 | 4,096 | 28408.9 | 28408.9 | 28434.5 | 8.6 | 8.6 | 117 | 63613.6 | 2060.3 | 64.4 | 2124.7 |
| 1 | 2 | 262,144 | 4,096 | 56745.9 | 56745.9 | 56780.9 | 9.4 | 7.8 | 128 | 95179.2 | 2754.1 | 43.0 | 2797.1 |
| 1 | 2 | 524,288 | 4,096 | 124715.1 | 124715.1 | 124821.0 | 9.2 | 9.1 | 109 | 162278.4 | 3230.4 | 25.2 | 3255.6 |
| 1 | 2 | 1,044,224 | 4,096 | 250698.5 | 250698.5 | 250788.6 | 9.9 | 9.7 | 103 | 291198.9 | 3585.8 | 14.1 | 3599.9 |
| 16 | 16 | 128 | 4,096 | 1554.1 | 1344.3 | 2653.6 | 13.8 | 13.9 | 72 | 58233.8 | 25.0 | 798.4 | 823.4 |
| 16 | 16 | 1,024 | 4,096 | 2674.9 | 2676.9 | 4239.5 | 14.7 | 14.6 | 69 | 62995.9 | 151.2 | 604.8 | 756.0 |
| 16 | 16 | 4,096 | 4,096 | 9173.7 | 8967.8 | 14379.9 | 14.7 | 13.7 | 73 | 69247.7 | 736.7 | 736.7 | 1473.4 |
| 16 | 16 | 8,192 | 4,096 | 11442.5 | 11251.1 | 18455.9 | 17.3 | 16.6 | 60 | 82457.6 | 856.8 | 428.4 | 1285.1 |
| 16 | 16 | 16,384 | 4,096 | 16956.7 | 16772.5 | 27362.0 | 15.3 | 12.7 | 78 | 79520.9 | 2961.7 | 740.4 | 3702.1 |
| 16 | 16 | 32,768 | 4,096 | 30294.6 | 29982.3 | 49363.0 | 17.6 | 12.9 | 78 | 102526.4 | 4468.0 | 558.5 | 5026.6 |
| 16 | 16 | 65,536 | 4,096 | 54737.7 | 52331.3 | 86910.1 | 20.8 | 13.2 | 76 | 140103.0 | 6853.6 | 428.3 | 7281.9 |
| 16 | 16 | 131,072 | 4,096 | 103582.1 | 100925.0 | 167108.5 | 27.6 | 12.5 | 80 | 216588.9 | 9371.0 | 292.8 | 9663.8 |
| 16 | 16 | 262,144 | 4,096 | 198697.3 | 194928.5 | 325494.6 | 45.5 | 15.5 | 64 | 384955.3 | 9388.0 | 146.7 | 9534.7 |
| 16 | 16 | 524,288 | 4,096 | 510766.8 | 483861.9 | 1066245.6 | 138.5 | 19.2 | 52 | 1077810.2 | 7230.7 | 56.5 | 7287.2 |
| 16 | 16 | 1,044,224 | 4,096 | 1147705.2 | 1113107.0 | 2341212.7 | 295.3 | 23.0 | 43 | 2357056.6 | 6846.4 | 26.9 | 6873.3 |

Grid columns: decode-only ITL is the mean per-token latency of the streamed decode chunks that were not stalled behind another user's prefill (per-token latency above 3x the 10th percentile of the cell counts as stalled; requests that delivered more than 6 tokens per chunk are left out); on the image-5 raw data this method reproduces the published decode-only column within 4% (checked on 6 cells). In the 524,288 and 1,044,224 token cells at concurrency B the decode-only value rests on few unstalled chunks. TTFT, TPOT and throughput columns are the benchmark tool's own fields. Grid A: OSL 128 (and 1,024 at a few lengths). Grid B: OSL 4,096.
