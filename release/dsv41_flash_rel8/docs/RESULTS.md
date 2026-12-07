# DeepSeek-V4.1-Flash on Blackhole Galaxy: results (release 0.27.2, rel8)

A request can hold up to 1,044,480 tokens (prompt plus output). Every number here was measured on one Blackhole Galaxy (our test host). Each step had its own fresh boot after an audited board reset. One run per cell, no repeats. AgentX ran 3,600 s in full mode with sessions equal to the batch size.

Tags: [M] measured, [C] computed from measured values, [E] estimate, [code] read from code or the catalog. Unless a table says otherwise, its values are [M].

**Shipped configuration:** image `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.27.2-5eadda7-103727c` (digest `sha256:8c68137ab1f623ff76778f51b9f0c7ea9cef43381745d4db26dadbfafd7dcbe9`; built locally as `dsv41-flash-local:rel8-5eadda70cbe-103727c-3cb9cc30a`). Entries `deepseek-v41-flash-b4-1m-pone-pb`, `deepseek-v41-flash-b8-1m-pone-pb` and `deepseek-v41-flash-b16-1m-pone-pb`, run with the catalog's default settings. B=16 runs with `trace_region_size` 1.0e9 (see Known issues in RELEASE_NOTES.md) and no kernel overlay.

## Provenance (read this first)
- **Which image measured what.**
  - AgentX, the regression checks and the vision gates at B=4, B=8 and B=16: the 0.27.1 image (`ghcr.io/.../vllm-tt-metal-src-dsv4.1-flash:0.27.1-1aa3814-70dac9c`, digest `sha256:094e81a7a2f6b96a952e3022380b6faa8c506a98bfd09f1517f4024cd3d48f60`), runs `r7f4`, `r7f8`, `r7f16`, 2026-12-07 09:41Z to 15:07Z, with the catalog's default settings only.
  - Evals (GSM8K, GPQA diamond, tau3) at B=8 and B=16: the final re-run of the 0.27.0 image (`ghcr.io/.../vllm-tt-metal-src-dsv4.1-flash:0.27.0-1aa3814-70dac9c`, digest `sha256:1ab6098ade0f7f269855621194695e1be2770fc74f80ae84d2dfe0a85342f321`), runs `r2t8` and `r2t16`, 2026-12-05 20:45Z to 2026-12-06 01:43Z.
  - CPU tests: the 0.27.2 image itself.
- **Why the 0.27.1 numbers stand for 0.27.2.** 0.27.2 is 0.27.1 with the CPU tests brought up to date. The sha256 manifests of the two build contexts list every baked file; 11 of the 37,719 files differ: 6 test files of the decode model, 1 test file of the plugin, the catalog (two copies), the catalog generator and the build script's record of the tree commit (`tt-metal/.rel8_tree_commit`, read by no served code) [M, `runs/img0272/manifest_diff.txt`]. The two catalogs are equal once 0.27.1 is replaced by 0.27.2 (`release_version` and the description text) [M]. The served code and every runtime setting are the same.
- **Why the 0.27.0 eval numbers stand for 0.27.2.** 0.27.0 has the same tt-metal tree (`1aa381475fa`, which 0.27.2 extends only by the test files) and the same plugin code (`70dac9c`; `103727c` changes only a test). In the catalog, every value of the B=8 and B=16 entries is equal between 0.27.0 and 0.27.1 (632 and 656 values) except the `metadata` text and the B=8 `default_impl` flag, which only picks the entry when `--impl` is not given [code].
- **Images.** 0.27.0: its sha256 manifest of every baked file checked out (`MANIFEST_OK 37696 files`), and the import smoke passed. 0.27.1: `MANIFEST_OK 37719 files` and `IMPORT_SMOKE_OK` before each final run (`r7f*/image_verify_43.txt`). 0.27.2: `MANIFEST_OK 37719 files` and `IMPORT_SMOKE_OK` (`runs/img0272/verify.out`). At every final boot, the env applied in the container matched the baked catalog: B=4 288 catalog keys, B=8 282, B=16 294, 0 mismatches (`proof_env_check.txt`).
- **Launch.** Every boot used the GETTING_STARTED.md command. The final boots (`r7f*`) added only a warm kernel cache. The eval boots (`r2t8`, `r2t16`) added the verification-only settings below. None of them is in the catalog. Customers do not set them.

| verification-only addition | purpose | effect on the numbers |
|---|---|---|
| `DSV41_PONE_IDLE_CHECK=1` (eval boots) | checks the prefix-cache store whenever the last live user is released | The check runs on the engine thread, so the next request waits; the cost per event is not logged. It was off in every AgentX run reported here. The eval boots logged 7 (B=8) and 6 (B=16) checks with `ok=False` [M]. Every `ok=False` reads `requests 1 reservations [n] left`. None is an index-invariant or held-block failure: the invariant check runs first and passed. One request held a prefix-cache reservation at that moment, which fits a next request whose hit was already planned but which was not yet a model user [E: not traced] |
| `TT_METAL_TRACE_ALLOC_TRACKING=1`, `DSV41_TRACE_ALLOC_LOG=1`, `DSV41_TRACE_ID_LOG=1`, `DSV41_TRACE_ALLOC_NOGC=1`, `DSV41_TRACE_ALLOC_OFF_FILE=/tmp/pone_trace_alloc_off`, `DSV41_TRACE_ALLOC_EXEMPT=store` (eval boots) | trace-allocation tracker. It runs during sanity (the "trackgate"); its per-replay checks are switched off before the measured work | per-replay checks off during measurement; the tracker itself stays loaded (not separately measured) |
| `P_VIS_REPLICA_CHECK=1` (eval boots) | vision gate V1: replica check of P's image path | not measured |
| `-v <state>/jit:/cache/kernels` (all boots) | a separate, already-warm kernel cache where the catalog's `TT_METAL_CACHE=/cache/kernels` points. The eval launches also passed `-e TT_METAL_CACHE=<state>/jit`, which the catalog value overrides at start-up (server log) | boot time only (a first boot on an empty kernel cache compiles kernels) |
| `BRINGUP_SPEC=<image path>` (eval boots) | same value as the catalog, which overrides it at start-up | none |

- **AgentX client.** `run_agentx.sh 4`, `8` and `16` from the 0.27.1 image itself (client image id = the release image's id, `r7f*/client_check.txt`) [M]. The AgentX dataset revision of these runs was not recorded. The over-200k counts come from the profiled client records (input length over 200,000 tokens).
- **AgentX metrics are aiperf's own** (`ax_art/profile_export_aiperf.json`). Output tok/s is aiperf's `output_token_throughput`. Per-user output tok/s is its `output_token_throughput_per_user`: the average over requests of each request's own rate (output tokens after the first ÷ time after the first token), with the median beside it. The median always equals 1000 ÷ the ITL median, but the average does not, so per-user figures here are never derived from ITL. The run verdicts (`verdict.txt`) gated on the harness's own output rate, 153.3 (B=4), 276.8 (B=8) and 418.3 (B=16) tok/s, which divides by the harness's own window.
- **Evals.** GSM8K (1,319 problems; sampled: 8-shot chain of thought, temperature 1.0, top-p 0.95, seed 42, up to 2,048 generated tokens, 8 concurrent) and GPQA diamond with thinking on (198 questions; seed 42, temperature 1.0, top-p 0.95, up to 64,500 generated tokens, 16 concurrent) ran with lm_eval. tau3 airline (50 tasks) ran last and alone.

| step | run dir | image | entry | boot to ready | what ran |
|---|---|---|---|---|---|
| tests B=8 | `r2t8` | 0.27.0 | b8 | 1,379 s | in-image CPU tests, sanity, vision V1-V5, trackgate, regressions, GSM8K, GPQA, tau3, over-length prompt last |
| tests B=16 | `r2t16` | 0.27.0 | b16 | 1,656 s | same, without the CPU tests (one per image) |
| final B=4 | `r7f4` | 0.27.1 | b4 | 1,535 s | sanity, vision V2-V5 and the log gates, AgentX 3,600 s with 4 sessions, regressions, over-length prompt last |
| final B=8 | `r7f8` | 0.27.1 | b8 | 1,749 s | same with 8 sessions |
| final B=16 | `r7f16` | 0.27.1 | b16 | 1,965 s | same with 16 sessions |

Every server stopped cleanly with exit 0 (`stop.txt`).

## Summary

### AgentX (aiperf, 3,600 s, 0.27.1 image, catalog defaults)
| | B=4 | B=8 | B=16 | gate |
|---|---|---|---|---|
| Output tok/s | 152.0 | 276.1 | 416.7 | |
| Per-user output tok/s (average / median) | 145.3 / 100.7 (a) | 79.8 / 71.4 (a) | 48.9 / 46.2 (a) | |
| Cache hit (prompt tokens) | 97.23 % | 96.68 % | 96.39 % | above 95 % |
| Requests (client errors), verdict | 449 (0), PASS | 972 (0), PASS | 1,444 (0), PASS | 0 errors |

(a) aiperf's average includes records it timed only up to an early chunk of the response: its request latency ends well before the HTTP response does. One B=4 record is a 5,359-token reply that aiperf rates at 15,612 tok/s; the full response took 60.6 s, 88.4 tok/s. B=8 and B=16 each have 5 records above 300 tok/s, whose full responses ran at 38 to 88 tok/s. B=4 also has a 2-token reply at 4,747 tok/s. Without the records above 300 tok/s, the averages are 100.3 (B=4), 70.7 (B=8) and 46.4 (B=16) [C from `ax_art/profile_export.jsonl`]. These records barely move the medians.

### Tests
| | B=4 | B=8 | B=16 | gate |
|---|---|---|---|---|
| GSM8K flexible-extract (0.27.0) | not run | **0.9568: FAIL by 2 problems** | 0.9583 | at least 0.9577 |
| GPQA diamond, thinking on (0.27.0) | not run | 0.9040 | 0.8939 | at least 0.76 |
| tau3 airline (0.27.0) | not run | 0.76 | 0.78 | at least 0.60 |
| Vision gates V2-V5, image prefix-cache checks (13) | pass, 13/13 | pass, 13/13 | pass, 13/13 | all pass |
| Needles 131,072 and 1,044,224 tokens, cold and repeat | found 4/4 | found 4/4 | found 4/4 | all found |
| Over-length prompt (1,046,000 tokens) | HTTP 400, server healthy | HTTP 400, server healthy | HTTP 400, server healthy | 4xx and server alive |
| Server error lines (Traceback / TT_FATAL; final and eval boots) | 0 | 0 | 0 | 0 |

## Notes
- **B=8 GSM8K is below its gate.** It scored 0.9568 ± 0.0056 (1,262 of 1,319; strict-match 0.6361). The 0.9577 gate needs 1,264, so the run is 2 problems short. GSM8K is sampled (8-shot chain of thought, temperature 1.0, top-p 0.95, seed 42), and the binomial standard error is 0.0056, about 7 problems [C]. B=16 scored 0.9583 ± 0.0055, which is 1,264 of 1,319, exactly the minimum that meets the gate (strict-match 0.6596).
- **No client errors.** The three final AgentX runs had 0 client errors, warm-up requests included.
- **The slowest first tokens.** The slowest first token of the B=4 run took 27.2 s, on a 73,647-token prompt with 73,216 tokens cached; its prompts over 200,000 tokens reached their first token in 1.64 s at the median and 16.9 s at the slowest. The slowest first token took 15.5 s at B=8 and 10.6 s at B=16 [C]. Not investigated.
- **Ethernet links on our test host.** Each final run started after an audited reset with every Ethernet channel live (32/32) [M]. Earlier resets sometimes left one channel down on one or two chips: `r2t16` booted with channel 10 down on chips 0 and 1 and passed every check; whether a down channel costs performance was not measured. One B=8 boot (`r3ax8`, channel 1 down on chip 9) failed at start-up with `ValueError: sparse_all_gather_2d: (0, 0) -> (3, 0) is not a direct link`; a retry after a reset with every link live passed.

## Regression checks (images, prefix cache, long context)
Checks run on the 0.27.1 image from a client on the server host, after AgentX in the same boot. Needle test: raw token ids, greedy, a 7-digit passcode at 50 % depth, tiled real-text filler, 24 output tokens. The 200,000-token prompt is built from real text.

| check | B=4 (`r7f4`) | B=8 (`r7f8`) | B=16 (`r7f16`) |
|---|---|---|---|
| `serving_apc_img_keys.py` (13 checks) | 13/13 | 13/13 | 13/13 |
| same image repeated: cached tokens cold / warm / warm | 0 / 3,584 / 3,584 | 0 / 3,584 / 3,584 | 0 / 3,584 / 3,584 |
| different image, same text: cached tokens (must not reach past the image) | 0 | 0 | 0 |
| literal `<｜deepseek_image｜>` text prompt: same output cold / warm, cached | yes, 2,560 | yes, 2,560 | yes, 2,560 |
| prompt cut at the image edge: cached | 3,072 of 3,351 | 3,072 of 3,351 | 3,072 of 3,351 |
| `cache_salt` isolation: cached | 0 | 0 | 0 |
| needle 131,072 tokens, cold / repeat | found, 2.8 s / 0.5 s | found, 2.9 s / 0.8 s | found, 2.5 s / 0.5 s |
| needle 1,044,224 tokens, cold / repeat | found, 21.7 s / 1.3 s | found, 21.8 s / 1.4 s | found, 21.9 s / 2.2 s |
| 200,000-token prompt, cold then prefix hit, 128 greedy tokens | cold 5 s, hit 1 s; first different token at index 10 | cold 5 s, hit 2 s; first different token at index 18 | cold 5 s, hit 2 s; first different token at index 10 |
| over-length prompt 1,046,000 tokens + 8 output tokens | HTTP 400 in 0.1 s, then `/health` 200, short request 200, container running, 0 restarts | same | same |
| server error lines during the checks | 0 | 0 | 0 |

Every repeat found the same passcode as its cold run. In 5 of the 6 needle runs the repeat's text equals the cold run's; at B=4, 131,072 tokens, the cold run went on after the passcode for the rest of its 24 tokens and the repeat stopped after it (see Known issues in RELEASE_NOTES.md on greedy output after a prefix hit). The HTTP 400 body says: "This model's maximum context length is 1044480 tokens. However, you requested 8 output tokens and your prompt contains 1046000 input tokens ...".

## Vision gates
| gate | check | final runs B=4 / B=8 / B=16 | eval boots B=8 / B=16 |
|---|---|---|---|
| V1 | P's image path replica checks: ok / mismatches | not measured (needs `P_VIS_REPLICA_CHECK`) | 162 / 0, 162 / 0 |
| V2 | `serving_apc_image_repeat.py`: rows ok | 33 of 33 each | 33 of 33 each |
| V3 | `serving_mixed_image_batch.py`, 30 iterations | 150 ok, 0 bad, each | 150 ok, 0 bad, each |
| V4 | image users seeded from the prefill taps; replays that cross image tokens | 230 / 221 / 218; 0 | 221 / 218; 0 |
| V5 | synthetic image accuracy: number exact, both colours | 48/48, 48/48 each | 48/48, 48/48 each |
| P | image-prefix hits handed back | not measured (needs `P_VIS_REPLICA_CHECK`) | 0 |
| E | Traceback / TT_THROW / TT_FATAL in the vision window | 0 | 0 |

## CPU tests in the image (no device)
Run on the 0.27.2 image (`cpu_image_img0272.txt`), one pytest process per file, with no list of known failures (the gate fails on any failure):
- Decode-model suite (26 files): 321 passed, 1 skipped, 0 failed.
- P-only prefill suites (36 files, ttnn stub): 1,419 passed, 20 skipped, 0 failed. Two files run with the image's real ttnn instead (`test_route_1d_cpu.py` 48 passed, `test_pone_warm_serving_cpu.py` 1 passed).
- vllm-tt-plugin suite: 2,372 passed, 1 skipped, 0 failed.

# B=4

## AgentX
InferenceX agentic trace replay, 3,600 s, closed loop, 4 sessions (`r7f4`, 0.27.1 image, catalog defaults).

| Metric | Value |
|---|---|
| Requests completed | 449 (0 client errors; 44 warm-up records dropped, 0 errors among them) |
| Output throughput | 152.0 tok/s |
| Output per user, average / p50 / p90 / p99 | 145.3 / 100.7 / 127.1 / 183.1 tok/s (average: see (a) under Summary) |
| TTFT p50 / p90 / p99 | 0.73 / 1.92 / 8.43 s |
| ITL mean / p50 / p90 / p99 | 10.6 / 9.9 / 14.2 / 21.1 ms |
| Cache hit (by prompt tokens) | 97.23 % |
| Prompts over 200k tokens: TTFT p50 / max | 1.64 / 16.89 s (n=119) [C] |
| Largest prompt in the hour | 580,272 tokens [C] |
| Effective concurrency | 1.60 |
| Prefix-cache lookups / hits / lost (server APC counters, AgentX window) | 477 / 444 / 0 |
| Cross-row prefix copies | 0 (32 cross-row plans) |
| P prefill chunks in the log window (padding) | 951 (25.0 %) |
| Decode round p50 (server log) | 28.1 ms |
| Where the 3,803 s server window went | decode rounds 68.6 %, P chunks 3.4 %, rest (host gaps, idle) 28.1 % [E: assumes 135 ms per P chunk] |
| Longest gap in model progress with requests pending | 18.8 s |
| Server log error lines | 0 |

---

# B=8

## AgentX
InferenceX agentic trace replay, 3,600 s, closed loop, 8 sessions (`r7f8`, 0.27.1 image, catalog defaults).

| Metric | Value |
|---|---|
| Requests completed | 972 (0 client errors; 87 warm-up records dropped, 0 errors among them) |
| Output throughput | 276.1 tok/s |
| Output per user, average / p50 / p90 / p99 | 79.8 / 71.4 / 93.6 / 131.3 tok/s (average: see (a) under Summary) |
| TTFT p50 / p90 / p99 | 0.72 / 1.83 / 4.69 s |
| ITL mean / p50 / p90 / p99 | 15.4 / 14.0 / 21.7 / 32.8 ms |
| Cache hit (by prompt tokens) | 96.68 % |
| Prompts over 200k tokens: TTFT p50 / max | 1.36 / 4.71 s (n=114) [C] |
| Largest prompt in the hour | 552,131 tokens [C] |
| Effective concurrency | 4.02 |
| Prefix-cache lookups / hits / lost (server APC counters, AgentX window) | 1,025 / 896 / 0 |
| Cross-row prefix copies | 0 (P plans hits from another row's pages without a device copy: 122 cross-row plans) |
| P prefill chunks in the log window (padding) | 1,909 (26.7 % of rows computed were padding) |
| Decode round p50 (server log) | 35.5 ms |
| Where the 3,869 s server window went | decode rounds 72.7 %, P chunks 6.7 %, rest (host gaps, idle) 20.6 % [E: assumes 135 ms per P chunk] |
| Longest gap in model progress with requests pending | 11.2 s |
| Server log error lines | 0 |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (chain of thought, 1,319 problems) | **0.9568 ± 0.0056** | flexible-extract exact match | at least 0.9577: **not met (2 problems short)** | strict-match 0.6361; 0.27.0 image (`r2t8`) |
| GPQA diamond, thinking on (198 questions) | 0.9040 ± 0.0210 | flexible-extract exact match | at least 0.76 | seed 42, temperature 1.0, top-p 0.95 |
| tau3 airline (50 tasks) | 0.76 | mean reward (a task scores 1 or 0) | at least 0.60 | 50 trials completed, 0 errored |

---

# B=16

## AgentX
InferenceX agentic trace replay, 3,600 s, closed loop, 16 sessions (`r7f16`, 0.27.1 image, catalog defaults).

| Metric | Value |
|---|---|
| Requests completed | 1,444 (0 client errors; 177 warm-up records dropped, 0 errors among them) |
| Output throughput | 416.7 tok/s |
| Output per user, average / p50 / p90 / p99 | 48.9 / 46.2 / 60.2 / 93.7 tok/s (average: see (a) under Summary) |
| TTFT p50 / p90 / p99 | 0.75 / 1.68 / 3.32 s |
| ITL mean / p50 / p90 / p99 | 24.0 / 21.6 / 32.0 / 64.1 ms |
| Cache hit (by prompt tokens) | 96.39 % |
| Prompts over 200k tokens: TTFT p50 / max | 1.60 / 6.63 s (n=166) [C] |
| Largest prompt in the hour | 734,028 tokens [C] |
| Effective concurrency | 9.14 |
| Prefix-cache lookups / hits / lost (server APC counters, AgentX window) | 1,540 / 1,478 / 0 |
| Cross-row prefix copies | 0 (53 cross-row plans) |
| P prefill chunks in the log window (padding) | 3,643 (20.9 %) |
| Decode round p50 (server log) | 45.8 ms |
| Where the 3,988 s server window went | decode rounds 66.7 %, P chunks 12.3 %, rest 21.0 % [E: assumes 135 ms per P chunk] |
| Longest gap in model progress with requests pending | 2.2 s |
| Server log error lines | 0 |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (chain of thought, 1,319 problems) | 0.9583 ± 0.0055 | flexible-extract exact match | at least 0.9577 (met with 0 problems to spare) | strict-match 0.6596; 0.27.0 image (`r2t16`) |
| GPQA diamond, thinking on (198 questions) | 0.8939 ± 0.0219 | flexible-extract exact match | at least 0.76 | seed 42, temperature 1.0, top-p 0.95 |
| tau3 airline (50 tasks) | 0.78 | mean reward | at least 0.60 | 50 trials completed, 0 errored |

## Sources
All run directories are under `/mnt/tt-data/ssinghal/dsv4-logs/program/relpf/pone/rel8/runs/`.
- Final runs (0.27.1): `r7f4/`, `r7f8/`, `r7f16/`: `boot.txt`, `proof_env_check.txt`, `client_check.txt`, `sanity.txt`, `vis/summary.txt`, `vlog.json`, `report.md`, `verdict.txt`, `gate_report.json`, `perf_window.json`, `ax_art/profile_export_aiperf.json` (every AgentX table value except the server-log rows), `ax_art/ix_metrics.json`, `ax_art/profile_export.jsonl` (the over-200k counts, largest prompt and per-record rates), `extra/summary.txt` (+ `extra/needle_*.log`, `extra/long200k.log`, `extra/overlen.json`, `extra/imgkeys.json`), `start_server.sh` (the exact launch), `stop.txt`.
- Evals (0.27.0): `r2t8/`, `r2t16/`: `ev/evals.txt` (+ `ev/tau3_result.json`, `ev/times.txt`), `vis/summary.txt`, `boot.txt`, `proof_env_check.txt`.
- Failed boot: `r3ax8/` (`FAILED`, `server_boot_failed.log.gz`).
- Images: 0.27.0 `../verify/image_43.txt`; 0.27.1 `build_43.log`, `r7f4/image_verify_43.txt`; 0.27.2 `img0272/` (`verify.out`, `manifest_diff.txt`, `cpu_tests.out`), CPU tests `cpu_image_img0272.txt`, build context `/mnt/tt-data/ssinghal/dsv4-docker-ctx-rel8/rel8-5eadda70cbe-103727c-3cb9cc30a/`.
