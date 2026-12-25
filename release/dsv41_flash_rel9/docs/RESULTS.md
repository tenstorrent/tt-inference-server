# DeepSeek-V4.1-Flash on Blackhole Galaxy: results (release 0.30.0, rel11)

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.30.0-cca9f3f-eb9f39a-132c394`

GSM8K ran on the shipped image. GPQA diamond and tau3 ran on earlier builds of the same commits that lack the native Engram library (the Engram hash and rows ran in numpy) and, at B=4 and B=16, the three API-server keys `DSV41_PH_TOKPAR`, `DSV41_HP_DETOK_TAIL` and `DSV41_HP_OWN_IDS`; the served probe was ALL_EQUAL on every build at every batch size.

# B=4

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 3,600 s, 4 |
| Requests completed (client errors) | 506 (0) |
| Output throughput | 177.6 tok/s |
| Output per user, median / average (a) / p90 / p99 | 159.6 / 157.2 / 198.7 / 226.2 tok/s |
| TTFT p50 / p90 / p99 | 0.32 / 0.77 / 2.42 s |
| ITL mean / p50 / p90 / p99 | 6.86 / 6.27 / 9.09 / 20.60 ms |
| Cache hit (by prompt tokens) | 97.34 % |

(a) Average without the replies that aiperf scores above 300 tok/s (none).

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9591 ± 0.0055 | flexible-extract exact match | at least 0.95 | 1,265 correct; strict-match 0.4261 |
| GPQA diamond, thinking on (198 questions) | 0.9293 ± 0.0183 | flexible-extract exact match | at least 0.88 | 184 correct |
| tau3 airline (50 tasks) | 0.74 | mean reward | at least 0.60 | 37 passed, 0 errored |

---

# B=8

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 3,600 s, 8 |
| Requests completed (client errors) | 1,108 (0) |
| Output throughput | 337.5 tok/s |
| Output per user, median / average (a) / p90 / p99 | 127.6 / 124.3 / 157.8 / 179.6 tok/s |
| TTFT p50 / p90 / p99 | 0.31 / 0.69 / 1.99 s |
| ITL mean / p50 / p90 / p99 | 8.64 / 7.84 / 11.70 / 21.37 ms |
| Cache hit (by prompt tokens) | 96.81 % |

(a) Average without the replies that aiperf scores above 300 tok/s (none).

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9629 ± 0.0052 | flexible-extract exact match | at least 0.95 | 1,270 correct; strict-match 0.4170 |
| GPQA diamond, thinking on (198 questions) | 0.9192 ± 0.0194 | flexible-extract exact match | at least 0.88 | 182 correct |
| tau3 airline (50 tasks) | 0.74 | mean reward | at least 0.60 | 37 passed, 0 errored |

---

# B=16

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 3,600 s, 16 |
| Requests completed (client errors) | 2,044 (0) |
| Output throughput | 524.6 tok/s |
| Output per user, median / average (a) / p90 / p99 | 70.5 / 71.0 / 96.0 / 132.8 tok/s |
| TTFT p50 / p90 / p99 | 0.41 / 0.86 / 2.44 s |
| ITL mean / p50 / p90 / p99 | 15.68 / 14.19 / 22.12 / 38.79 ms |
| Cache hit (by prompt tokens) | 96.48 % |

(a) Average without the replies that aiperf scores above 300 tok/s (none).

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9629 ± 0.0052 | flexible-extract exact match | at least 0.95 | 1,270 correct; strict-match 0.4215 |
| GPQA diamond, thinking on (198 questions) | 0.9242 ± 0.0189 | flexible-extract exact match | at least 0.88 | 183 correct |
| tau3 airline (50 tasks) | 0.78 | mean reward | at least 0.60 | 39 passed, 0 errored |
