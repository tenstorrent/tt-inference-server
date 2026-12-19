# DeepSeek-V4.1-Flash on Blackhole Galaxy: results (release 0.28.2, rel9.2)

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.28.2-6fd0229-31b760a`

# B=4

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 3,600 s, 4 |
| Requests completed (client errors) | 497 (0) |
| Output throughput | 169.7 tok/s |
| Output per user, median / average / p90 / p99 | 143.1 / 260.4 / 179.5 / 1,239.2 tok/s |
| TTFT p50 / p90 / p99 | 0.73 / 1.91 / 5.89 s |
| ITL mean / p50 / p90 / p99 | 8.04 / 6.99 / 10.07 / 17.67 ms |
| Cache hit (by prompt tokens) | 97.28 % |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9613 ± 0.0053 | flexible-extract exact match | at least 0.9577 | 1,268 correct; strict-match 0.4261 |
| GPQA diamond, thinking on (198 questions) | 0.9091 ± 0.0205 | flexible-extract exact match | at least 0.76 | 180 correct |
| tau3 airline (50 tasks) | 0.86 | mean reward | at least 0.60 | 43 passed, 0 errored |

---

# B=8

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 3,600 s, 8 |
| Requests completed (client errors) | 1,039 (0) |
| Output throughput | 302.2 tok/s |
| Output per user, median / average / p90 / p99 | 98.5 / 124.0 / 130.1 / 244.2 tok/s |
| TTFT p50 / p90 / p99 | 0.73 / 1.65 / 3.89 s |
| ITL mean / p50 / p90 / p99 | 11.11 / 10.14 / 15.86 / 24.57 ms |
| Cache hit (by prompt tokens) | 96.82 % |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9591 ± 0.0055 | flexible-extract exact match | at least 0.9577 | 1,265 correct; strict-match 0.4291 |
| GPQA diamond, thinking on (198 questions) | 0.9141 ± 0.0200 | flexible-extract exact match | at least 0.76 | 181 correct |
| tau3 airline (50 tasks) | 0.82 | mean reward | at least 0.60 | 41 passed, 0 errored |

---

# B=16

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 3,600 s, 16 |
| Requests completed (client errors) | 1,708 (3) |
| Output throughput | 462.4 tok/s |
| Output per user, median / average / p90 / p99 | 57.1 / 59.6 / 77.9 / 107.9 tok/s |
| TTFT p50 / p90 / p99 | 0.73 / 1.71 / 3.54 s |
| ITL mean / p50 / p90 / p99 | 19.54 / 17.50 / 27.38 / 50.03 ms |
| Cache hit (by prompt tokens) | 96.46 % |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9553 ± 0.0057 | flexible-extract exact match | at least 0.9577 | 1,260 correct; strict-match 0.4185; rerun: 1,264 |
| GPQA diamond, thinking on (198 questions) | 0.9091 ± 0.0205 | flexible-extract exact match | at least 0.76 | 180 correct |
| tau3 airline (50 tasks) | 0.74 | mean reward | at least 0.60 | 37 passed, 1 errored; rerun: 0.78 (39 passed, 0 errored) |
