# DeepSeek-V4.1-Flash on Blackhole Galaxy: results (release 0.28.1, rel9.1)

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.28.1-aa30259-0bddb60`

# B=4

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 3,600 s, 4 |
| Requests completed (client errors) | 491 (0) |
| Output throughput | 166.3 tok/s |
| Output per user, median / average / p90 / p99 | 138.9 / 395.5 / 174.0 / 1,119.4 tok/s |
| TTFT p50 / p90 / p99 | 0.73 / 1.88 / 3.21 s |
| ITL mean / p50 / p90 / p99 | 7.70 / 7.20 / 10.24 / 15.66 ms |
| Cache hit (by prompt tokens) | 97.25 % |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9629 ± 0.0052 | flexible-extract exact match | at least 0.9577 | 1,270 correct; strict-match 0.6323 |
| GPQA diamond, thinking on (198 questions) | 0.9192 ± 0.0194 | flexible-extract exact match | at least 0.76 | 182 correct |
| tau3 airline (50 tasks) | 0.76 | mean reward | at least 0.60 | 38 passed, 0 errored |

---

# B=8

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 3,600 s, 8 |
| Requests completed (client errors) | 1,037 (0) |
| Output throughput | 305.2 tok/s |
| Output per user, median / average / p90 / p99 | 94.8 / 108.9 / 125.7 / 164.6 tok/s |
| TTFT p50 / p90 / p99 | 0.71 / 1.67 / 4.13 s |
| ITL mean / p50 / p90 / p99 | 11.42 / 10.54 / 15.96 / 24.76 ms |
| Cache hit (by prompt tokens) | 96.75 % |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9629 ± 0.0052 | flexible-extract exact match | at least 0.9577 | 1,270 correct; strict-match 0.6300 |
| GPQA diamond, thinking on (198 questions) | 0.8737 ± 0.0237 | flexible-extract exact match | at least 0.76 | 173 correct |
| tau3 airline (50 tasks) | 0.70 | mean reward | at least 0.60 | 35 passed, 0 errored |

---

# B=16

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 3,600 s, 16 |
| Requests completed (client errors) | 1,696 (0) |
| Output throughput | 460.1 tok/s |
| Output per user, median / average / p90 / p99 | 55.7 / 63.1 / 75.8 / 98.6 tok/s |
| TTFT p50 / p90 / p99 | 0.73 / 1.62 / 3.42 s |
| ITL mean / p50 / p90 / p99 | 19.71 / 17.96 / 27.48 / 46.12 ms |
| Cache hit (by prompt tokens) | 96.43 % |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9651 ± 0.0051 | flexible-extract exact match | at least 0.9577 | 1,273 correct; strict-match 0.6376 |
| GPQA diamond, thinking on (198 questions) | 0.9141 ± 0.0200 | flexible-extract exact match | at least 0.76 | 181 correct |
| tau3 airline (50 tasks) | 0.74 | mean reward | at least 0.60 | 37 passed, 0 errored |
