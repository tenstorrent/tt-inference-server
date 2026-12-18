# DeepSeek-V4.1-Flash on Blackhole Galaxy: results (release 0.28.1, rel9.1)

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.28.1-aa30259-0bddb60`

# B=4

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 1,200 s, 4 |
| Requests completed (client errors) | 219 (0) |
| Output throughput | 171.5 tok/s |
| Output per user, median / average / p90 / p99 | 132.6 / 141.4 / 177.7 / 293.8 tok/s |
| TTFT p50 / p90 / p99 | 0.58 / 1.41 / 2.50 s |
| ITL mean / p50 / p90 / p99 | 8.03 / 7.54 / 10.66 / 22.37 ms |
| Cache hit (by prompt tokens) | 96.19 % |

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
| Duration, sessions | 1,200 s, 8 |
| Requests completed (client errors) | 332 (0) |
| Output throughput | 239.0 tok/s |
| Output per user, median / average / p90 / p99 | 101.7 / 107.5 / 130.3 / 203.7 tok/s |
| TTFT p50 / p90 / p99 | 0.60 / 1.27 / 2.46 s |
| ITL mean / p50 / p90 / p99 | 11.88 / 9.84 / 14.78 / 24.58 ms |
| Cache hit (by prompt tokens) | 97.19 % |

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
| Duration, sessions | 1,200 s, 16 |
| Requests completed (client errors) | 544 (0) |
| Output throughput | 444.5 tok/s |
| Output per user, median / average / p90 / p99 | 55.1 / 61.2 / 81.8 / 111.3 tok/s |
| TTFT p50 / p90 / p99 | 0.76 / 1.63 / 4.48 s |
| ITL mean / p50 / p90 / p99 | 20.25 / 18.15 / 28.40 / 51.60 ms |
| Cache hit (by prompt tokens) | 96.14 % |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9651 ± 0.0051 | flexible-extract exact match | at least 0.9577 | 1,273 correct; strict-match 0.6376 |
| GPQA diamond, thinking on (198 questions) | 0.9141 ± 0.0200 | flexible-extract exact match | at least 0.76 | 181 correct |
| tau3 airline (50 tasks) | 0.74 | mean reward | at least 0.60 | 37 passed, 0 errored |
