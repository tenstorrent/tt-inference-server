# DeepSeek-V4.1-Flash on Blackhole Galaxy: results (release 0.29.2, rel10.2)

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.29.2-26d7983-50b8a9c-a5300a2`

# B=4

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 3,600 s, 4 |
| Requests completed (client errors) | 507 (0) |
| Output throughput | 181.4 tok/s |
| Output per user, median / average / p90 / p99 | 160.4 / 641.7 / 198.6 / 4,460.8 tok/s |
| TTFT p50 / p90 / p99 | 0.45 / 1.04 / 6.24 s |
| ITL mean / p50 / p90 / p99 | 6.66 / 6.23 / 8.98 / 13.18 ms |
| Cache hit (by prompt tokens) | 97.24 % |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9583 ± 0.0055 | flexible-extract exact match | at least 0.9577 | 1,264 correct; strict-match 0.4230 |
| GPQA diamond, thinking on (198 questions) | 0.9343 ± 0.0176 | flexible-extract exact match | at least 0.76 | 185 correct |
| tau3 airline (50 tasks) | 0.84 | mean reward | at least 0.60 | 42 passed, 0 errored |

---

# B=8

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 3,600 s, 8 |
| Requests completed (client errors) | 1,091 (0) |
| Output throughput | 328.9 tok/s |
| Output per user, median / average / p90 / p99 | 121.7 / 493.0 / 155.4 / 187.9 tok/s |
| TTFT p50 / p90 / p99 | 0.52 / 0.99 / 2.76 s |
| ITL mean / p50 / p90 / p99 | 9.28 / 8.22 / 12.78 / 22.29 ms |
| Cache hit (by prompt tokens) | 96.74 % |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9613 ± 0.0053 | flexible-extract exact match | at least 0.9577 | 1,268 correct; strict-match 0.4215 |
| GPQA diamond, thinking on (198 questions) | 0.9091 ± 0.0205 | flexible-extract exact match | at least 0.76 | 180 correct |
| tau3 airline (50 tasks) | 0.82 | mean reward | at least 0.60 | 41 passed, 0 errored |

---

# B=16

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 3,600 s, 16 |
| Requests completed (client errors) | 1,966 (0) |
| Output throughput | 506.3 tok/s |
| Output per user, median / average / p90 / p99 | 66.2 / 70.8 / 93.8 / 133.8 tok/s |
| TTFT p50 / p90 / p99 | 0.54 / 1.06 / 2.71 s |
| ITL mean / p50 / p90 / p99 | 16.59 / 15.11 / 22.91 / 40.71 ms |
| Cache hit (by prompt tokens) | 96.45 % |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9583 ± 0.0055 | flexible-extract exact match | at least 0.9577 | 1,264 correct; strict-match 0.4238 |
| GPQA diamond, thinking on (198 questions) | 0.8990 ± 0.0215 | flexible-extract exact match | at least 0.76 | 178 correct |
| tau3 airline (50 tasks) | 0.78 | mean reward | at least 0.60 | 39 passed, 0 errored |
