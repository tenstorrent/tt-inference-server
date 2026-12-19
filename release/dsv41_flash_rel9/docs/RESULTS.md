# DeepSeek-V4.1-Flash on Blackhole Galaxy: results (release 0.29.1, rel10.1)

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.29.1-65427b4-210149b-64aa04d`

# B=4

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 3,600 s, 4 |
| Requests completed (client errors) | 484 (0) |
| Output throughput | 164.6 tok/s |
| Output per user, median / average / p90 / p99 | 147.3 / 190.3 / 192.1 / 278.9 tok/s |
| TTFT p50 / p90 / p99 | 0.68 / 1.69 / 2.76 s |
| ITL mean / p50 / p90 / p99 | 8.47 / 6.79 / 9.50 / 13.91 ms |
| Cache hit (by prompt tokens) | 97.34 % |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9606 ± 0.0054 | flexible-extract exact match | at least 0.9577 | 1,267 correct; strict-match 0.4276 |
| GPQA diamond, thinking on (198 questions) | 0.9293 ± 0.0183 | flexible-extract exact match | at least 0.76 | 184 correct |
| tau3 airline (50 tasks) | 0.80 | mean reward | at least 0.60 | 40 passed, 0 errored |

---

# B=8

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 3,600 s, 8 |
| Requests completed (client errors) | 1,061 (0) |
| Output throughput | 318.4 tok/s |
| Output per user, median / average / p90 / p99 | 113.7 / 218.3 / 145.4 / 173.2 tok/s |
| TTFT p50 / p90 / p99 | 0.67 / 1.52 / 3.02 s |
| ITL mean / p50 / p90 / p99 | 10.13 / 8.80 / 13.01 / 22.64 ms |
| Cache hit (by prompt tokens) | 96.69 % |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9568 ± 0.0056 | flexible-extract exact match | at least 0.9577 | 1,262 correct; strict-match 0.4276 |
| GPQA diamond, thinking on (198 questions) | 0.9343 ± 0.0176 | flexible-extract exact match | at least 0.76 | 185 correct |
| tau3 airline (50 tasks) | 0.76 | mean reward | at least 0.60 | 38 passed, 0 errored |

---

# B=16

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 3,600 s, 16 |
| Requests completed (client errors) | 1,895 (0) |
| Output throughput | 493.3 tok/s |
| Output per user, median / average / p90 / p99 | 64.4 / 71.6 / 90.2 / 132.2 tok/s |
| TTFT p50 / p90 / p99 | 0.73 / 1.75 / 3.60 s |
| ITL mean / p50 / p90 / p99 | 17.04 / 15.51 / 23.02 / 44.70 ms |
| Cache hit (by prompt tokens) | 96.46 % |

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9606 ± 0.0054 | flexible-extract exact match | at least 0.9577 | 1,267 correct; strict-match 0.4246 |
| GPQA diamond, thinking on (198 questions) | 0.9242 ± 0.0189 | flexible-extract exact match | at least 0.76 | 183 correct |
| tau3 airline (50 tasks) | 0.74 | mean reward | at least 0.60 | 37 passed, 0 errored |
