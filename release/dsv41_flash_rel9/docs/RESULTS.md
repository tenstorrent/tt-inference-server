# DeepSeek-V4.1-Flash on Blackhole Galaxy: results (release 0.30.1, rel11.1)

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.30.1-b4b9c4-5b62c07-9beee95`. Local build: `dsv41-flash-local:rel11.1-b4b9c463a33-5b62c07-9beee950c`

# B=4

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 3,600 s, 4 |
| Requests completed (client errors) | 511 (0) |
| Output throughput | 182.5 tok/s |
| Output per user, median / average (a) / p90 / p99 | 168.6 / 165.0 / 205.7 / 253.9 tok/s |
| TTFT p50 / p90 / p99 | 0.32 / 0.79 / 2.01 s |
| ITL mean / p50 / p90 / p99 | 6.58 / 5.93 / 8.14 / 18.66 ms |
| Cache hit (by prompt tokens) | 97.36 % |

(a) Average without the replies that aiperf scores above 300 tok/s (none).

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9644 ± 0.0051 | flexible-extract exact match | at least 0.95 | 1,272 correct; strict-match 0.4200 |
| GPQA diamond, thinking on (198 questions) | 0.9242 ± 0.0189 | flexible-extract exact match | at least 0.88 | 183 correct |
| tau3 airline (50 tasks) | 0.80 | mean reward | at least 0.60 | 40 passed, 0 errored |

---

# B=8

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 3,600 s, 8 |
| Requests completed (client errors) | 1,106 (0) |
| Output throughput | 335.9 tok/s |
| Output per user, median / average (a) / p90 / p99 | 122.1 / 121.0 / 154.6 / 176.0 tok/s |
| TTFT p50 / p90 / p99 | 0.30 / 0.73 / 2.01 s |
| ITL mean / p50 / p90 / p99 | 8.84 / 8.19 / 11.75 / 19.43 ms |
| Cache hit (by prompt tokens) | 97.03 % |

(a) Average without the replies that aiperf scores above 300 tok/s (none).

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9606 ± 0.0054 | flexible-extract exact match | at least 0.95 | 1,267 correct; strict-match 0.4200 |
| GPQA diamond, thinking on (198 questions) | 0.9343 ± 0.0176 | flexible-extract exact match | at least 0.88 | 185 correct |
| tau3 airline (50 tasks) | 0.78 | mean reward | at least 0.60 | 39 passed, 0 errored |

---

# B=16

## AgentX

| Metric | Value |
|---|---|
| Duration, sessions | 3,600 s, 16 |
| Requests completed (client errors) | 2,021 (0) |
| Output throughput | 517.3 tok/s |
| Output per user, median / average (a) / p90 / p99 | 67.6 / 68.5 / 94.7 / 121.7 tok/s |
| TTFT p50 / p90 / p99 | 0.42 / 0.84 / 2.40 s |
| ITL mean / p50 / p90 / p99 | 16.67 / 14.79 / 23.05 / 48.21 ms |
| Cache hit (by prompt tokens) | 96.59 % |

(a) Average without the replies that aiperf scores above 300 tok/s (none).

## Evals

| Eval | Score | Metric | Gate | Notes |
|---|---|---|---|---|
| GSM8K (1,319 problems) | 0.9553 ± 0.0057 | flexible-extract exact match | at least 0.95 | 1,260 correct; strict-match 0.4284 |
| GPQA diamond, thinking on (198 questions) | 0.9141 ± 0.0200 | flexible-extract exact match | at least 0.88 | 181 correct |
| tau3 airline (50 tasks) | 0.76 | mean reward | at least 0.60 | 38 passed, 0 errored |
