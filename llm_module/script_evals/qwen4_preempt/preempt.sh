#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC
#
# Qwen4 release preemption test (script eval qwen4_preempt): drive the row into a vLLM KV-pressure preemption and
# check that the engine survives it and every request completes. Four users each send a distinct ~24 %-of-pool prompt
# and decode DECODE tokens with ignore_eos, so 4 x (prompt + decode) outgrows the pool; while they decode, a ~1M-token
# request arrives. Round 2 re-sends the round-1 prompts plus a short tail, so their prefixes come back from host
# offload under pressure. This is the shape that killed the RC2.1 / RC2.2.1 engines ('decode reload row ... no n-gram
# context' -> EngineDead, findings F18 / F19) and that the RC2.2.2 fix (tt-metal 874d30a14d7) must survive.
#
# It can kill the engine by design: run it LAST in the release's agentic child.
#
# Env contract (ScriptEvalDriver): BASE_URL, API_KEY, MODEL, OUT_DIR, LIMIT (any value = smoke: 1 round, else 2).
# Optional: PREEMPT_POOL (tokens; default: the server's kv_cache_size_tokens from /metrics), PREEMPT_DECODE (40000),
#           PREEMPT_BIG (1000000, capped at max_model_len - 64 - 4096), PREEMPT_ROUNDS. Prompts are sized with /tokenize.
# Writes OUT_DIR/preempt.jsonl (every request + 5 s /metrics and /health samples) and OUT_DIR/result.json;
# exit 0 when the test ran (graded by the driver); 3 = NOT RUN with the reason in not_run.txt: no preemption counter,
# no /tokenize to size prompts exactly, a design check that cannot hold on this server (4 prompts must fit the pool,
# 4 x (prompt + decode) must overflow it, every request under max_model_len), or any 4xx from the server.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${BASE_URL:?}" "${OUT_DIR:?}"
python3 -c 'import requests' 2>/dev/null || { echo "python3 requests missing" > "$OUT_DIR/not_run.txt"; exit 3; }
if [[ -n "${LIMIT:-}" ]]; then export PREEMPT_ROUNDS=${PREEMPT_ROUNDS:-1}; fi
python3 "$here/preempt_probe.py" "$OUT_DIR"
