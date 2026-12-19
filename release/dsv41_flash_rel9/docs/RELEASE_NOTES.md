# DeepSeek-V4.1-Flash on Blackhole Galaxy: release notes (0.28.2, rel9.2)

Start-up and benchmark commands: `GETTING_STARTED.md`. Build: `BUILD_FROM_SOURCE.md`. Measurements: `RESULTS.md`.

The release is branch `ssinghal/dsv4.1-rel9.2` in tenstorrent/tt-metal (`6fd022900fa`), tenstorrent/tt-inference-server (`32db47519`) and tenstorrent/vllm-tt-plugin (`31b760a`). The image holds tt-inference-server `32db47519`; the branch adds these docs on top of it.

Image: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-dsv4.1-flash:0.28.2-6fd0229-31b760a` (digest `sha256:92427aff9fec690ffc6a72539a344585928e656429fff116f2dc928cab455c28`). Get it with `docker pull <that tag>`. The package belongs to the tenstorrent organization on ghcr.io; if the pull is refused, run `docker login ghcr.io` with an account that has read access. The same image was built locally as `dsv41-flash-local:rel9.2-6fd022900fa-31b760a-32db47519` (image id `sha256:92427aff9fec690ffc6a72539a344585928e656429fff116f2dc928cab455c28`); to build it yourself, see BUILD_FROM_SOURCE.md.

The tt-metal tree, the vllm-tt-plugin and the catalog are baked into the image. Nothing is mounted except the usual weight, cache and state directories (one exception: see Known issues). The image passed its manifest check (37,872 files), the import smoke of all three entries and the in-image CPU tests. Its version files and the catalog's `release_version` read 0.28.2.

## What is supported

| | B=4 | B=8 | B=16 |
|---|---|---|---|
| Users | 4 | 8 | 16 |
| Max request length (prompt + requested output) | 1,044,480 tokens | same | same |
| Launch | `--impl deepseek-v41-flash-b4-1m-pone-pb` | `--impl deepseek-v41-flash-b8-1m-pone-pb` | `--impl deepseek-v41-flash-b16-1m-pone-pb` |
| Start-up (host and cache used before) | 1,690 s (28 min), one boot | 1,224 s (20 min), one boot | 1,626 s (27 min), one boot |

The B=8 entry is the default when `--impl` is not given.

Serving features:
- OpenAI-compatible API (chat, completions, streaming). Requests beyond the user count queue.
- Image input in all three entries (`DSV41_VISION=1`). Images are prefilled on P, the prefill model.
- Speculative decoding with the model's MTP drafter (adaptive k in {3, 5}), lossless.
- On-device sampling (temperature, top-k, top-p, per-request seed).
- Prefix caching (APC), on by default and kept on P's state. Cross-row hits are on. Row-match admission is off (`DSV41_ROW_MATCH_K=0`).
- Chunked prefill interleaved with decode: 2 prefill steps to 1 decode step, one 5,120-token P chunk per prefill step.
- Every prefill runs on P inside the served process ("P-only prefill"), one request in prefill at a time.

## What is new in 0.28.2
- **DeepSeek-V4.1-Flash-1214 weights**, served as `deepseek-ai/DeepSeek-V4.1-Flash` (mount the 1214 checkpoint as `MODEL_WEIGHTS_DIR`).
- **Structured outputs with speculative decoding** (tt-metal `1ee4ae497a8`, vllm-tt-plugin `31b760a`, `DSV41_SPECSO=1`). A structured request now speculates with the MTP drafts like a plain request (next section).
- **Unchanged from 0.28.1:** the decode optimizations, the pre-bind fix, P-only prefill, the prefix cache, images, the request length limit and the prefill scheduling. In each release entry, only `DSV41_SPECSO` changed; the catalog's `release_version` reads 0.28.2.

## What changed: structured outputs with speculative decoding
The key below is set in both env blocks of each release entry (`env_vars` and `device_model_spec.env_vars`), so a launch needs no extra env. tt-metal `6fd022900fa` and vllm-tt-plugin `31b760a` read it; it is off by default in code.

| group | keys | B | what it does |
|---|---|---|---|
| Structured spec | `DSV41_SPECSO=1` | all | a structured request (`json_schema`, `json_object`, `tool_choice="required"` or a named tool) is offered the MTP drafts like a plain request; the plugin keeps a copy of the request's grammar and builds the mask of every verified draft position from the drafts the device verifies, while the verify trace runs; the device accepts a draft only where it equals the masked sample |

**What it does.** Without the switch, a structured request decodes one token per round: it is offered no drafts, and each verify round applies its grammar to the first column only. With the switch, the plugin keeps a copy of each structured request's grammar, builds the mask of every draft position from the drafts the device verifies (while the verify trace runs), and the device accepts a structured row's draft only where it equals the masked sample, so a structured row commits several tokens per round like a plain row.

**With the switch,** every committed token of a structured request satisfies its grammar, and plain rows in the same batch are unchanged: on the device at B=4, 8 and 16, the masks of every verified column equal a host reference and the plain rows' verify logits are bit-identical with and without the switch.

## Benchmark results

### AgentX (InferenceX agentic trace replay)
3,600 s, closed loop, sessions equal to the batch size, fresh boot after a board reset, the catalog's default settings, one run per batch size. Values are aiperf's own.

| | B=4 (4 sessions) | B=8 (8 sessions) | B=16 (16 sessions) |
|---|---|---|---|
| Requests completed (client errors) | 497 (0) | 1,039 (0) | 1,708 (3) |
| Output tok/s | 169.7 | 302.2 | 462.4 |
| Per-user output tok/s (median / average) | 143.1 / 260.4 (a) | 98.5 / 124.0 (a) | 57.1 / 59.6 (a) |
| TTFT p50 / p90 / p99 | 0.73 / 1.91 / 5.89 s | 0.73 / 1.65 / 3.89 s | 0.73 / 1.71 / 3.54 s |
| ITL mean / p50 / p90 / p99 | 8.04 / 6.99 / 10.07 / 17.67 ms | 11.11 / 10.14 / 15.86 / 24.57 ms | 19.54 / 17.50 / 27.38 / 50.03 ms |
| Decode round p50 (server log) | 20.8 ms | 25.7 ms | 35.3 ms |
| Cache hit (prompt tokens) | 97.28 % | 96.82 % | 96.46 % |
| Prompts over 200k tokens: TTFT p50 / max | 1.71 s / 3.02 s (n=131) | 1.26 s / 10.60 s (n=161) | 1.68 s / 5.83 s (n=186) |
| Server error lines | 0 | 0 | 0 |

(a) Without the replies that aiperf scores above 300 tok/s, the averages are 140.4 (B=4), 97.4 (B=8) and 57.2 (B=16).

### Evals
All evals ran with the catalog env only.

| 0.28.2 image | B=4 | B=8 | B=16 | gate |
|---|---|---|---|---|
| GSM8K (flexible-extract, 1,319 problems) | 0.9613 ± 0.0053 (1,268 correct) | 0.9591 ± 0.0055 (1,265) | 0.9553 ± 0.0057 (1,260); rerun: 1,264 | 0.9577 (1,264 correct) |
| GPQA diamond, thinking on (198) | 0.9091 ± 0.0205 (180) | 0.9141 ± 0.0200 (181) | 0.9091 ± 0.0205 (180) | 0.76 |
| tau3 airline (50 tasks) | 0.86 (43 of 50, 0 errored trials) | 0.82 (41, 0 errored) | 0.74 (37, 1 errored); rerun: 0.78 (39, 0 errored) | 0.60 |

## Known issues
- **B=16 GSM8K sits at the gate with the 1214 weights.** Release run 1,260, same-boot rerun 1,264, gate 1,264. The misses are mostly answer-format extraction (`$57.00.`, `**$6.00**`, boxed fractions); strict-match 0.4185 / 0.4359.
- **B=16 tau3: one trial errored in the release run.** Its container's setup (`pip install` of the agent's packages) timed out reading from files.pythonhosted.org, so the agent never ran. The other 49 trials scored 37 passes (0.74 of 50); a rerun on a fresh B=16 boot scored 0.78 (39 of 50, 0 errored).
- **Request length.** The limit is 1,044,480 tokens (prompt plus requested output); the model context is 1,048,576. A 1,044,224-token prompt leaves room for 256 output tokens.
- **One request in prefill at a time.** Long cold prompts that arrive together are prefilled one after another, so the last one waits for all the others. Because the next prefill is picked by shortest remaining prefill, short requests can pass long ones.
- **The server launch mounts a directory at a developer path.** P's spec (`BRINGUP_SPEC`) names its artifact root as `/home/ttuser/ssinghal/tt-metal-cache/p7demo/art`. Every verified boot mounted a host directory there, as GETTING_STARTED.md does.
- **B=16 trace region.** The B=16 entry sets `trace_region_size` to 1.0e9 in its `device_model_spec` block and in `DSV41_TRACE_REGION`, but to 1.2e9 in its entry-level `override_tt_config`. The B=16 server runs with 1.0e9, and every B=16 number here was measured with it. B=4 and B=8 use 1.2e9 in both places.
- **The decode model's own prefill path is still in the tree** (`DSV41_PONE=0`). The release entries never run it.
- **Stale text in the catalog and the image.**
  - Catalog: the release entries carry `status` EXPERIMENTAL. The B=16 `model_id` contains "vlm". The entries' `metadata.opt` text says "rel9.2 / 0.28.2 (local, not pushed; ...)", and `metadata.pone` still says "rel8 (0.27.2)".
  - Image: the catalog sits under `release/dsv41_flash_rel8/` in the image's tt-inference-server tree, and the replica table path names that directory. `BUILD_INFO` and the image's description label say "local, not pushed" and give pre-release branch names.
  - None of this changes what runs.
- Structured output (`json_schema`, `json_object`, `tool_choice="required"` or a named tool) is accepted (HTTP 200) and speculates. Its rounds run without drafts until the plugin's copy of its grammar has compiled (the first round of a new schema).

## Sources
The 0.28.2 runs are from 2026-12-18 to 2026-12-19 (UTC).
