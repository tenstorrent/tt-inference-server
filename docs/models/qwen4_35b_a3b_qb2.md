# Qwen4-35B-A3B on QuietBox 2 (B=8): server and AgentX

Getting-started notes for the Qwen4-35B-A3B MoE (35B total / ~3B active, text +
image + video) on one QuietBox 2: four Blackhole chips, TP4 on a `1x4` mesh, served by
vLLM through the TT plugin. Written for the development catalogue
(`--dev-mode`) and for the AgentX measured runs that produced the B=8/K=3
numbers.

There are two different ways to run this model, and they are not the same
thing:

| | catalogue entry (`qwen4_vlm_b8`) | measured B=8/K=3 spec |
|---|---|---|
| context | 8192 | 1M tier |
| spec decode | `num_speculative_tokens: 1` | Dflash2 block drafter, K=3 (`B x (K+1) = 32` rows) |
| prefix caching / chunked prefill | off | on, `max_num_batched_tokens 8192` |
| prefill/decode interleave | off | `decode_interleave_prefill_steps 3` |
| admission gate | off | on (`QWEN4_ADMISSION=1`) |
| purpose | correctness / image smoke, catalogue baseline | the perf arm; this is what the 196 tok/s / TTFT 1226 ms result was measured on |

The catalogue entry is a sanity path. The B=8/K=3 numbers come from the spec
file in section 3, and any comparison against them must use that spec.

## 1. Prerequisites

* **The four chips are free and nobody else is using the box.** `bin/chips.sh
  status` must print `chip 0..3: free`, `/proc/loadavg` load1 must be <= 4, and
  the `CHIP_HOLD` file must not exist. All device work is claimed through
  `bin/chips.sh`; the window scripts do it for you.
* **Runtime tree.** The tt-metal tree under test is passed as `T` and becomes
  `--tt-metal-home`. A separate built tree supplies `build/lib` and
  `python_env` (the build tree may lag the runtime tree by many commits; the
  server imports the built tree and reads the runtime tree's model code).
* **Kernel sources.** `TT_METAL_KERNEL_PATH` (the kernel overlay) must contain
  every kernel source the runtime tree references. A kernel that exists only in
  the runtime tree is invisible to `KernelSource::from_path`, and the boot then
  dies at the prefill warmup after ~40 minutes. Check before launching:
  `check_kernel_overlay.sh <T> <TT_METAL_KERNEL_PATH>`.
* **Weights.** A converted-weights root and an HF snapshot for the vision tower
  (`QWEN4_WEIGHTS_ROOT`, `QWEN4_VISION_ROOT`); the serving host passes the
  model directory as `--host-weights-dir`.
* **CPU discipline.** Server (`run.py` and its EngineCore children) pinned to
  `taskset -c 0-3`; clients to `nice -n 19 taskset -c 4-7,12-15`; at most four
  client threads. Client load on cores 0-3 shows up in the timings.
* **Host tests before hardware.** The Qwen4 suites are host-only and cheap:

  ```bash
  B=<built tt-metal tree>
  env -u TT_VISIBLE_DEVICES PYTHONPATH=$PWD:$B/ttnn:$B:$B/tools \
    pytest --noconftest <suite>
  ```

## 2. Boot the catalogue server

The `qwen4_vlm_b8` entry is in `workflows/model_specs/dev/vlm.yaml`
(`qwen4_vlm_b4` / `qwen4_vlm_b8` / `qwen4_vlm_b16` are all `EXPERIMENTAL`). It
selects the image-capable class through
`TT_MODEL_CLASS_OVERRIDES=Qwen4MoeForConditionalGeneration=...server.vlm:Qwen4MTPForConditionalGeneration`.

Media support: **multi-image, video and mixed prompts** (up to 16 images and
4 videos per prompt at the API; the context check and the tower ladder are the
real bounds). A video is prefilled as its per-frame runs with the same 3-D
position rule as images — positions are bit-identical to HF's
`get_rope_index` on the processor's live output.

The checkpoint's `processing_qwen4.py` needs the companion patch
[`qwen4_35b_a3b_qb2_processing_qwen4.patch`](qwen4_35b_a3b_qb2_processing_qwen4.patch).
vLLM processes each video separately and then calls the HF processor again with
video placeholders but no video objects; the unpatched count check rejects that
internal call. The patch passes absent-modality placeholders through instead.
Its provenance is pinned by SHA-256:

* input: `8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8`
* patched result: `12d3810d9ea45d6a3d25b19f4afafb41b319c1b44431c5846e0bbc3d108e0243`

Apply it to the `processing_qwen4.py` in `--host-weights-dir`, then remove that
model's entry under `$HF_HOME/modules/transformers_modules` so the next boot
cannot load a stale cached copy.

### Served media smoke and validation status

The five-case client and its SIGTERM-only server window are in the tt-metal tree at
`models/demos/blackhole/qwen4_35b_a3b/tests/perf/serve_spec/`:
`media_smoke_client_v1.py` and `serve_spec_mediasmoke_window_v1.sh`. Set `T`, `SPEC`,
`SB=8`, `SK=3`, and `V27_HARNESS` to the directory containing `serve_spec_lib_v27.sh`,
then run the window with `bash`. The client requests text, one image, one four-frame
video, image+video, and two images, in that order; every case must return HTTP 200
with a non-empty answer.

On four-chip B=8/K=3 silicon run 6 (`mediasmoke_20261227T170718Z`, 2026-12-27), all
five cases returned HTTP 200 with non-empty answers and `finish_reason=stop`: text `OK`,
image `red`, video `video`, mixed image+video `color`, and two images `red`. The log
contains all four expected device-tower vision lines and no `TT_THROW`, `Traceback`, or
`EngineCore failed`; SIGTERM-only shutdown released all four chips cleanly. Earlier runs
4 and 5 had passed text/image/video and reached the expected multi-item encodes before
transient fresh-kernel JIT failures killed EngineCore. The failed run-5 compiler commands
all succeeded when replayed sequentially. All host-inclusive timings from these runs are
`TIMING_CONTAMINATED` by a foreign CPU process and must not be used for performance claims.

The sequential 950-image E3 rerun passed: 710/950 (74.7%) versus the AR reference's
705/950 (74.2%), a -0.53-point drop (0.53 points above AR) against the <=1.5-point
drop gate. All 950
requests returned HTTP 200 and the clean-stop gate passed. The actual server log confirms
`device tower (V3)`. A separate generic report prints E0/`SERVING ACCEPTANCE (W2): FAIL`
because the generated metadata lacks `tower=device`, so that report searches for a host-V2
line; this metadata mismatch does not alter the E3/E5 gate verdict. Its wall-time numbers
are also `TIMING_CONTAMINATED` and are not performance results.

```bash
python3 run.py --model Qwen/Qwen4-35B-A3B --impl qwen4_vlm_b8 \
  --device p300x2 --workflow server --local-server --dev-mode \
  --tt-metal-home <TT_METAL_CHECKOUT> \
  --tt-metal-python-venv-dir <tt-metal python_env with vLLM + plugin> \
  --host-weights-dir <QWEN4_MODEL_DIR>
```

Note on the dev entries: they carry `<TT_METAL_CHECKOUT>`,
`<QWEN4_CONVERTED_WEIGHTS>` and `<QWEN4_HF_SNAPSHOT>` placeholders in
`env_vars`, and those are passed through verbatim. Substitute them (edit the
catalogue, or pass `--runtime-model-spec-json` with a spec that has the real
paths) before launching. A server that comes up with a literal `<...>` in
`PYTHONPATH` is booting from the wrong directories.

`--dev-mode` is what loads the dev catalogue (`MODEL_SPECS_ENV=dev`); without it
the entry does not exist. Everything else in the launch (health wait, SIGTERM
stop, log paths) is the standard `server` workflow described in
[Workflows User Guide](../workflows_user_guide.md).

## 3. The measured B=8/K=3 spec

The arm that produced the current numbers:

```text
/tmp/opencode/spec_trace/b8k3.stock_pread.devtaps_admbal.spec.json
sha256 20feb116b89f9f0a84808f65b133eb107b21493662505873469ddbe36162cb18
impl   qwen4_mtp_b8_1m_k3_vlm_il_dr2
model  id_Qwen4-35B-A3B-qwen4_mtp_b8_1m-p300x2_k3_il_dr2_vlm-vllm
```

`/tmp` is not durable; copy the spec into the experiment directory before you
rely on it.

The knobs that matter:

| knob | value | what it does |
|---|---|---|
| `QWEN4_GDN_ROWS_SCAN` | `0` | stock GDN (the row-scan prototype is default-off; the served config does not use it) |
| `QWEN4_PLE_MODE` | `pread` | PLE gather path |
| `QWEN4_DRAFT_HOOK_SLAB` | `512` | prefill ring fill in 512-row slabs, one ring program per 16 granules; `32` is the bit-exact stock granule and the default |
| `QWEN4_PLE_PREFETCH` | `1` | suffix PLE gather starts at admission, so chunk 0 does not wait for it |
| `QWEN4_DRAFT_HOOK_DEVICE_TAPS` | `1` | taps stay on device; ring fill runs on `ttnn.slice` views of the seam result |
| `QWEN4_ADMISSION` | `1` | server-side admission gate |
| `QWEN4_ADMISSION_BALANCE` | `1` | cold requests rotate over the pairs that tie on idle lanes instead of piling on pair 0 |
| `QWEN4_ADMISSION_WAIT_S_PER_TOKEN` | `0.0003` | wait budget = 0.3 ms x resident hit tokens (ski rental: never wait longer than re-prefilling the hit would take) |
| `QWEN4_CHUNKED_PREFILL`, `QWEN4_SPEC_CHUNKED_PREFILL` | `1` | chunked prefill, 8192 batched tokens, 4096 long-prefill threshold |
| `QWEN4_PREFILL_TRACE` | `1` | writes the per-chunk trace the analysis reads |

Each of these is default-off in the source with the stock path as fallback, so
an arm can flip exactly one and attribute the result. `QWEN4_GDN_ROWS_SCAN`
must stay `0` for serving unless a new arm is being measured.

## 4. Run an AgentX arm

The harness owns the claim, the boot, the client timeouts, the gates, the
SIGTERM-only stop and the release. `O` (eval) and `QUEUE_O` (queue) are separate
so queue output never overwrites the exported eval directory.

```bash
EXP=<experiment dir>              # holds harness_l1fix_v8_tmpfs, tools, device/
HARNESS=$EXP/harness_l1fix_v8_tmpfs            # v27
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
export T=<runtime tree>
export SPEC=<the spec from section 3>
export SB=8 SK=3 STEPS=agentx DUR=1800            # 1800 s measured window
export O=$EXP/device/agentx_<name>_$STAMP/eval
export QUEUE_O=$EXP/device/agentx_<name>_$STAMP/queue
export TASK=qwen4-<name>-$STAMP BUILT=<built tree>
export L1S=6144 TT_METAL_KERNEL_PATH=$EXP/kernel_overlay/qwen4_k7_rows_scan_v1
export AGENTX_TMPFS_CACHE=$P/cache/qwen4-rows-scan-agentx-b8k3-20261223T194057Z
export CLAIM_MIN=720 RUN_TO=28800 READY_S=14400 MAXWAIT=7200 LOAD_MAX=4
cd "$HARNESS" && bash "$EXP/tools/agentx_queue_v27.sh" eval
```

`TASK` is both the claim name and the JIT cache directory (`$P/cache/$TASK`) --
the boot and eval windows must share it or the second window pays the cold
compile again. `AGENTX_TMPFS_CACHE` is the JIT cache the run actually uses
(tmpfs, so it is fast and volatile); `AGENTX_AIPERF_MMAP_BASE` points AI-Perf
at `/dev/shm` for the same reason.

Hosted as an OS-owned service so the run survives the shell and its CPU
accounting is separable from the agent, in `system.slice`:

```bash
sudo systemd-run --slice=system --property=User=$USER --property=Group=$GROUP \
  --property=OOMScoreAdjust=-500 --property=Environment=HOME=$HOME \
  --unit=qwen4-agentx-<name>-$STAMP --collect \
  /bin/bash <launcher>.sh $STAMP
```

The launcher is just those exports plus a kernel-overlay preflight: it refuses
to start if the overlay is missing sources (`exit 3`).

Cost: warm boot ~26 min (cold 60-90 min), AgentX 1800 s measured after 87
warmup turns, a few minutes of probes and traces, SIGTERM stop ~3 min -- roughly
45 min of four chips when the cache is warm, 2-3 h when it is not.

Under the hood the window runs the standard TIS server workflow:

```bash
$VENV/bin/python $TIS/run.py --model Qwen/Qwen3.6-27B \
  --runtime-model-spec-json $SPEC --tt-device p300x2 \
  --workflow server --local-server --tt-metal-home $T \
  --tt-metal-python-venv-dir $VENV --host-weights-dir $SRV/model_dir \
  --no-auth --skip-system-sw-validation --service-port 8000
```

`--model` is a placeholder: `--runtime-model-spec-json` wins outright, so the
served model comes from the spec, not from that argument. The whole thing is
wrapped in `bin/chips.sh run $TASK --` (claim + health + release) and
`taskset -c 0-3`.

## 5. Gates and where the artifacts are

The eval window writes `$O/eval_gates.txt` when it finishes:

```text
GATE E5: PASS  clean stop (shutdown.txt): ('1', '0', '0')   # rel 1, force-kill 0, stuck 0
GATE E6: PASS  AGENTX B=8 c=8: 196.2 tok/s total (1.135x AR 172.84), ...
```

* **E5** is the clean stop: the server released, nothing was SIGKILLed, nothing
  is stuck.
* **E6** is the perf gate against the AR baseline of the same B: >= 1.10x on
  total and per-user throughput, TTFT p50 <= 1.25x. The baseline is the
  `agentx_B8stepA_*` run; comparing against a different baseline run or a
  different host load is not the gate.

Artifacts, all under `$O`:

| path | contents |
|---|---|
| `eval_gates.txt` | E5/E6 verdict, one line of numbers each |
| `server_log_path.txt` | the vLLM server log the analysis reads (`admit rid=`, `chunk call=`, `chunk_total`) |
| `agentx/agentx/aiperf/profile_export.jsonl` | per-request AI-Perf records (`time_to_first_token`, `usage_prompt_tokens`, `usage_prompt_cache_read_tokens`) |
| `agentx/trace_proof.json`, `agentx/trace_artifact_gate.txt` | proof that the traced/chunked path ran and no eager or capture event happened after the timing arm |
| `agentx/agentx_report.txt` | the human summary |
| `boot_cold.json`, `shutdown.txt`, `marks.txt`, `window.out`, `health.log` | boot seconds, stop accounting, step marks, window timings |

Reading it back:

* `admit rid=chatcmpl-<uuid>-<hex> ... wait_s=` -- the admission gate. `wait_s`
  is first-ask to admit; `why=order:...,lanes:...` says which holds
  contributed. The `rid` carries the client uuid, which is how AI-Perf's
  `x_request_id` joins (the adapter log has **no fractional seconds**, so a
  `[.,](\d+)` timestamp regex silently drops every line).
* `chunk call=... [a, b) of n more|final <s>` -- one chunked prefill call with
  its wall time; the trace's own `chunk_total = 71 ms + 0.252 ms/token` is the
  device-side cost with the host excluded.
* TTFT p50 is a property of the population as much as of the server: a faster
  arm completes more turns in the same window, so its median turn is a longer
  context. Compare arms rank-matched and suffix-matched, not only at the
  population p50.

## 6. Pitfalls

* **Foreign load invalidates every host-inclusive number.** A 100 % CPU PID
  outside the slice stretches boot and client timings and the gate can still
  pass. Label such runs `TIMING_CONTAMINATED` and do not compare them against
  clean ones.
* **A failing arm is not a slow arm.** rc 2 / 6 / 7 / 9 (boot, forbidden string,
  health, hang) mean the run did not complete; read `window.out` and
  `eval_gates.txt` before quoting numbers.
* **Stop rule is SIGTERM only.** Never SIGKILL and never use a reset tool; a
  server still alive 120 s after SIGTERM keeps the claim and the window says so.
* **Root filesystem.** Each arm writes on the order of 10-25 GB of logs and
  cache; check free space before queueing a second arm.
* **One change per arm.** Every candidate in section 3 is default-off with a
  stock fallback precisely so that a failing result is attributable.
