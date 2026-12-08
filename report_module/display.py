# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC


from __future__ import annotations

import re
from typing import Dict

# Raw data key → display header. Canonical name per key (no per-task
# variations — pick one, the renderer applies it everywhere). Names
# without a unit suffix appear as-is; metrics with units include them in
# parens so the column header is self-describing.
DISPLAY_NAMES: Dict[str, str] = {
    # Sequence / concurrency
    "input_sequence_length": "ISL",
    "isl": "ISL",
    "output_sequence_length": "OSL",
    "osl": "OSL",
    "max_con": "Concurrency",
    "max_concurrency": "Concurrency",
    "concurrency": "Concurrency",
    "num_requests": "Num Requests",
    "num_successful": "Successful Requests",
    "error_request_count": "Errors",
    "num_runs": "Total Runs",
    "num_prompts": "Num Prompts",
    "num_responses": "Num Responses",
    "num_concurrent_requests": "Num Concurrent Requests",
    # Latency
    "mean_ttft_ms": "TTFT (ms)",
    "std_ttft_ms": "TTFT Std (ms)",
    "ttft": "TTFT",
    "ttft_ms": "TTFT (ms)",
    "ttft_p50": "TTFT P50 (s)",
    "ttft_p90": "TTFT P90 (s)",
    "ttft_p95": "TTFT P95 (s)",
    "p5_ttft": "P5 TTFT (ms)",
    "p25_ttft": "P25 TTFT (ms)",
    "p50_ttft": "P50 TTFT (ms)",
    "p90_ttft": "P90 TTFT (ms)",
    "p95_ttft": "P95 TTFT (ms)",
    "p99_ttft": "P99 TTFT (ms)",
    "mean_tpot_ms": "TPOT (ms)",
    "std_tpot_ms": "TPOT Std (ms)",
    "tpot": "TPOT",
    "mean_itl_ms": "ITL (ms)",
    "itl": "ITL",
    "mean_e2el_ms": "E2EL (ms)",
    "e2el": "E2EL",
    "fc_p50_ms": "FC P50 (ms)",
    "fc_p95_ms": "FC P95 (ms)",
    "fc_max_ms": "FC Max (ms)",
    "sc_p50_ms": "SC P50 (ms)",
    "sc_p95_ms": "SC P95 (ms)",
    "sc_max_ms": "SC Max (ms)",
    "tc_p50_ms": "TC P50 (ms)",
    "tc_p95_ms": "TC P95 (ms)",
    "tc_max_ms": "TC Max (ms)",
    "c4_p50_ms": "4C+ P50 (ms)",
    "c4_p95_ms": "4C+ P95 (ms)",
    "c4_max_ms": "4C+ Max (ms)",
    "margin_p50_ms": "Margin P50 (ms)",
    "margin_p5_ms": "Margin P5 (ms)",
    "margin_min_ms": "Margin Min (ms)",
    # Throughput
    "mean_tps": "Tput User (TPS)",
    "std_tps": "Tput User Std (TPS)",
    "tput_user": "Tput User (TPS)",
    "tps_decode_throughput": "Tput Output (TPS)",
    "tput_decode": "Tput Output (TPS)",
    "tput": "Tput Output (TPS)",
    "tps_input_throughput": "Tput Input (TPS)",
    "tps_output_throughput": "Tput Output (TPS)",
    "tps_total_throughput": "Tput Total (TPS)",
    "tps_prefill_throughput": "Tput Prefill (TPS)",
    "tput_prefill": "Tput Prefill (TPS)",
    "request_throughput": "Req Tput (RPS)",
    "req_tput": "Req Tput (RPS)",
    "throughput_rps": "Req Tput (RPS)",
    "million_chars_per_hour": "Throughput (Mchar/h)",
    "total_token_throughput": "Total Token Throughput (tokens/s)",
    "total_input_tokens": "Total Input Tokens",
    "total_output_tokens": "Total Output Tokens",
    # Image-generation / CNN / video
    "num_inference_steps": "Inference Steps",
    "inference_steps_per_second": "Steps/Sec",
    "image_height": "Image Height",
    "image_width": "Image Width",
    "image_resolution": "Image Resolution",
    "images_per_prompt": "Images per Prompt",
    "images": "Images",
    "requests_duration": "Request Duration (s)",
    "average_duration": "Avg Duration (s)",
    "max_duration": "Max Duration (s)",
    "avg_duration": "Avg Duration (s)",
    "target_time": "Target (s)",
    "within_target": "Within Target",
    "total_requests": "Total Requests",
    "batch_size": "Batch Size",
    # Image-eval scores (image_generation_evals + image_eval)
    "fid_score": "FID",
    "average_clip": "CLIP Score",
    "deviation_clip_score": "CLIP Std",
    "same_seed_ssim": "Same-Seed SSIM",
    "diff_params_ssim": "Diff-Params SSIM",
    "same_requests_match": "Same-Request Match",
    "diff_params_differs": "Diff-Params Differs",
    "lora_differentiation": "LoRA Differentiation",
    "lora_configs": "LoRA Configs",
    # Audio / TTS
    "wer": "WER",
    # TTS correctness eval
    "load_requests": "Load Requests",
    "load_failures": "Load Failures",
    "reference_requests": "Reference Requests",
    "reference_failures": "Reference Failures",
    "max_wer": "Max WER",
    "failed_responses": "Failed Responses",
    "results_file": "Results File",
    "rtr": "RTR",
    "t/s/u": "T/S/U",
    "audio_duration": "Audio Duration (s)",
    "streaming_enabled": "Streaming Enabled",
    "preprocessing_enabled": "Preprocessing Enabled",
    "reference_text": "Reference Text",
    "average_concurrency": "Avg Concurrency",
    "average_chunks": "Avg Chunks",
    "chars_per_request": "Chars per Request",
    "arrival_model": "Arrival Model",
    "raw_results": "Raw Results",
    "benchmark_integrity": "Benchmark Integrity",
    # Embedding
    "embedding_dimension": "Embedding Dimension",
    # Eval (orchestrator)
    "task_name": "Task",
    "tolerance": "Tolerance",
    "published_score": "Published Score",
    "published_score_ref": "Published Score Ref",
    "gpu_reference_score": "GPU Reference Score",
    "score": "Score",
    "ratio_to_published": "Ratio to Published",
    "ratio_to_reference": "Ratio to Reference",
    "accuracy_check": "Accuracy Check",
    "accuracy_rule": "Accuracy Rule",
    "noise_n": "Noise n",
    "noise_se": "Noise SE",
    "noise_z": "Noise z",
    "n_evaluator_not_run": "Evaluator Did Not Run",
    # Benchmarks report a performance-target verdict, not an accuracy check.
    "target_check": "Target Check",
    # Liveness / infra
    "status": "Status",
    "expected_devices": "Expected Devices",
    "ready_workers": "Ready Workers",
    "alive_workers": "Alive Workers",
    "ready_count": "Ready Count",
    "alive_count": "Alive Count",
    "model_ready": "Model Ready",
    "runner_in_use": "Runner",
    "child_result": "Child Result",
    # vLLM parameter-conformance tables
    "test_case": "Test Case",
    "parametrization": "Parametrization",
    "summary": "Summary",
    "message": "Message",
    "endpoint_url": "Endpoint URL",
    # Common envelope
    "name": "Name",
    "success": "Success",
    "attempts": "Attempts",
    "backend": "Source",
    "task_type": "Task Type",
    "dataset": "Dataset",
    "structured_output_ratio": "SO Ratio",
    "correct_rate_pct": "Correct Rate (%)",
    # Speculative decoding (aiperf spec-decode sweep)
    "public_dataset": "Dataset",
    "output_len": "OSL",
    "completed": "Completed",
    "placeholder_prompts": "Placeholders in Dataset",
    "acceptance_rate": "Accept Rate",
    "mean_accepted_length": "Mean Acc Len",
    "acceptance_source": "Acceptance Source",
    "p95_ttft_ms": "P95 TTFT (ms)",
    "p95_tpot_ms": "P95 TPOT (ms)",
    "p95_e2el_ms": "P95 E2EL (ms)",
    "p99_e2el_ms": "P99 E2EL (ms)",
    "output_throughput": "Output Token Throughput (tokens/s)",
}

# Raw key → digits after the decimal point. Missing keys use
# :data:`report_module.formatting._format_float`'s significant-digits
# default. Pull these straight from v1's sig_digits_map and
# decimal_places_map;
DECIMAL_PLACES: Dict[str, int] = {
    "mean_ttft_ms": 1,
    "ttft_ms": 1,
    "std_ttft_ms": 1,
    "p5_ttft": 1,
    "p25_ttft": 1,
    "p50_ttft": 1,
    "p90_ttft": 1,
    "p95_ttft": 1,
    "p99_ttft": 1,
    "mean_tpot_ms": 1,
    "std_tpot_ms": 1,
    "mean_itl_ms": 1,
    "mean_e2el_ms": 1,
    "fc_p50_ms": 1,
    "fc_p95_ms": 1,
    "fc_max_ms": 1,
    "sc_p50_ms": 1,
    "sc_p95_ms": 1,
    "sc_max_ms": 1,
    "tc_p50_ms": 1,
    "tc_p95_ms": 1,
    "tc_max_ms": 1,
    "c4_p50_ms": 1,
    "c4_p95_ms": 1,
    "c4_max_ms": 1,
    "margin_p50_ms": 1,
    "margin_p5_ms": 1,
    "margin_min_ms": 1,
    "mean_tps": 2,
    "std_tps": 2,
    "tput_user": 2,
    "tps_decode_throughput": 1,
    "tps_input_throughput": 1,
    "tps_output_throughput": 1,
    "tps_total_throughput": 1,
    "tps_prefill_throughput": 1,
    "request_throughput": 3,
    "throughput_rps": 3,
    "million_chars_per_hour": 2,
    "average_concurrency": 2,
    "average_chunks": 1,
    "total_token_throughput": 2,
    "requests_duration": 2,
    "average_duration": 2,
    "max_duration": 2,
    "avg_duration": 2,
    "target_time": 2,
    "inference_steps_per_second": 1,
    "elapsed_seconds": 2,
    "fid_score": 2,
    "average_clip": 4,
    "deviation_clip_score": 4,
    "same_seed_ssim": 4,
    "diff_params_ssim": 4,
    "tput_decode": 1,
    "tput_prefill": 1,
    "rtr": 3,
    "wer": 4,
    "audio_duration": 2,
    "acceptance_rate": 3,
    "mean_accepted_length": 2,
    "p95_ttft_ms": 1,
    "p95_tpot_ms": 1,
    "p95_e2el_ms": 1,
    "p99_e2el_ms": 1,
    "output_throughput": 2,
}

# Footnote glossary. Looked up by raw key. Only add entries for terms
# that aren't already obvious from the display name itself.
EXPLANATIONS: Dict[str, str] = {
    "input_sequence_length": "Input Sequence Length (tokens)",
    "output_sequence_length": "Output Sequence Length (tokens)",
    "max_con": "number of concurrent requests (batch size)",
    "num_requests": "total number of requests (sample size, N)",
    "mean_ttft_ms": "Time To First Token (ms)",
    "mean_tpot_ms": "Time Per Output Token (ms)",
    "mean_tps": "Throughput per user (TPS)",
    "tps_decode_throughput": "Throughput for output tokens, across all users (TPS)",
    "tps_input_throughput": "Throughput for input (prefill) tokens, across all users (TPS)",
    "tps_output_throughput": "Throughput for output (decode) tokens, across all users (TPS)",
    "tps_total_throughput": "Throughput for input + output tokens, across all users (TPS)",
    "tps_prefill_throughput": "Throughput for prefill tokens (TPS)",
    "mean_e2el_ms": "End-to-End Latency (ms)",
    "request_throughput": "Request Throughput (RPS)",
}

# Per-section footnotes, looked up by ``Block.kind`` and appended below
# the rendered table(s). Carries over the methodology notes that the v1
# report stack emitted (eval GPU-reference note, benchmark mean-column
# note). Kinds without an entry render footnote-free.
_BENCHMARK_MEAN_NOTE = (
    "Note: Columns without a percentile label (e.g. P50, P95, P99) report "
    "the mean value across the benchmark run."
)

_EVALS_FOOTNOTE = (
    "Note: The ratio to published scores defines if eval ran roughly "
    "correctly, as the exact methodology of the model publisher cannot "
    "always be reproduced. For this reason the accuracy check is based "
    "first on being equivalent to the GPU reference within a +/- "
    "tolerance. If a value GPU reference is not available, the accuracy "
    "check is based on the direct ratio to the published score."
)

_SPEC_DECODE_FOOTNOTE = (
    f"{_BENCHMARK_MEAN_NOTE}\n\n"
    "Note: Throughput columns (Output Token Throughput, Total Token "
    "Throughput) are time-averaged over the full benchmark duration and "
    "are therefore influenced by prefill performance.\n\n"
    "Note: Near-constant TPOT across tasks is the expected behaviour; the "
    "one known exception is that TPOT increases with the concurrency "
    "factor."
)

FOOTNOTES: Dict[str, str] = {
    "evals": _EVALS_FOOTNOTE,
    "vllm": _BENCHMARK_MEAN_NOTE,
    "aiperf": _BENCHMARK_MEAN_NOTE,
    "genai_perf": _BENCHMARK_MEAN_NOTE,
    "guidellm": _BENCHMARK_MEAN_NOTE,
    "aiperf_spec_decode": _SPEC_DECODE_FOOTNOTE,
}


def display_name(raw_key: str) -> str:
    """Translate a raw data key to its display header, or fall back."""
    return DISPLAY_NAMES.get(raw_key, raw_key)


def decimal_places(raw_key: str) -> int | None:
    """Per-key float precision, or None when the default formatter applies."""
    return DECIMAL_PLACES.get(raw_key)


_UNIT_SUFFIX = re.compile(r"\s*\([^)]*\)\s*$")
_CHECK_SUFFIX = "_check"
_RATIO_SUFFIX = "_ratio"


def _base_display(raw_key: str) -> str:
    return _UNIT_SUFFIX.sub("", display_name(raw_key))


def target_checks_header(col: str) -> str:
    if col == "name":
        return "Tier"
    if col.endswith(_CHECK_SUFFIX):
        return f"{_base_display(col[: -len(_CHECK_SUFFIX)])} Check"
    if col.endswith(_RATIO_SUFFIX):
        return f"{_base_display(col[: -len(_RATIO_SUFFIX)])} Ratio"
    return f"{_base_display(col)} Target"


__all__ = [
    "DISPLAY_NAMES",
    "DECIMAL_PLACES",
    "EXPLANATIONS",
    "FOOTNOTES",
    "display_name",
    "decimal_places",
    "target_checks_header",
]
