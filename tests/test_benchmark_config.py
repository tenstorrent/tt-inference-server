#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import importlib
import sys
from dataclasses import replace
from typing import Iterable, List, Optional, Set, Tuple

import pytest

from workflows.model_spec import (
    MODEL_SPEC_CATALOG_FILES,
    _MODEL_SPECS_DIR,
    get_model_spec_map,
    load_templates_from_yaml,
)
from workflows.utils_report import BenchmarkTaskParams, BenchmarkTaskParamsCNN
from workflows.workflow_types import DeviceTypes, ModelType

# Benchmark configs are generated for models *under test*, and tt-inference's
# run.py always runs with --dev-mode in CI (MODEL_SPECS_ENV=dev), so nightly /
# weekly benchmarks resolve their specs from the dev catalog -- not prod, which
# only holds released models. Resolve the fixtures here from dev for the same
# reason (e.g. gemma-3-4b-it is a dev-only VLM, never released to prod).
MODEL_SPECS = get_model_spec_map(
    [
        template
        for fname in MODEL_SPEC_CATALOG_FILES
        for template in load_templates_from_yaml(
            _MODEL_SPECS_DIR / "dev" / fname, env="dev"
        )
    ]
)


def _find_model_id(
    *, model_name: str, device: DeviceTypes, impl_name: Optional[str] = None
) -> str:
    for model_id, spec in MODEL_SPECS.items():
        if spec.model_name != model_name:
            continue
        if spec.device_type != device:
            continue
        if impl_name is not None and spec.impl.impl_name != impl_name:
            continue
        return model_id
    raise AssertionError(
        f"Could not find model_id for model_name={model_name!r}, device={device}, impl_name={impl_name!r}"
    )


def _import_benchmark_config(monkeypatch):
    # benchmark_config optionally skips sweeps based on ONLY_BENCHMARK_TARGETS.
    # We want sweeps enabled here.
    #
    # NOTE: bool(os.getenv("ONLY_BENCHMARK_TARGETS")) treats any non-empty string
    # as True (including "0"), so we must *unset* the env var.
    monkeypatch.delenv("ONLY_BENCHMARK_TARGETS", raising=False)

    module_name = "reference_config.benchmarking.benchmark_config"
    if module_name in sys.modules:
        return importlib.reload(sys.modules[module_name])
    return importlib.import_module(module_name)


def _allowed_max_concurrency(
    *, isl: int, osl: int, max_context: int, model_max_concurrency: int
) -> int:
    total_seq_len = isl + osl
    if total_seq_len > max_context:
        return 1
    return min(max_context // total_seq_len, model_max_concurrency)


def _extract_sweep_triplets(
    sweep_params: Iterable, *, include_images: bool = True
) -> List[Tuple[int, int, int]]:
    triplets: Set[Tuple[int, int, int]] = set()
    for p in sweep_params:
        # CNN / audio / embedding sweeps may not have isl/osl at all
        if p.isl is None or p.osl is None or p.max_concurrency is None:
            continue
        if not include_images and getattr(p, "task_type", "text") == "image":
            continue
        triplets.add((int(p.isl), int(p.osl), int(p.max_concurrency)))
    return sorted(triplets)


@pytest.mark.parametrize(
    "model_name,device,expect_image_sweeps",
    [
        ("Qwen3-8B", DeviceTypes.N150, False),
        ("gemma-3-4b-it", DeviceTypes.N150, True),
    ],
)
def test_benchmark_configs_selected_models_print_sweeps(
    monkeypatch, model_name: str, device: DeviceTypes, expect_image_sweeps: bool
):
    benchmark_config = _import_benchmark_config(monkeypatch)

    model_id = _find_model_id(
        model_name=model_name, device=device, impl_name="tt-transformers"
    )
    config = benchmark_config.get_benchmark_config(MODEL_SPECS[model_id])
    assert config.model_id == model_id
    assert len(config.tasks) == 3  # perf_reference + sweeps + structured_output

    perf_ref_task = config.tasks[0]
    sweep_task = config.tasks[1]

    assert device in perf_ref_task.param_map
    assert device in sweep_task.param_map
    assert isinstance(sweep_task.param_map[device], list)
    assert len(sweep_task.param_map[device]) > 0

    model_spec = MODEL_SPECS[model_id]
    max_context = model_spec.device_model_spec.max_context
    model_max_concurrency = model_spec.device_model_spec.max_concurrency

    # Validate that text sweep params never exceed context/model limits.
    for p in sweep_task.param_map[device]:
        if p.isl is None or p.osl is None or p.max_concurrency is None:
            continue
        if getattr(p, "task_type", "text") != "text":
            continue
        allowed = _allowed_max_concurrency(
            isl=p.isl,
            osl=p.osl,
            max_context=max_context,
            model_max_concurrency=model_max_concurrency,
        )
        assert p.max_concurrency <= allowed

    # Spot-check concurrency capping for a couple of representative pairs on Qwen3-8B
    if model_name == "Qwen3-8B":
        sweep_params = sweep_task.param_map[device]
        pairs_to_expected = {
            (128, 128): [1, 32],
            (65536, 128): [],
        }
        for (isl, osl), expected_concurrency in pairs_to_expected.items():
            got = sorted(
                p.max_concurrency
                for p in sweep_params
                if p.isl == isl
                and p.osl == osl
                and getattr(p, "task_type", "text") == "text"
            )
            assert got == expected_concurrency

    # For VLMs, confirm we actually got image sweeps and that they are capped properly
    if expect_image_sweeps:
        image_params = [
            p
            for p in sweep_task.param_map[device]
            if getattr(p, "task_type", "text") == "vlm"
        ]
        assert len(image_params) > 0

        for p in image_params:
            # gemma-3 vision tokens are fixed at 256 per image (see calculate_vision_tokens)
            vision_tokens = 256 * int(p.images_per_prompt or 0)
            total_seq_len = int(p.isl) + int(p.osl) + vision_tokens
            if total_seq_len > max_context:
                allowed = 1
            else:
                allowed = min(max_context // total_seq_len, model_max_concurrency)
            assert int(p.max_concurrency) <= int(allowed)

    # Print all (isl, osl, concurrency) combinations for visibility when running with `pytest -s`.
    triplets = _extract_sweep_triplets(
        sweep_task.param_map[device], include_images=expect_image_sweeps
    )
    print(f"\nModel: {model_name} ({model_id}) device={device.name}")
    print("isl,osl,max_concurrency:")
    for isl, osl, c in triplets:
        print(f"{isl},{osl},{c}")


@pytest.mark.parametrize(
    "model_name,device",
    [
        ("Qwen3-8B", DeviceTypes.N150),
        ("gemma-3-4b-it", DeviceTypes.N150),
    ],
)
def test_select_smoke_test_benchmark_config(
    monkeypatch, model_name: str, device: DeviceTypes
):
    benchmark_config = _import_benchmark_config(monkeypatch)
    model_id = _find_model_id(
        model_name=model_name, device=device, impl_name="tt-transformers"
    )

    config = benchmark_config.get_benchmark_config(MODEL_SPECS[model_id])
    smoke_config = benchmark_config.select_smoke_test_benchmark_config(config, device)

    assert smoke_config.model_id == config.model_id
    assert len(smoke_config.tasks) == 1
    assert smoke_config.tasks[0].param_map[device] == config.tasks[0].param_map[device]


def test_select_smoke_test_benchmark_config_adds_smoke_pair_without_targets(
    monkeypatch,
):
    benchmark_config = _import_benchmark_config(monkeypatch)

    perf_task = benchmark_config.BenchmarkTask(param_map={DeviceTypes.N150: []})
    sweep_task = benchmark_config.BenchmarkTask(
        param_map={
            DeviceTypes.N150: [
                BenchmarkTaskParams(
                    isl=128,
                    osl=128,
                    max_concurrency=32,
                    num_prompts=256,
                )
            ]
        }
    )
    config = benchmark_config.BenchmarkConfig(
        model_id="smoke-test-model",
        tasks=[perf_task, sweep_task],
    )

    smoke_config = benchmark_config.select_smoke_test_benchmark_config(
        config, DeviceTypes.N150
    )

    assert len(smoke_config.tasks) == 1
    smoke_sweep_params = smoke_config.tasks[0].param_map[DeviceTypes.N150]
    assert len(smoke_sweep_params) == 1
    assert (
        smoke_sweep_params[0].isl,
        smoke_sweep_params[0].osl,
    ) == benchmark_config.SMOKE_TEST_BENCHMARK_PAIR
    assert smoke_sweep_params[0].max_concurrency == 1
    assert smoke_sweep_params[0].num_prompts == benchmark_config.get_num_prompts(
        *benchmark_config.SMOKE_TEST_BENCHMARK_PAIR, 1
    )
    assert getattr(smoke_sweep_params[0], "task_type", "text") == "text"


def test_select_smoke_test_benchmark_config_skips_rows_without_targets(
    monkeypatch,
):
    benchmark_config = _import_benchmark_config(monkeypatch)

    # Informational perf-reference rows (no targets) must not become the smoke
    # test: MiniMax-M3's long-context rows would run ~63M input tokens.
    perf_task = benchmark_config.BenchmarkTask(
        param_map={
            DeviceTypes.N150: [
                BenchmarkTaskParams(
                    isl=262144, osl=1024, max_concurrency=62, num_prompts=62
                )
            ]
        }
    )
    sweep_task = benchmark_config.BenchmarkTask(
        param_map={
            DeviceTypes.N150: [
                BenchmarkTaskParams(
                    isl=128, osl=128, max_concurrency=32, num_prompts=256
                )
            ]
        }
    )
    config = benchmark_config.BenchmarkConfig(
        model_id="smoke-test-model",
        tasks=[perf_task, sweep_task],
    )

    smoke_config = benchmark_config.select_smoke_test_benchmark_config(
        config, DeviceTypes.N150
    )

    smoke_params = smoke_config.tasks[0].param_map[DeviceTypes.N150]
    assert len(smoke_params) == 1
    assert (
        smoke_params[0].isl,
        smoke_params[0].osl,
    ) == benchmark_config.SMOKE_TEST_BENCHMARK_PAIR
    assert smoke_params[0].max_concurrency == 1


def test_get_benchmark_config_uses_runtime_spec_even_when_model_id_collides(
    monkeypatch,
):
    benchmark_config = _import_benchmark_config(monkeypatch)

    source_id = _find_model_id(
        model_name="Qwen3-8B", device=DeviceTypes.N150, impl_name="tt-transformers"
    )
    source_spec = MODEL_SPECS[source_id]
    runtime_spec = replace(
        source_spec,
        device_model_spec=replace(
            source_spec.device_model_spec,
            max_context=256,
            max_concurrency=32,
        ),
    )

    config = benchmark_config.get_benchmark_config(runtime_spec)

    assert config.model_id == source_id
    assert len(config.tasks) == 3
    assert runtime_spec.device_type in config.tasks[0].param_map
    assert config.tasks[0].param_map[runtime_spec.device_type]

    sweep_task = config.tasks[1]
    sweep_params = sweep_task.param_map[runtime_spec.device_type]
    assert [
        p.max_concurrency
        for p in sweep_params
        if p.isl == 128 and p.osl == 128 and getattr(p, "task_type", "text") == "text"
    ] == [1]
    assert not [
        p
        for p in sweep_params
        if p.isl == 128 and p.osl == 1024 and getattr(p, "task_type", "text") == "text"
    ]


def test_select_smoke_test_benchmark_config_skips_non_text_sweeps(monkeypatch):
    benchmark_config = _import_benchmark_config(monkeypatch)

    perf_task = benchmark_config.BenchmarkTask(param_map={DeviceTypes.N150: []})
    sweep_task = benchmark_config.BenchmarkTaskCNN(
        param_map={DeviceTypes.N150: [BenchmarkTaskParamsCNN(num_eval_runs=5)]}
    )
    config = benchmark_config.BenchmarkConfig(
        model_id="smoke-test-model",
        tasks=[perf_task, sweep_task],
    )

    smoke_config = benchmark_config.select_smoke_test_benchmark_config(
        config, DeviceTypes.N150
    )

    assert smoke_config.tasks == []


def test_get_num_prompts_min_floor(monkeypatch):
    benchmark_config = _import_benchmark_config(monkeypatch)

    # High-ISL point: base is 1x concurrency (=64); the floor raises it to 256.
    assert benchmark_config.get_num_prompts(245760, 128, 64) == 64
    assert benchmark_config.get_num_prompts(245760, 128, 64, min_num_prompts=256) == 256

    # Low-ISL point: base is 8x concurrency (=512), already above the floor.
    assert benchmark_config.get_num_prompts(128, 128, 64) == 512
    assert benchmark_config.get_num_prompts(128, 128, 64, min_num_prompts=256) == 512

    # The floor never lowers a base count that already exceeds it.
    assert (
        benchmark_config.get_num_prompts(245760, 128, 512, min_num_prompts=256) == 512
    )


def _make_super_cluster_runtime_spec():
    source_id = _find_model_id(
        model_name="Qwen3-8B", device=DeviceTypes.N150, impl_name="tt-transformers"
    )
    source_spec = MODEL_SPECS[source_id]
    return source_id, replace(
        source_spec,
        device_type=DeviceTypes.SUPER_CLUSTER,
        device_model_spec=replace(
            source_spec.device_model_spec,
            device=DeviceTypes.SUPER_CLUSTER,
            max_context=262144,  # 256K, matching Kimi's SUPER_CLUSTER spec
            max_concurrency=64,
        ),
    )


def test_super_cluster_sweep_enforces_min_num_prompts(monkeypatch):
    benchmark_config = _import_benchmark_config(monkeypatch)

    _, runtime_spec = _make_super_cluster_runtime_spec()
    config = benchmark_config.get_benchmark_config(runtime_spec)

    sweep_params = config.tasks[1].param_map[DeviceTypes.SUPER_CLUSTER]
    text_params = [p for p in sweep_params if getattr(p, "task_type", "text") == "text"]
    assert text_params

    floor = (
        benchmark_config.SUPER_CLUSTER_MIN_NUM_PROMPTS_BATCH_MULTIPLE
        * runtime_spec.device_model_spec.max_concurrency
    )

    for p in text_params:
        # A sweep point must never issue fewer prompts than its concurrency.
        assert p.num_prompts >= p.max_concurrency
        # Multi-user points must honor the SUPER_CLUSTER floor.
        if p.max_concurrency > 1:
            assert p.num_prompts >= floor

    # Single-user latency points use the normal length-based count (1-8);
    # applying the throughput floor here would waste hundreds of serial requests.
    single_user = [p for p in text_params if p.max_concurrency == 1]
    assert single_user
    for p in single_user:
        assert p.num_prompts == benchmark_config.get_num_prompts(p.isl, p.osl, 1)
        assert p.num_prompts < floor

    # The high-ISL extension points must be present and respect the floor
    # (their base 1x concurrency count would otherwise fall well below it).
    high_isl = [p for p in text_params if p.isl >= 196608 and p.max_concurrency > 1]
    assert high_isl
    for p in high_isl:
        assert p.num_prompts >= floor


def test_non_super_cluster_sweep_has_no_min_num_prompts_floor(monkeypatch):
    benchmark_config = _import_benchmark_config(monkeypatch)

    model_id = _find_model_id(
        model_name="Qwen3-8B", device=DeviceTypes.N150, impl_name="tt-transformers"
    )
    config = benchmark_config.get_benchmark_config(MODEL_SPECS[model_id])

    sweep_params = config.tasks[1].param_map[DeviceTypes.N150]
    text_params = [p for p in sweep_params if getattr(p, "task_type", "text") == "text"]
    assert text_params

    # num_prompts must match the unfloored helper for a non-SUPER_CLUSTER device.
    for p in text_params:
        assert p.num_prompts == benchmark_config.get_num_prompts(
            p.isl, p.osl, p.max_concurrency
        )

    # At least one point falls below the SUPER_CLUSTER floor (e.g. the
    # concurrency=1 sweep points), proving the floor is not applied here.
    spec_max_concurrency = MODEL_SPECS[model_id].device_model_spec.max_concurrency
    super_cluster_floor = (
        benchmark_config.SUPER_CLUSTER_MIN_NUM_PROMPTS_BATCH_MULTIPLE
        * spec_max_concurrency
    )
    assert any(p.num_prompts < super_cluster_floor for p in text_params)


def test_vision_tokens_per_image_follow_the_model_family():
    """Fixed-token families route by name: medgemma-4b-it keeps the Gemma 3 rule
    (its name contains 'gemma-4b', not the 'gemma-4-' family prefix)."""
    from reference_config.benchmarking.benchmark_config import calculate_vision_tokens

    assert calculate_vision_tokens(896, 896, 1, "google/medgemma-4b-it") == 256
    assert calculate_vision_tokens(896, 896, 1, "google/medgemma-27b-it") == 256
    assert calculate_vision_tokens(896, 896, 1, "google/gemma-3-27b-it") == 256
    for repo in (
        "google/gemma-4-31B-it",
        "google/gemma-4-12B-it",
        "google/gemma-4-26B-A4B-it",
    ):
        assert calculate_vision_tokens(896, 896, 2, repo) == 560, repo


def _super_cluster_spec(max_context: int, max_concurrency: int = 64):
    _, spec = _make_super_cluster_runtime_spec()
    return replace(
        spec,
        device_model_spec=replace(
            spec.device_model_spec,
            max_context=max_context,
            max_concurrency=max_concurrency,
        ),
    )


def _text_sweep(config):
    return [
        p
        for p in config.tasks[1].param_map[DeviceTypes.SUPER_CLUSTER]
        if getattr(p, "task_type", "text") == "text"
    ]


def test_super_cluster_sweep_reaches_1m_only_with_a_1m_context(monkeypatch):
    benchmark_config = _import_benchmark_config(monkeypatch)
    one_m = 1024000 - 128

    full = _text_sweep(
        benchmark_config.get_benchmark_config(_super_cluster_spec(1048576))
    )
    assert max(p.isl for p in full) == one_m

    short = _text_sweep(
        benchmark_config.get_benchmark_config(_super_cluster_spec(262144))
    )
    assert max(p.isl for p in short) == 256000 - 128


def test_max_concurrency_env_caps_the_sweep(monkeypatch):
    benchmark_config = _import_benchmark_config(monkeypatch)
    spec = _super_cluster_spec(1048576)

    monkeypatch.setenv("BENCHMARK_MAX_CONCURRENCY", "1")
    sweep = _text_sweep(benchmark_config.get_benchmark_config(spec))
    assert sweep
    assert {p.max_concurrency for p in sweep} == {1}
    assert {p.isl for p in sweep} >= {128, 131072, 1024000 - 128}

    # A cap above the spec's max_concurrency leaves the spec's value.
    monkeypatch.setenv("BENCHMARK_MAX_CONCURRENCY", "1000")
    sweep = _text_sweep(benchmark_config.get_benchmark_config(spec))
    assert max(p.max_concurrency for p in sweep) == 64


@pytest.mark.parametrize("value", ["0", "-2", "one"])
def test_max_concurrency_env_rejects_non_positive_values(monkeypatch, value):
    benchmark_config = _import_benchmark_config(monkeypatch)
    monkeypatch.setenv("BENCHMARK_MAX_CONCURRENCY", value)
    with pytest.raises(ValueError, match="BENCHMARK_MAX_CONCURRENCY"):
        benchmark_config.get_benchmark_config(_super_cluster_spec(262144))


def test_concurrency_sweeps_add_powers_of_two_under_the_cap(monkeypatch):
    benchmark_config = _import_benchmark_config(monkeypatch)
    spec = _super_cluster_spec(262144, max_concurrency=64)
    monkeypatch.setenv("BENCHMARK_MAX_CONCURRENCY", "8")

    config = benchmark_config.get_benchmark_config(spec)
    swept = benchmark_config.apply_concurrency_sweeps(
        config, spec, DeviceTypes.SUPER_CLUSTER
    )

    assert swept.tasks[0] == config.tasks[0]
    by_shape = {}
    for p in _text_sweep(swept):
        by_shape.setdefault((p.isl, p.osl), set()).add(p.max_concurrency)
    assert by_shape[(128, 128)] == {1, 2, 4, 8}
    assert all(max(c) <= 8 for c in by_shape.values())


def test_max_concurrency_env_leaves_out_reference_rows_above_it(monkeypatch):
    """A reference row keeps the concurrency its targets were measured at."""
    benchmark_config = _import_benchmark_config(monkeypatch)

    def reference_rows(spec):
        rows = benchmark_config.get_benchmark_config(spec).tasks[0].param_map
        return rows[spec.device_type]

    spec = next(
        s
        for s in MODEL_SPECS.values()
        if s.model_type == ModelType.LLM
        and {1} < {p.max_concurrency for p in reference_rows(s)}
    )
    uncapped = reference_rows(spec)

    monkeypatch.setenv("BENCHMARK_MAX_CONCURRENCY", "1")
    capped = reference_rows(spec)
    assert capped == [p for p in uncapped if p.max_concurrency == 1]


def test_sweep_stops_at_a_model_s_input_ceiling(monkeypatch):
    benchmark_config = _import_benchmark_config(monkeypatch)
    spec = replace(_super_cluster_spec(1048576), model_name="Kimi-K3.1-Pro")

    sweep = _text_sweep(benchmark_config.get_benchmark_config(spec))
    assert max(p.isl for p in sweep) == 1014784  # not the shared 1,023,872 point


def test_reference_rows_are_all_kept_without_the_cap(monkeypatch):
    """Rows without isl/osl can sit above the spec's max_concurrency."""
    benchmark_config = _import_benchmark_config(monkeypatch)
    for spec in MODEL_SPECS.values():
        rows = benchmark_config.get_benchmark_config(spec).tasks[0].param_map
        assert len(rows[spec.device_type]) == len(spec.device_model_spec.perf_reference)


def test_gemma4_default_entries_gate_at_their_max_users():
    """Every default Gemma 4 dev entry on the Blackhole QB2 and Galaxy resolves benchmark gating rows
    (get_perf_reference keys them by the entry's data_parallel_size), and its multi-user rows run at the entry's
    max users."""
    specs = [
        spec
        for spec in MODEL_SPECS.values()
        if spec.hf_model_repo.startswith("google/gemma-4-")
        and spec.device_type in (DeviceTypes.P300X2, DeviceTypes.BLACKHOLE_GALAXY)
        and spec.device_model_spec.default_impl
    ]
    assert len(specs) == 6, sorted(spec.model_id for spec in specs)
    for spec in specs:
        dms = spec.device_model_spec
        rows = [t for t in dms.perf_reference if t.task_type == "text"]
        assert rows, (
            f"{spec.model_id}: no gating rows resolve for data_parallel_size "
            f"{dms.vllm_args.get('data_parallel_size')}"
        )
        multi = {t.max_concurrency for t in rows if t.max_concurrency > 1}
        assert multi == {dms.max_concurrency}, (
            f"{spec.model_id}: multi-user rows at {multi}, max users {dms.max_concurrency}"
        )


def test_isl_osl_pairs_env_replaces_the_sweep_pairs(monkeypatch):
    benchmark_config = _import_benchmark_config(monkeypatch)
    spec = _super_cluster_spec(1048576)
    monkeypatch.setenv(
        "BENCHMARK_ISL_OSL_PAIRS", "8192:128, 32768:128,131072:128,524160:128"
    )

    sweep = _text_sweep(benchmark_config.get_benchmark_config(spec))

    assert {(p.isl, p.osl) for p in sweep} == {
        (8192, 128),
        (32768, 128),
        (131072, 128),
        (524160, 128),
    }
    assert {p.max_concurrency for p in sweep} == {1, 64}


def test_isl_osl_pairs_env_still_leaves_out_what_the_context_cannot_hold(monkeypatch):
    benchmark_config = _import_benchmark_config(monkeypatch)
    monkeypatch.setenv("BENCHMARK_ISL_OSL_PAIRS", "8192:128,524160:128")

    sweep = _text_sweep(
        benchmark_config.get_benchmark_config(_super_cluster_spec(262144))
    )

    assert {(p.isl, p.osl) for p in sweep} == {(8192, 128)}


def test_concurrencies_env_replaces_one_and_max(monkeypatch):
    benchmark_config = _import_benchmark_config(monkeypatch)
    spec = _super_cluster_spec(1048576, max_concurrency=64)
    monkeypatch.setenv("BENCHMARK_ISL_OSL_PAIRS", "8192:128,524160:128")
    # 224 is above the spec's 64 and is run as given: the list is the operator's choice.
    monkeypatch.setenv("BENCHMARK_CONCURRENCIES", "8, 1,224,8")

    sweep = _text_sweep(benchmark_config.get_benchmark_config(spec))

    assert _extract_sweep_triplets(sweep) == [
        (8192, 128, 1),
        (8192, 128, 8),
        (8192, 128, 224),
        (524160, 128, 1),
        (524160, 128, 8),
        (524160, 128, 224),
    ]
    by_shape = {(p.isl, p.max_concurrency): p.num_prompts for p in sweep}
    # One user sends the plain multiple; more users keep the SUPER_CLUSTER floor of two spec batches.
    assert by_shape[(8192, 1)] == 2
    assert by_shape[(524160, 1)] == 1
    assert by_shape[(524160, 8)] == 128
    assert by_shape[(8192, 224)] == 448
    assert by_shape[(524160, 224)] == 224


def test_concurrencies_env_alone_keeps_the_standard_pairs(monkeypatch):
    benchmark_config = _import_benchmark_config(monkeypatch)
    spec = _super_cluster_spec(262144)
    monkeypatch.setenv("BENCHMARK_CONCURRENCIES", "4")

    sweep = _text_sweep(benchmark_config.get_benchmark_config(spec))

    assert {p.max_concurrency for p in sweep} == {4}
    assert {p.isl for p in sweep} >= {128, 131072, 256000 - 128}


@pytest.mark.parametrize(
    "name,value",
    [
        ("BENCHMARK_ISL_OSL_PAIRS", "8192"),
        ("BENCHMARK_ISL_OSL_PAIRS", "8192:128,x:128"),
        ("BENCHMARK_ISL_OSL_PAIRS", "0:128"),
        ("BENCHMARK_ISL_OSL_PAIRS", "8192:0"),
        ("BENCHMARK_ISL_OSL_PAIRS", ","),
        ("BENCHMARK_CONCURRENCIES", "1,eight"),
        ("BENCHMARK_CONCURRENCIES", "0"),
        ("BENCHMARK_CONCURRENCIES", ","),
    ],
)
def test_sweep_grid_envs_reject_bad_values(monkeypatch, name, value):
    benchmark_config = _import_benchmark_config(monkeypatch)
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        benchmark_config.get_benchmark_config(_super_cluster_spec(262144))
