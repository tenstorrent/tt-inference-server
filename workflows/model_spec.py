# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

from __future__ import annotations

import json
import os
import re
import yaml
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Tuple, Union

from workflows.utils import (
    get_repo_root_path,
    get_version,
    parse_commits_from_docker_image,
    parse_image_version,
)
from workflows.utils_report import BenchmarkTaskParams, PerformanceTarget
from workflows.workflow_types import (
    DeviceTypes,
    InferenceEngine,
    ModelStatusTypes,
    ModelType,
    VersionMode,
    WorkflowType,
)

if TYPE_CHECKING:
    from workflows.runtime_config import RuntimeConfig

VERSION = get_version()
MODEL_SPECS_SCHEMA_VERSION = "0.1.0"


def generate_docker_tag(
    version: Optional[str],
    tt_metal_commit: Optional[str],
    vllm_commit: Optional[str],
) -> str:
    if version is None or tt_metal_commit is None:
        raise ValueError(
            "Cannot generate docker tag: version and tt_metal_commit are required"
        )
    max_tag_len = 12
    if vllm_commit:
        return f"{version}-{tt_metal_commit[:max_tag_len]}-{vllm_commit[:max_tag_len]}"
    else:
        return f"{version}-{tt_metal_commit[:max_tag_len]}"


def generate_code_link(repo_url: str, revision: Optional[str], code_path: str) -> str:
    """``code_path`` at ``revision`` of ``repo_url`` (see ``ImplSpec.source_revision``)."""
    if revision is None:
        raise ValueError("Cannot generate code link: revision is None")
    return f"{repo_url}/tree/{revision}/{code_path}"


# Implementations whose code lives in tenstorrent/agentic-models are served by the vLLM
# server image that repository builds, not by the image built from this one. A release
# publishes that image under its own package, so the two never share a name.
AGENTIC_MODELS_REPO_URL = "https://github.com/tenstorrent/agentic-models"
AGENTIC_MODELS_RELEASE_IMAGE = (
    "ghcr.io/tenstorrent/tt-inference-server/agentic-models-vllm-server"
)


def is_agentic_models_impl(impl: Optional["ImplSpec"]) -> bool:
    """Whether an implementation's code lives in tenstorrent/agentic-models."""
    return impl is not None and impl.repo_url == AGENTIC_MODELS_REPO_URL


def generate_default_docker_link(
    version: Optional[str],
    tt_metal_commit: Optional[str],
    vllm_commit: Optional[str],
    inference_engine: str = "",
    multihost: bool = False,
    impl: Optional["ImplSpec"] = None,
) -> str:
    _default_docker_tag = generate_docker_tag(version, tt_metal_commit, vllm_commit)
    if is_agentic_models_impl(impl):
        if not vllm_commit:
            raise ValueError(
                "Cannot generate docker link: an agentic-models implementation is "
                "served by a vLLM image, vllm_commit is required"
            )
        return f"{AGENTIC_MODELS_RELEASE_IMAGE}:{_default_docker_tag}"
    if vllm_commit is not None:
        if multihost:
            _default_docker_repo = "ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-multihost-ubuntu-22.04-amd64"
        else:
            _default_docker_repo = "ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64"
    elif inference_engine == "forge":
        _default_docker_repo = "ghcr.io/tenstorrent/tt-media-inference-server-forge"
    else:
        _default_docker_repo = "ghcr.io/tenstorrent/tt-media-inference-server"
    return f"{_default_docker_repo}:{_default_docker_tag}"


def read_performance_reference_json() -> Dict[DeviceTypes, List[BenchmarkTaskParams]]:
    default_filepath = (
        get_repo_root_path()
        / "reference_config"
        / "benchmarking"
        / "benchmark_targets"
        / "model_performance_reference.json"
    )
    filepath = Path(os.getenv("OVERRIDE_BENCHMARK_TARGETS", default_filepath))
    assert filepath.exists(), f"Override benchmark file not found: {filepath}"
    with open(filepath, "r") as f:
        data = json.load(f)
    return data


model_performance_reference = read_performance_reference_json()


def get_perf_reference_map(
    hf_model_repo: str,
    perf_targets_map: Dict[str, float],
    impl_id: Optional[str] = None,
) -> Dict[DeviceTypes, List[BenchmarkTaskParams]]:
    perf_reference_map: Dict[DeviceTypes, List[BenchmarkTaskParams]] = {}
    model_data = model_performance_reference.get(hf_model_repo, {})

    for device_str, benchmarks in model_data.items():
        device_type = DeviceTypes.from_string(device_str)

        params_list: List[BenchmarkTaskParams] = []

        for bench in benchmarks:
            # Measured references can differ between implementations of one
            # checkpoint. Unscoped entries retain their shared legacy behavior.
            if bench.get("impl") is not None and bench["impl"] != impl_id:
                continue
            # Parse performance targets under the "reference" key.
            target_dict = {}
            targets = bench.get("targets", {})
            for target_name, target_data in targets.items():
                # Create the PerformanceTarget instance.
                if target_name == "theoretical":
                    # add customer definitions: functional, complete, sellable
                    for target_key, percentage in perf_targets_map.items():
                        target_dict[target_key] = PerformanceTarget(
                            ttft_ms=target_data.get("ttft_ms") / percentage
                            if target_data.get("ttft_ms")
                            else None,
                            tput_user=target_data.get("tput_user") * percentage
                            if target_data.get("tput_user")
                            else None,
                            tput=target_data.get("tput") * percentage
                            if target_data.get("tput")
                            else None,
                        )

            # A "measured" block gates acceptance instead of the theoretical
            # ceiling: measured/theoretical is 0.35 on Galaxy and 0.48 on T3K,
            # so a "target" tier at 100% of theoretical can never pass.
            # theoretical still yields the functional/complete tiers, so the
            # ceiling stays visible. Mirrors how evals use gpu_reference_score.
            measured = targets.get("measured")
            if measured:
                target_dict["target"] = PerformanceTarget(
                    ttft_ms=measured.get("ttft_ms"),
                    tput_user=measured.get("tput_user"),
                    tput=measured.get("tput"),
                    tolerance=measured.get("tolerance", 0.05),
                )

            # Create the BenchmarkTaskParams instance.
            benchmark_task = BenchmarkTaskParams(
                data_parallel=bench.get("data_parallel"),
                isl=bench.get("isl"),
                osl=bench.get("osl"),
                max_concurrency=bench.get("max_concurrency"),
                num_prompts=bench.get("num_prompts"),
                task_type=bench.get("task_type", "text"),
                image_height=bench.get("image_height", None),
                image_width=bench.get("image_width", None),
                images_per_prompt=bench.get("images_per_prompt", None),
                targets=target_dict,
            )
            params_list.append(benchmark_task)

        perf_reference_map[device_type] = params_list
    return perf_reference_map


def scale_llm_perf_targets(
    task: BenchmarkTaskParams, data_parallel: int
) -> BenchmarkTaskParams:
    """Scale throughput metrics in performance targets by data_parallel factor."""
    scaled_targets = {}
    for target_name, target in task.targets.items():
        scaled_targets[target_name] = PerformanceTarget(
            ttft_ms=target.ttft_ms,
            tput_user=target.tput_user,
            # Concurrency is deliberately left unscaled at 1 (see below), so
            # the aggregate must not be scaled either: with one user only one
            # data-parallel group is active, so aggregate == per-user.
            tput=target.tput * data_parallel
            if target.tput and task.max_concurrency != 1
            else target.tput,
            tolerance=target.tolerance,
        )
    return BenchmarkTaskParams(
        data_parallel=task.data_parallel,
        isl=task.isl,
        osl=task.osl,
        max_concurrency=task.max_concurrency
        if task.max_concurrency == 1
        else task.max_concurrency * data_parallel,
        num_prompts=task.num_prompts,
        image_height=task.image_height,
        image_width=task.image_width,
        images_per_prompt=task.images_per_prompt,
        task_type=task.task_type,
        theoretical_ttft_ms=task.theoretical_ttft_ms,
        theoretical_tput_user=task.theoretical_tput_user,
        targets=scaled_targets,
        target_peak_perf=task.target_peak_perf,
        num_inference_steps=task.num_inference_steps,
    )


def get_perf_reference(device_model_spec, perf_reference_map):
    # Migrated to vLLM API for data parallelism
    data_parallel = device_model_spec.vllm_args.get("data_parallel_size")
    own_entries = perf_reference_map.get(device_model_spec.device, [])

    if data_parallel:
        # Prefer entries this device declares for THIS data_parallel. Their
        # targets already describe the whole device, so they are used verbatim:
        # no subdevice remap and no scaling. This keeps Galaxy numbers under
        # "galaxy" rather than silently reading (and requiring edits to) the
        # t3k row, which was the single most confusing thing about this file.
        direct = [t for t in own_entries if t.data_parallel == data_parallel]
        if direct:
            return direct

        # Legacy fallback: a Galaxy at DP=4 runs as four T3K-sized groups, so
        # read the subdevice row and scale it. Kept for models that have no
        # explicit data_parallel entries yet.
        dp_device = device_model_spec.device.get_data_parallel_subdevice(data_parallel)
        perf_reference = [
            t for t in perf_reference_map.get(dp_device, []) if t.data_parallel is None
        ]
        if perf_reference:
            perf_reference = [
                scale_llm_perf_targets(task, data_parallel) for task in perf_reference
            ]
    else:
        perf_reference = [t for t in own_entries if t.data_parallel is None]
    return perf_reference


def model_weights_to_model_name(model_weights: str) -> str:
    return Path(model_weights).name


def get_model_id(impl_name: str, model_name: str, device: str) -> str:
    # Validate that all parameters are strings
    assert isinstance(impl_name, str), (
        f"Impl name must be a string, got {type(impl_name)}"
    )
    assert isinstance(model_name, str), (
        f"Model name must be a string, got {type(model_name)}"
    )
    assert isinstance(device, str), f"Device must be a string, got {type(device)}"

    # Validate that all parameters are non-empty
    assert impl_name.strip(), "Impl name cannot be empty or whitespace-only"
    assert model_name.strip(), "Model name cannot be empty or whitespace-only"
    assert device.strip(), "Device cannot be empty or whitespace-only"

    model_id = f"id_{impl_name}_{model_name}_{device}"
    return model_id


@dataclass(frozen=True)
class ImplSpec:
    impl_id: str
    impl_name: str
    repo_url: str
    code_path: str
    # The revision of repo_url that holds code_path. None: the spec's tt_metal_commit,
    # right for an implementation in tt-metal; one in another repository sets its own.
    code_revision: Optional[str] = None

    def source_revision(
        self, tt_metal_commit: Optional[str], released: Optional[str] = None
    ) -> Optional[str]:
        """The revision source links use.

        ``released`` is the one a release recorded for an entry (a prod template's
        ``code_revision``: the commit its image was built from). Else this
        implementation's own ``code_revision``, else ``tt_metal_commit``.
        """
        return released or self.code_revision or tt_metal_commit


tt_transformers_impl = ImplSpec(
    impl_id="tt_transformers",
    impl_name="tt-transformers",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/tt_transformers",
)
llama3_70b_galaxy_impl = ImplSpec(
    impl_id="llama3_70b_galaxy",
    impl_name="llama3-70b-galaxy",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/llama3_70b_galaxy",
)
llama31_8b_qb2_impl = ImplSpec(
    impl_id="llama31_8b_qb2",
    impl_name="llama31-8b-qb2",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/llama31_8b_qb2",
)
qwen3_32b_galaxy_impl = ImplSpec(
    impl_id="qwen3_32b_galaxy",
    impl_name="qwen3-32b-galaxy",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/llama3_70b_galaxy",
)
gpt_oss_impl = ImplSpec(
    impl_id="gpt_oss",
    impl_name="gpt-oss",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/gpt_oss",
)
# gpt-oss DFlash on the plugin's speculative contract (z-lab drafter, vLLM-scheduled
# drafts); the same models/demos/gpt_oss code, a separate impl so a model spec can
# offer it next to plain decode for the same (model, device).
gpt_oss_dflash_impl = ImplSpec(
    impl_id="gpt_oss_dflash",
    impl_name="gpt-oss-dflash",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/gpt_oss",
)
deepseek_r1_galaxy_impl = ImplSpec(
    impl_id="deepseek_r1_galaxy",
    impl_name="deepseek-r1-galaxy",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/deepseek_v3",
)
whisper_impl = ImplSpec(
    impl_id="whisper",
    impl_name="whisper",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/whisper",
)
speecht5_impl = ImplSpec(
    impl_id="speecht5_tts",
    impl_name="speecht5-tts",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/experimental/speecht5_tts",
)
tt_tts_impl = ImplSpec(
    impl_id="tt_tts",
    impl_name="tt-tts",
    repo_url="https://github.com/tenstorrent/tt-inference-server",
    code_path="tt-media-server/cpp_server",
)
qwen3_tts_impl = ImplSpec(
    impl_id="qwen3_tts",
    impl_name="qwen3-tts",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/audio/qwen3_tts",
)
forge_vllm_plugin_impl = ImplSpec(
    impl_id="forge_vllm_plugin",
    impl_name="forge-vllm-plugin",
    repo_url="https://github.com/tenstorrent/tt-xla/tree/main",
    code_path="integrations/vllm_plugin",
)
tt_vllm_plugin_impl = ImplSpec(
    impl_id="tt_vllm_plugin",
    impl_name="tt-vllm-plugin",
    repo_url="https://github.com/tenstorrent/tt-inference-server/tree/dev/tt-vllm-plugin",
    code_path="tt_vllm_plugin",
)
# Distinct impl for forge SDXL so its model_id does not collide with the media
# SDXL spec (which uses tt_transformers_impl) on shared Blackhole devices.
sdxl_forge_impl = ImplSpec(
    impl_id="sdxl_forge",
    impl_name="sdxl-forge",
    repo_url="https://github.com/tenstorrent/tt-inference-server",
    code_path="tt-media-server/tt_model_runners/forge_runners/sdxl_forge_runner.py",
)
# --- Qwen3.5/3.6 on Blackhole: one tt-metal code path, several serving profiles ---
#
# All three impls below point at the SAME tt-metal code (repo_url + code_path are
# identical: models/demos/blackhole/qwen36, which serves the whole Qwen3.5/3.6
# family, text and vision, config-driven). They are NOT separate implementations.
#
# Why separate impl_id/impl_name entries then? Because a model spec is keyed by
# get_model_id() = f"id_{impl_name}_{model_name}_{device}". To offer more than one
# serving profile for the SAME (model_name, device) pair -- e.g. Qwen3.6-27B on
# P150X4 as text-only, as vision (VLM), or as batch=8 -- each profile needs a
# distinct impl_name so its model_id does not collide in the catalog. The impl_id
# is therefore a selection/name-spacing key (chosen at launch via --impl), not a
# different codebase. The per-profile differences (model_type, supported_modalities,
# vllm_args, trace_region_size, release pins, ...) live in the dev/prod *.yaml specs,
# not here.
#
# Profiles:
#   qwen36_blackhole       -> text-only (LLM). Default profile for chat/tool use;
#                             lighter trace / no mm processor. Kept even though the
#                             VLM profile could also serve text, so text-only
#                             workloads and their benchmarks/release pins stay isolated.
#   qwen36_blackhole_vlm   -> native vision (VLM); model_type=VLM, modalities
#                             text+image+video, larger trace_region for the vision tower.
qwen36_blackhole_impl = ImplSpec(
    impl_id="qwen36_blackhole",
    impl_name="qwen36-blackhole",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/blackhole/qwen36",
)
# Same tt-metal code as qwen36_blackhole; distinct impl_id only so the VLM (vision)
# spec gets its own model_id and does not collide with the text spec on the same
# (model_name, device). Selectable via --impl qwen36-blackhole-vlm.
qwen36_blackhole_vlm_impl = ImplSpec(
    impl_id="qwen36_blackhole_vlm",
    impl_name="qwen36-blackhole-vlm",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/blackhole/qwen36",
)
diffusion_gemma_impl = ImplSpec(
    impl_id="diffusion_gemma",
    impl_name="diffusion-gemma",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/experimental/diffusion_gemma",
)
training_lora_impl = ImplSpec(
    impl_id="training_lora",
    impl_name="training-lora",
    repo_url="https://github.com/tenstorrent/tt-inference-server",
    code_path="tt-media-server/tt_model_runners/forge_training_runners/training_lora_runner.py",
)
# tt-blacksmith-backed LoRA runner (CrankLLMTrainer). Distinct impl_id so it does
# not collide with the legacy `training_lora` on the same (model_name, device);
# selectable via --impl trainer-training-lora.
trainer_training_lora_impl = ImplSpec(
    impl_id="trainer_training_lora",
    impl_name="trainer-training-lora",
    repo_url="https://github.com/tenstorrent/tt-inference-server",
    code_path="tt-media-server/tt_model_runners/forge_training_runners/trainer_training_lora_runner.py",
)

quetzal_impl = ImplSpec(
    impl_id="quetzal",
    impl_name="quetzal",
    repo_url="https://github.com/tenstorrent/tt-quetzalcoatlus",
    code_path="serving",
)

# The 31B dFlash drafter (z-lab block-diffusion checkpoint) on the plugin's
# speculative contract: a non-default candidate over models/demos/gemma4 (the
# tt_transformers code path), measured by the shield release flow against the
# MTP default of the tt_transformers entries; the better one becomes the 31B
# default. Selected with --impl gemma4-dflash-contract.
gemma4_dflash_contract_impl = ImplSpec(
    impl_id="gemma4_dflash_contract",
    impl_name="gemma4-dflash-contract",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/gemma4",
)
# Dedicated Gemma 4 31B QB2 implementation from tt-metal PR #56765: a separate
# code path (models/demos/gemma4_31b_qb2, architectures TTGemma4QB2ForCausalLM),
# not a profile over models/demos/gemma4 (tt_transformers, gemma4_dflash_contract).
gemma4_31b_qb2_impl = ImplSpec(
    impl_id="gemma4_31b_qb2",
    impl_name="gemma4-31b-qb2",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/gemma4_31b_qb2",
)
gemma4_26b_a4b_qb2_impl = ImplSpec(
    impl_id="gemma4_26b_a4b_qb2",
    impl_name="gemma4-26b-a4b-qb2",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/gemma4_26b_a4b_qb2",
)
granite42_30b_qb2_impl = ImplSpec(
    impl_id="granite42_30b_qb2",
    impl_name="granite42-30b-qb2",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/granite42_30b_qb2",
)
qwen38_27b_qb2_impl = ImplSpec(
    impl_id="qwen38_27b_qb2",
    impl_name="qwen38-27b-qb2",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/qwen38_27b_qb2",
)
# Aleph-Alpha/Kolibri-1 TP4 autoport produced by the tt-model-bringup pipeline. Like
# other autoports, the code_path lives under models/autoports/ and exists only on a
# tt-metal branch (vkovacevic/kolibri-1-qb2-model), not on main.
kolibri_1_qb2_impl = ImplSpec(
    impl_id="kolibri_1_qb2",
    impl_name="kolibri-1-qb2",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/autoports/aleph_alpha_kolibri_1_bf16",
)
# tenstorrent/agentic-models main at the merge of tenstorrent/agentic-models#300, the first
# commit that holds all seven QB2 packages these impls serve (source links use it, not the
# spec's tt_metal_commit, which names a tt-metal commit).
AGENTIC_MODELS_QB2_REVISION = "3d7200253f6f5415849d02f926513517ba8febb2"
# google/gemma-4-12B-it TP4 on QB2 served from the tenstorrent/agentic-models package
# gemma_4_12b_it (architecture TTGemma4_12BQB2ForCausalLM, registered from the package's
# vllm_metadata.json through EXTRA_MODELS_DIR), produced by the tt-model-bringup pipeline.
gemma4_12b_qb2_impl = ImplSpec(
    impl_id="gemma4_12b_qb2",
    impl_name="gemma4-12b-qb2",
    repo_url="https://github.com/tenstorrent/agentic-models",
    code_path="src/agentic_models/models/gemma_4_12b_it/vllm",
    code_revision=AGENTIC_MODELS_QB2_REVISION,
)
# google/gemma-4-12B-it on one Blackhole chip (P150) from the tenstorrent/agentic-models package
# gemma_4_12b_it_p150 (architecture TTGemma4P150ForCausalLM, registered through EXTRA_MODELS_DIR),
# a separate tt-model-bringup port: one fused decode program per layer, BFP8 weights, bf16 KV.
# agentic-models #574 merge commit on main; its own revision, after the shared one.
AGENTIC_MODELS_GEMMA4_12B_P150_REVISION = "31009bba43ef5669383f69d9f891a493d68026bd"
gemma4_12b_p150_impl = ImplSpec(
    impl_id="gemma4_12b_p150",
    impl_name="gemma4-12b-p150",
    repo_url="https://github.com/tenstorrent/agentic-models",
    code_path="src/agentic_models/models/gemma_4_12b_it_p150/vllm",
    code_revision=AGENTIC_MODELS_GEMMA4_12B_P150_REVISION,
)
# C++ Blaze media server. Remote SUPER_CLUSTER catalog entries use this.
blaze_impl = ImplSpec(
    impl_id="blaze",
    impl_name="blaze",
    repo_url="https://github.com/tenstorrent/tt-inference-server",
    code_path="tt-media-server/cpp_server",
)

# IFM/K2-Horizon-7B TP4 on QB2: dedicated implementation under
# models/demos/k2_horizon_7b_qb2 (architecture TTK2HorizonForCausalLM), produced by
# the tt-model-bringup pipeline.
k2_horizon_7b_qb2_impl = ImplSpec(
    impl_id="k2_horizon_7b_qb2",
    impl_name="k2-horizon-7b-qb2",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/k2_horizon_7b_qb2",
)
# IFM/K2-Horizon-MoVA-36B-A4B TP4/EP4 on QB2 served from the tenstorrent/agentic-models package
# k2_horizon_mova_36b_a4b (architecture TTK2HorizonMoVAQB2ForCausalLM, registered from the
# package's vllm_metadata.json through EXTRA_MODELS_DIR), produced by the tt-model-bringup pipeline.
k2_horizon_mova_qb2_impl = ImplSpec(
    impl_id="k2_horizon_mova_qb2",
    impl_name="k2-horizon-mova-qb2",
    repo_url="https://github.com/tenstorrent/agentic-models",
    code_path="src/agentic_models/models/k2_horizon_mova_36b_a4b/vllm",
    code_revision=AGENTIC_MODELS_QB2_REVISION,
)

# Five QB2 (P300X2, 1x4 mesh) tt-model-bringup ports served from tenstorrent/agentic-models
# packages (src/agentic_models/models/<package>/vllm). Each registers through
# TT_MODEL_CLASS_OVERRIDES on the checkpoint's own TT-prefixed architecture (dev/llm.yaml),
# not EXTRA_MODELS_DIR.
# Qwen/Qwen3.6-35B-A3B TP4/EP4
qwen36_35b_a3b_qb2_impl = ImplSpec(
    impl_id="qwen36_35b_a3b_qb2",
    impl_name="qwen36-35b-a3b-qb2",
    repo_url="https://github.com/tenstorrent/agentic-models",
    code_path="src/agentic_models/models/qwen3_6_35b_a3b/vllm",
    code_revision=AGENTIC_MODELS_QB2_REVISION,
)
# ornith-ai/Ornith-1.5-9B TP4
ornith15_9b_qb2_impl = ImplSpec(
    impl_id="ornith15_9b_qb2",
    impl_name="ornith15-9b-qb2",
    repo_url="https://github.com/tenstorrent/agentic-models",
    code_path="src/agentic_models/models/ornith_1_5_9b/vllm",
    code_revision=AGENTIC_MODELS_QB2_REVISION,
)
# Qwen/Qwen3.6-27B TP4 (a separate code path from qwen36_blackhole)
qwen36_27b_qb2_impl = ImplSpec(
    impl_id="qwen36_27b_qb2",
    impl_name="qwen36-27b-qb2",
    repo_url="https://github.com/tenstorrent/agentic-models",
    code_path="src/agentic_models/models/qwen3_6_27b/vllm",
    code_revision=AGENTIC_MODELS_QB2_REVISION,
)
# ornith-ai/Ornith-1.5-35B-A3B TP4/EP4
ornith15_35b_a3b_qb2_impl = ImplSpec(
    impl_id="ornith15_35b_a3b_qb2",
    impl_name="ornith15-35b-a3b-qb2",
    repo_url="https://github.com/tenstorrent/agentic-models",
    code_path="src/agentic_models/models/ornith_1_5_35b_a3b/vllm",
    code_revision=AGENTIC_MODELS_QB2_REVISION,
)
# nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 TP4
nemotron35_lightning_qb2_impl = ImplSpec(
    impl_id="nemotron35_lightning_qb2",
    impl_name="nemotron35-lightning-qb2",
    repo_url="https://github.com/tenstorrent/agentic-models",
    code_path="src/agentic_models/models/nemotron_3_5_lightning_30b_a3b/vllm",
    code_revision=AGENTIC_MODELS_QB2_REVISION,
)

# Nanbeige/Nanbeige4.3-33B TP4 (dense Llama)
nanbeige43_33b_qb2_impl = ImplSpec(
    impl_id="nanbeige43_33b_qb2",
    impl_name="nanbeige43-33b-qb2",
    repo_url="https://github.com/tenstorrent/agentic-models",
    code_path="src/agentic_models/models/nanbeige_4_3_33b/vllm",
    # agentic-models #356 (merged as 6cd5b7c0): the Nanbeige package on tt-metal 37178622; its own revision, after the shared one.
    code_revision="6cd5b7c094d3bd640dfc68f9c1a26e9299d47d00",
)

# Qwen/Qwen4-35B-A3B TP2 on one p300 card (1x2 mesh): its own agentic-models package
# qwen4_35b_a3b_p300 on the standard agentic-models pins (not the QB2 4-chip Qwen4 release).
# Until the package PR merges: the PR head; after the merge: the merge commit.
AGENTIC_MODELS_QWEN4_35B_A3B_P300_REVISION = "00b78987ea9b800dd10680ee4054f7371ce9176d"
qwen4_35b_a3b_p300_impl = ImplSpec(
    impl_id="qwen4_35b_a3b_p300",
    impl_name="qwen4-35b-a3b-p300",
    repo_url="https://github.com/tenstorrent/agentic-models",
    code_path="src/agentic_models/models/qwen4_35b_a3b_p300/vllm",
    code_revision=AGENTIC_MODELS_QWEN4_35B_A3B_P300_REVISION,
)

# thinkingmachines/Inkling-2-Mini TP4 on QB2 from the tenstorrent/agentic-models package inkling_2_mini
# (vllm phase): the Astra re-bring-up, which replaces the package's scenario-2 port (agentic-models #335).
# Architecture TTInkling2ForCausalLM on the package's served directory (serve/prestart.py, run through
# metadata.served_model_dir_builder). Its own revision: until agentic-models #592 merges, the PR head;
# after the merge, the merge commit.
AGENTIC_MODELS_INKLING_REVISION = "b4460c59e6c76197b92f9e9dadb907981dadabb3"
inkling2_mini_qb2_impl = ImplSpec(
    impl_id="inkling2_mini_qb2",
    impl_name="inkling2-mini-qb2",
    repo_url="https://github.com/tenstorrent/agentic-models",
    code_path="src/agentic_models/models/inkling_2_mini/vllm",
    code_revision=AGENTIC_MODELS_INKLING_REVISION,
)

# tencent/Hy4.1-flash on QB2 (4 chips): the vllm phase of the agentic-models package hy4_1_flash (bring-up on
# tt-metal 57d4ca8d, ported to the agentic-models main pins 0c3520b3). Plain BFP4 experts, built from the public
# checkpoint on first start. Architecture TTHYV4FlashTextForCausalLM on the package's served directory
# (serve/prestart.py through metadata.served_model_dir_builder). Its own revision: until the agentic-models PR
# merges, the PR head; after the merge, the merge commit.
AGENTIC_MODELS_HY41_FLASH_REVISION = "c99edd759b2602e21adf8aad27a25d5f83c43b1b"
hy41_flash_qb2_impl = ImplSpec(
    impl_id="hy41_flash_qb2",
    impl_name="hy41-flash-qb2",
    repo_url="https://github.com/tenstorrent/agentic-models",
    code_path="src/agentic_models/models/hy4_1_flash/vllm",
    code_revision=AGENTIC_MODELS_HY41_FLASH_REVISION,
)

# google/gemma-4-12B-it TP2 on one p300 card (1x2 mesh): its own agentic-models package
# gemma_4_12b_it_p300, separate from the QB2 package gemma_4_12b_it above.
# agentic-models #575 (merged as b60ec2c4).
AGENTIC_MODELS_GEMMA4_12B_P300_REVISION = "b60ec2c4ffdc24d06a06de677c0a66023cb1fd00"
gemma4_12b_p300_impl = ImplSpec(
    impl_id="gemma4_12b_p300",
    impl_name="gemma4-12b-p300",
    repo_url="https://github.com/tenstorrent/agentic-models",
    code_path="src/agentic_models/models/gemma_4_12b_it_p300/vllm",
    code_revision=AGENTIC_MODELS_GEMMA4_12B_P300_REVISION,
)

# mistralai/NemoChonk-Nano-95B-A7B-Preview TP4 (hybrid MoE, 512 experts / 10 active)
nemochonk_nano_qb2_impl = ImplSpec(
    impl_id="nemochonk_nano_qb2",
    impl_name="nemochonk-nano-qb2",
    repo_url="https://github.com/tenstorrent/agentic-models",
    code_path="src/agentic_models/models/nemochonk_nano_95b_a7b_preview/vllm",
    # agentic-models #576 merge commit: the NemoChonk package on tt-metal 57d4ca8d; its own revision.
    code_revision="73291e32c792125d92b3995981eca379fa6a0e55",
)

# meta-models/Muse-Glimmer-1.5-30B TP4 on QB2 (dense, text decoder; DFlash-2 speculative decoding with the
# model's own drafter): the vllm phase of the agentic-models package muse_glimmer_1_5_30b, separate from the
# Muse-Glimmer-30B (1.0) impl below. Its own revision: until the agentic-models PR merges, the PR head; after
# the merge, the merge commit.
AGENTIC_MODELS_MUSE_GLIMMER15_REVISION = "e25801075be5fa64b103208b5fa4039a3f26a279"
muse_glimmer15_30b_qb2_impl = ImplSpec(
    impl_id="muse_glimmer15_30b_qb2",
    impl_name="muse-glimmer15-30b-qb2",
    repo_url="https://github.com/tenstorrent/agentic-models",
    code_path="src/agentic_models/models/muse_glimmer_1_5_30b/vllm",
    code_revision=AGENTIC_MODELS_MUSE_GLIMMER15_REVISION,
)

# meta-models/Muse-Glimmer-30B TP4 on QB2 under models/demos/muse_glimmer_30b_qb2,
# produced by the tt-model-bringup pipeline.
muse_glimmer_30b_qb2_impl = ImplSpec(
    impl_id="muse_glimmer_30b_qb2",
    impl_name="muse-glimmer-30b-qb2",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/muse_glimmer_30b_qb2",
)

# --- GLM-5.3-Flash on the Blackhole Galaxy: six serving profiles, one code path ---
#
# Same profile pattern as above: every profile points at models/demos/glm53_flash
# (the persistent stack, tt-metal PR #64931). Each fixes the stack's slot
# geometry (decode slots x context per slot) and its decode features, which one
# (model_name, device) spec cannot express (dev/llm.yaml has the details):
#   glm53-flash (default)  1 M x 8 users on the B 16 build, plain decode
#   glm53-flash-mtp        1 M x 4 users, the lone-user MTP speculative step
#   glm53-flash-mtp-mu     1 M x 16 users, the multi-user MTP steps
#   glm53-flash-1m         1 M x 8 users on the B 16 build: narrow width 4, exact
#                          prefix snapshots + host tier, the multi-user MTP
#                          steps, 4 device steps per verify
#   glm53-flash-128k       128 K x 16 users, plain decode, packed short prefills
#   glm53-flash-128k-mm    glm53-flash-128k with image input
# Selectable via --impl <impl_name>.
glm53_flash_impl = ImplSpec(
    impl_id="glm53_flash",
    impl_name="glm53-flash",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/glm53_flash",
)
glm53_flash_128k_impl = ImplSpec(
    impl_id="glm53_flash_128k",
    impl_name="glm53-flash-128k",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/glm53_flash",
)
# the 128 K profile with image input (the adapter's multimodal class): --impl glm53-flash-128k-mm
glm53_flash_128k_mm_impl = ImplSpec(
    impl_id="glm53_flash_128k_mm",
    impl_name="glm53-flash-128k-mm",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/glm53_flash",
)
# the 1 M profile with the stack's MTP speculative step (a lone greedy request; synchronous scheduling)
glm53_flash_mtp_impl = ImplSpec(
    impl_id="glm53_flash_mtp",
    impl_name="glm53-flash-mtp",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/glm53_flash",
)

# the B 16 1 M build with the multi-user MTP step (G users x (K + 1) verify rows in one launch; synchronous)
glm53_flash_mtp_mu_impl = ImplSpec(
    impl_id="glm53_flash_mtp_mu",
    impl_name="glm53-flash-mtp-mu",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/glm53_flash",
)

# the 1 M agentic-loop profile: the B 16 1 M build with narrow width 4, exact prefix snapshots + the host tier, and the
# sparse multi-user MTP steps (4 x 3, 8 x 1, a lone user's 1 x 3, and the 8-row halves 2 x 3 / 4 x 1 when the live
# users all sit on one half; the MTP state in the snapshots; synchronous)
glm53_flash_1m_impl = ImplSpec(
    impl_id="glm53_flash_1m",
    impl_name="glm53-flash-1m",
    repo_url="https://github.com/tenstorrent/tt-metal",
    code_path="models/demos/glm53_flash",
)

_IMPL_REGISTRY: Dict[str, ImplSpec] = {
    "quetzal": quetzal_impl,
    "tt_transformers": tt_transformers_impl,
    "gemma4_dflash_contract": gemma4_dflash_contract_impl,
    "gemma4_31b_qb2": gemma4_31b_qb2_impl,
    "gemma4_12b_qb2": gemma4_12b_qb2_impl,
    "gemma4_12b_p150": gemma4_12b_p150_impl,
    "gemma4_26b_a4b_qb2": gemma4_26b_a4b_qb2_impl,
    "granite42_30b_qb2": granite42_30b_qb2_impl,
    "qwen38_27b_qb2": qwen38_27b_qb2_impl,
    "kolibri_1_qb2": kolibri_1_qb2_impl,
    "k2_horizon_7b_qb2": k2_horizon_7b_qb2_impl,
    "k2_horizon_mova_qb2": k2_horizon_mova_qb2_impl,
    "qwen36_35b_a3b_qb2": qwen36_35b_a3b_qb2_impl,
    "ornith15_9b_qb2": ornith15_9b_qb2_impl,
    "qwen36_27b_qb2": qwen36_27b_qb2_impl,
    "ornith15_35b_a3b_qb2": ornith15_35b_a3b_qb2_impl,
    "nemotron35_lightning_qb2": nemotron35_lightning_qb2_impl,
    "nanbeige43_33b_qb2": nanbeige43_33b_qb2_impl,
    "qwen4_35b_a3b_p300": qwen4_35b_a3b_p300_impl,
    "inkling2_mini_qb2": inkling2_mini_qb2_impl,
    "hy41_flash_qb2": hy41_flash_qb2_impl,
    "gemma4_12b_p300": gemma4_12b_p300_impl,
    "nemochonk_nano_qb2": nemochonk_nano_qb2_impl,
    "muse_glimmer15_30b_qb2": muse_glimmer15_30b_qb2_impl,
    "muse_glimmer_30b_qb2": muse_glimmer_30b_qb2_impl,
    "glm53_flash": glm53_flash_impl,
    "glm53_flash_128k": glm53_flash_128k_impl,
    "glm53_flash_128k_mm": glm53_flash_128k_mm_impl,
    "glm53_flash_mtp": glm53_flash_mtp_impl,
    "glm53_flash_mtp_mu": glm53_flash_mtp_mu_impl,
    "glm53_flash_1m": glm53_flash_1m_impl,
    "llama3_70b_galaxy": llama3_70b_galaxy_impl,
    "llama31_8b_qb2": llama31_8b_qb2_impl,
    "qwen3_32b_galaxy": qwen3_32b_galaxy_impl,
    "gpt_oss": gpt_oss_impl,
    "gpt_oss_dflash": gpt_oss_dflash_impl,
    "deepseek_r1_galaxy": deepseek_r1_galaxy_impl,
    "whisper": whisper_impl,
    "speecht5_tts": speecht5_impl,
    "tt_tts": tt_tts_impl,
    "qwen3_tts": qwen3_tts_impl,
    "forge_vllm_plugin": forge_vllm_plugin_impl,
    "tt_vllm_plugin": tt_vllm_plugin_impl,
    "sdxl_forge": sdxl_forge_impl,
    "qwen36_blackhole": qwen36_blackhole_impl,
    "qwen36_blackhole_vlm": qwen36_blackhole_vlm_impl,
    "diffusion_gemma": diffusion_gemma_impl,
    "training_lora": training_lora_impl,
    "trainer_training_lora": trainer_training_lora_impl,
    "blaze": blaze_impl,
}


@dataclass(frozen=True)
class VersionRequirement:
    """Represents a software version requirement with a specific mode."""

    specifier: str
    mode: VersionMode


@dataclass(frozen=True)
class SystemRequirements:
    """Represents system software version requirements."""

    firmware: VersionRequirement = None
    kmd: VersionRequirement = None


@dataclass(frozen=True)
class KnownIssue:
    workflow_type: WorkflowType
    reason: str
    task_name: Optional[str] = None

    def __post_init__(self):
        if not isinstance(self.workflow_type, WorkflowType):
            coerced = WorkflowType.from_string(str(self.workflow_type))
            object.__setattr__(self, "workflow_type", coerced)

    def matches(self, workflow_type: WorkflowType, task_name: Optional[str]) -> bool:
        if self.workflow_type != workflow_type:
            return False
        if self.task_name is None:
            return True
        return task_name is not None and self.task_name == task_name


# vllm bench serve (backend, endpoint) per DeviceModelSpec.benchmark_endpoint.
BENCHMARK_ENDPOINTS = {
    "chat": ("openai-chat", "/v1/chat/completions"),
    "completions": ("openai", "/v1/completions"),
}


@dataclass(frozen=True)
class DeviceModelSpec:
    """
    Model-specific specification for a specific device.
    """

    device: DeviceTypes
    max_concurrency: int
    max_context: int
    # Explicit device KV-pool token budget for benchmark concurrency; set only when the pool is decoupled from max_context*max_num_seqs (does NOT affect max_context). None => derived from max_context.
    max_tokens_all_users_override: Optional[int] = None
    perf_targets_map: Dict[str, float] = field(default_factory=dict)
    default_impl: bool = False
    perf_reference: List[BenchmarkTaskParams] = field(default_factory=list)
    vllm_args: Dict[str, str] = field(default_factory=dict)
    override_tt_config: Dict[str, str] = field(default_factory=dict)
    env_vars: Dict[str, str] = field(default_factory=dict)
    tensor_cache_timeout: float = 3600.0
    # When set, the docker server runs this entry in a private IPC namespace with a /dev/shm of
    # this size (docker --ipc private --shm-size) instead of sharing the host's (--ipc host). Use it
    # where the host prunes /dev/shm under running jobs: vLLM's engine<->worker ring buffers and
    # multiprocessing semaphores live there, and a multi-engine (data-parallel) server attaches to
    # them only after model load.
    # TODO: address https://github.com/tenstorrent/tt-inference-server/issues/5388 (map this field into the
    # auto-generated Helm chart values)
    docker_shm_size: Optional[str] = None
    system_requirements: Optional[SystemRequirements] = None
    known_issues: List[KnownIssue] = field(default_factory=list)
    # When set, run_evals appends max_retries=<N> to lm-eval --model_args.
    # Default 3 × exponential backoff = hours of burn on permanent 4xx.
    eval_max_retries: Optional[int] = None
    # num_calls = num_batches * max_concurrency.
    # Uniform default of 3 across all image models; override per model in the YAML spec
    image_benchmark_num_batches: int = 3
    # OpenAI endpoint the LLM benchmark (vllm bench serve) drives: "chat"
    # (/v1/chat/completions, the default) or "completions" (/v1/completions,
    # no chat template or chat-output parsing). gpt-oss uses "completions": the
    # benchmark's ignore_eos generates past the Harmony stop token, which the
    # chat parser rejects (vllm-project/vllm#59254, fixed in vLLM 0.32).
    benchmark_endpoint: str = "chat"
    # Modalities this device profile serves when narrower than the template's
    # ``supported_modalities`` (a board that serves the text model only inside
    # a multimodal entry). None inherits the template's list.
    supported_modalities: Optional[List[str]] = None

    def __post_init__(self):
        self.validate_data()
        self._infer_data()

    def validate_data(self):
        """Validate that required specification is present."""
        if self.benchmark_endpoint not in BENCHMARK_ENDPOINTS:
            raise ValueError(
                f"benchmark_endpoint must be one of {sorted(BENCHMARK_ENDPOINTS)}, "
                f"got {self.benchmark_endpoint!r}"
            )

        # vllm_args.data_parallel_external_lb (vLLM's one server per DP rank behind an external load balancer): the
        # launcher (vllm-tt-metal/src/run_vllm_api_server.py) runs data_parallel_size independent engines, one per
        # device group it discovers as vllm-tt-plugin's standard DP does (a Galaxy's 1 x 8 rows for 4), behind
        # vllm-router on the service port. vllm_args keep the whole server's data_parallel_size and each engine's
        # max_num_seqs.
        if self.vllm_args.get("data_parallel_external_lb"):
            data_parallel_size = self.vllm_args.get("data_parallel_size")
            assert isinstance(data_parallel_size, int) and data_parallel_size >= 2, (
                "data_parallel_external_lb runs one engine per data-parallel rank: vllm_args.data_parallel_size "
                f"must be at least 2 (got {data_parallel_size})"
            )

    def _infer_data(self):
        """Infer missing data fields from other specification values."""
        max_tokens_all_users = self.max_context
        max_concurrency = self.max_concurrency
        if data_parallel_size := self.vllm_args.get("data_parallel_size"):
            assert isinstance(data_parallel_size, int)
            # vllm args need to be set per engine instance, the number of which is
            # the data_parallel_size (# of DP ranks). The variables must be computed
            # and passed to client consumers however that will make requests to the
            # DP engines without needing to know about DP rank.
            max_concurrency = max_concurrency // data_parallel_size
            max_tokens_all_users = max_tokens_all_users * data_parallel_size
        # Remote SUPER_CLUSTER endpoints are not bound by a single-device KV
        # pool: the servable token budget across concurrent users is
        # context * concurrency.
        if self.device == DeviceTypes.SUPER_CLUSTER:
            max_tokens_all_users = self.max_context * self.max_concurrency
        # An explicit override is the true total device pool: used verbatim (no data_parallel scaling).
        if self.max_tokens_all_users_override is not None:
            max_tokens_all_users = self.max_tokens_all_users_override
        object.__setattr__(self, "max_tokens_all_users", max_tokens_all_users)
        # TODO: we should get max_num_batched_tokens from DeviceModelSpec in the future
        default_vllm_args = {
            "block_size": "64",
            "max_model_len": str(self.max_context),
            "max_num_seqs": str(max_concurrency),
            "max_num_batched_tokens": str(self.max_context),
            "max-log-len": "32",
            "seed": "9472",
            "additional_config": json.dumps({"tt": self.override_tt_config}),
        }
        merged_vllm_args = {**default_vllm_args, **self.vllm_args}
        object.__setattr__(self, "vllm_args", merged_vllm_args)

        self._infer_env_vars()

    def find_known_issue(
        self, workflow_type: WorkflowType, task_name: Optional[str] = None
    ) -> Optional[KnownIssue]:
        for issue in self.known_issues:
            if issue.matches(workflow_type, task_name):
                return issue
        return None

    def _infer_env_vars(self):
        inferred_env_vars = {}
        if self.device in [DeviceTypes.N300, DeviceTypes.T3K, DeviceTypes.GALAXY_T3K]:
            inferred_env_vars["WH_ARCH_YAML"] = "wormhole_b0_80_arch_eth_dispatch.yaml"

        inferred_env_vars["MESH_DEVICE"] = self.device.to_mesh_device_str()

        # TODO: Remove once all model specs are uplifted to tt-metal >= 0.60.0
        if self.device.is_wormhole():
            inferred_env_vars["ARCH_NAME"] = "wormhole_b0"
        elif self.device.is_blackhole():
            inferred_env_vars["ARCH_NAME"] = "blackhole"

        merged_env_vars = {
            **inferred_env_vars,
            **self.env_vars,
        }
        object.__setattr__(self, "env_vars", merged_env_vars)


@dataclass(frozen=True)
class ModelSpec:
    """
    Fully instantiated specification for a specific model on a specific device.
    This is what gets used throughout the system after template expansion.
    """

    # Core identity - required fields (NO DEFAULTS)
    model_id: str
    impl: ImplSpec
    hf_model_repo: str
    model_name: str
    inference_engine: InferenceEngine
    device_type: DeviceTypes  # Single device, not a set
    device_model_spec: DeviceModelSpec

    # Optional specification fields (WITH DEFAULTS)
    system_requirements: Optional[SystemRequirements] = None
    env_vars: Dict[str, str] = field(default_factory=dict)
    tt_metal_commit: Optional[str] = None
    vllm_commit: Optional[str] = None
    hf_weights_repo: Optional[str] = (
        None  # HF repo to download weights from (defaults to hf_model_repo)
    )
    param_count: Optional[int] = None
    min_disk_gb: Optional[int] = None
    min_ram_gb: Optional[int] = None
    model_type: Optional[ModelType] = ModelType.LLM
    repacked: int = 0
    version: Optional[str] = None
    docker_image: Optional[str] = None
    status: str = ModelStatusTypes.EXPERIMENTAL
    code_link: Optional[str] = None
    override_tt_config: Dict[str, str] = field(default_factory=dict)
    supported_modalities: List[str] = field(default_factory=lambda: ["text"])
    subdevice_type: Optional[DeviceTypes] = (
        None  # Used for data-parallel configurations
    )
    uses_tensor_model_cache: bool = True
    has_builtin_warmup: bool = False
    metadata: Dict = field(default_factory=dict)

    # DEPRECATED - only used by tt-media-server, kept for backwards compatibility
    cli_args: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        # Skipped for forge/media: Forge vLLM relies on torch.compile/dynamo for its compilation pipeline; TORCHDYNAMO_DISABLE=1 breaks warmup.
        if self.inference_engine in (
            InferenceEngine.FORGE.value,
            InferenceEngine.MEDIA.value,
        ):
            default_env_vars = {}
        else:
            default_env_vars = {
                "VLLM_CONFIGURE_LOGGING": "1",
                "VLLM_RPC_TIMEOUT": "900000",
                "VLLM_TARGET_DEVICE": "tt",
                "TORCHDYNAMO_DISABLE": "1",
            }
        # order of precedence: default, env_vars, device_model_spec
        merged_env_vars = {
            **default_env_vars,
            **self.env_vars,
            **self.device_model_spec.env_vars,
        }
        object.__setattr__(self, "env_vars", merged_env_vars)

        # A device profile that serves fewer modalities than the template
        # (text-only board in a multimodal entry) narrows the spec's list.
        if self.device_model_spec.supported_modalities is not None:
            object.__setattr__(
                self,
                "supported_modalities",
                list(self.device_model_spec.supported_modalities),
            )

        # order of precedence: default_vllm_args, device_model_spec.vllm_args
        default_vllm_args = {
            "model": self.hf_model_repo,
        }
        merged_vllm_args = {
            **default_vllm_args,
            **self.device_model_spec.vllm_args,
        }
        object.__setattr__(self.device_model_spec, "vllm_args", merged_vllm_args)

        self._validate_data()
        self._infer_data()

    def _infer_data(self):
        """Infer missing data fields from other specification values."""
        # Note: ONLY run this in __post_init__
        # need to use __setattr__ because instance is frozen

        # Default hf_weights_repo to hf_model_repo if not set
        if not self.hf_weights_repo:
            object.__setattr__(self, "hf_weights_repo", self.hf_model_repo)

        # Infer param count from model repo name
        if not self.param_count:
            object.__setattr__(
                self, "param_count", ModelSpec.infer_param_count(self.hf_model_repo)
            )

        # Calculate conservative disk and ram minimums based on param count
        if not self.min_disk_gb and self.param_count:
            MIN_DISK_GB_AFTER_DOWNLOAD = 20
            if self.repacked:
                # 2x for raw fp16 weights hf cache (may already be present)
                # 1x for repacked quantized copy
                # 1x for tt-metal cache
                # 1x for overhead
                object.__setattr__(
                    self,
                    "min_disk_gb",
                    self.param_count * 3 + MIN_DISK_GB_AFTER_DOWNLOAD,
                )
            else:
                # 2x for raw fp16 weights hf cache (may already be present)
                # 2x for copy
                object.__setattr__(
                    self,
                    "min_disk_gb",
                    self.param_count * 2 + MIN_DISK_GB_AFTER_DOWNLOAD,
                )

        if not self.min_ram_gb and self.param_count:
            # assume fp16 equivalent weights, add 0.5x overhead buffer
            object.__setattr__(self, "min_ram_gb", self.param_count * 2.5)

        # Generate default docker image if not provided. Synthesis needs
        # version + tt_metal_commit; dev specs omit both, so skip and leave docker_image=None
        if (
            not self.docker_image
            and self.version is not None
            and self.tt_metal_commit is not None
        ):
            # TODO: Use ubuntu version to interpolate this string
            _default_docker_link = generate_default_docker_link(
                self.version,
                self.tt_metal_commit,
                self.vllm_commit,
                inference_engine=self.inference_engine,
                multihost=self.device_type.is_multihost(),
                impl=self.impl,
            )
            object.__setattr__(self, "docker_image", _default_docker_link)

        # Generate code link at the implementation's source revision (its own
        # code_revision, else tt_metal_commit); skip when neither is set (dev specs).
        code_revision = self.impl.source_revision(self.tt_metal_commit)
        if not self.code_link and code_revision is not None:
            object.__setattr__(
                self,
                "code_link",
                generate_code_link(
                    self.impl.repo_url, code_revision, self.impl.code_path
                ),
            )

        data_parallel = self.device_model_spec.vllm_args.get("data_parallel_size")
        if data_parallel:
            object.__setattr__(
                self,
                "subdevice_type",
                self.device_type.get_data_parallel_subdevice(data_parallel),
            )

    def _validate_data(self):
        """Validate that required specification is present."""
        assert self.hf_model_repo, "hf_model_repo must be set"
        assert self.model_name, "model_name must be set"
        assert self.model_id, "model_id must be set"
        assert self.inference_engine in [e.value for e in InferenceEngine], (
            f"inference_engine must be one of {[e.value for e in InferenceEngine]}"
        )

    @staticmethod
    def infer_param_count(hf_model_repo: str) -> Optional[int]:
        """
        Infers the parameter count (in billions) from the hf_model_repo string.

        Examples:
            "deepseek-ai/DeepSeek-R1-Distill-Llama-70B" -> 70
            "Qwen/Qwen2.5-72B" -> 72
            "meta-llama/Llama-3.1-8B" -> 8

        Returns:
            The inferred parameter count as an int, or None if no pattern is found.
        """
        matches = re.findall(r"(\d+(?:\.\d+)?)[Bb]", hf_model_repo)
        if matches:
            # Take the last match which is typically the parameter count
            count_str = matches[-1]
            try:
                # Convert to float first (to handle potential decimals) and then to int.
                count_float = float(count_str)
                return int(count_float)
            except ValueError:
                return None
        return None

    def get_serialized_dict(self) -> str:
        """
        Get the serialized representation of this model specification.
        """

        def serialize_value(obj):
            """Recursively serialize complex objects for JSON export."""
            # Handle enums first (they have __dict__ but aren't dataclasses)
            if hasattr(obj, "name") and hasattr(obj, "value"):  # Enum
                return obj.name
            elif isinstance(obj, ModelType):  # Explicit ModelType handling
                return obj.name
            elif hasattr(obj, "__dict__") and hasattr(obj, "__dataclass_fields__"):
                # Handle dataclasses by converting to dict
                result = asdict(obj)
                return {k: serialize_value(v) for k, v in result.items()}
            elif isinstance(obj, dict):
                return {k: serialize_value(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [serialize_value(item) for item in obj]
            else:
                return obj

        # Serialize the model spec
        spec_dict = serialize_value(self)
        return spec_dict

    def to_json(self, run_id: str, output_dir: str = ".") -> Path:
        """
        Export this model specification to a JSON file.

        Args:
            output_dir: Directory to write the JSON file (defaults to current directory)
            filename: Custom filename (defaults to "tt_model_spec_{model_id}.json")

        Returns:
            The path to the created JSON file
        """
        spec_dict = self.get_serialized_dict()

        # Create output directory if it doesn't exist
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        filename = f"tt_model_spec_{run_id}.json"
        filepath = output_path / filename

        # Write JSON file
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(spec_dict, f, indent=2, ensure_ascii=False)

        return filepath

    @classmethod
    def from_json(cls, json_fpath: str) -> "ModelSpec":
        """
        Create a ModelSpec instance from a JSON file.

        Args:
            json_fpath: Path to the JSON file to read

        Returns:
            ModelSpec instance created from the JSON data

        Raises:
            FileNotFoundError: If the JSON file doesn't exist
            ValueError: If the JSON data is invalid or missing required fields
        """
        json_path = Path(json_fpath)
        if not json_path.exists():
            raise FileNotFoundError(f"JSON file not found: {json_fpath}")

        # Read JSON data
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Handle combined format: {"runtime_model_spec": …, "runtime_config": …}
        if "runtime_model_spec" in data and "runtime_config" in data:
            data = data["runtime_model_spec"]

        def deserialize_enum(enum_class, value):
            """Helper to deserialize enum values."""
            if isinstance(value, str):
                # Try to get enum by name first, then by value
                try:
                    return getattr(enum_class, value)
                except AttributeError:
                    # Try by value if name lookup fails
                    for enum_member in enum_class:
                        if enum_member.value == value:
                            return enum_member
                    raise ValueError(f"Invalid {enum_class.__name__} value: {value}")
            return value

        def deserialize_dataclass_field(field_type, value):
            """Helper to deserialize nested dataclass fields."""
            if value is None:
                return None

            # Handle Optional types
            if hasattr(field_type, "__origin__") and field_type.__origin__ is Union:
                # Extract the non-None type from Optional
                args = getattr(field_type, "__args__", ())
                if len(args) == 2 and type(None) in args:
                    field_type = args[0] if args[1] is type(None) else args[1]

            # Handle specific dataclass types
            if field_type == ImplSpec and isinstance(value, dict):
                return ImplSpec(**value)
            elif field_type == DeviceModelSpec and isinstance(value, dict):
                # Handle nested BenchmarkTaskParams in perf_reference
                perf_reference = value.get("perf_reference", [])
                if perf_reference:
                    deserialized_perf_ref = []
                    for task_data in perf_reference:
                        if isinstance(task_data, dict):
                            # Handle PerformanceTarget objects in targets
                            targets = task_data.get("targets", {})
                            deserialized_targets = {}
                            for target_name, target_data in targets.items():
                                if isinstance(target_data, dict):
                                    deserialized_targets[target_name] = (
                                        PerformanceTarget(**target_data)
                                    )
                                else:
                                    deserialized_targets[target_name] = target_data
                            task_data["targets"] = deserialized_targets
                            deserialized_perf_ref.append(
                                BenchmarkTaskParams(**task_data)
                            )
                        else:
                            deserialized_perf_ref.append(task_data)
                    value["perf_reference"] = deserialized_perf_ref
                known_issues = value.get("known_issues", [])
                if known_issues:
                    value["known_issues"] = [
                        KnownIssue(**ki) if isinstance(ki, dict) else ki
                        for ki in known_issues
                    ]
                return DeviceModelSpec(**value)
            elif field_type == SystemRequirements and isinstance(value, dict):
                for requirement_name, requirement_spec in value.items():
                    # not all system requirements are always defined
                    if requirement_spec is None:
                        continue
                    requirement_spec["mode"] = deserialize_enum(
                        VersionMode, requirement_spec["mode"]
                    )
                    version_requirement = VersionRequirement(**requirement_spec)
                    value[requirement_name] = version_requirement
                return SystemRequirements(**value)
            elif field_type == DeviceTypes:
                return deserialize_enum(DeviceTypes, value)
            elif field_type == ModelStatusTypes:
                return deserialize_enum(ModelStatusTypes, value)

            return value

        # Handle enum fields
        if "device_type" in data:
            data["device_type"] = deserialize_enum(DeviceTypes, data["device_type"])
        if "subdevice_type" in data and data["subdevice_type"] is not None:
            data["subdevice_type"] = deserialize_enum(
                DeviceTypes, data["subdevice_type"]
            )
        if "status" in data:
            data["status"] = deserialize_enum(ModelStatusTypes, data["status"])
        if "model_type" in data and data["model_type"] is not None:
            data["model_type"] = deserialize_enum(ModelType, data["model_type"])
        if "device_model_spec" in data:
            data["device_model_spec"]["device"] = deserialize_enum(
                DeviceTypes, data["device_model_spec"]["device"]
            )

        # Handle nested dataclass fields
        if "impl" in data:
            data["impl"] = deserialize_dataclass_field(ImplSpec, data["impl"])
        if "device_model_spec" in data:
            data["device_model_spec"] = deserialize_dataclass_field(
                DeviceModelSpec, data["device_model_spec"]
            )
        if "system_requirements" in data:
            system_requirements = deserialize_dataclass_field(
                SystemRequirements, data["system_requirements"]
            )
            if system_requirements is not None:
                data["system_requirements"] = system_requirements

        # Create and return the ModelSpec instance
        return cls(**data)

    def apply_overrides(self, runtime_config: RuntimeConfig):
        """Apply spec-mutating runtime overrides from RuntimeConfig.

        Only modifies fields that are part of the model specification itself
        (vllm_args, override_tt_config, docker_image, commits).  Orchestration
        and workflow state belong in RuntimeConfig, not here.
        """
        if runtime_config.override_tt_config:
            override_config_from_cli = json.loads(runtime_config.override_tt_config)

            merged_override_config = dict(self.device_model_spec.override_tt_config)

            for key, value in override_config_from_cli.items():
                if value is None:
                    merged_override_config.pop(key, None)
                else:
                    merged_override_config[key] = value

            object.__setattr__(
                self.device_model_spec,
                "override_tt_config",
                merged_override_config,
            )
            merged_vllm_args = {
                **self.device_model_spec.vllm_args,
                "additional_config": json.dumps({"tt": merged_override_config}),
            }
            object.__setattr__(self.device_model_spec, "vllm_args", merged_vllm_args)

        if runtime_config.vllm_override_args:
            vllm_override_args_from_cli = json.loads(runtime_config.vllm_override_args)

            merged_vllm_args = dict(self.device_model_spec.vllm_args)

            for key, value in vllm_override_args_from_cli.items():
                if value is None:
                    merged_vllm_args.pop(key, None)
                else:
                    merged_vllm_args[key] = value

            object.__setattr__(self.device_model_spec, "vllm_args", merged_vllm_args)

            # Mirror overridden vllm_args into env_vars so forge/media containers,
            # which read bare env vars (not vllm CLI args), pick up the override.
            VLLM_ARG_TO_ENV = {
                "max_num_seqs": "MAX_NUM_SEQS",
                "max_model_len": "MAX_MODEL_LENGTH",
            }
            overridden_env = {
                env_key: str(vllm_override_args_from_cli[vllm_key])
                for vllm_key, env_key in VLLM_ARG_TO_ENV.items()
                if vllm_override_args_from_cli.get(vllm_key) is not None
            }
            if overridden_env:
                object.__setattr__(
                    self, "env_vars", {**self.env_vars, **overridden_env}
                )

        if runtime_config.service_port:
            merged_vllm_args = {
                **self.device_model_spec.vllm_args,
                "port": runtime_config.service_port,
            }
            object.__setattr__(self.device_model_spec, "vllm_args", merged_vllm_args)

        if runtime_config.override_docker_image:
            object.__setattr__(
                self, "docker_image", runtime_config.override_docker_image
            )
            tt_metal_commit, vllm_commit = parse_commits_from_docker_image(
                runtime_config.override_docker_image
            )
            object.__setattr__(self, "tt_metal_commit", tt_metal_commit)
            object.__setattr__(self, "vllm_commit", vllm_commit)
            # Re-parse `version` from the override tag so the pre-0.11
            # support check (validate_runtime_args) sees the actual image
            # being run, not the template default. Unparseable override
            # tags (`:dev`, `:latest`) leave version untouched.
            parsed_version = parse_image_version(runtime_config.override_docker_image)
            if parsed_version is not None:
                object.__setattr__(
                    self, "version", ".".join(str(p) for p in parsed_version)
                )


@dataclass(frozen=True)
class ModelSpecTemplate:
    """
    Template specification that gets expanded into individual ModelSpec instances
    for each weight variant and device combination. This represents the shared specification
    across multiple models and devices.
    """

    # Required fields (NO DEFAULTS) - must come first
    weights: List[str]  # List of HF model repos to create specs for
    impl: ImplSpec
    inference_engine: InferenceEngine
    device_model_specs: List[DeviceModelSpec]

    # Optional template fields (WITH DEFAULTS) - must come after required fields
    system_requirements: Optional[SystemRequirements] = None
    status: str = ModelStatusTypes.EXPERIMENTAL
    env_vars: Dict[str, str] = field(default_factory=dict)
    supported_modalities: List[str] = field(default_factory=lambda: ["text"])
    repacked: int = 0
    perf_targets_map: Dict[str, float] = field(default_factory=dict)
    # Dev entries may select an already-reviewed image only by immutable OCI
    # digest. Tags and source/build release pins remain prod-only.
    docker_image: Optional[str] = None
    # True when the catalog explicitly pinned the image via `version` or
    # `docker_image`. When neither is
    # set, no docker tag is synthesized, so these specs are excluded from
    # IMAGE_PINNED_MODEL_SPECS (the list the helm chart generator consumes).
    # Set by _build_template from YAML key presence; defaults True for directly
    # constructed templates so they are never dropped.
    image_pinned: bool = True
    model_type: Optional[ModelType] = ModelType.LLM
    min_disk_gb: Optional[int] = None
    min_ram_gb: Optional[int] = None
    uses_tensor_model_cache: bool = True
    hf_weights_repo: Optional[str] = (
        None  # HF repo to download weights from (shared across all weights)
    )
    has_builtin_warmup: bool = False
    metadata: Dict[str, Dict] = field(default_factory=dict)
    # Leaf-granular prod entries retain their source model family, which a
    # single-weight entry cannot imply. This keeps documentation grouping
    # stable; performance targets are looked up per weight and do not use it.
    model_display_name: Optional[str] = None

    def __post_init__(self):
        self._validate_data()
        self._infer_data()

    def _validate_data(self):
        """Validate that required specification is present."""
        assert self.device_model_specs, "device_model_specs must be provided"
        assert self.weights, "weights must be provided"
        assert self.inference_engine in [engine.value for engine in InferenceEngine], (
            f"inference_engine must be a valid InferenceEngine! \
            Available: {[engine for engine in InferenceEngine]}"
        )
        # check that metadata keys are a subset of weights
        if self.metadata:
            invalid_keys = set(self.metadata.keys()) - set(self.weights)
            assert not invalid_keys, (
                f"These keys do not exist as weights: {invalid_keys}, valid weights: {self.weights}"
            )

    def _infer_data(self):
        """Infer missing data fields from other specification values."""
        # Note: ONLY run this in __post_init__
        # need to use __setattr__ because instance is frozen
        # Set default performance targets if not provided
        if not self.perf_targets_map:
            # performance targets expressed as percentage of theoretical performance
            default_perf_targets_map = {
                "functional": 0.10,
                "complete": 0.50,
                "target": 1.0,
            }
            object.__setattr__(self, "perf_targets_map", default_perf_targets_map)

    def expand_to_specs(self) -> List["ModelSpec"]:
        """Expand this template into individual ModelSpec instances."""
        specs = []

        for weight in self.weights:
            template_reference_map = get_perf_reference_map(
                weight, self.perf_targets_map, impl_id=self.impl.impl_id
            )
            for device_model_spec in self.device_model_specs:
                device_type = device_model_spec.device
                model_name = Path(weight).name
                model_id = get_model_id(
                    self.impl.impl_name, model_name, device_type.name.lower()
                )

                # A device may be graded against a different fraction of
                # theoretical than the rest of the template -- one board where
                # this impl is known to reach less. Its map overrides the
                # template's tier by tier, so a device can loosen `complete`
                # without restating the others, and the theoretical reference
                # itself stays shared (it is a property of the model and the
                # hardware, not of the stack). Recomputed only when the device
                # actually overrides; otherwise this is one map per weight.
                if device_model_spec.perf_targets_map:
                    perf_reference_map = get_perf_reference_map(
                        weight,
                        {
                            **self.perf_targets_map,
                            **device_model_spec.perf_targets_map,
                        },
                        impl_id=self.impl.impl_id,
                    )
                else:
                    perf_reference_map = template_reference_map

                # Perf reference for this device accounting for impl features
                # e.g. data parallelism factor
                perf_reference = get_perf_reference(
                    device_model_spec, perf_reference_map
                )

                device_model_spec_with_perf = replace(
                    device_model_spec, perf_reference=perf_reference
                )
                # A release can record the commit an entry's image was built from
                # (prod only, see ProdModelSpecTemplate.code_revision). Its link names
                # that commit; without one ModelSpec links as the implementation says.
                released_revision = getattr(self, "code_revision", None)
                spec = ModelSpec(
                    # Core identity
                    device_type=device_type,
                    impl=self.impl,
                    hf_model_repo=weight,
                    model_id=model_id,
                    model_name=model_name,
                    inference_engine=self.inference_engine,
                    device_model_spec=device_model_spec_with_perf,
                    # Version control
                    system_requirements=device_model_spec.system_requirements
                    if device_model_spec.system_requirements
                    else self.system_requirements,
                    # Release pins live only on ProdModelSpecTemplate; dev (base)
                    # templates omit them, so read via getattr (None for dev).
                    tt_metal_commit=getattr(self, "tt_metal_commit", None),
                    vllm_commit=getattr(self, "vllm_commit", None),
                    hf_weights_repo=self.hf_weights_repo,
                    # Template fields
                    env_vars=self.env_vars,
                    repacked=self.repacked,
                    version=getattr(self, "version", None),
                    docker_image=getattr(self, "docker_image", None),
                    code_link=generate_code_link(
                        self.impl.repo_url, released_revision, self.impl.code_path
                    )
                    if released_revision
                    else None,
                    status=self.status,
                    override_tt_config=device_model_spec.override_tt_config,
                    supported_modalities=self.supported_modalities,
                    min_disk_gb=self.min_disk_gb,
                    min_ram_gb=self.min_ram_gb,
                    model_type=self.model_type,
                    uses_tensor_model_cache=self.uses_tensor_model_cache,
                    has_builtin_warmup=self.has_builtin_warmup,
                    metadata=self.metadata.get(weight, {}),
                )

                specs.append(spec)
        return specs


@dataclass(frozen=True, kw_only=True)
class ProdModelSpecTemplate(ModelSpecTemplate):
    """Prod catalog template: carries the release pins the dev base omits.

    ``version`` and ``tt_metal_commit`` are required (a prod YAML missing either
    fails to construct); ``vllm_commit`` and ``docker_image`` are optional
    (FORGE/MEDIA specs have no vllm_commit; most specs synthesize their image).
    Construction enforces the prod contract directly — no separate field check.
    """

    tt_metal_commit: str
    version: str
    vllm_commit: Optional[str] = None
    # The commit of impl.repo_url the released image was built from, when the
    # release knows it. Written for an entry served from the agentic-models image:
    # the image tag names the tt-metal and vLLM commits but not the agentic-models
    # one, and the revision the implementation names (ImplSpec.code_revision) is
    # typed once while the image moves on. Source links prefer this value.
    code_revision: Optional[str] = None


# Catalog data lives in workflows/model_specs/catalog.yaml.
# spec_templates below loads from that file at import time.


def _build_system_requirements(data: Optional[Dict]) -> Optional["SystemRequirements"]:
    if data is None:
        return None
    kwargs: Dict = {}
    for key in ("firmware", "kmd"):
        if data.get(key) is not None:
            kwargs[key] = VersionRequirement(
                specifier=data[key]["specifier"],
                mode=VersionMode[data[key]["mode"]],
            )
    return SystemRequirements(**kwargs)


def _build_device_model_spec(data: Dict) -> "DeviceModelSpec":
    kwargs = dict(data)
    kwargs["device"] = DeviceTypes.from_string(kwargs["device"])
    if "perf_reference" in kwargs:
        raise ValueError(
            "Catalog YAML must not define perf_reference; it is derived from "
            "model_performance_reference.json"
        )
    if "system_requirements" in kwargs:
        kwargs["system_requirements"] = _build_system_requirements(
            kwargs["system_requirements"]
        )
    if "known_issues" in kwargs:
        kwargs["known_issues"] = [
            KnownIssue(
                workflow_type=WorkflowType.from_string(ki["workflow_type"]),
                reason=ki["reason"],
                task_name=ki.get("task_name"),
            )
            for ki in kwargs["known_issues"]
        ]
    return DeviceModelSpec(**kwargs)


def _build_template(data: Dict, env: str = "prod") -> "ModelSpecTemplate":
    """Build a template from a raw catalog dict.

    ``env`` selects the dataclass and thus the field contract: "prod" builds a
    ProdModelSpecTemplate (version + tt_metal_commit required), anything else
    builds the dev base ModelSpecTemplate (which has no pin fields, so a dev
    entry that sets one fails to construct). Construction errors are re-raised
    with the offending weights for a readable, catalog-scoped message.
    """
    kwargs = dict(data)
    if env != "prod" and (docker_image := data.get("docker_image")) is not None:
        if (
            not isinstance(docker_image, str)
            or re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", docker_image) is None
        ):
            raise ValueError(
                "dev docker_image must be an immutable OCI repo@sha256 digest"
            )
    impl_id = kwargs["impl"]
    if impl_id not in _IMPL_REGISTRY:
        raise ValueError(
            f"Unknown impl '{impl_id}'. Known impls: {sorted(_IMPL_REGISTRY)}"
        )
    kwargs["impl"] = _IMPL_REGISTRY[impl_id]
    kwargs["inference_engine"] = InferenceEngine[kwargs["inference_engine"]].value
    kwargs["device_model_specs"] = [
        _build_device_model_spec(d) for d in kwargs["device_model_specs"]
    ]
    if "system_requirements" in kwargs:
        kwargs["system_requirements"] = _build_system_requirements(
            kwargs["system_requirements"]
        )
    if "model_type" in kwargs and kwargs["model_type"] is not None:
        kwargs["model_type"] = ModelType[kwargs["model_type"]]
    if "status" in kwargs:
        kwargs["status"] = ModelStatusTypes[kwargs["status"]]
    # An image is "pinned" when the catalog gives an explicit `version` or
    # `docker_image`. Without either, the tag falls back to the repo-wide
    # VERSION and is not a real published image.
    kwargs["image_pinned"] = (
        data.get("version") is not None or data.get("docker_image") is not None
    )
    cls = ProdModelSpecTemplate if env == "prod" else ModelSpecTemplate
    try:
        return cls(**kwargs)
    except TypeError as exc:
        weights = data.get("weights", ["<unknown>"])
        raise ValueError(f"{env} template {weights}: {exc}") from exc


def load_templates_from_yaml(
    path: Path, env: Optional[str] = None
) -> List["ModelSpecTemplate"]:
    """Load one catalog file as templates for the given catalog environment.

    ``env`` selects the template contract -- "prod" requires release pins, dev
    rejects them -- so callers that already know which catalog they are reading
    should pass it. It defaults to the parent directory name because the runtime
    catalogs live in ``model_specs/<env>/``, but relying on that default makes
    the contract depend on where a file happens to sit.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not data or "templates" not in data:
        raise ValueError(f"YAML file {path} is empty or missing 'templates' key")
    if env is None:
        env = path.parent.name
    return [_build_template(t, env) for t in data["templates"]]


_MODEL_SPECS_DIR = get_repo_root_path() / "workflows" / "model_specs"

# Catalog environments live in sibling directories under _MODEL_SPECS_DIR.
# Set MODEL_SPECS_ENV=dev to load the dev set instead of prod.
_VALID_MODEL_SPECS_ENVS = ("prod", "dev")
_MODEL_SPECS_ENV = os.getenv("MODEL_SPECS_ENV", "prod")
if _MODEL_SPECS_ENV not in _VALID_MODEL_SPECS_ENVS:
    raise ValueError(
        f"MODEL_SPECS_ENV must be one of {_VALID_MODEL_SPECS_ENVS}, "
        f"got {_MODEL_SPECS_ENV!r}"
    )

# One catalog file per model category. Load order determines spec_templates
# order, which in turn determines MODEL_SPECS dict insertion order. Release
# resolution uses this same list so it cannot discover specs runtime ignores.
MODEL_SPEC_CATALOG_FILES = (
    "llm.yaml",
    "vlm.yaml",
    "video.yaml",
    "image.yaml",
    "audio_tts.yaml",
    "embedding.yaml",
    "cnn.yaml",
    "training.yaml",
)

spec_templates: List["ModelSpecTemplate"] = [
    template
    for fname in MODEL_SPEC_CATALOG_FILES
    for template in load_templates_from_yaml(
        _MODEL_SPECS_DIR / _MODEL_SPECS_ENV / fname, env=_MODEL_SPECS_ENV
    )
]


def model_spec_leaf_identity(spec: ModelSpec) -> Tuple[str, str, str, str]:
    """Return the exact identity of one expanded catalog leaf."""
    return (
        spec.hf_model_repo,
        spec.device_type.to_string(),
        spec.inference_engine,
        spec.impl.impl_id,
    )


def validate_model_specs(specs: List[ModelSpec]) -> None:
    """Reject catalog identities that would resolve or collapse ambiguously."""
    specs_by_identity: Dict[Tuple[str, str, str, str], ModelSpec] = {}
    identities_by_model_id: Dict[str, Tuple[str, str, str, str]] = {}

    for spec in specs:
        identity = model_spec_leaf_identity(spec)
        if identity in specs_by_identity:
            raise ValueError(f"Duplicate model spec leaf identity: {identity!r}")
        specs_by_identity[identity] = spec

        previous_identity = identities_by_model_id.get(spec.model_id)
        if previous_identity is not None and previous_identity != identity:
            raise ValueError(
                f"Model ID {spec.model_id!r} maps to multiple leaf identities: "
                f"{previous_identity!r} and {identity!r}"
            )
        identities_by_model_id[spec.model_id] = identity

    defaults_by_group: Dict[Tuple[str, str, str], List[str]] = {}
    for spec in specs:
        if not spec.device_model_spec.default_impl:
            continue
        # Implementation alternatives share everything but impl_id, so trimming
        # it off the leaf identity yields the group that must hold one default.
        group = model_spec_leaf_identity(spec)[:3]
        defaults_by_group.setdefault(group, []).append(spec.impl.impl_id)

    for group, impl_ids in defaults_by_group.items():
        if len(impl_ids) > 1:
            raise ValueError(
                f"Multiple default implementations for model spec group {group!r}: "
                f"{impl_ids!r}"
            )


def get_model_spec_map(
    templates: List[ModelSpecTemplate],
) -> Dict[str, ModelSpec]:
    """
    Generate final model specifications from templates.

    Args:
        templates: List of ModelSpecTemplate instances to expand

    Returns:
        Dictionary mapping model_id to ModelSpec instances
    """
    specs = [spec for template in templates for spec in template.expand_to_specs()]
    validate_model_specs(specs)
    return {spec.model_id: spec for spec in specs}


def export_model_specs_json(model_specs: dict, output_path: Path) -> int:
    """Export MODEL_SPECS to a nested JSON file.

    Output is wrapped with metadata and nested model specs:
    schema_version, release_version, model_specs[hf_model_repo][device_type]
    [inference_engine][impl_id].

    Args:
        model_specs: Dictionary mapping model_id to ModelSpec objects.
        output_path: Path where the JSON file should be written.

    Returns:
        Number of model specs exported.
    """
    nested_specs = {}
    num_specs = 0
    for model_id, model_spec in model_specs.items():
        hf_repo = model_spec.hf_model_repo
        device = model_spec.device_type.to_string()
        engine = model_spec.inference_engine
        impl_id = model_spec.impl.impl_id

        nested_specs.setdefault(hf_repo, {})
        nested_specs[hf_repo].setdefault(device, {})
        nested_specs[hf_repo][device].setdefault(engine, {})
        nested_specs[hf_repo][device][engine][impl_id] = (
            model_spec.get_serialized_dict()
        )
        num_specs += 1

    export_data = {
        "schema_version": MODEL_SPECS_SCHEMA_VERSION,
        "release_version": VERSION,
        "model_specs": nested_specs,
    }

    with open(output_path, "w") as f:
        json.dump(export_data, f, indent=2)

    return num_specs


# Final model specifications generated from templates
MODEL_SPECS = get_model_spec_map(spec_templates)

# model_ids whose catalog template pins no image (set neither `version` nor
# `docker_image`); their docker tag would be synthesized from the repo VERSION.
_UNPINNED_IMAGE_MODEL_IDS = {
    spec.model_id
    for template in spec_templates
    if not template.image_pinned
    for spec in template.expand_to_specs()
}

# The list of "valid" specs the helm chart generator consumes: every spec EXCEPT
# the unpinned ones above. MODEL_SPECS still holds all specs for other consumers
# (run.py, model-support docs, the release_model_spec.json export).
IMAGE_PINNED_MODEL_SPECS: List[ModelSpec] = [
    spec
    for spec in MODEL_SPECS.values()
    if spec.model_id not in _UNPINNED_IMAGE_MODEL_IDS
]


def resolve_model_spec(
    specs: Iterable[ModelSpec],
    *,
    model: str,
    device: Union[str, DeviceTypes],
    engine: Optional[Union[str, InferenceEngine]] = None,
    impl: Optional[str] = None,
    catalog_name: str = "catalog",
) -> ModelSpec:
    """Resolve one model request from an explicit set of expanded specs."""
    if not isinstance(model, str) or not model:
        raise ValueError(
            f"Model selector must be a non-empty string for {catalog_name}"
        )
    model_name = Path(model).name
    try:
        device_type = (
            device
            if isinstance(device, DeviceTypes)
            else DeviceTypes.from_string(device)
        )
    except (AttributeError, ValueError) as exc:
        raise ValueError(f"Invalid device {device!r} for {catalog_name}") from exc

    try:
        engine_value = (
            engine.value
            if isinstance(engine, InferenceEngine)
            else InferenceEngine.from_string(engine).value
            if engine
            else None
        )
    except (AttributeError, KeyError, ValueError) as exc:
        raise ValueError(
            f"Invalid inference engine {engine!r} for {catalog_name}"
        ) from exc

    spec_list = list(specs)
    if "/" in model:
        model_specs = [spec for spec in spec_list if spec.hf_model_repo == model]
    else:
        model_specs = [spec for spec in spec_list if spec.model_name == model_name]
        hf_repos = sorted({spec.hf_model_repo for spec in model_specs})
        if len(hf_repos) > 1:
            raise ValueError(
                f"Model basename {model_name!r} is ambiguous in {catalog_name}; "
                f"matching Hugging Face repositories: {hf_repos!r}; "
                "use the full Hugging Face repository"
            )

    candidates = [
        spec
        for spec in model_specs
        if spec.device_type == device_type
        and (engine_value is None or spec.inference_engine == engine_value)
        and (impl is None or spec.impl.impl_name == impl)
    ]
    query = (
        f"model={model_name!r}, device={device_type.to_string()!r}, "
        f"engine={engine_value!r}, impl={impl!r}"
    )
    if not candidates:
        raise ValueError(f"No model spec matches {query} in {catalog_name}")

    default_specs = [spec for spec in candidates if spec.device_model_spec.default_impl]

    # Preserve the existing no-engine runtime behavior. Defaults in different
    # engines are valid and engine inference historically follows catalog order.
    if engine_value is None:
        selected_spec = next(iter(default_specs), None)
        if selected_spec is not None:
            return selected_spec
        if impl is not None:
            return candidates[0]
        raise ValueError(
            f"Model {model_name!r} does not have a default impl for "
            f"device={device_type.to_string()!r} in {catalog_name}; "
            "pass --impl or --engine"
        )

    if len(default_specs) == 1:
        return default_specs[0]
    if len(default_specs) > 1:
        identities = sorted(model_spec_leaf_identity(spec) for spec in default_specs)
        raise ValueError(
            f"Multiple default implementations match {query} in {catalog_name}: "
            f"{identities!r}"
        )
    if len(candidates) == 1:
        return candidates[0]

    identities = sorted(model_spec_leaf_identity(spec) for spec in candidates)
    raise ValueError(
        f"No unique default implementation matches {query} in {catalog_name}; "
        f"candidates: {identities!r}"
    )


def get_runtime_model_spec(
    model: str,
    device: str,
    engine: Optional[str] = None,
    impl: Optional[str] = None,
) -> Tuple[ModelSpec, str, str]:
    """Select a ModelSpec from the active catalog.

    The active catalog is whatever was loaded into MODEL_SPECS at module
    import time, controlled by MODEL_SPECS_ENV (default "prod"). Callers that
    want the dev catalog must set MODEL_SPECS_ENV=dev in the environment
    before importing this module -- run.py does this automatically when
    --dev-mode is on the command line.

    Pure function -- does **not** mutate any external state.

    Returns ``(model_spec, resolved_impl, resolved_engine)`` so the caller
    can construct a fully-initialised RuntimeConfig in one step.
    """
    model_spec = resolve_model_spec(
        MODEL_SPECS.values(),
        model=model,
        device=device,
        engine=engine,
        impl=impl,
        catalog_name=f"{_MODEL_SPECS_ENV!r} catalog",
    )
    resolved_impl = model_spec.impl.impl_name
    resolved_engine = model_spec.inference_engine
    return model_spec, resolved_impl, resolved_engine


def derive_custom_weights_spec(
    base_spec: ModelSpec,
    custom_weights: str,
    *,
    local_model_path: Optional[str] = None,
) -> ModelSpec:
    """Re-key a resolved base spec onto a custom-weights identity.

    Inherits the base's impl/device/engine/env_vars/image but sets model_name to
    basename(custom_weights), hf_model_repo/hf_weights_repo to the label, and
    regenerates model_id. Since all persistent paths (docker volume, tt-metal
    cache, weights dir) key off model_name, the derived spec gets its own subtree.

    custom_weights must be a valid HF repo id when downloading from the Hub, but
    can be any label when paired with --host-weights-dir (bytes come from disk).

    vllm_args: served_model_name always exposes the label on the API. model is
    set to local_model_path (the container weights mount) when given so weights
    load offline; otherwise it stays the label, which is the HF repo id.
    """
    if not custom_weights or not custom_weights.strip():
        raise ValueError("custom_weights must be a non-empty string")

    custom_weights = custom_weights.strip()
    model_name = model_weights_to_model_name(custom_weights)
    model_id = get_model_id(
        base_spec.impl.impl_name, model_name, base_spec.device_type.name.lower()
    )

    # __post_init__ baked vllm_args["model"] from the base hf_model_repo; rebuild it.
    new_vllm_args = dict(base_spec.device_model_spec.vllm_args)
    new_vllm_args["model"] = local_model_path if local_model_path else custom_weights
    new_vllm_args["served_model_name"] = custom_weights
    new_device_model_spec = replace(
        base_spec.device_model_spec, vllm_args=new_vllm_args
    )

    return replace(
        base_spec,
        model_id=model_id,
        model_name=model_name,
        hf_model_repo=custom_weights,
        hf_weights_repo=custom_weights,
        device_model_spec=new_device_model_spec,
    )
