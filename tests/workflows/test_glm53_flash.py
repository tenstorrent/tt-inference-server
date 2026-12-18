# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The GLM-5.3-Flash Blackhole Galaxy profiles (dev catalog) agree with the stack adapter's contract.

The adapter (tt-metal models/demos/glm53_flash/tt/generator_vllm_stack.py) builds the device stack with
GLM53_STACK_BUILD_B rows (at least max_num_seqs, default max_num_seqs), every admitted user owns a full context on
device, and the speculative profiles' plugin lookahead must reach the adapter's draft length.
"""

import json

import pytest

from workflows.model_spec import (
    get_perf_reference_map,
    load_templates_from_yaml,
    resolve_model_spec,
)
from workflows.utils import get_repo_root_path
from workflows.workflow_types import DeviceTypes

GLM53_REPO = "zai-org/GLM-5.3-Flash"
GLM53_IMPLS = (
    "glm53_flash",
    "glm53_flash_mtp",
    "glm53_flash_mtp_mu",
    "glm53_flash_1m",
    "glm53_flash_128k",
    "glm53_flash_128k_mm",
)
# The multi-user MTP steps verify G (K + 1) rows on the B 16 build (tt-metal spec_mtp.py asserts the verify width
# fits the build's rows; generator_vllm_stack.spec_plan_for plans them for GLM53_SPEC_MULTI_W = 16).
SPEC_MULTI_BUILD_ROWS = 16


def _glm53_specs():
    templates = load_templates_from_yaml(
        get_repo_root_path() / "workflows" / "model_specs" / "dev" / "llm.yaml"
    )
    return [
        spec
        for template in templates
        if template.weights == [GLM53_REPO]
        for spec in template.expand_to_specs()
        if spec.device_type == DeviceTypes.BLACKHOLE_GALAXY
    ]


def _spec(impl_id):
    (spec,) = [s for s in _glm53_specs() if s.impl.impl_id == impl_id]
    return spec


def test_every_glm53_profile_is_listed_once_with_one_default():
    specs = _glm53_specs()
    assert sorted(s.impl.impl_id for s in specs) == sorted(GLM53_IMPLS)
    defaults = [s.impl.impl_id for s in specs if s.device_model_spec.default_impl]
    assert len(defaults) == 1
    resolved = resolve_model_spec(
        specs, model=GLM53_REPO, device="blackhole_galaxy", catalog_name="dev"
    )
    assert resolved.impl.impl_id == defaults[0]
    # every reference row a GLM-5.3 profile gets is a benchmark point: a list item without isl / osl (e.g. a
    # comment-only entry) would come back as a row of None values for every profile
    for impl_id in GLM53_IMPLS:
        rows = get_perf_reference_map(GLM53_REPO, {}, impl_id=impl_id).get(
            DeviceTypes.BLACKHOLE_GALAXY, []
        )
        assert all(r.isl and r.osl and r.max_concurrency for r in rows), impl_id
        if impl_id in ("glm53_flash", "glm53_flash_128k", "glm53_flash_1m"):
            assert rows, impl_id  # these profiles carry reference rows


@pytest.mark.parametrize("impl_id", GLM53_IMPLS)
def test_admission_is_resident_and_the_serving_defaults_stay_on_device(impl_id):
    dms = _spec(impl_id).device_model_spec
    max_num_seqs = int(dms.vllm_args["max_num_seqs"])
    # every admitted user is resident: the clients' concurrency is the engine's admission
    assert dms.max_concurrency == max_num_seqs
    # the logical KV pool: each admitted user owns a full context (the adapter's get_max_tokens_all_users)
    assert int(dms.vllm_args["max_model_len"]) == dms.max_context
    assert dms.max_tokens_all_users_override == max_num_seqs * dms.max_context
    assert dms.max_tokens_all_users == dms.max_tokens_all_users_override
    # the bounded top-k default that keeps requests omitting top_k on the stack's device sampler (max_device_top_k 10):
    # without it the plugin samples every such request's steps on the host
    assert json.loads(dms.vllm_args["override_generation_config"])["top_k"] == 10
    # tool calls: the glm47 parser's default strict level (function) gives every request with tools a grammar; auto
    # leaves tool_choice "auto" requests with non-strict tools and parallel_tool_calls left true without one
    assert dms.vllm_args["tool-strict-level"] == "auto"
    # structured output (and the tool calls that keep a grammar) speculates on glm53_flash_1m: tt-metal declares
    # supports_spec_device_mask only with GLM53_SPEC_SAMPLED and GLM53_DEVICE_GRAMMAR (generator_vllm_stack
    # spec_device_mask_enabled), and the plugin admits such requests on a plan with narrow decode and a
    # sample_on_device_mode (spec_masks_offered); glm53_flash_mtp / _mtp_mu refuse them, the plain profiles sample
    # them on the host
    env = dms.env_vars
    masked = env.get("GLM53_SPEC_DEVICE_MASK") == "1"
    assert masked == (impl_id == "glm53_flash_1m")
    if masked:
        assert env["GLM53_SPEC_SAMPLED"] == env["GLM53_DEVICE_GRAMMAR"] == "1"
        assert "GLM53_STACK_NARROW_WIDTHS" in env
        assert dms.override_tt_config["sample_on_device_mode"]
    # image input runs on the stack's multimodal class (generator_vllm_stack.declare_multimodal_class): the default 1M
    # profile (speculating image requests) and the 128K one; it needs the class override for the checkpoint's
    # architecture, the embedding table's extra rows (GLM53_STACK_MM) and vLLM's image limits with video refused (the
    # adapter encodes images only), and leaves the feature cache to the adapter
    images = "image" in _spec(impl_id).supported_modalities
    assert images == (impl_id in ("glm53_flash_1m", "glm53_flash_128k_mm"))
    overrides = dict(kv.split("=") for kv in env["TT_MODEL_CLASS_OVERRIDES"].split(","))
    mm_class = overrides["Glm5NextForConditionalGeneration"].endswith(
        ":GLM53StackForConditionalGeneration"
    )
    assert mm_class == images == (env.get("GLM53_STACK_MM") == "1")
    if images:
        limits = json.loads(dms.vllm_args["limit-mm-per-prompt"])
        assert limits["image"] > 0
        assert int(dms.vllm_args["mm-processor-cache-gb"]) == 0
        # video (tt-metal: frame groups as tower windows) on the 1M profile. Every image stays inside one tower call
        # (the 4096-patch buckets: no row bands). The 1M profile caps images only (images_kwargs): a video keeps vLLM's
        # 30,000-token video limit, cut across prefill steps (vllm-tt-plugin supports_chunked_multimodal_input); the
        # 128K profile, without video, caps them flat
        video = "video" in _spec(impl_id).supported_modalities
        assert video == (impl_id == "glm53_flash_1m") == (limits["video"] > 0)
        kwargs = json.loads(dms.vllm_args.get("mm-processor-kwargs", "{}"))
        assert set(kwargs) == ({"images_kwargs"} if video else {"max_image_tokens"})
        cap = kwargs["images_kwargs"] if video else kwargs
        assert 4 * int(cap["max_image_tokens"]) <= int(
            dms.env_vars["GLM53_STACK_MM_TOWER_PATCHES"]
        )
    # MMMU runs on the image profiles only: they select the eval variant that adds it to the shared GLM tasks
    from reference_config.evals.eval_config import ALL_EVAL_CONFIGS, resolve_eval_config

    cfg = resolve_eval_config(
        GLM53_REPO, _spec(impl_id), shared_configs=ALL_EVAL_CONFIGS
    )
    assert ("mmmu_val" in [t.task_name for t in cfg.tasks]) == images
    # the packed short-prompt prefill (GLM53_PF_PACKED) is on the 128K profiles only, and alike on both: image prompts
    # join its replays (tt-metal Glm53Generator._mm_packable); the 1M profiles keep one prompt per replay
    packed = env.get("GLM53_PF_PACKED")
    assert (packed is not None) == (
        impl_id in ("glm53_flash_128k", "glm53_flash_128k_mm")
    )
    if packed is not None:
        text_env = _spec("glm53_flash_128k").device_model_spec.env_vars
        assert packed == text_env["GLM53_PF_PACKED"]
        assert (
            env.get("GLM53_PF_PACKED_DEVMASK")
            == text_env.get("GLM53_PF_PACKED_DEVMASK")
            == "1"
        )


@pytest.mark.parametrize("impl_id", GLM53_IMPLS)
def test_the_build_holds_every_user_and_every_speculative_step(impl_id):
    dms = _spec(impl_id).device_model_spec
    env = dms.env_vars
    max_num_seqs = int(dms.vllm_args["max_num_seqs"])
    build_b = int(env.get("GLM53_STACK_BUILD_B", max_num_seqs))
    assert build_b >= max_num_seqs

    if "GLM53_SPEC_K" not in env:
        assert "speculative_config" not in dms.vllm_args
        return
    k = int(env["GLM53_SPEC_K"])
    m = int(env.get("GLM53_SPEC_STEPS_PER_CALL", "1"))
    spec_config = json.loads(dms.vllm_args["speculative_config"])
    # the plugin's draft length for M device steps per verify is M (K + 1) - 1 (generator_vllm_stack.spec_plugin_k)
    assert spec_config["num_speculative_tokens"] >= m * (k + 1) - 1

    multi_user = env.get("GLM53_SPEC_MULTI") == "1" or any(
        key in env for key in ("GLM53_SPEC_MULTI_USERS", "GLM53_SPEC_MULTI_ALT")
    )
    if multi_user:
        rows = int(env.get("GLM53_SPEC_MULTI_USERS", "0")) * (k + 1)
        if "GLM53_SPEC_MULTI_ALT" in env:
            alt_users, alt_k = (int(v) for v in env["GLM53_SPEC_MULTI_ALT"].split(":"))
            rows = max(rows, alt_users * (alt_k + 1))
        assert 0 < rows <= SPEC_MULTI_BUILD_ROWS
        assert build_b >= SPEC_MULTI_BUILD_ROWS

    if env.get("GLM53_SPEC_W8_VERIFY") == "1":
        # the width-8 verify runs the 8-row half of a 16-row multi-user step on the shared MTP state; tt-metal refuses
        # it otherwise (generator.spec_w8_env: GLM53_SPEC_MULTI + GLM53_SPEC_MTP_SPARSE on the B 16 build;
        # spec_w8_verify: a 16-row step with an even user count to halve)
        assert (
            env.get("GLM53_SPEC_MULTI") == "1"
            and env.get("GLM53_SPEC_MTP_SPARSE") == "1"
        )
        assert build_b == SPEC_MULTI_BUILD_ROWS
        steps = [(int(env.get("GLM53_SPEC_MULTI_USERS", "0")), k)]
        if "GLM53_SPEC_MULTI_ALT" in env:
            steps.append(tuple(int(v) for v in env["GLM53_SPEC_MULTI_ALT"].split(":")))
        assert any(
            g % 2 == 0 and g * (kk + 1) == SPEC_MULTI_BUILD_ROWS for g, kk in steps
        ), steps
