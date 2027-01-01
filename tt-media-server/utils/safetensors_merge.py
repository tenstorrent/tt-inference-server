# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Merge a LoRA adapter into its base model on their safetensors files: no model code.

For each weight the adapter adapts, W += scale * B @ A (transposed for a layer that
stores its weight fan-in first, PEFT's ``fan_in_fan_out``), where scale is
lora_alpha / r, or lora_alpha / sqrt(r) with rsLoRA. The adapter's tensors name the
base model's weights (``base_model.model.<weight path minus .weight>.lora_A.weight``),
so the merge needs only the tensor names: a model brought up for training, whose
architecture `transformers` doesn't know, merges like any other. The base model's
shards are rewritten one at a time, with their names and index, and its config,
tokenizer and other files are copied. Each merge is computed in float32 and written
in the weight's own dtype.
"""

import json
import math
import os
import re
import shutil
import tempfile

ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
_ADAPTER_KEY = re.compile(
    r"^(?:base_model\.model\.)?(?P<module>.+)\.lora_(?P<part>[AB])(?:\.default)?\.weight$"
)
_ALLOWED_CONFIG_KEYS = frozenset(
    {
        "peft_type",
        "r",
        "lora_alpha",
        "use_rslora",
        "fan_in_fan_out",
        "bias",
        "init_lora_weights",
        "target_modules",
        "exclude_modules",
        "base_model_name_or_path",
        "revision",
        "task_type",
        "inference_mode",
        "lora_dropout",
        "layers_to_transform",
        "layers_pattern",
        "modules_to_save",
        "peft_version",
        "auto_mapping",
        "megatron_config",
        "megatron_core",
        "qalora_group_size",
        "use_qalora",
        "use_dora",
        "alpha_pattern",
        "rank_pattern",
        "lora_bias",
        "loftq_config",
        "corda_config",
        "eva_config",
        "arrow_config",
        "alora_invocation_tokens",
        "use_bdlora",
        "trainable_token_indices",
        "layer_replication",
        "runtime_config",
        "ensure_weight_tying",
        "target_parameters",
    }
)
_UNSUPPORTED_TRUTHY_KEYS = frozenset(
    {
        "alpha_pattern",
        "rank_pattern",
        "use_dora",
        "use_qalora",
        "modules_to_save",
        "lora_bias",
        "loftq_config",
        "corda_config",
        "eva_config",
        "arrow_config",
        "alora_invocation_tokens",
        "use_bdlora",
        "trainable_token_indices",
        "layer_replication",
        "target_parameters",
        "megatron_config",
        "ensure_weight_tying",
    }
)
_ALLOWED_INIT_LORA_STRINGS = frozenset({"gaussian", "orthogonal"})
_FLOAT_DTYPE_NAMES = frozenset({"float16", "bfloat16", "float32"})


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"{ADAPTER_CONFIG} contains non-standard JSON constant {token!r}")


def _dtype_name(dtype: object) -> str:
    name = getattr(dtype, "name", None)
    if isinstance(name, str):
        return name
    return str(dtype).removeprefix("torch.")


def _tensor_all_finite(tensor: object) -> bool:
    if hasattr(tensor, "isfinite"):
        return bool(tensor.isfinite().all())
    arr = getattr(tensor, "_arr", None)
    if arr is not None:
        import numpy as np

        return bool(np.isfinite(arr).all())
    import torch

    return bool(torch.isfinite(tensor).all())


def _adapter(adapter_dir: str) -> tuple[dict, int, float, bool]:
    """The adapter's (A, B) per base weight name, rank, scale, and whether its layers
    store their weights fan-in first."""
    from safetensors.torch import load_file

    with open(os.path.join(adapter_dir, ADAPTER_CONFIG), encoding="utf-8") as handle:
        config = json.load(handle, parse_constant=_reject_json_constant)
    if not isinstance(config, dict):
        raise ValueError(
            f"{ADAPTER_CONFIG} must be a JSON object, got {type(config).__name__}"
        )
    if config.get("peft_type", "LORA") != "LORA":
        raise ValueError(f"not a LoRA adapter: peft_type {config.get('peft_type')!r}")
    bias = config.get("bias", "none")
    if bias not in (None, "none"):
        raise ValueError(
            f"trained biases (bias={bias!r}) aren't supported by the merge on files"
        )
    init_lora_weights = config.get("init_lora_weights", True)
    if (
        init_lora_weights is not None
        and not isinstance(init_lora_weights, bool)
        and not (
            isinstance(init_lora_weights, str)
            and init_lora_weights in _ALLOWED_INIT_LORA_STRINGS
        )
    ):
        raise ValueError(
            f"init_lora_weights={init_lora_weights!r} isn't supported by the merge on files"
        )
    for key, value in config.items():
        if key in _UNSUPPORTED_TRUTHY_KEYS and value:
            if key == "use_dora":
                raise ValueError("DoRA adapters aren't supported by the merge on files")
            raise ValueError(f"{key} isn't supported by the merge on files")
        if key not in _ALLOWED_CONFIG_KEYS and value:
            raise ValueError(f"{key} isn't supported by the merge on files")

    raw_r = config.get("r")
    if isinstance(raw_r, bool) or not isinstance(raw_r, int) or raw_r <= 0:
        raise ValueError(f"LoRA rank r must be a positive integer, got {raw_r!r}")
    raw_alpha = config.get("lora_alpha")
    if (
        isinstance(raw_alpha, bool)
        or not isinstance(raw_alpha, (int, float))
        or not math.isfinite(float(raw_alpha))
    ):
        raise ValueError(f"lora_alpha must be a finite number, got {raw_alpha!r}")
    use_rslora = config.get("use_rslora", False)
    if not isinstance(use_rslora, bool):
        raise ValueError(f"use_rslora must be a bool, got {use_rslora!r}")
    fan_in_fan_out = config.get("fan_in_fan_out", False)
    if not isinstance(fan_in_fan_out, bool):
        raise ValueError(f"fan_in_fan_out must be a bool, got {fan_in_fan_out!r}")

    r, alpha = raw_r, float(raw_alpha)
    scale = alpha / math.sqrt(r) if use_rslora else alpha / r
    pairs: dict[str, dict[str, object]] = {}
    for key, tensor in load_file(os.path.join(adapter_dir, ADAPTER_WEIGHTS)).items():
        match = _ADAPTER_KEY.match(key)
        if match is None:
            raise ValueError(
                f"the adapter holds {key!r}, which is no LoRA A or B weight"
            )
        weight_name = f"{match['module']}.weight"
        part = match["part"]
        slot = pairs.setdefault(weight_name, {})
        if part in slot:
            raise ValueError(
                f"the adapter defines duplicate lora_{part} weights for {weight_name!r}"
            )
        slot[part] = tensor
    if not pairs:
        raise ValueError(f"{adapter_dir} holds no LoRA adapter weights")
    if incomplete := sorted(name for name, pair in pairs.items() if len(pair) != 2):
        raise ValueError(f"the adapter lacks A or B for {incomplete}")
    return pairs, r, scale, fan_in_fan_out


def _allowed_shard_roots(base_real: str) -> tuple[str, ...]:
    """Allow shards inside *base_real*, plus the per-repo ``blobs/`` directory (and
    cache-wide ``hub/blobs/`` shared store) of a HuggingFace Hub cache snapshot
    (``.../models--<org>--<repo>/snapshots/<rev>``)."""
    roots = [base_real]
    parent = os.path.dirname(base_real)
    if os.path.basename(parent) == "snapshots":
        repo_dir = os.path.dirname(parent)
        candidates = [os.path.join(repo_dir, "blobs")]
        if os.path.basename(repo_dir).startswith("models--"):
            candidates.append(os.path.join(os.path.dirname(repo_dir), "blobs"))
        for candidate in candidates:
            blobs_dir = os.path.realpath(candidate)
            if os.path.isdir(blobs_dir):
                roots.append(blobs_dir)
    return tuple(roots)


def _validate_shard_name(shard: object, base_dir: str) -> str:
    if (
        not isinstance(shard, str)
        or not shard
        or os.path.isabs(shard)
        or os.path.basename(shard) != shard
        or not shard.endswith(".safetensors")
    ):
        raise ValueError(f"invalid safetensors shard name in index: {shard!r}")
    base_real = os.path.realpath(base_dir)
    shard_path = os.path.join(base_dir, shard)
    if not os.path.isfile(shard_path):
        raise FileNotFoundError(f"indexed shard {shard!r} not found in {base_dir}")
    shard_real = os.path.realpath(shard_path)
    if not any(
        os.path.commonpath([root, shard_real]) == root
        for root in _allowed_shard_roots(base_real)
    ):
        raise ValueError(f"indexed shard {shard!r} resolves outside {base_dir}")
    return shard


def _shards(base_dir: str) -> list[str]:
    index = os.path.join(base_dir, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index, encoding="utf-8") as handle:
            data = json.load(handle)
        weight_map = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"{index} must contain a non-empty weight_map object")
        return sorted({_validate_shard_name(s, base_dir) for s in weight_map.values()})
    if os.path.isfile(os.path.join(base_dir, "model.safetensors")):
        return [_validate_shard_name("model.safetensors", base_dir)]
    raise FileNotFoundError(f"{base_dir} holds no model.safetensors (or its index)")


def _check_distinct_dirs(base_dir: str, output_dir: str) -> None:
    base_real = os.path.realpath(base_dir)
    out_real = os.path.realpath(output_dir)
    if base_real == out_real or os.path.commonpath([base_real, out_real]) in (
        base_real,
        out_real,
    ):
        raise ValueError(
            f"output_dir ({output_dir!r}) must be distinct from and non-overlapping with base_dir ({base_dir!r})"
        )


def _read_base_config(base_dir: str) -> dict | None:
    cfg_path = os.path.join(base_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return None
    try:
        with open(cfg_path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def merge_adapter_files(base_dir: str, adapter_dir: str, output_dir: str) -> None:
    """Write the base model at *base_dir* with the LoRA adapter at *adapter_dir*
    merged into it to *output_dir*, as a HuggingFace model directory."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    _check_distinct_dirs(base_dir, output_dir)
    pairs, rank, scale, fan_in_fan_out = _adapter(adapter_dir)
    base_cfg = _read_base_config(base_dir)
    if base_cfg and base_cfg.get("quantization_config"):
        raise ValueError(
            "quantized base models (quantization_config) aren't supported by the merge on files"
        )
    shards = _shards(base_dir)

    out_abs = os.path.abspath(output_dir)
    if os.path.islink(out_abs):
        raise ValueError(f"output_dir ({output_dir!r}) must not be a symlink")
    if os.path.exists(out_abs) and not os.path.isdir(out_abs):
        raise ValueError(
            f"output_dir ({output_dir!r}) already exists and is not a directory"
        )
    out_parent = os.path.dirname(out_abs)
    os.makedirs(out_parent, exist_ok=True)
    stage_dir = tempfile.mkdtemp(prefix=".safetensors_merge_", dir=out_parent)
    try:
        merged: set[str] = set()
        for shard in shards:
            src_shard = os.path.join(base_dir, shard)
            dst_shard = os.path.join(stage_dir, shard)
            with safe_open(src_shard, framework="pt") as f:
                keys = list(f.keys())
                if not any(name in pairs for name in keys):
                    shutil.copy2(src_shard, dst_shard)
                    continue
                metadata = f.metadata() or {"format": "pt"}
                tensors = {name: f.get_tensor(name) for name in keys}
            for name, weight in tensors.items():
                if name not in pairs:
                    continue
                if _dtype_name(weight.dtype) not in _FLOAT_DTYPE_NAMES:
                    raise ValueError(
                        f"{name}: unsupported base weight dtype {weight.dtype!r}; "
                        f"expected one of {sorted(_FLOAT_DTYPE_NAMES)}"
                    )
                a_raw, b_raw = pairs[name]["A"], pairs[name]["B"]
                for label, raw_t in (("A", a_raw), ("B", b_raw)):
                    if _dtype_name(raw_t.dtype) not in _FLOAT_DTYPE_NAMES:
                        raise ValueError(
                            f"{name}: unsupported LoRA {label} dtype {raw_t.dtype!r}; "
                            f"expected one of {sorted(_FLOAT_DTYPE_NAMES)}"
                        )
                if (
                    len(a_raw.shape) != 2
                    or len(b_raw.shape) != 2
                    or len(weight.shape) != 2
                ):
                    raise ValueError(
                        f"{name}: only 2-D LoRA weights are supported "
                        f"(got weight {list(weight.shape)}, A {list(a_raw.shape)}, B {list(b_raw.shape)})"
                    )
                if a_raw.shape[0] != rank or b_raw.shape[1] != rank:
                    raise ValueError(
                        f"{name}: adapter tensor rank (A={a_raw.shape[0]}, B={b_raw.shape[1]}) "
                        f"does not match adapter_config.json r={rank}"
                    )
                a, b = a_raw.float(), b_raw.float()
                delta = (b @ a) * scale
                if fan_in_fan_out:
                    delta = delta.T
                if delta.shape != weight.shape:
                    raise ValueError(
                        f"{name}: the adapter's update is {list(delta.shape)}, the weight {list(weight.shape)}"
                    )
                updated = (weight.float() + delta).to(weight.dtype)
                if not _tensor_all_finite(updated):
                    raise ValueError(
                        f"{name}: merged weight contains non-finite values (NaN or Inf)"
                    )
                tensors[name] = updated
                merged.add(name)
            save_file(tensors, dst_shard, metadata=metadata)

        if unmatched := sorted(set(pairs) - merged):
            raise ValueError(
                f"the base model has no weights {unmatched} that the adapter adapts"
            )

        untie_head = bool(
            base_cfg
            and base_cfg.get("tie_word_embeddings") is not False
            and "lm_head.weight" in merged
        )
        for entry in os.listdir(base_dir):
            source = os.path.join(base_dir, entry)
            if os.path.isfile(source) and not entry.endswith(
                (".safetensors", ".bin", ".pt", ".pth")
            ):
                dst_file = os.path.join(stage_dir, entry)
                if entry == "config.json" and untie_head:
                    updated_cfg = {**base_cfg, "tie_word_embeddings": False}
                    with open(dst_file, "w", encoding="utf-8") as handle:
                        json.dump(updated_cfg, handle, indent=2)
                else:
                    shutil.copy2(source, dst_file)

        if os.path.islink(out_abs):
            raise ValueError(f"output_dir ({output_dir!r}) must not be a symlink")
        if os.path.exists(out_abs):
            backup_dir = os.path.join(
                out_parent, f".safetensors_merge_backup_{os.getpid()}_{id(stage_dir)}"
            )
            os.replace(out_abs, backup_dir)
            try:
                os.replace(stage_dir, out_abs)
            except BaseException:
                if not os.path.exists(out_abs) and os.path.exists(backup_dir):
                    os.replace(backup_dir, out_abs)
                raise
            shutil.rmtree(backup_dir, ignore_errors=True)
        else:
            os.replace(stage_dir, out_abs)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
