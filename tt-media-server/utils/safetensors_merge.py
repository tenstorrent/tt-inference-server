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

ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
_ADAPTER_KEY = re.compile(
    r"^(?:base_model\.model\.)?(?P<module>.+)\.lora_(?P<part>[AB])(?:\.default)?\.weight$"
)


def _adapter(adapter_dir: str) -> tuple[dict, float, bool]:
    """The adapter's (A, B) per base weight name, its scale, and whether its layers
    store their weights fan-in first."""
    from safetensors.torch import load_file

    with open(os.path.join(adapter_dir, ADAPTER_CONFIG), encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("peft_type", "LORA") != "LORA":
        raise ValueError(f"not a LoRA adapter: peft_type {config.get('peft_type')!r}")
    for unsupported in ("alpha_pattern", "rank_pattern"):
        if config.get(unsupported):
            raise ValueError(f"{unsupported} isn't supported by the merge on files")
    if config.get("use_dora"):
        raise ValueError("DoRA adapters aren't supported by the merge on files")
    r, alpha = int(config["r"]), float(config["lora_alpha"])
    if r <= 0:
        raise ValueError(f"LoRA rank r must be positive, got {r}")
    scale = alpha / math.sqrt(r) if config.get("use_rslora") else alpha / r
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
    return pairs, scale, bool(config.get("fan_in_fan_out"))


def _shards(base_dir: str) -> list[str]:
    index = os.path.join(base_dir, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index, encoding="utf-8") as handle:
            return sorted(set(json.load(handle)["weight_map"].values()))
    if os.path.isfile(os.path.join(base_dir, "model.safetensors")):
        return ["model.safetensors"]
    raise FileNotFoundError(f"{base_dir} holds no model.safetensors (or its index)")


def merge_adapter_files(base_dir: str, adapter_dir: str, output_dir: str) -> None:
    """Write the base model at *base_dir* with the LoRA adapter at *adapter_dir*
    merged into it to *output_dir*, as a HuggingFace model directory."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    pairs, scale, fan_in_fan_out = _adapter(adapter_dir)
    os.makedirs(output_dir, exist_ok=True)
    merged = set()
    for shard in _shards(base_dir):
        with safe_open(os.path.join(base_dir, shard), framework="pt") as f:
            metadata = f.metadata() or {"format": "pt"}
            tensors = {name: f.get_tensor(name) for name in f.keys()}
        for name, weight in tensors.items():
            if name not in pairs:
                continue
            a, b = pairs[name]["A"].float(), pairs[name]["B"].float()
            delta = (b @ a) * scale
            if fan_in_fan_out:
                delta = delta.T
            if delta.shape != weight.shape:
                raise ValueError(
                    f"{name}: the adapter's update is {list(delta.shape)}, the weight {list(weight.shape)}"
                )
            tensors[name] = (weight.float() + delta).to(weight.dtype)
            merged.add(name)
        save_file(tensors, os.path.join(output_dir, shard), metadata=metadata)
    if unmatched := sorted(set(pairs) - merged):
        raise ValueError(
            f"the base model has no weights {unmatched} the adapter adapts"
        )
    for entry in os.listdir(base_dir):
        source = os.path.join(base_dir, entry)
        if os.path.isfile(source) and not entry.endswith(
            (".safetensors", ".bin", ".pt", ".pth")
        ):
            shutil.copy2(source, os.path.join(output_dir, entry))
