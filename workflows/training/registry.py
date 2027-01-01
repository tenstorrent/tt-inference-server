# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Maps a (model, device) training run to its checked-in loss expectation.

Explicit rather than derived: the expectation file name encodes the dataset and
device, which cannot be reconstructed from the model name alone. Add a row here
when onboarding a new training test.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

EXPECTED_CONFIG_DIR = Path(__file__).parent / "expected"

# Keyed on model_spec.model_name (the weights basename, e.g.
# "Llama-3.1-8B-Instruct"), which is what _build_training_cmd forwards — NOT the
# full HF repo path.
_EXPECTED_BY_MODEL_DEVICE: Dict[Tuple[str, str], str] = {
    # Llama 3.1 8B SST-2 LoRA runs full-board meshes (P150 [1, 1], P300 [1, 2] TP,
    # P300X2 [1, 4] TP); all share this expectation template until per-TP curves diverge.
    ("Llama-3.1-8B-Instruct", "p150"): "llama_3_1_8b_instruct_sst2.yaml",
    ("Llama-3.1-8B-Instruct", "p300"): "llama_3_1_8b_instruct_sst2.yaml",
    ("Llama-3.1-8B-Instruct", "p300x2"): "llama_3_1_8b_instruct_sst2.yaml",
}


def expected_config_path(model_name: str, device: str) -> Path:
    """Resolve the expectation YAML for a (model, device), or raise.

    Raises loudly with the known keys so a missing mapping is obvious in CI
    rather than silently skipping the loss gate.
    """
    key = (model_name, str(device).lower())
    filename = _EXPECTED_BY_MODEL_DEVICE.get(key)
    if filename is None:
        known = ", ".join(f"{m} on {d}" for (m, d) in _EXPECTED_BY_MODEL_DEVICE)
        raise KeyError(
            f"No training loss expectation registered for {model_name} on {device}. "
            f"Known: {known}. Add a row to workflows/training/registry.py and a "
            f"YAML under {EXPECTED_CONFIG_DIR}."
        )
    return EXPECTED_CONFIG_DIR / filename
