# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
import json
import math
import os

from config.constants import (
    DeviceTypes,
    ModelDisplayNames,
    ModelNames,
    SupportedModels,
    TrainingOptimizers,
    TrainingTrainers,
    training_model_id,
    training_presets_path,
)

from utils.dataset_loaders.dataset_resolver import AVAILABLE_DATASET_LOADERS

TRAINING_CATALOG_DATA = {
    "trainers": {
        TrainingTrainers.LORA: {"display_name": "LoRA", "supported": True},
        TrainingTrainers.SFT: {"display_name": "SFT", "supported": False},
    },
    "optimizers": {
        TrainingOptimizers.ADAMW: {"display_name": "AdamW", "supported": True},
    },
}


def _build_models_catalog(model: str):
    try:
        model_enum = ModelNames(model)
    except ValueError:
        return []
    try:
        model_config = SupportedModels[model_enum.name].value
        display_name = ModelDisplayNames[model_enum.name].value
    except KeyError:
        return []
    return [
        {
            "id": model_enum.value,
            "display_name": display_name,
            "supported": True,
            "model_config": model_config,
        }
    ]


def _build_clusters_catalog(device: str, device_mesh_shape: tuple, num_workers: int):
    try:
        dt = DeviceTypes(device)
    except ValueError:
        return []
    mesh_shape = list(device_mesh_shape)
    chips_per_worker = math.prod(mesh_shape)
    total_devices = num_workers * chips_per_worker
    return [
        {
            "id": dt.value,
            "display_name": dt.value.upper(),
            "supported": True,
            "partition": None,
            "mesh_shape": mesh_shape,
            "num_workers": num_workers,
            "topology": {
                "mesh_shape": mesh_shape,
                "nodes": num_workers,
                "total_devices": total_devices,
            },
        }
    ]


def build_training_catalog(
    device: str,
    device_mesh_shape: tuple,
    num_workers: int,
    model: str = "",
):
    models = _build_models_catalog(model)
    presets = _training_presets()
    resolved_model = training_model_id(model) if model else ""
    if (
        not models
        and resolved_model
        and any(p.get("model") == resolved_model for p in presets)
    ):
        # A model covered by a training preset: either a HuggingFace id not in
        # ModelNames, or a ModelNames entry without a ModelDisplayNames entry.
        models = [
            {
                "id": model,
                "display_name": model,
                "supported": True,
                "model_config": resolved_model,
            }
        ]
    clusters = _build_clusters_catalog(device, device_mesh_shape, num_workers)

    datasets = [
        {
            "id": loader.value,
            "display_name": loader.value,
            "supported": True,
        }
        for loader in AVAILABLE_DATASET_LOADERS
    ]

    trainers = [
        {
            "id": t.value,
            "display_name": meta["display_name"],
            "supported": meta["supported"],
        }
        for t, meta in TRAINING_CATALOG_DATA["trainers"].items()
    ]

    optimizers = [
        {
            "id": o.value,
            "display_name": meta["display_name"],
            "supported": meta["supported"],
        }
        for o, meta in TRAINING_CATALOG_DATA["optimizers"].items()
    ]

    supported_trainers = [
        t.value
        for t, meta in TRAINING_CATALOG_DATA["trainers"].items()
        if meta["supported"]
    ]
    supported_optimizers = [
        o.value
        for o, meta in TRAINING_CATALOG_DATA["optimizers"].items()
        if meta["supported"]
    ]

    return {
        "supported": {
            "trainers": supported_trainers,
            "optimizers": supported_optimizers,
        },
        "models": models,
        "datasets": datasets,
        "trainers": trainers,
        "optimizers": optimizers,
        "clusters": clusters,
        "presets": presets,
    }


def _training_presets() -> list:
    """The training presets the runner trains with (written at its warmup): each
    one's name, method (lora, full), model, device type and limits. Empty until a
    runner has warmed up."""
    path = training_presets_path()
    if not os.path.isfile(path):
        return []
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return []
