# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import copy
import inspect
import json
import os
import re
import sys
import types
from unittest.mock import MagicMock

# CRITICAL: Import and setup REAL numpy FIRST before anything else
# This ensures that when memory_queue.py imports numpy, it gets the real one
import numpy as np

sys.modules["numpy"] = np
if hasattr(np, "core"):
    sys.modules["numpy.core"] = np.core
if hasattr(np, "_core"):
    sys.modules["numpy._core"] = np._core

# Prefer the real PIL when it's installed. Tests that exercise actual image
# decoding (e.g. tests/test_image_manager.py) would otherwise see a MagicMock for Image.new
# and silently produce empty payloads that fail downstream validation.
# The mock_modules loop below preserves the legacy mock fallback for envs
# without Pillow installed, since `if module not in sys.modules` skips it.
try:
    import PIL  # noqa: F401
    import PIL.Image  # noqa: F401
except ImportError:
    pass

# Only then import pytest
import pytest

# tt-metal's Wan, MiniMax-H3 and Ideogram 4 policies, for real where tt-metal is
# importable. They load before the mocks below; the torch, ttnn and `models`
# modules they import are then dropped again, so the other tests see the same
# mocks as without tt-metal.
_TT_METAL_POLICY_MODULES = (
    "models.tt_dit.pipelines.wan.policy",
    "models.tt_dit.pipelines.minimax_h3.policy",
    "models.tt_dit.pipelines.minimax_h3.packing",
    "models.tt_dit.pipelines.minimax_h3.packing_ref2va",
    "models.tt_dit.pipelines.ideogram4.policy",
)
_modules_before_tt_metal = set(sys.modules)
try:
    import models.tt_dit.pipelines.ideogram4.policy  # noqa: F401
    import models.tt_dit.pipelines.minimax_h3.policy  # noqa: F401
    import models.tt_dit.pipelines.wan.policy  # noqa: F401

    TT_METAL_POLICY_IS_REAL = True
except ImportError:
    TT_METAL_POLICY_IS_REAL = False
if TT_METAL_POLICY_IS_REAL:
    _tt_metal_policies = {name: sys.modules[name] for name in _TT_METAL_POLICY_MODULES}
else:
    from tests.fake_tt_metal_policy import placeholder_policies

    _tt_metal_policies = placeholder_policies()

# tt-metal's FLUX.3 pipeline where importable, for the constants drift test
_TT_METAL_FLUX3_MODULES = (
    "models.tt_dit.pipelines.flux3_klein.pipeline_flux3_klein",
    "models.tt_dit.pipelines.flux3_klein.upsampler_flux3_klein",
)
try:
    import models.tt_dit.pipelines.flux3_klein.pipeline_flux3_klein  # noqa: F401
    import models.tt_dit.pipelines.flux3_klein.upsampler_flux3_klein  # noqa: F401

    _tt_metal_flux3 = {name: sys.modules[name] for name in _TT_METAL_FLUX3_MODULES}
except ImportError:
    _tt_metal_flux3 = None

# Mock modules that are not available in test environment
mock_modules = [
    "ttnn",
    "torch",
    "transformers",
    "PIL",
    "diffusers",
    "torchvision",
    # "numpy",  # REMOVED - we use real numpy now
    "cv2",
    "pyarrow",
    "vllm",
    "torch_xla",
    "datasets",
    "pytorchcv",
    "peft",
]

for _name in set(sys.modules) - _modules_before_tt_metal:
    if _name.partition(".")[0] in {*mock_modules, "models"}:
        del sys.modules[_name]

# Add mocks to sys.modules before any imports
for module in mock_modules:
    if module not in sys.modules:
        mock = MagicMock()

        # Special configurations for specific modules
        if module == "ttnn":
            mock.get_arch_name = MagicMock(return_value="blackhole")
            mock.device = MagicMock()
            mock.open_device = MagicMock()
            mock.close_device = MagicMock()
            mock.experimental = MagicMock()
            mock.experimental.tensor = MagicMock()
            # Add data types
            mock.bfloat16 = MagicMock()
            mock.float32 = MagicMock()
            mock.int32 = MagicMock()
            mock.uint32 = MagicMock()
            # Add common functions
            mock.to_device = MagicMock()
            mock.from_device = MagicMock()
            mock.deallocate = MagicMock()
            mock.matmul = MagicMock()
            mock.add = MagicMock()
            mock.multiply = MagicMock()
            mock.reshape = MagicMock()
            mock.transpose = MagicMock()
            mock.permute = MagicMock()
            mock.concat = MagicMock()
            mock.split = MagicMock()
            mock.slice = MagicMock()
            # Add memory configs and storage types
            mock.DRAM_MEMORY_CONFIG = MagicMock()
            mock.L1_MEMORY_CONFIG = MagicMock()
            mock.TILE_LAYOUT = MagicMock()
            mock.ROW_MAJOR_LAYOUT = MagicMock()
            # Add core grid types
            mock.CoreRangeSet = MagicMock()
            mock.CoreRange = MagicMock()
            mock.CoreCoord = MagicMock()
            # Add Conv2D slice types
            mock.Conv2dDRAMSliceHeight = MagicMock()
            mock.Conv2dDRAMSliceWidth = MagicMock()
            mock.Conv2dL1Full = MagicMock()
            # Add model preprocessing
            mock.model_preprocessing = MagicMock()
            mock.model_preprocessing.preprocess_model_parameters = MagicMock()
            mock.model_preprocessing.Conv2dArgs = MagicMock()
            # Add Device and Tensor types
            mock.Device = MagicMock()
            mock.Tensor = MagicMock()
            # Add utils_for_testing
            mock.utils_for_testing = MagicMock()
            mock.utils_for_testing.assert_with_pcc = MagicMock()
        elif module == "torch":
            mock.cuda = MagicMock()
            mock.cuda.is_available = MagicMock(return_value=False)
            mock.device = MagicMock(return_value="cpu")
            mock.nn = MagicMock()
            mock.nn.Module = MagicMock()
            mock.nn.Linear = MagicMock()
            mock.nn.Conv2d = MagicMock()
            mock.nn.GroupNorm = MagicMock()
            mock.nn.SiLU = MagicMock()
            mock.nn.Dropout = MagicMock()
            mock.nn.functional = MagicMock()
            mock.nn.init = MagicMock()
            mock.utils = MagicMock()
            mock.utils.data = MagicMock()
            mock.hub = MagicMock()
            mock.hub.load = MagicMock()
            mock.distributed = MagicMock()
            mock.tensor = MagicMock()
            mock.zeros = MagicMock()
            mock.ones = MagicMock()
            mock.randn = MagicMock()
        elif module == "transformers":
            mock.models = MagicMock()
            mock.models.whisper = MagicMock()
            mock.generation = MagicMock()
            mock.generation.configuration_utils = MagicMock()
            mock.generation.configuration_utils.GenerationConfig = MagicMock()
            mock.generation.logits_process = MagicMock()
            # Add all the logits processors
            for processor_name in [
                "EncoderNoRepeatNGramLogitsProcessor",
                "EncoderRepetitionPenaltyLogitsProcessor",
                "ExponentialDecayLengthPenalty",
                "ForcedBOSTokenLogitsProcessor",
                "ForcedEOSTokenLogitsProcessor",
                "HammingDiversityLogitsProcessor",
                "InfNanRemoveLogitsProcessor",
                "LogitNormalization",
                "LogitsProcessorList",
                "MinLengthLogitsProcessor",
                "MinNewTokensLengthLogitsProcessor",
                "NoBadWordsLogitsProcessor",
                "NoRepeatNGramLogitsProcessor",
                "PrefixConstrainedLogitsProcessor",
                "RepetitionPenaltyLogitsProcessor",
                "SuppressTokensAtBeginLogitsProcessor",
                "SuppressTokensLogitsProcessor",
            ]:
                setattr(mock.generation.logits_process, processor_name, MagicMock())
        elif module == "PIL":
            # Set up PIL.Image as a submodule
            image_mock = MagicMock()
            mock.Image = image_mock
            # Also add it as a separate module
            sys.modules["PIL.Image"] = image_mock
        elif module == "diffusers":
            mock.image_processor = MagicMock()
            mock.image_processor.VaeImageProcessor = MagicMock()
            mock.models = MagicMock()
            mock.models.autoencoders = MagicMock()
            mock.models.autoencoders.autoencoder_kl = MagicMock()
            mock.models.autoencoders.autoencoder_kl.AutoencoderKL = MagicMock()
            mock.models.transformers = MagicMock()
            mock.models.transformers.transformer_sd3 = MagicMock()
            mock.models.transformers.transformer_sd3.SD3Transformer2DModel = MagicMock()
            mock.schedulers = MagicMock()
            mock.schedulers.scheduling_flow_match_euler_discrete = MagicMock()
            mock.schedulers.scheduling_flow_match_euler_discrete.FlowMatchEulerDiscreteScheduler = MagicMock()
        elif module == "torchvision":
            mock.transforms = MagicMock()
            mock.transforms.functional = MagicMock()
            # Create ops as a proper submodule
            ops_module = MagicMock()
            ops_module.misc = MagicMock()
            mock.ops = ops_module
            mock.models = MagicMock()
            mock.datasets = MagicMock()
        elif module == "pytorchcv":
            mock.model_provider = MagicMock()
            # Create a mock model that looks like a PyTorch model
            mock_model = MagicMock()
            mock_model.eval = MagicMock(return_value=mock_model)
            mock_model.to = MagicMock(return_value=mock_model)
            mock.model_provider.get_model = MagicMock(return_value=mock_model)
        elif module == "vllm":
            # Mock vllm module with all necessary submodules
            mock.AsyncEngineArgs = MagicMock()
            mock.AsyncLLMEngine = MagicMock()
            mock.SamplingParams = MagicMock()
            mock.sampling_params = MagicMock()
            mock.sampling_params.RequestOutputKind = MagicMock()

        sys.modules[module] = mock

# Ensure submodules are also mocked - use existing parent mocks where possible
submodules = {
    "torch.nn": sys.modules["torch"].nn if "torch" in sys.modules else MagicMock(),
    "torch.nn.functional": sys.modules["torch"].nn.functional
    if "torch" in sys.modules
    else MagicMock(),
    "torch.nn.init": sys.modules["torch"].nn.init
    if "torch" in sys.modules
    else MagicMock(),
    "torch.utils": sys.modules["torch"].utils
    if "torch" in sys.modules
    else MagicMock(),
    "torch.utils.data": sys.modules["torch"].utils.data
    if "torch" in sys.modules
    else MagicMock(),
    "torch.hub": sys.modules["torch"].hub if "torch" in sys.modules else MagicMock(),
    "torch.distributed": sys.modules["torch"].distributed
    if "torch" in sys.modules
    else MagicMock(),
    "transformers.models": sys.modules["transformers"].models
    if "transformers" in sys.modules
    else MagicMock(),
    "transformers.models.whisper": sys.modules["transformers"].models.whisper
    if "transformers" in sys.modules
    else MagicMock(),
    "transformers.generation": sys.modules["transformers"].generation
    if "transformers" in sys.modules
    else MagicMock(),
    "transformers.generation.configuration_utils": sys.modules[
        "transformers"
    ].generation.configuration_utils
    if "transformers" in sys.modules
    else MagicMock(),
    "transformers.generation.logits_process": sys.modules[
        "transformers"
    ].generation.logits_process
    if "transformers" in sys.modules
    else MagicMock(),
    "ttnn.experimental": sys.modules["ttnn"].experimental
    if "ttnn" in sys.modules
    else MagicMock(),
    "ttnn.experimental.tensor": sys.modules["ttnn"].experimental.tensor
    if "ttnn" in sys.modules
    else MagicMock(),
    "ttnn.device": sys.modules["ttnn"].device if "ttnn" in sys.modules else MagicMock(),
    "ttnn.model_preprocessing": sys.modules["ttnn"].model_preprocessing
    if "ttnn" in sys.modules
    else MagicMock(),
    "ttnn.utils_for_testing": sys.modules["ttnn"].utils_for_testing
    if "ttnn" in sys.modules
    else MagicMock(),
    "numpy.core": sys.modules.get("numpy.core", MagicMock()),
    "numpy.core.multiarray": sys.modules.get("numpy.core", MagicMock()),
    "numpy._core": sys.modules.get("numpy._core", MagicMock()),
    "numpy._core.multiarray": sys.modules.get("numpy._core", MagicMock()),
    "diffusers.image_processor": sys.modules["diffusers"].image_processor
    if "diffusers" in sys.modules
    else MagicMock(),
    "diffusers.models": sys.modules["diffusers"].models
    if "diffusers" in sys.modules
    else MagicMock(),
    "diffusers.models.modeling_outputs": MagicMock(),
    "diffusers.models.autoencoders": sys.modules["diffusers"].models.autoencoders
    if "diffusers" in sys.modules
    else MagicMock(),
    "diffusers.models.autoencoders.autoencoder_kl": sys.modules[
        "diffusers"
    ].models.autoencoders.autoencoder_kl
    if "diffusers" in sys.modules
    else MagicMock(),
    "diffusers.models.autoencoders.vae": MagicMock(),
    "diffusers.models.transformers": sys.modules["diffusers"].models.transformers
    if "diffusers" in sys.modules
    else MagicMock(),
    "diffusers.models.transformers.transformer_sd3": sys.modules[
        "diffusers"
    ].models.transformers.transformer_sd3
    if "diffusers" in sys.modules
    else MagicMock(),
    "diffusers.schedulers": sys.modules["diffusers"].schedulers
    if "diffusers" in sys.modules
    else MagicMock(),
    "diffusers.schedulers.scheduling_flow_match_euler_discrete": sys.modules[
        "diffusers"
    ].schedulers.scheduling_flow_match_euler_discrete
    if "diffusers" in sys.modules
    else MagicMock(),
    "torchvision.transforms": sys.modules["torchvision"].transforms
    if "torchvision" in sys.modules
    else MagicMock(),
    "torchvision.transforms.functional": sys.modules[
        "torchvision"
    ].transforms.functional
    if "torchvision" in sys.modules
    else MagicMock(),
    "torchvision.ops": sys.modules["torchvision"].ops
    if "torchvision" in sys.modules
    else MagicMock(),
    "torchvision.ops.misc": sys.modules["torchvision"].ops.misc
    if "torchvision" in sys.modules
    else MagicMock(),
    "torchvision.datasets": sys.modules["torchvision"].datasets
    if "torchvision" in sys.modules
    else MagicMock(),
    "pytorchcv.model_provider": sys.modules["pytorchcv"].model_provider
    if "pytorchcv" in sys.modules
    else MagicMock(),
    "torch_xla.core": MagicMock(),
    "torch_xla.core.xla_model": MagicMock(),
    "torch_xla.runtime": MagicMock(),
    "torch_xla.distributed": MagicMock(),
    "torch_xla.distributed.spmd": MagicMock(),
    "peft": sys.modules.get("peft", MagicMock()),
    "vllm.sampling_params": sys.modules["vllm"].sampling_params
    if "vllm" in sys.modules
    else MagicMock(),
}

for submodule, mock in submodules.items():
    if submodule not in sys.modules:
        sys.modules[submodule] = mock


def _install_ttml_stubs():
    """Import shims for ttml, which only ships in images built with tt-train.

    They keep the contract of ttml.jobs (tt-metal's
    tt-train/sources/ttml/ttml/jobs/) without a device. A
    TrainingJob runs one config after another: ``setup`` loads the plug-ins and
    builds the run, ``train`` runs it once, and ``cleanup`` forgets it but keeps
    the callbacks. A failure in ``setup`` or ``train`` goes to every
    JobCallback's ``on_setup_error`` / ``on_train_error`` and is
    re-raised. ``_build`` opens nothing: it gives the run a trainer whose
    ``train`` does nothing, which tests replace to fire the hooks as ttml's
    SFTTrainer does. The trainer has the run's ``step``, ``epoch``
    (STEPS_PER_EPOCH steps an epoch) and ``config.max_steps``.

    Callbacks subclass JobCallback at import time, so it is a real
    class. ``load_plugins`` loads nothing and records each call in
    ``PLUGINS_LOADED``; ``registered_components`` names ttml's built-in ones.

    Presets (``ttml.jobs.presets``) are ``StubPreset``s in a registry that
    holds, to begin with, a LoRA and a full one for Llama 3.1 8B Instruct on p150;
    ``apply_preset`` lays a job over one (including preset-pinned
    ``sft_config.model`` clash checks) and checks the job's model, method and
    size against it, as ttml's does.
    """

    class StubTrainerCallback:
        """ttml.trainers.TrainerCallback: the SFTTrainer's hooks, all no-ops."""

        def on_train_begin(self, trainer):
            pass

        def on_after_forward(self, trainer, batch, loss):
            pass

        def on_after_backward(self, trainer, batch):
            pass

        def on_before_optimizer_step(self, trainer):
            pass

        def on_step_end(self, trainer, step, *args, **kwargs):
            pass

        def on_eval_end(self, trainer, step, eval_loss):
            pass

        def on_save(self, trainer, step, path):
            pass

        def on_train_end(self, trainer):
            pass

    class StubJobCallback(StubTrainerCallback):
        def on_setup_error(self, job, exception):
            pass

        def on_train_error(self, trainer, exception):
            pass

    class StubTrainer:
        """What the callbacks read of ttml's SFTTrainer."""

        def __init__(self, max_steps=None, steps_per_epoch=10):
            self.step = 0
            self.train_dataloader = None
            self.eval_dataloader = None
            self.config = types.SimpleNamespace(max_steps=max_steps)
            self._steps_per_epoch = steps_per_epoch

        @property
        def epoch(self):
            """The epoch of the data the last step trained on."""
            return max(0, self.step - 1) // self._steps_per_epoch

        def train(self):
            pass

    plugins_loaded = []

    def load_plugins(modules=()):
        plugins_loaded.append(list(modules))
        return []

    def registered_components():
        return {
            "strategies": ["sft"],
            "model_providers": ["hf"],
            "dataset_providers": ["alpaca", "custom", "sst2"],
            "losses": ["cross_entropy"],
            "optimizers": ["AdamW"],
            "trainable_models": sorted({p.model_id for p in presets()}),
            "presets": [preset.name for preset in presets()],
        }

    class PluginError(ImportError):
        pass

    class StubPreset:
        def __init__(
            self,
            name,
            model_id,
            device_type,
            method,
            mesh_shape=(1, 1),
            max_sequence_length=2048,
            device_config=None,
            hf_config=None,
            strategy="sft",
            model_provider=None,
            model_options=None,
            optimizer_type=None,
            optimizer_options=None,
            loss_type=None,
            loss_options=None,
            allowed_lora_targets=None,
            max_lora_rank=None,
        ):
            self.name = name
            self.model_id = (
                model_id[0] if isinstance(model_id, (list, tuple)) else model_id
            )
            self.strategy = strategy
            self.device_type = device_type
            self.method = method
            lora_limits = (
                types.SimpleNamespace(
                    max_rank=max_lora_rank,
                    target_modules=list(allowed_lora_targets)
                    if allowed_lora_targets is not None
                    else None,
                )
                if (max_lora_rank is not None or allowed_lora_targets is not None)
                else None
            )
            self.limits = types.SimpleNamespace(
                general=types.SimpleNamespace(max_sequence_length=max_sequence_length),
                model=types.SimpleNamespace(lora=lora_limits)
                if lora_limits is not None
                else None,
                max_sequence_length=max_sequence_length,
            )
            self.allowed_lora_targets = (
                tuple(allowed_lora_targets)
                if allowed_lora_targets is not None
                else None
            )
            self.max_lora_rank = max_lora_rank
            self.device_config = copy.deepcopy(
                device_config or {"mesh_shape": list(mesh_shape)}
            )
            self.model_provider = model_provider
            self.model_options = dict(model_options or {})
            self.optimizer_type = optimizer_type
            self.optimizer_options = dict(optimizer_options or {})
            self.loss_type = loss_type
            self.loss_options = dict(loss_options or {})
            self.runner_type = "memory_efficient"
            self.source = "tests/conftest.py"
            self.hf_config = hf_config

        @property
        def optimizer_config(self):
            if self.optimizer_type is None and not self.optimizer_options:
                return {}
            merged = {}
            if self.optimizer_type is not None:
                merged["type"] = self.optimizer_type
            merged.update(self.optimizer_options)
            return merged

        def covers(self, model):
            """ttml's Preset.covers: exact model_id, or a local directory whose
            config.json has every value hf_config lists."""
            if model == self.model_id:
                return True
            config_json = os.path.join(str(model), "config.json")
            if self.hf_config is None or not os.path.isfile(config_json):
                return False
            with open(config_json) as f:
                config = json.load(f)
            return all(
                key in config and config[key] == value
                for key, value in self.hf_config.items()
            )

    presets_registry = {}

    def register_preset(preset):
        if preset.name in presets_registry:
            raise ValueError(f"a preset named {preset.name!r} is already registered")
        presets_registry[preset.name] = preset
        return preset

    def presets():
        load_plugins()
        return [presets_registry[name] for name in sorted(presets_registry)]

    def get_preset(name):
        load_plugins()
        try:
            return presets_registry[name]
        except KeyError:
            raise ValueError(
                f"no preset named {name!r}; registered: {sorted(presets_registry)}"
            ) from None

    def find_presets(model, device_type, method, *, strategy=None):
        load_plugins()
        return [
            p
            for p in presets()
            if p.device_type == device_type.lower()
            and p.method == method
            and (strategy is None or p.strategy == strategy)
            and p.covers(model)
        ]

    def _merge_pinned(preset_name, parent, key, pinned, *, path, empty_keys=()):
        if not pinned:
            return
        target = parent.setdefault(key, {})
        clash = []
        for k in pinned:
            if k not in target:
                continue
            val = target[k]
            if val is None or (k in empty_keys and isinstance(val, dict) and not val):
                continue
            clash.append(k)
        if clash:
            raise ValueError(
                f"the preset {preset_name!r} sets {path} {sorted(clash)}: the job may not"
            )
        target.update(copy.deepcopy(pinned))

    def apply_preset(preset, job):
        preset = get_preset(preset) if isinstance(preset, str) else preset
        config = copy.deepcopy(dict(job))
        if preset.device_config:
            held_dev = config.get("device_config")
            if held_dev:
                raise ValueError(
                    f"the preset {preset.name!r} sets device_config "
                    f"{sorted(held_dev)}: the job may not"
                )
            config["device_config"] = copy.deepcopy(preset.device_config)
        _merge_pinned(
            preset.name,
            config,
            "transformer_config",
            {"runner_type": preset.runner_type},
            path="transformer_config",
        )
        training = config.setdefault("training_config", {})
        sft = training.setdefault("sft_config", {})
        pinned_model = {}
        if preset.model_provider is not None:
            pinned_model["provider"] = preset.model_provider
        if preset.model_options:
            pinned_model["options"] = dict(preset.model_options)
        _merge_pinned(
            preset.name,
            sft,
            "model",
            pinned_model,
            path="training_config.sft_config.model",
            empty_keys=("options",),
        )
        _merge_pinned(
            preset.name,
            training,
            "optimizer",
            preset.optimizer_config,
            path="training_config.optimizer",
        )
        pinned_loss = {}
        if preset.loss_type is not None:
            pinned_loss["type"] = preset.loss_type
        if preset.loss_options:
            pinned_loss["options"] = dict(preset.loss_options)
        if pinned_loss:
            _merge_pinned(
                preset.name,
                sft,
                "loss",
                pinned_loss,
                path="training_config.sft_config.loss",
                empty_keys=("options",),
            )
        elif sft.get("loss") is None:
            sft["loss"] = {"type": "cross_entropy"}

        name = f"the preset {preset.name!r}"
        if not preset.covers(training.get("model_source")):
            raise ValueError(
                f"{name} trains {preset.model_id!r}, not {training.get('model_source')!r}"
            )
        method = "lora" if sft.get("lora") else "full"
        if method != preset.method:
            raise ValueError(
                f"{name} is for {preset.method} training, and the job's is {method}"
            )
        length = config.get("transformer_config", {}).get("max_sequence_length", 128)
        if length > preset.limits.max_sequence_length:
            raise ValueError(
                f"transformer_config.max_sequence_length {length} is past "
                f"{name}'s {preset.limits.max_sequence_length}"
            )
        raw_lora = sft.get("lora")
        if isinstance(raw_lora, dict):
            if (
                preset.max_lora_rank is not None
                and raw_lora.get("r", 0) > preset.max_lora_rank
            ):
                raise ValueError(
                    f"training_config.sft_config.lora.r {raw_lora['r']} is past "
                    f"{name}'s limits.model.lora.max_rank ({preset.max_lora_rank})"
                )
            if preset.allowed_lora_targets is not None:
                allowed = set(preset.allowed_lora_targets)
                disallowed = sorted(
                    t
                    for t in raw_lora.get("target_modules", [])
                    if t.strip() not in allowed
                    and t.strip().rsplit(".", 1)[-1] not in allowed
                )
                if disallowed:
                    raise ValueError(
                        f"training_config.sft_config.lora.target_modules {disallowed} "
                        f"are not in {name}'s limits.model.lora.target_modules"
                    )
        return config

    model = "meta-llama/Llama-3.1-8B-Instruct"
    register_preset(
        StubPreset(
            "llama-3.1-8b-instruct/sft-p150-lora-1k",
            model,
            "p150",
            "lora",
            max_sequence_length=1024,
            allowed_lora_targets=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
    )
    register_preset(
        StubPreset(
            "llama-3.1-8b-instruct/sft-p150-full-1k",
            model,
            "p150",
            "full",
            max_sequence_length=1024,
        )
    )

    class StubTrainingJob:
        STEPS_PER_EPOCH = 10

        def __init__(self, callbacks=(), dataset=None):
            self.callbacks = list(callbacks)
            self._dataset = dataset
            self._reset()

        def _reset(self):
            self.config = None
            self.trainer = None
            self.total_steps = None
            self._trained = False

        def _fire(self, hook, *args):
            for callback in self.callbacks:
                if isinstance(callback, StubJobCallback):
                    try:
                        getattr(callback, hook)(*args)
                    except Exception:
                        pass

        def setup(self, config):
            try:
                if self.config is not None:
                    self.cleanup()
                load_plugins()
                self.config = dict(config)
                self._build(self.config)
            except BaseException as exception:
                self._fire("on_setup_error", self, exception)
                raise

        def _build(self, config):
            training = config["training_config"]
            self.total_steps = (
                training.get("max_steps")
                or training["num_epochs"] * self.STEPS_PER_EPOCH
            )
            self.trainer = StubTrainer(self.total_steps, self.STEPS_PER_EPOCH)
            if training.get("eval_every", 0) > 0:
                self.trainer.eval_dataloader = []

        def train(self):
            if self.trainer is None:
                raise RuntimeError(
                    "TrainingJob.setup(config) must succeed before train()"
                )
            if self._trained:
                raise RuntimeError(
                    "train() runs once per setup(); call setup(config) again"
                )
            self._trained = True
            try:
                self.trainer.train()
            except BaseException as exception:
                self._fire("on_train_error", self.trainer, exception)
                raise

        def cleanup(self):
            self._reset()

    def module(name, **attrs):
        stub = types.ModuleType(name)
        stub.__path__ = []
        for key, value in attrs.items():
            setattr(stub, key, value)
        sys.modules[name] = stub
        # As an import does, the parent package gets its submodule.
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, stub)

    metal_env_releases = []
    module("ttml")
    module("ttml.trainers", TrainerCallback=StubTrainerCallback)
    module("ttml.core")
    module(
        "ttml.core.distributed",
        release_metal_env=lambda: metal_env_releases.append(True),
        RELEASES=metal_env_releases,
    )
    module(
        "ttml.jobs",
        TrainingJob=StubTrainingJob,
        JobCallback=StubJobCallback,
        PluginError=PluginError,
        load_plugins=load_plugins,
        registered_components=registered_components,
        PLUGINS_LOADED=plugins_loaded,
        StubPreset=StubPreset,
        register_preset=register_preset,
        presets=presets,
        get_preset=get_preset,
        find_presets=find_presets,
        apply_preset=apply_preset,
        PRESETS=presets_registry,
    )


try:
    import ttml.jobs  # noqa: F401
except ImportError:
    _install_ttml_stubs()

# Mock open_ai_api modules that use FastAPI decorators with Pydantic models
# This prevents import errors when test_device_worker.py mocks domain objects.
# The .router must be a REAL (empty) APIRouter, not a MagicMock: open_ai_api
# registers it via api_router.include_router(image.router), and FastAPI >=0.137
# asserts `not router._contains_router(self)` during include_router. A MagicMock
# returns a truthy Mock there, tripping the assert at import time.
from fastapi import APIRouter as _APIRouter

mock_open_ai_api_image = MagicMock()
mock_open_ai_api_image.router = _APIRouter()
sys.modules["open_ai_api.image"] = mock_open_ai_api_image

# Add tests.ttnn as a proper module mock to avoid pytest import issues
if "tests.ttnn" not in sys.modules:
    tests_ttnn_mock = MagicMock()
    tests_ttnn_mock.utils_for_testing = MagicMock()
    tests_ttnn_mock.utils_for_testing.assert_with_pcc = MagicMock()
    sys.modules["tests.ttnn"] = tests_ttnn_mock
    sys.modules["tests.ttnn.utils_for_testing"] = tests_ttnn_mock.utils_for_testing


# Mock log_execution_time before importing any runner modules
def mock_log_execution_time(*args, **kwargs):
    """Mock log_execution_time to be a no-op decorator."""

    def decorator(func):
        return func

    return decorator


# Patch it in utils.decorators before imports
import utils.decorators

utils.decorators.log_execution_time = mock_log_execution_time

# Mock models.demos structure BEFORE importing any runner modules
if "models" not in sys.modules:
    models_mock = MagicMock()

    # Set up common submodule at top level
    common_mock_top = MagicMock()
    common_mock_top.utility_functions = MagicMock()
    common_mock_top.generation_utils = MagicMock()
    models_mock.common = common_mock_top

    # Set up demos submodule
    demos_mock = MagicMock()
    models_mock.demos = demos_mock

    # Set up whisper submodule
    whisper_mock = MagicMock()
    whisper_tt_mock = MagicMock()
    whisper_tt_mock.ttnn_optimized_functional_whisper = MagicMock()
    whisper_tt_mock.whisper_generator = MagicMock()
    whisper_tt_mock.whisper_generator.GenerationParams = MagicMock()
    whisper_tt_mock.whisper_generator.WhisperGenerator = MagicMock()
    whisper_mock.tt = whisper_tt_mock
    demos_mock.whisper = whisper_mock

    # Set up yolov4 submodule
    yolov4_mock = MagicMock()
    yolov4_mock.post_processing = MagicMock()
    yolov4_reference_mock = MagicMock()
    yolov4_reference_mock.yolov4 = MagicMock()
    yolov4_mock.reference = yolov4_reference_mock
    demos_mock.yolov4 = yolov4_mock

    # Set up common submodule with get_mesh_mappers
    common_mock = MagicMock()
    common_mock.get_mesh_mappers = MagicMock(return_value=(MagicMock(), MagicMock()))
    common_mock.YOLOV4_L1_SMALL_SIZE = 10960
    yolov4_mock.common = common_mock

    # Set up runner submodule
    runner_mock = MagicMock()
    runner_mock.performant_runner = MagicMock()
    yolov4_mock.runner = runner_mock

    # Set up utils submodule
    utils_mock = MagicMock()
    utils_mock.common_demo_utils = MagicMock()
    demos_mock.utils = utils_mock

    # Set up experimental submodule
    experimental_mock = MagicMock()
    sdxl_base_mock = MagicMock()
    sdxl_tests_mock = MagicMock()
    sdxl_tests_mock.test_common = MagicMock()
    sdxl_base_mock.tests = sdxl_tests_mock
    sdxl_tt_mock = MagicMock()
    sdxl_tt_mock.tt_sdxl_pipeline = MagicMock()
    sdxl_tt_mock.tt_sdxl_img2img_pipeline = MagicMock()
    sdxl_tt_mock.tt_sdxl_inpainting_pipeline = MagicMock()
    sdxl_base_mock.tt = sdxl_tt_mock
    experimental_mock.stable_diffusion_xl_base = sdxl_base_mock
    tt_dit_mock = MagicMock()
    pipelines_mock = MagicMock()
    sd35_large_mock = MagicMock()
    sd35_large_mock.pipeline_stable_diffusion_35_large = MagicMock()
    pipelines_mock.stable_diffusion_35_large = sd35_large_mock
    flux1_mock = MagicMock()
    flux1_mock.pipeline_flux1 = MagicMock()
    pipelines_mock.flux1 = flux1_mock
    mochi_mock = MagicMock()
    mochi_mock.pipeline_mochi = MagicMock()
    pipelines_mock.mochi = mochi_mock
    motif_mock = MagicMock()
    motif_mock.pipeline_motif = MagicMock()
    pipelines_mock.motif = motif_mock
    wan_mock = MagicMock()
    wan_mock.pipeline_wan = MagicMock()
    pipelines_mock.wan = wan_mock
    tt_dit_mock.pipelines = pipelines_mock
    tt_dit_mock.parallel = MagicMock()
    tt_dit_mock.parallel.config = MagicMock()
    experimental_mock.tt_dit = tt_dit_mock
    models_mock.experimental = experimental_mock

    # Register all modules
    sys.modules["models"] = models_mock
    sys.modules["models.common"] = common_mock_top
    sys.modules["models.common.utility_functions"] = common_mock_top.utility_functions
    sys.modules["models.common.generation_utils"] = common_mock_top.generation_utils
    sys.modules["models.demos"] = demos_mock
    sys.modules["models.demos.whisper"] = whisper_mock
    sys.modules["models.demos.yolov4"] = yolov4_mock
    sys.modules["models.demos.yolov4.common"] = common_mock
    sys.modules["models.demos.yolov4.runner"] = runner_mock
    sys.modules["models.demos.yolov4.runner.performant_runner"] = (
        runner_mock.performant_runner
    )
    sys.modules["models.demos.utils"] = utils_mock
    sys.modules["models.demos.utils.common_demo_utils"] = utils_mock.common_demo_utils
    sys.modules["models.experimental"] = experimental_mock
    sys.modules["models.demos.stable_diffusion_xl_base"] = sdxl_base_mock
    sys.modules["models.demos.stable_diffusion_xl_base.tests"] = sdxl_tests_mock
    sys.modules["models.demos.stable_diffusion_xl_base.tests.test_common"] = (
        sdxl_tests_mock.test_common
    )
    sys.modules["models.demos.stable_diffusion_xl_base.tt"] = sdxl_tt_mock
    sys.modules["models.demos.stable_diffusion_xl_base.tt.tt_sdxl_pipeline"] = (
        sdxl_tt_mock.tt_sdxl_pipeline
    )
    sys.modules["models.demos.stable_diffusion_xl_base.tt.tt_sdxl_img2img_pipeline"] = (
        sdxl_tt_mock.tt_sdxl_img2img_pipeline
    )
    sys.modules[
        "models.demos.stable_diffusion_xl_base.tt.tt_sdxl_inpainting_pipeline"
    ] = sdxl_tt_mock.tt_sdxl_inpainting_pipeline
    sys.modules["models.tt_dit"] = tt_dit_mock
    sys.modules["models.tt_dit.parallel"] = tt_dit_mock.parallel
    sys.modules["models.tt_dit.parallel.config"] = tt_dit_mock.parallel.config
    sys.modules["models.tt_dit.pipelines"] = pipelines_mock
    sys.modules["models.tt_dit.pipelines.stable_diffusion_35_large"] = sd35_large_mock
    sys.modules[
        "models.tt_dit.pipelines.stable_diffusion_35_large.pipeline_stable_diffusion_35_large"
    ] = sd35_large_mock.pipeline_stable_diffusion_35_large
    sys.modules["models.tt_dit.pipelines.flux1"] = flux1_mock
    sys.modules["models.tt_dit.pipelines.flux1.pipeline_flux1"] = (
        flux1_mock.pipeline_flux1
    )
    sys.modules["models.tt_dit.pipelines.mochi"] = mochi_mock
    sys.modules["models.tt_dit.pipelines.mochi.pipeline_mochi"] = (
        mochi_mock.pipeline_mochi
    )
    sys.modules["models.tt_dit.pipelines.motif"] = motif_mock
    sys.modules["models.tt_dit.pipelines.motif.pipeline_motif"] = (
        motif_mock.pipeline_motif
    )
    sys.modules["models.tt_dit.pipelines.wan"] = wan_mock
    sys.modules["models.tt_dit.pipelines.wan.pipeline_wan"] = wan_mock.pipeline_wan
    sys.modules["models.demos.whisper"] = whisper_mock
    sys.modules["models.demos.whisper.tt"] = whisper_tt_mock
    sys.modules["models.demos.whisper.tt.ttnn_optimized_functional_whisper"] = (
        whisper_tt_mock.ttnn_optimized_functional_whisper
    )
    sys.modules["models.demos.whisper.tt.whisper_generator"] = (
        whisper_tt_mock.whisper_generator
    )
    sys.modules["models.demos.yolov4.reference"] = yolov4_reference_mock
    sys.modules["models.demos.yolov4.reference.yolov4"] = yolov4_reference_mock.yolov4
    sys.modules["models.demos.yolov4.post_processing"] = yolov4_mock.post_processing

for _name, _module in _tt_metal_policies.items():
    sys.modules[_name] = _module
    _parent, _, _child = _name.rpartition(".")
    if _parent in sys.modules:
        setattr(sys.modules[_parent], _child, _module)


# Mock logger - BEFORE anything else
class MockLogger:
    """Proper mock logger that doesn't interfere with other operations"""

    def info(self, msg):
        pass

    def warning(self, msg):
        pass

    def error(self, msg):
        pass

    def debug(self, msg):
        pass


mock_logger = MockLogger()
mock_logger_module = type("module", (), {})()
mock_logger_module.TTLogger = lambda *_args, **_kwargs: mock_logger
sys.modules["utils.logger"] = mock_logger_module


# Create mock runner classes with proper names BEFORE any imports
def create_mock_runner_class(class_name: str):
    """Create a mock runner class with the specified name."""

    def mock_init(self, worker_id):
        """Mock __init__ that accepts both worker_id"""
        self.worker_id = worker_id

    mock_class = type(
        class_name,
        (),
        {"__init__": mock_init},
    )
    return mock_class


# Create mock runner modules directly in sys.modules with our custom classes
# This prevents Python from trying to import and execute the actual runner files
runner_mocks = {
    "tt_model_runners.sdxl_generate_runner_trace": {
        "TTSDXLGenerateRunnerTrace": create_mock_runner_class(
            "TTSDXLGenerateRunnerTrace"
        )
    },
    "tt_model_runners.sdxl_image_to_image_runner_trace": {
        "TTSDXLImageToImageRunner": create_mock_runner_class("TTSDXLImageToImageRunner")
    },
    "tt_model_runners.sdxl_edit_runner_trace": {
        "TTSDXLEditRunner": create_mock_runner_class("TTSDXLEditRunner")
    },
    "tt_model_runners.dit_runners": {
        "TTSD35Runner": create_mock_runner_class("TTSD35Runner"),
        "TTFlux1DevRunner": create_mock_runner_class("TTFlux1DevRunner"),
        "TTFlux1SchnellRunner": create_mock_runner_class("TTFlux1SchnellRunner"),
        "TTMotifImage6BPreviewRunner": create_mock_runner_class(
            "TTMotifImage6BPreviewRunner"
        ),
        "TTMochi1Runner": create_mock_runner_class("TTMochi1Runner"),
        "TTWan22Runner": create_mock_runner_class("TTWan22Runner"),
        "TTWan22I2VRunner": create_mock_runner_class("TTWan22I2VRunner"),
    },
    "tt_model_runners.z_image_turbo_runner": {
        "ZImageTurboRunner": create_mock_runner_class("ZImageTurboRunner"),
    },
    "tt_model_runners.whisper_runner": {
        "TTWhisperRunner": create_mock_runner_class("TTWhisperRunner")
    },
    "tt_model_runners.embedding_runner": {
        "BGELargeENRunner": create_mock_runner_class("BGELargeENRunner"),
        "BGEM3Runner": create_mock_runner_class("BGEM3Runner"),
        "Qwen3Embedding8BRunner": create_mock_runner_class("Qwen3Embedding8BRunner"),
    },
    "tt_model_runners.llm_test_runner": {
        "LLMTestRunner": create_mock_runner_class("LLMTestRunner"),
    },
    "tt_model_runners.vllm_forge_qwen_embedding_runner": {
        "VLLMForgeEmbeddingQwenRunner": create_mock_runner_class(
            "VLLMForgeEmbeddingQwenRunner"
        )
    },
    "tt_model_runners.mock_runner": {
        "MockRunner": create_mock_runner_class("MockRunner")
    },
    "tt_model_runners.speecht5_runner": {
        "TTSpeechT5Runner": create_mock_runner_class("TTSpeechT5Runner")
    },
    "tt_model_runners.forge_runners": {},
    "tt_model_runners.forge_runners.runners": {
        "ForgeResnetRunner": create_mock_runner_class("ForgeResnetRunner"),
        "ForgeVovnetRunner": create_mock_runner_class("ForgeVovnetRunner"),
        "ForgeMobilenetv2Runner": create_mock_runner_class("ForgeMobilenetv2Runner"),
        "ForgeEfficientnetRunner": create_mock_runner_class("ForgeEfficientnetRunner"),
        "ForgeSegformerRunner": create_mock_runner_class("ForgeSegformerRunner"),
        "ForgeUnetRunner": create_mock_runner_class("ForgeUnetRunner"),
        "ForgeVitRunner": create_mock_runner_class("ForgeVitRunner"),
    },
    "tt_model_runners.forge_runners.forge_runner": {
        "ForgeRunner": create_mock_runner_class("ForgeRunner")
    },
}

# Create mock modules and add them to sys.modules
for module_name, classes in runner_mocks.items():
    # Use types.ModuleType to create a proper module object
    mock_module = types.ModuleType(module_name)
    for class_name, class_obj in classes.items():
        setattr(mock_module, class_name, class_obj)
    sys.modules[module_name] = mock_module

# Mock load_dynamic before importing forge runners
import tt_model_runners.forge_runners.runners as forge_runners_module


def mock_load_dynamic(model_name: str):
    """Mock loader that returns a MagicMock model loader."""
    mock_loader = MagicMock()
    mock_loader.load_model = MagicMock(return_value=MagicMock())
    mock_loader._variant_config = MagicMock()
    mock_loader._variant_config.pretrained_model_name = f"mock_{model_name}"
    mock_loader.image_to_input = MagicMock(return_value=MagicMock())
    mock_loader.output_to_prediction = MagicMock(return_value=MagicMock())
    return mock_loader


forge_runners_module.load_dynamic = mock_load_dynamic

# Also add forge runner classes to the already-imported forge_runners_module
forge_runners_module.ForgeResnetRunner = create_mock_runner_class("ForgeResnetRunner")
forge_runners_module.ForgeVovnetRunner = create_mock_runner_class("ForgeVovnetRunner")
forge_runners_module.ForgeMobilenetv2Runner = create_mock_runner_class(
    "ForgeMobilenetv2Runner"
)
forge_runners_module.ForgeEfficientnetRunner = create_mock_runner_class(
    "ForgeEfficientnetRunner"
)
forge_runners_module.ForgeSegformerRunner = create_mock_runner_class(
    "ForgeSegformerRunner"
)
forge_runners_module.ForgeUnetRunner = create_mock_runner_class("ForgeUnetRunner")
forge_runners_module.ForgeVitRunner = create_mock_runner_class("ForgeVitRunner")

# Don't import AVAILABLE_RUNNERS here - let test files import it when needed
# The mocks are already in sys.modules, so imports will work correctly


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "requires_tt_metal_policy: needs tt-metal's Wan/H3/Ideogram 4 policy; skipped "
        "where only the placeholder loads",
    )


def pytest_collection_modifyitems(config, items):
    if TT_METAL_POLICY_IS_REAL:
        return
    skip = pytest.mark.skip(reason="needs tt-metal's Wan/H3/Ideogram 4 policy")
    for item in items:
        if "requires_tt_metal_policy" in item.keywords:
            item.add_marker(skip)


def pytest_addoption(parser):
    parser.addoption(
        "--start-from",
        action="store",
        default=0,
        help="Start from prompt number (0-4999)",
    )
    parser.addoption(
        "--num-prompts",
        action="store",
        default=5000,
        help="Number of prompts to process (default: 5000)",
    )


@pytest.fixture
def evaluation_range(request):
    start_from = request.config.getoption("--start-from")
    num_prompts = request.config.getoption("--num-prompts")
    if start_from is not None:
        start_from = int(start_from)
    else:
        start_from = 0

    if num_prompts is not None:
        num_prompts = int(num_prompts)
    else:
        num_prompts = 5000

    return start_from, num_prompts


def generate_runner_test_params():
    """Generate (runner_name, expected_class_name) tuples from AVAILABLE_RUNNERS."""
    # Import here to avoid importing runner_fabric at conftest module level
    from tt_model_runners.runner_fabric import AVAILABLE_RUNNERS

    params = []
    for runner_enum, lambda_func in AVAILABLE_RUNNERS.items():
        try:
            # Extract class name from pattern: fromlist=["ClassName"]).ClassName(wid)
            match = re.search(r'fromlist=\["(\w+)"\]', inspect.getsource(lambda_func))
            if match:
                class_name = match.group(1)
                params.append((runner_enum.value, class_name))
        except (OSError, TypeError):
            pass
    return params


def pytest_generate_tests(metafunc):
    """Pytest hook to dynamically generate test parameters."""
    # Check if this is the runner fabric test module (handle both module name formats)
    if metafunc.module.__name__.endswith("test_runner_fabric"):
        if (
            "runner_name" in metafunc.fixturenames
            and "expected_class_name" in metafunc.fixturenames
        ):
            params = generate_runner_test_params()
            if params:
                metafunc.parametrize("runner_name,expected_class_name", params)
            else:
                # Fallback to ensure test doesn't fail
                metafunc.parametrize(
                    "runner_name,expected_class_name", [("mock", "MockRunner")]
                )


@pytest.fixture
def tt_metal_flux3() -> dict:
    """tt-metal's FLUX.3 pipeline and upsampler modules, by name."""
    if _tt_metal_flux3 is None:
        pytest.skip("needs tt-metal's FLUX.3 pipeline")
    return _tt_metal_flux3
