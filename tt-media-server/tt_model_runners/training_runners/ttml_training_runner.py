# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Training runner backed by ttml's training job API (tt-metal's tt-train ``ttml.jobs``): LoRA and full fine-tuning.

The deployment's model (``TRAINING_MODEL``) trains with the training presets (``ttml.jobs.presets``) that cover it
on the server's device type, at most one per method: a request with ``model.lora`` set trains LoRA adapters with the
``lora`` preset, and one with ``model.lora: null`` trains every weight with the ``full`` preset. A preset sets the
mesh (one chip, or several: FSDP, tensor parallel), the runner and the precision, and the limits it was run at;
``TRAINING_PRESETS`` names the presets when more than one would do. ``warmup`` loads the ttml.jobs plug-ins
installed in the image (a bring-up's models, data, losses, optimizers, strategies and presets) and picks the presets.

A request becomes a job laid over its preset (``_training_config``), which ``ttml.jobs.TrainingJob`` checks before it
downloads weights or opens the device (the components it names, the preset's limits), then runs: it builds the model,
the tokenized data, the optimizer and ttml's ``SFTTrainer``, validates, saves checkpoints (PEFT adapters for LoRA, the
dcp state of every weight for a full fine-tune) and closes the device when the job ends.
"""

import contextlib
import gc
import json
import math
import os
import tempfile
from typing import Optional

from config.constants import (
    TrainingOptimizers,
    training_model_id,
    training_presets_path,
)
from domain.training_request import TrainingRequest
from tt_model_runners.base_device_runner import BaseDeviceRunner
from tt_model_runners.training_runners.callbacks import (
    CheckpointCallback,
    JobControlCallback,
    JobMetricsCallback,
    StopTraining,
)
import ttml
from ttml.jobs import (
    TrainingJob,
    apply_preset,
    find_presets,
    get_preset,
    load_plugins,
    registered_components,
)
from utils.decorators import log_execution_time

# ttml's name for each optimizer name of the job API; other names go to ttml as they are.
TTML_OPTIMIZERS = {TrainingOptimizers.ADAMW.value: "AdamW"}
# ttml pads every batch to max_length, and device attention takes whole tiles of this many tokens.
TILE_TOKENS = 32
METHODS = ("lora", "full")

# Multi-chip Blackhole host topologies and the equivalent sub-board preset device_type
# when a host is partitioned into smaller per-worker chip groups (e.g. 4 parallel
# 1-chip workers on p300x2 via DEVICE_IDS="(0),(1),(2),(3)").
_BLACKHOLE_BOARD_CHIPS: dict[str, int] = {
    "p150": 1,
    "p300": 2,
    "p300x2": 4,
    "p150x4": 4,
    "p150x8": 8,
}
_BLACKHOLE_SLICE_DEVICE: dict[int, str] = {
    1: "p150",
    2: "p300",
    4: "p300x2",
}


class TtmlTrainingRunner(BaseDeviceRunner):
    def __init__(self, device_id: str, num_torch_threads: int = 1):
        super().__init__(device_id, num_torch_threads=num_torch_threads)
        if not self.settings.training_model:
            raise ValueError("TRAINING_MODEL and MODEL_RUNNER both must be set")
        self.model_name = training_model_id(self.settings.training_model)

        self._training = None
        self._presets = {}
        self._metrics_callback = None
        self._checkpoint_callback = None
        self._control_callback = None

    @property
    def _chips(self) -> int:
        """The chips this worker trains on: its device group (TT_VISIBLE_DEVICES)."""
        group = [chip for chip in str(self.device_id or "").split(",") if chip.strip()]
        return max(1, len(group))

    @property
    def _preset_device_type(self) -> str:
        """Preset ``device_type`` for this worker's chip slice.

        Equals ``settings.device`` when the worker owns the full board (or on unknown
        board types). When a multi-chip Blackhole host is partitioned into smaller
        per-worker chip groups (e.g. 4 parallel 1-chip workers on ``p300x2``), maps to
        the matching Blackhole slice (1 chip -> ``p150``, 2 -> ``p300``, 4 -> ``p300x2``).
        """
        device = str(self.settings.device).lower()
        board_chips = _BLACKHOLE_BOARD_CHIPS.get(device)
        if board_chips is not None and self._chips < board_chips:
            return _BLACKHOLE_SLICE_DEVICE.get(self._chips, device)
        return device

    @log_execution_time("Setting up ttml training")
    async def warmup(self) -> bool:
        self._metrics_callback = JobMetricsCallback(self.logger)
        self._checkpoint_callback = CheckpointCallback(
            self.logger, self._metrics_callback
        )
        self._control_callback = JobControlCallback(self.logger)
        # The plug-ins installed in the image: a broken one fails warmup rather
        # than every job.
        plugins = load_plugins()
        self._presets = self._select_presets()
        self._write_presets()
        presets = {method: preset.name for method, preset in self._presets.items()}
        self.logger.info(
            f"ttml.jobs plug-ins: {plugins or 'none'}; presets: {presets}; "
            f"requests may name {registered_components()}"
        )
        # Order matters: the control callback stops the run by raising, so the
        # metrics and checkpoint callbacks have to see the step or validation
        # it stops on first. TrainingJob opens the device only in setup.
        self._training = TrainingJob(
            callbacks=[
                self._metrics_callback,
                self._checkpoint_callback,
                self._control_callback,
            ]
        )
        self._release_chips()
        return True

    def _release_chips(self) -> None:
        """Let go of the chips between jobs. Importing ttml takes them (its
        MetalEnv), and closing a job's mesh keeps them: released, another process
        (a model export) can open them until the next job opens them again."""
        try:
            gc.collect()
            ttml.core.distributed.release_metal_env()
        except Exception as error:
            self.logger.warning(
                f"Device {self.device_id}: could not release the chips: {error}"
            )

    def _select_presets(self) -> dict:
        """The preset of each method this worker trains: those TRAINING_PRESETS names,
        or the one preset per method covering the model on this worker's chip slice."""
        host_device = str(self.settings.device).lower()
        preset_device = self._preset_device_type
        allowed_devices = {host_device, preset_device}
        chosen = {}
        names = [
            name.strip()
            for name in (self.settings.training_presets or "").split(",")
            if name.strip()
        ]
        for name in names:
            preset = get_preset(name)
            if getattr(preset, "strategy", "sft") != "sft":
                raise ValueError(
                    f"TRAINING_PRESETS names {name!r}, which uses strategy "
                    f"{getattr(preset, 'strategy', None)!r}, not 'sft'"
                )
            if preset.method not in METHODS:
                raise ValueError(
                    f"TRAINING_PRESETS names {name!r}, which uses unsupported method "
                    f"{preset.method!r} (expected one of {list(METHODS)})"
                )
            # covers: a hub id the preset's TrainableModel names, or a local
            # directory whose config.json has its hf_config, as find_presets matches.
            if (
                not preset.covers(self.model_name)
                or preset.device_type not in allowed_devices
            ):
                raise ValueError(
                    f"TRAINING_PRESETS names {name!r}, which trains {preset.model_id!r} "
                    f"on {preset.device_type}, not {self.model_name} on {preset_device}"
                )
            if preset.method in chosen:
                raise ValueError(
                    f"TRAINING_PRESETS names two {preset.method} presets: "
                    f"{chosen[preset.method].name!r} and {name!r}"
                )
            chosen[preset.method] = preset
        if not names:
            for method in METHODS:
                found = find_presets(
                    self.model_name, preset_device, method, strategy="sft"
                )
                if not found and preset_device != host_device:
                    found = [
                        p
                        for p in find_presets(
                            self.model_name, host_device, method, strategy="sft"
                        )
                        if math.prod(p.device_config.get("mesh_shape", [1, 1]))
                        <= self._chips
                    ]
                if len(found) > 1:
                    raise ValueError(
                        f"{len(found)} {method} presets train {self.model_name} on {preset_device}: "
                        f"set TRAINING_PRESETS to one of {[preset.name for preset in found]}"
                    )
                if found:
                    chosen[method] = found[0]
        if not chosen:
            raise ValueError(
                f"no training preset trains {self.model_name} on {preset_device}: a preset "
                "(ttml.jobs.presets, built in or a plug-in's) has to cover it"
            )
        for preset in chosen.values():
            mesh = preset.device_config.get("mesh_shape", [1, 1])
            if math.prod(mesh) > self._chips:
                raise ValueError(
                    f"the preset {preset.name!r} trains on {math.prod(mesh)} chips, and this "
                    f"worker has {self._chips} (device group {self.device_id!r})"
                )
        return chosen

    def _write_presets(self) -> None:
        """What the server trains, for the catalog: the presets' names, methods and
        limits. A failure to write it is logged; training doesn't need it."""
        presets = []
        for method, preset in sorted(self._presets.items()):
            entry = {
                "name": preset.name,
                "method": method,
                "strategy": preset.strategy,
                "model": self.model_name,
                "device_type": preset.device_type,
                "max_sequence_length": preset.limits.max_sequence_length,
            }
            if preset.allowed_lora_targets is not None:
                entry["allowed_lora_targets"] = list(preset.allowed_lora_targets)
            if preset.max_lora_rank is not None:
                entry["max_lora_rank"] = preset.max_lora_rank
            presets.append(entry)
        path = training_presets_path()
        directory = os.path.dirname(path) or "."
        tmp = None
        try:
            os.makedirs(directory, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                json.dump(presets, f, indent=2)
            os.replace(tmp, path)
            tmp = None
        except OSError as error:
            if tmp:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
            self.logger.warning(
                f"could not write the training presets to {path}: {error}"
            )

    @log_execution_time("ttml training")
    def run(self, training_requests: list) -> list:
        if len(training_requests) > 1:
            self.logger.warning(
                f"Batch processing not supported. Processing only first of "
                f"{len(training_requests)} requests"
            )

        request: TrainingRequest = training_requests[0]

        log_handler = None
        if request._training_logs is not None:
            log_handler = self.logger.add_list_handler(request._training_logs)

        self.logger.info(
            f"Job started at Device {self.device_id}",
            extra={"log_type": "info", "step": 0},
        )

        callbacks = (
            self._metrics_callback,
            self._checkpoint_callback,
            self._control_callback,
        )
        for callback in callbacks:
            callback.bind(request)

        training = self._training
        try:
            config = self._validate(request)
            self.logger.info(
                "Downloading and preparing model weights for training.",
                extra={"log_type": "info", "step": 0},
            )
            # Training checks the config before it downloads weights or opens
            # the device, and reports its own failures to the callbacks.
            training.setup(config)
            # Cancellation ends the run early; the job still succeeded.
            with contextlib.suppress(StopTraining):
                training.train()
        finally:
            # Closes the device the run opened, so the next job opens it afresh.
            try:
                training.cleanup()
            except Exception as cleanup_error:
                self.logger.error(
                    f"Device {self.device_id}: job cleanup failed: {cleanup_error}"
                )
            self._release_chips()
            self.logger.info(
                f"Device {self.device_id}: Training completed - memory cleaned up"
            )
            if log_handler:
                self.logger.remove_handler(log_handler)

        return [request._output_model_path]

    def _validate(self, request: TrainingRequest) -> dict:
        """The request's ttml.jobs config, once the request is one this server
        trains and within its preset's limits; logs and raises ValueError otherwise."""
        error = self._validation_error(request)
        config = None
        if error is None:
            try:
                config = self._training_config(request)
            except ValueError as limits:
                error = str(limits)
        if error is not None:
            self.logger.error(error, extra={"log_type": "error", "step": 0})
            raise ValueError(error)
        return config

    @staticmethod
    def _method(request: TrainingRequest) -> str:
        return "lora" if request.model.lora is not None else "full"

    def _validation_error(self, request: TrainingRequest) -> Optional[str]:
        # What the runner supports, checked before ttml downloads weights or
        # opens the device. ttml checks the rest itself, also before the device
        # opens: the component names, the LoRA targets against the model, and
        # the preset's limits.
        if request.device_type != self.settings.device:
            return (
                f"Request device '{request.device_type}' does not match "
                f"server device '{self.settings.device}'"
            )
        method = self._method(request)
        if method not in self._presets:
            how = "model.lora set" if method == "lora" else "model.lora null"
            return (
                f"this server trains {self.model_name} with {sorted(self._presets)} "
                f"only, not {method} ({how}): no training preset covers it on this device"
            )
        lora = request.model.lora
        if lora is not None and lora.task_type != "CAUSAL_LM":
            return f"model.lora.task_type must be 'CAUSAL_LM', not {lora.task_type!r}"
        if request.dtype != "bfloat16":
            return (
                f"dtype must be 'bfloat16', which ttml trains in, not {request.dtype!r}"
            )
        if request.max_length % TILE_TOKENS:
            return (
                f"max_length must be a multiple of {TILE_TOKENS}, "
                f"not {request.max_length}"
            )
        return None

    def _training_config(self, request: TrainingRequest) -> dict:
        """The request as a ttml.jobs config (train.py's YAML layout, with SFT's
        block), laid over the preset of its method, which checks the job against
        the preset's limits."""
        preset = self._presets[self._method(request)]
        lora = request.model.lora
        stopping = request.stopping_criteria
        validation = request.metrics.validation
        validation_frequency = validation.frequency
        optimizer = request.optimizer
        data = {
            "provider": request.dataset.provider,
            "options": self._dataset_options(request),
        }
        if not request.dataset.shuffle:
            data["shuffle"] = False
        sft = {
            "data": data,
            # Before the first step and after the last too, when it validates.
            "eval_on_start": (
                validation.eval_on_start
                if validation.eval_on_start is not None
                else validation_frequency > 0
            ),
            "eval_on_end": (
                validation.eval_on_end
                if validation.eval_on_end is not None
                else validation_frequency > 0
            ),
        }
        # Only set sft_config.model keys that do not redundantly repeat a
        # preset-pinned value; conflicting values still pass through so
        # apply_preset() refuses them.
        model_block = {}
        if (
            request.model.provider is not None
            and request.model.provider != preset.model_provider
        ):
            model_block["provider"] = request.model.provider
        if request.model.revision is not None:
            model_block["revision"] = request.model.revision
        if request.model.options:
            model_block["options"] = dict(request.model.options)
        if model_block:
            sft["model"] = model_block
        if lora is not None:
            lora_block = {
                "r": lora.r,
                "alpha": lora.alpha,
                "target_modules": list(lora.target_modules),
            }
            if lora.dropout:
                lora_block["dropout"] = lora.dropout
            if lora.use_rslora:
                lora_block["use_rslora"] = True
            sft["lora"] = lora_block
        if request.loss is not None:
            loss_block = {}
            if request.loss.type != preset.loss_type:
                loss_block["type"] = request.loss.type
            if request.loss.options:
                loss_block["options"] = dict(request.loss.options)
            if loss_block:
                sft["loss"] = loss_block
        # Built-in presets pin components.optimizer.type (e.g. "AdamW") and may
        # pin keys in components.optimizer.options. Omit unset defaults that the
        # preset already pins (or weight_decay for MuonComposite, which refuses
        # unknown keys), while keeping explicitly requested values so
        # apply_preset() enforces any conflict.
        pinned_opt_opts = getattr(preset, "optimizer_options", None) or {}
        if optimizer.type is None:
            effective_opt_type = (
                preset.optimizer_type or TTML_OPTIMIZERS[TrainingOptimizers.ADAMW.value]
            )
        else:
            effective_opt_type = TTML_OPTIMIZERS.get(
                optimizer.type.lower(), optimizer.type
            )
        optimizer_block = dict(optimizer.options)
        no_top_level_lr = {"MuonWithAdamW", "NoOp"}
        no_top_level_wd = {"MuonComposite", "MuonWithAdamW", "NoOp"}
        if "lr" in optimizer.model_fields_set or (
            "lr" not in pinned_opt_opts and effective_opt_type not in no_top_level_lr
        ):
            optimizer_block["lr"] = optimizer.lr
        if "weight_decay" in optimizer.model_fields_set or (
            "weight_decay" not in pinned_opt_opts
            and effective_opt_type not in no_top_level_wd
        ):
            optimizer_block["weight_decay"] = optimizer.weight_decay
        if optimizer.type is None:
            if preset.optimizer_type is None:
                optimizer_block["type"] = effective_opt_type
        elif effective_opt_type != preset.optimizer_type:
            optimizer_block["type"] = effective_opt_type
        training = {
            "model_source": self.model_name,
            "seed": request.seed,
            "batch_size": request.batch_size,
            "validation_batch_size": (
                request.validation_batch_size
                if request.validation_batch_size is not None
                else request.batch_size
            ),
            ("max_steps" if stopping.type == "step" else "num_epochs"): stopping.limit,
            "gradient_accumulation_steps": request.gradient_accumulation_steps,
            # Every `frequency` steps; a frequency of 0 never validates.
            "eval_every": validation_frequency,
            # One optimizer over every trainable weight.
            "optimizer": optimizer_block,
            "sft_config": sft,
        }
        if request.max_grad_norm is not None:
            training["use_clip_grad_norm"] = True
            training["clip_grad_norm_max_norm"] = request.max_grad_norm
        if request.scheduler is not None:
            sched = request.scheduler
            training["scheduler_type"] = sched.type
            if sched.warmup_steps is not None:
                training["warmup_steps"] = sched.warmup_steps
            training["warmup_ratio"] = sched.warmup_ratio
            training["min_lr_ratio"] = sched.min_lr_ratio
            training["lr_schedule_steps"] = sched.lr_schedule_steps
        save_strategy = request.checkpoint.save_strategy
        if save_strategy.type != "none":
            training["checkpoint_dir"] = request._output_model_path
            training["model_save_interval"] = save_strategy.frequency
            sft["checkpoint"] = self._checkpoint(request, lora is not None)
        job = {
            "training_config": training,
            "transformer_config": {"max_sequence_length": request.max_length},
        }
        return apply_preset(preset, job)

    def _checkpoint(self, request: TrainingRequest, lora: bool) -> dict:
        """<output>/ckpt-step-<N>, every `frequency` steps and at the last step: a
        LoRA run's PEFT adapters (by default), whose adapter_config.json names the
        model they apply to; a full fine-tune's dcp state ("tt"), which the export
        endpoint writes as a HuggingFace model directory, the last few kept."""
        opts = request.checkpoint
        fmt = opts.format or ("peft" if lora else "tt")
        checkpoint = {"format": fmt, "save_last": True}
        if fmt == "peft":
            checkpoint["base_model_name_or_path"] = self.model_name
        if opts.resume_state:
            checkpoint["resume_state"] = True
        if opts.keep_last is not None:
            checkpoint["keep_last"] = opts.keep_last
        elif not lora and self.settings.training_full_keep_checkpoints > 0:
            checkpoint["keep_last"] = self.settings.training_full_keep_checkpoints
        if opts.keep_best is not None:
            checkpoint["keep_best"] = opts.keep_best
            checkpoint["best_metric"] = opts.best_metric
            checkpoint["best_mode"] = opts.best_mode
        return checkpoint

    def _dataset_options(self, request: TrainingRequest) -> dict:
        custom = request.dataset.custom_options
        if custom is None:
            return dict(request.dataset.options)
        options = {
            "train_path": custom.train_dataset_path,
            "template": custom.template,
        }
        # Unset, ttml reads the type from the train file's extension.
        if custom.file_type is not None:
            options["file_type"] = custom.file_type
        if custom.val_dataset_path is not None:
            options["validation_path"] = custom.val_dataset_path
        if custom.column_mapping is not None:
            options["column_mapping"] = dict(custom.column_mapping)
        return options
