# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""LoRA fine-tuning runner backed by ttml's training jobs (tt-metal's tt-train ``ttml.jobs``).

A request becomes an ``SFTJobConfig`` (``_job_config``), which a ``ttml.jobs.TrainingJob`` runs: it builds the model
from the HuggingFace checkpoint with its LoRA adapters, the tokenized data, the optimizer and ttml's ``SFTTrainer``,
validates and saves PEFT adapters, and closes the device when the job ends.
"""

import contextlib
import math
from typing import Optional

from config.constants import ModelNames, SupportedModels, TrainingOptimizers
from domain.training_request import TrainingRequest
from tt_model_runners.base_device_runner import BaseDeviceRunner
from tt_model_runners.training_runners.callbacks import (
    AdapterCheckpointCallback,
    JobControlCallback,
    JobMetricsCallback,
    StopTraining,
)
from ttml.jobs import TrainingJob
from utils.decorators import log_execution_time

# ttml's name for each optimizer a request may name; ttml matches names exactly.
TTML_OPTIMIZERS = {TrainingOptimizers.ADAMW.value: "AdamW"}
# The dataset providers ttml.jobs registers, which dataset.id names (case-insensitively).
TTML_DATASETS = ("sst2", "alpaca", "custom")
# The job pads every batch to max_length, and device attention takes whole tiles of this many tokens.
TILE_TOKENS = 32


class TtmlTrainingLoraRunner(BaseDeviceRunner):
    def __init__(self, device_id: str, num_torch_threads: int = 1):
        super().__init__(device_id, num_torch_threads=num_torch_threads)
        if not self.settings.training_model:
            raise ValueError("TRAINING_MODEL and MODEL_RUNNER both must be set")
        self.model_name = SupportedModels[
            ModelNames(self.settings.training_model).name
        ].value

        self._job = None
        self._metrics_callback = None
        self._checkpoint_callback = None
        self._control_callback = None

    @property
    def _is_multichip(self) -> bool:
        return math.prod(self.settings.device_mesh_shape) > 1

    @log_execution_time("Setting up ttml LoRA training")
    async def warmup(self) -> bool:
        if self._is_multichip:
            raise NotImplementedError(
                f"{type(self).__name__} supports single-chip training only, but "
                f"device_mesh_shape is {self.settings.device_mesh_shape}."
            )

        self._metrics_callback = JobMetricsCallback(self.logger)
        self._checkpoint_callback = AdapterCheckpointCallback(
            self.logger, self._metrics_callback
        )
        self._control_callback = JobControlCallback(self.logger)
        # Order matters: the control callback stops the run by raising, so the
        # metrics and checkpoint callbacks have to see the step or validation
        # it stops on first. The job opens the device only in setup.
        self._job = TrainingJob(
            callbacks=[
                self._metrics_callback,
                self._checkpoint_callback,
                self._control_callback,
            ]
        )
        return True

    @log_execution_time("ttml LoRA training")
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

        job = self._job
        try:
            self._validate(request)
            self.logger.info(
                "Downloading and preparing model weights for training.",
                extra={"log_type": "info", "step": 0},
            )
            # The job checks the config before it downloads weights or opens the
            # device, and reports its own failures to the callbacks.
            job.setup(self._job_config(request))
            if request.metrics.validation.frequency > 0:
                # The job validates once before the first step.
                self._metrics_callback.announce_compile(job.trainer, "validation")
            # Cancellation ends the run early; the job still succeeded.
            with contextlib.suppress(StopTraining):
                job.train()
        finally:
            # Closes the device the job opened, so the next job opens it afresh.
            try:
                job.cleanup()
            except Exception as cleanup_error:
                self.logger.error(
                    f"Device {self.device_id}: job cleanup failed: {cleanup_error}"
                )
            self.logger.info(
                f"Device {self.device_id}: Training completed - memory cleaned up"
            )
            if log_handler:
                self.logger.remove_handler(log_handler)

        return [request._output_model_path]

    def _validate(self, request: TrainingRequest) -> None:
        error = self._validation_error(request)
        if error is not None:
            self.logger.error(error, extra={"log_type": "error", "step": 0})
            raise ValueError(error)

    def _validation_error(self, request: TrainingRequest) -> Optional[str]:
        # What ttml supports, checked before the job downloads weights or opens
        # the device. ttml checks the LoRA targets against the model itself.
        if request.device_type != self.settings.device:
            return (
                f"Request device '{request.device_type}' does not match "
                f"server device '{self.settings.device}'"
            )
        lora = request.model.lora
        if lora is None:
            return "Full fine-tuning is not supported yet; model.lora must be set"
        if lora.task_type != "CAUSAL_LM":
            return f"model.lora.task_type must be 'CAUSAL_LM', not {lora.task_type!r}"
        if request.dtype != "bfloat16":
            return (
                f"dtype must be 'bfloat16', which ttml trains in, not {request.dtype!r}"
            )
        if request.optimizer.type.lower() not in TTML_OPTIMIZERS:
            return (
                f"optimizer.type must be one of {sorted(TTML_OPTIMIZERS)}, "
                f"not {request.optimizer.type!r}"
            )
        if request.dataset.id.lower() not in TTML_DATASETS:
            return (
                f"dataset.id must be one of {list(TTML_DATASETS)}, "
                f"not {request.dataset.id!r}"
            )
        if request.max_length % TILE_TOKENS:
            return (
                f"max_length must be a multiple of {TILE_TOKENS}, "
                f"not {request.max_length}"
            )
        return None

    def _job_config(self, request: TrainingRequest) -> dict:
        """The request as a ttml ``SFTJobConfig`` (which the job validates)."""
        lora = request.model.lora
        stopping = request.stopping_criteria
        validation_frequency = request.metrics.validation.frequency
        optimizer = request.optimizer
        return {
            "strategy": "sft",
            "model": {
                "name": self.model_name,
                "max_sequence_length": request.max_length,
                "lora": (
                    {
                        "r": lora.r,
                        "alpha": lora.alpha,
                        "target_modules": list(lora.target_modules),
                    }
                    if lora is not None
                    else None
                ),
            },
            "device": {"mesh_shape": [1, 1]},
            "data": {
                "provider": request.dataset.id.lower(),
                "options": self._dataset_options(request),
                "batch_size": request.batch_size,
            },
            # One optimizer over every trainable weight (the adapters).
            "optimizer": {
                "type": TTML_OPTIMIZERS.get(optimizer.type.lower(), optimizer.type),
                "lr": optimizer.lr,
                "weight_decay": optimizer.weight_decay,
            },
            "run": {
                ("max_steps" if stopping.type == "step" else "epochs"): stopping.limit,
                "gradient_accumulation_steps": request.gradient_accumulation_steps,
                "seed": request.seed,
                # Every `frequency` steps, before the first step and after the
                # last; a frequency of 0 never validates.
                "eval_interval": validation_frequency,
                "eval_on_start": validation_frequency > 0,
                "eval_on_end": validation_frequency > 0,
            },
            "checkpoint": self._checkpoint(request),
        }

    def _dataset_options(self, request: TrainingRequest) -> dict:
        custom = request.dataset.custom_options
        if custom is None:
            return {}
        options = {
            "train_path": custom.train_dataset_path,
            "file_type": custom.file_type,
            "template": custom.template,
        }
        if custom.val_dataset_path is not None:
            options["validation_path"] = custom.val_dataset_path
        if custom.column_mapping is not None:
            options["column_mapping"] = dict(custom.column_mapping)
        return options

    def _checkpoint(self, request: TrainingRequest) -> Optional[dict]:
        save_strategy = request.checkpoint.save_strategy
        if save_strategy.type == "none":
            return None
        # PEFT adapters, <output>/ckpt-step-<N>, every `frequency` steps and at
        # the last step; adapter_config.json names the model they apply to.
        return {
            "output_dir": request._output_model_path,
            "every": save_strategy.frequency,
            "save_last": True,
            "format": "peft",
            "base_model_name_or_path": self.model_name,
        }
