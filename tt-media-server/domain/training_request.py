# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.


import time
from multiprocessing import Event
from typing import Annotated, Any, Literal, Optional, Union

from config.constants import DeviceTypes
from config.settings import settings
from domain.base_request import BaseRequest
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

# The ttml runner maps the request onto a ttml.jobs run (tt-metal's tt-train:
# train.py's YAML layout, with supervised fine-tuning's block), adding what the
# server sets: the model (TRAINING_MODEL) and the checkpoint directory, and lays it
# over the server's training preset for its method, which sets the mesh and checks
# the job against the limits it was run at. Unknown fields are rejected, so a
# misspelled or renamed field fails instead of training with its default.
#
# A request names its components: the model's provider, the dataset, the
# optimizer and the loss. Besides ttml's own, they are those the plug-ins
# installed in the image register (ttml.jobs.plugins), with their options;
# ttml checks every name before it opens the device.


class _Options(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class LoraOptions(_Options):
    r: int = Field(default=4, gt=0)
    alpha: float = Field(default=8, gt=0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    use_rslora: bool = False
    target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"],
        min_length=1,
    )
    task_type: str = "CAUSAL_LM"


class ModelOptions(_Options):
    # The ttml.jobs model provider that provides the server's model
    # (TRAINING_MODEL): None lets the preset's pinned provider (or ttml's
    # default "hf") take effect; otherwise a registered provider name.
    provider: Optional[str] = Field(default=None, min_length=1)
    revision: Optional[str] = Field(default=None, min_length=1)
    options: dict[str, Any] = Field(default_factory=dict)
    # null trains every weight (full fine-tuning), with the server's full preset.
    lora: Optional[LoraOptions] = Field(default_factory=LoraOptions)


class CustomDatasetOptions(_Options):
    # "json", "jsonl", "csv" or "parquet"; unset, ttml reads the train file's extension.
    file_type: Optional[str] = None
    train_dataset_path: str = Field(min_length=1)
    # No validation when unset.
    val_dataset_path: Optional[str] = None
    template: str = "alpaca"
    # Template field -> dataset column, for columns not named like the template's fields.
    column_mapping: Optional[dict[str, str]] = None


# The dataset providers ttml.jobs has built in, matched case-insensitively.
BUILT_IN_DATASETS = ("sst2", "alpaca", "custom")


class DatasetOptions(_Options):
    # "sst2", "alpaca" or "custom", matched case-insensitively, or the name of
    # a dataset provider a plug-in registers.
    id: str = Field(default="sst2", min_length=1)
    custom_options: Optional[CustomDatasetOptions] = None
    # The provider's options; a custom dataset takes custom_options instead.
    options: dict[str, Any] = Field(default_factory=dict)
    shuffle: bool = True

    @model_validator(mode="after")
    def _check_custom_options(self) -> "DatasetOptions":
        is_custom = self.id.lower() == "custom"
        if is_custom and self.custom_options is None:
            raise ValueError("custom_options is required when id is 'custom'")
        if not is_custom and self.custom_options is not None:
            raise ValueError(
                f"custom_options is only read when id is 'custom', not {self.id!r}"
            )
        if is_custom and self.options:
            raise ValueError("a custom dataset takes custom_options, not options")
        return self

    @property
    def provider(self) -> str:
        """The ttml.jobs dataset provider the id names."""
        built_in = self.id.lower()
        return built_in if built_in in BUILT_IN_DATASETS else self.id


class OptimizerOptions(_Options):
    # None uses the preset's pinned optimizer (or ttml's AdamW default);
    # otherwise "adamw" or an optimizer type registered in ttml / a plug-in.
    type: Optional[str] = Field(default=None, min_length=1)
    lr: float = Field(default=2e-5, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    # The optimizer's other settings, as its type reads them.
    options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_options(self) -> "OptimizerOptions":
        if repeated := sorted({"type", "lr", "weight_decay"} & set(self.options)):
            raise ValueError(
                f"optimizer.options repeats {repeated}: set them as fields"
            )
        return self


class SchedulerOptions(_Options):
    # LR schedule forwarded to ttml.jobs (training_config.scheduler_type).
    type: Literal["identity", "warmup_linear"] = "identity"
    warmup_steps: Optional[int] = Field(default=None, ge=0)
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    min_lr_ratio: float = Field(default=0.01, ge=0.0, le=1.0)
    lr_schedule_steps: int = Field(default=0, ge=0)


class LossOptions(_Options):
    # A loss registered with ttml.jobs.register_loss (built-in or a plug-in's).
    type: str = Field(min_length=1)
    options: dict[str, Any] = Field(default_factory=dict)


class StoppingCriteria(_Options):
    # "epoch": passes over the train data. "step": optimizer steps.
    type: Literal["epoch", "step"] = "step"
    limit: int = Field(default=500, gt=0)


class TrainMetricsOptions(_Options):
    frequency: int = Field(default=10, ge=1)


class ValidationMetricsOptions(_Options):
    # 0 disables validation.
    frequency: int = Field(default=0, ge=0)
    # None follows `frequency > 0`; set explicitly to override start/end eval.
    eval_on_start: Optional[bool] = None
    eval_on_end: Optional[bool] = None


class MetricsOptions(_Options):
    train: TrainMetricsOptions = Field(default_factory=TrainMetricsOptions)
    validation: ValidationMetricsOptions = Field(
        default_factory=ValidationMetricsOptions
    )


class StepSave(_Options):
    type: Literal["step"] = "step"
    frequency: int = Field(default=100, ge=1)


class NoSave(_Options):
    type: Literal["none"] = "none"


SaveStrategy = Annotated[Union[StepSave, NoSave], Field(discriminator="type")]


class CheckpointOptions(_Options):
    save_strategy: SaveStrategy = Field(default_factory=StepSave)
    # None defaults to "peft" for LoRA runs and "tt" for full fine-tunes.
    format: Optional[Literal["peft", "hf", "tt"]] = None
    resume_state: bool = False
    keep_last: Optional[int] = Field(default=None, gt=0)
    keep_best: Optional[int] = Field(default=None, gt=0)
    best_metric: str = Field(default="val_loss", min_length=1)
    best_mode: Literal["min", "max"] = "min"


class TrainingRequest(BaseRequest):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    model: ModelOptions = Field(default_factory=ModelOptions)
    dataset: DatasetOptions = Field(default_factory=DatasetOptions)
    optimizer: OptimizerOptions = Field(default_factory=OptimizerOptions)
    scheduler: Optional[SchedulerOptions] = None
    # null trains with ttml's own loss, cross-entropy over the response tokens.
    loss: Optional[LossOptions] = None
    dtype: str = "bfloat16"

    batch_size: int = Field(default=4, gt=0)
    validation_batch_size: Optional[int] = Field(default=None, gt=0)
    gradient_accumulation_steps: int = Field(default=1, ge=1)
    max_grad_norm: Optional[float] = Field(default=None, gt=0.0)
    seed: int = Field(default=0, ge=0, lt=2**32)
    # Every batch is padded to this many tokens; longer examples are dropped.
    max_length: int = Field(default=64, gt=0)
    stopping_criteria: StoppingCriteria = Field(default_factory=StoppingCriteria)

    metrics: MetricsOptions = Field(default_factory=MetricsOptions)
    checkpoint: CheckpointOptions = Field(default_factory=CheckpointOptions)

    device_type: str = DeviceTypes.P150.value

    _output_model_path: str = PrivateAttr(default=None)
    _start_event: Event = PrivateAttr(default=None)
    _cancel_event: Event = PrivateAttr(default=None)
    _training_metrics: list = PrivateAttr(default=None)
    _training_logs: list = PrivateAttr(default=None)
    _training_checkpoints: list = PrivateAttr(default=None)
    _progress_tracker: object = PrivateAttr(default=None)
    _worker_assignment: object = PrivateAttr(default=None)
    # Worker-local timestamp used to throttle writes to the shared tracker.
    _last_heartbeat_time: float = PrivateAttr(default=0.0)

    @model_validator(mode="after")
    def _check_validation_data(self) -> "TrainingRequest":
        # A custom dataset has a validation split only with val_dataset_path, and
        # a run without one records no validation loss.
        if (
            self.dataset.id.lower() == "custom"
            and self.dataset.custom_options.val_dataset_path is None
            and (
                self.metrics.validation.frequency > 0
                or self.metrics.validation.eval_on_start is True
                or self.metrics.validation.eval_on_end is True
            )
        ):
            raise ValueError(
                "validation must be disabled for a custom dataset "
                "without dataset.custom_options.val_dataset_path"
            )
        return self

    @model_validator(mode="after")
    def _check_save_frequency(self) -> "TrainingRequest":
        # Every checkpoint carries the train and validation loss of its own step.
        save_strategy = self.checkpoint.save_strategy
        if save_strategy.type != "step":
            return self
        metrics = self.metrics
        fields = [("metrics.train.frequency", metrics.train.frequency)]
        # Periodic validation runs when frequency > 0 (eval_on_start / eval_on_end
        # may independently toggle boundary validations).
        if metrics.validation.frequency > 0:
            fields.append(
                ("metrics.validation.frequency", metrics.validation.frequency)
            )
        for field, metrics_frequency in fields:
            if save_strategy.frequency % metrics_frequency:
                raise ValueError(
                    f"checkpoint.save_strategy.frequency ({save_strategy.frequency}) "
                    f"must be a multiple of {field} ({metrics_frequency}), so every "
                    "checkpoint carries the metrics of its own step"
                )
        return self

    def touch_progress(self) -> None:
        """Publish a throttled runner heartbeat to the API process."""
        if self._progress_tracker is None:
            return
        now = time.monotonic()
        if (
            now - self._last_heartbeat_time
            < settings.training_progress_heartbeat_interval_seconds
        ):
            return
        self._progress_tracker.value = now
        self._last_heartbeat_time = now
