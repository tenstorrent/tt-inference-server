# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Callbacks bridging ttml's fine-tuning (``ttml.jobs.TrainingJob``) to the fine-tuning job API.

They are trainer callbacks on the hooks of ttml's ``SFTTrainer`` (and specialized
``JobStrategy`` trainers), which ``TrainingJob`` runs, plus the two it fires
itself, ``on_setup_error`` / ``on_train_error``. The trainer each hook gets has
the run's ``step``, optional ``epoch`` (of the data the last step trained on) and
optional length (``config.max_steps``); ``bind`` points a callback at the request
it reports to.
"""

import math
import os
import time
import traceback
from collections.abc import Mapping
from datetime import timedelta

from ttml.jobs import JobCallback as TtmlJobCallback

_UNSET = object()


class TrainingDiverged(Exception):
    """Raised when a step's train loss or a validation loss isn't finite.

    The run has diverged and its weights are no longer usable, so the job fails
    instead of training on, validating or saving them.
    """


class StopTraining(Exception):
    """Raised from a callback to end the run early.

    Like any exception, it reaches every callback's ``on_train_error`` and
    propagates out of ``TrainingJob.train()``. The runner treats it as a
    successful end of the job, and the job callbacks' ``on_train_error`` tell it
    apart from a real failure.
    """


class JobCallback(TtmlJobCallback):
    """Base for callbacks that outlive the job they report on."""

    def __init__(self, logger):
        self._logger = logger
        self._request = None

    def bind(self, request) -> None:
        """Point the callback at a new job and drop the previous one's state."""
        self._request = request
        self._reset()

    def _reset(self) -> None:
        pass

    def _touch_progress(self) -> None:
        if self._request is not None:
            self._request.touch_progress()

    @staticmethod
    def _epoch(trainer) -> int:
        """The 1-based epoch of the trainer's last step, as the job API reports it."""
        return (getattr(trainer, "epoch", None) or 0) + 1


def _extract_step_loss_and_lr(loss, lr, kwargs):
    """Support both SFTTrainer's ``(step, loss, lr)`` and a metrics mapping."""
    metrics = loss if isinstance(loss, Mapping) else kwargs.get("metrics")
    if isinstance(metrics, Mapping):
        step_loss = metrics.get("train_loss")
        if step_loss is None:
            step_loss = metrics.get("loss")
        return step_loss, metrics.get("lr", lr)
    if loss is None:
        loss = kwargs.get("train_loss", kwargs.get("loss"))
    if lr is None and "lr" in kwargs:
        lr = kwargs["lr"]
    return loss, lr


class JobMetricsCallback(JobCallback):
    """Feeds train/validation losses to the job's metrics and logs.

    Progress (epoch/step) is logged every step so the job stream moves while
    tqdm stays off. A job's first validation, train forward, train backward and
    optimizer passes are announced before they run, since compiling the kernels
    they use for the first time takes minutes; a job that validates does so
    once before its first step, right after ``on_train_begin``. The end of the
    loop is logged with its duration since ``on_train_begin``.
    The train loss is the mean over the steps since it was last logged, every
    ``metrics.train.frequency`` steps and on the run's last step; the
    validation loss is logged after each validation.
    """

    def _reset(self) -> None:
        self._compile_announced = set()
        self._train_started_at = None
        self._window_loss = 0.0
        self._window_steps = 0
        self._learning_rate = None
        self.last_train_loss = None
        self.last_train_loss_step = None
        self.last_val_loss = None
        self.last_val_loss_step = None

    def on_train_begin(self, trainer):
        self._train_started_at = time.monotonic()
        n_batches = None
        dataloader = getattr(trainer, "train_dataloader", None)
        if dataloader is not None:
            try:
                n_batches = len(dataloader)
            except TypeError:
                pass
        msg = f"{self._label(trainer)} | Starting training" + (
            f" ({n_batches} batches per epoch)" if n_batches is not None else ""
        )
        self._logger.info(msg, extra={"log_type": "info", "step": trainer.step})
        # The validation before the first step runs next (a request validates
        # when it sets a frequency and the trainer has an eval dataloader; a
        # resumed run doesn't), or else the first forward.
        validation = self._request.metrics.validation if self._request else None
        eval_on_start = validation is not None and (
            validation.eval_on_start
            if validation.eval_on_start is not None
            else validation.frequency > 0
        )
        has_eval = getattr(trainer, "eval_dataloader", _UNSET) is not None
        if eval_on_start and has_eval and trainer.step == 0:
            self.announce_compile(trainer, "validation")
        else:
            self.announce_compile(trainer, "train forward")

    def on_after_forward(self, trainer, batch, loss):
        self.announce_compile(trainer, "train backward")

    def on_before_optimizer_step(self, trainer):
        self.announce_compile(trainer, "optimizer")

    def on_step_end(self, trainer, step, loss=None, lr=None, *args, **kwargs):
        # loss is the mean loss of the step's micro-batches.
        loss, lr = _extract_step_loss_and_lr(loss, lr, kwargs)
        if lr is not None:
            self._learning_rate = lr
        if loss is not None:
            self._window_loss += loss
            self._window_steps += 1
        self._logger.info(
            self._label(trainer), extra={"log_type": "info", "step": step}
        )

        if self._window_steps == 0:
            return
        frequency = self._request.metrics.train.frequency if self._request else 1
        max_steps = getattr(getattr(trainer, "config", None), "max_steps", None)
        if step % frequency and step != max_steps:
            return

        # The last step's window may be shorter than frequency.
        self.last_train_loss = self._window_loss / self._window_steps
        self.last_train_loss_step = step
        self._window_loss, self._window_steps = 0.0, 0
        self._record(trainer, "train_loss", self.last_train_loss, log_type="info")

    def on_eval_end(self, trainer, step, eval_loss):
        self.last_val_loss = float(eval_loss)
        self.last_val_loss_step = step
        self._record(trainer, "val_loss", self.last_val_loss, log_type="eval")
        # After the validation before the first step, the first forward runs next.
        if "validation" in self._compile_announced:
            self.announce_compile(trainer, "train forward")

    def on_train_end(self, trainer):
        # Flush any trailing partial window when a trainer lacks config.max_steps.
        if self._window_steps > 0:
            self.last_train_loss = self._window_loss / self._window_steps
            self.last_train_loss_step = getattr(trainer, "step", None)
            self._window_loss, self._window_steps = 0.0, 0
            self._record(trainer, "train_loss", self.last_train_loss, log_type="info")
        self._log_training_end(trainer, cancelled=False)

    def on_train_error(self, trainer, exception):
        # Cancellation ends the run with StopTraining, so on_train_end never fires.
        if isinstance(exception, StopTraining):
            self._log_training_end(trainer, cancelled=True)

    def announce_compile(self, trainer, pass_name: str) -> None:
        """Log, once per job, that *pass_name* runs for the first time and compiles its kernels."""
        if pass_name in self._compile_announced:
            return
        self._compile_announced.add(pass_name)
        self._logger.info(
            f"{self._label(trainer)} | First {pass_name} pass; compiling "
            "its kernels on first use can take several minutes...",
            extra={"log_type": "info", "step": trainer.step},
        )

    def _label(self, trainer) -> str:
        # The stopping criterion's limit is shown next to what it counts.
        epoch_part = f"Epoch {self._epoch(trainer)}"
        step_part = f"Step {trainer.step}"
        stopping = self._request.stopping_criteria if self._request else None
        if stopping is not None and stopping.type == "epoch":
            epoch_part += f"/{stopping.limit}"
        elif stopping is not None:
            step_part += f"/{stopping.limit}"
        return f"{epoch_part} | {step_part}"

    def _log_training_end(self, trainer, cancelled: bool) -> None:
        # Raising from on_train_error would replace StopTraining and fail the job.
        if self._train_started_at is None:
            return
        elapsed = timedelta(seconds=round(time.monotonic() - self._train_started_at))
        outcome = (
            f"cancelled after {elapsed}" if cancelled else f"finished in {elapsed}"
        )
        self._logger.info(
            f"{self._label(trainer)} | Training {outcome}",
            extra={"log_type": "info", "step": trainer.step},
        )

    def _record(self, trainer, name: str, value: float, log_type: str) -> None:
        self._logger.info(
            f"{self._label(trainer)} | {name}: {value:.6f}",
            extra={"log_type": log_type, "step": trainer.step},
        )
        if self._request is None or self._request._training_metrics is None:
            return
        learning_rate = self._learning_rate
        if learning_rate is None:  # a validation before the first step
            learning_rate = self._request.optimizer.lr
        self._request._training_metrics.append(
            {
                "global_step": trainer.step,
                "epoch": self._epoch(trainer),
                "metric_name": name,
                "value": round(value, 6),
                "learning_rate": learning_rate,
                "timestamp": time.time(),
            }
        )


class CheckpointCallback(JobCallback):
    """Records each checkpoint the job writes in the job's checkpoints: a LoRA run's
    adapter, or a full fine-tune's state.

    The job saves ``<output>/ckpt-step-<N>`` every ``frequency`` optimizer steps
    of a "step" ``checkpoint.save_strategy``, and on the run's last step, after
    that step's validation. Every checkpoint carries the train and validation
    loss of its own step: ``TrainingRequest`` requires the frequency to be a
    multiple of the metrics' ``frequency``, and the last step logs and
    validates too.
    """

    def __init__(self, logger, metrics: JobMetricsCallback):
        super().__init__(logger)
        self._metrics = metrics

    def on_save(self, trainer, step, path):
        self._logger.info(
            f"Model checkpoint saved to {path}.",
            extra={"log_type": "checkpoint", "step": step},
        )
        if self._request is None or self._request._training_checkpoints is None:
            return
        self._request._training_checkpoints.append(
            {
                "id": os.path.basename(os.path.normpath(path)),
                "step": step,
                "epoch": self._epoch(trainer),
                "metrics": self._checkpoint_metrics(step, trainer),
                "created_at": time.time(),
            }
        )

    def _checkpoint_metrics(self, step: int, trainer=None) -> dict:
        metrics = {}
        if self._metrics.last_train_loss is not None and (
            self._metrics.last_train_loss_step is None
            or self._metrics.last_train_loss_step == step
        ):
            metrics["train_loss"] = round(self._metrics.last_train_loss, 6)
        elif self._metrics._window_steps > 0:
            # Specialized trainers without config.max_steps run on_save before on_train_end
            # flushes the final partial window.
            metrics["train_loss"] = round(
                self._metrics._window_loss / self._metrics._window_steps, 6
            )
        elif trainer is not None:
            raw_metrics = getattr(trainer, "metrics", None)
            if isinstance(raw_metrics, dict) and isinstance(
                raw_metrics.get("train_loss"), (int, float)
            ):
                metrics["train_loss"] = round(float(raw_metrics["train_loss"]), 6)
        if self._metrics.last_val_loss is not None and (
            self._metrics.last_val_loss_step is None
            or self._metrics.last_val_loss_step == step
        ):
            metrics["val_loss"] = round(self._metrics.last_val_loss, 6)
        return metrics


class JobControlCallback(JobCallback):
    """Enforces cancellation, keeps the job's progress heartbeat, fails a run whose
    loss stops being finite, and logs real failures to the job.

    Cancellation is checked after every micro-batch's backward, so it stays
    responsive when a step takes several micro-batches, and after every
    validation; a validation pass runs to its end first. A step's train loss is
    checked when the step ends, before that step's validation and save.
    """

    def _reset(self) -> None:
        self.stop_reason = None

    def on_train_begin(self, trainer):
        self._touch_progress()
        self._stop_if_cancelled(trainer)

    def on_after_backward(self, trainer, batch):
        self._touch_progress()
        self._stop_if_cancelled(trainer)

    def on_step_end(self, trainer, step, loss=None, lr=None, *args, **kwargs):
        self._touch_progress()
        loss, _ = _extract_step_loss_and_lr(loss, lr, kwargs)
        if loss is not None:
            self._fail_if_diverged(f"the train loss of step {step}", loss)
        self._stop_if_cancelled(trainer)

    def on_eval_end(self, trainer, step, eval_loss):
        self._touch_progress()
        self._fail_if_diverged(f"the validation loss at step {step}", eval_loss)
        self._stop_if_cancelled(trainer)

    @staticmethod
    def _fail_if_diverged(what: str, loss) -> None:
        if not math.isfinite(loss):
            raise TrainingDiverged(f"{what} is {loss}: the run diverged")

    def _stop_if_cancelled(self, trainer) -> None:
        request = self._request
        if request is None or request._cancel_event is None:
            return
        if not request._cancel_event.is_set():
            return
        self._stop(
            trainer,
            f"Job cancelled at step {trainer.step}. "
            f"Directory containing checkpoints: {request._output_model_path}",
        )

    def _stop(self, trainer, reason: str) -> None:
        self.stop_reason = reason
        self._logger.info(reason, extra={"log_type": "info", "step": trainer.step})
        raise StopTraining(reason)

    def on_setup_error(self, job, exception):
        self._log_failure(0, f"Job failed during setup: {exception}")

    def on_train_error(self, trainer, exception):
        if isinstance(exception, StopTraining):
            return
        self._log_failure(
            trainer.step, f"Job failed at step {trainer.step}: {exception}"
        )

    def _log_failure(self, step: int, message: str) -> None:
        self._logger.error(message, extra={"log_type": "error", "step": step})
        self._logger.error(
            f"Full traceback: {traceback.format_exc()}",
            extra={"log_type": "error", "step": step},
        )
