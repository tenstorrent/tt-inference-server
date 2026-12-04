# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml
from config.constants import (
    MODEL_SERVICE_RUNNER_MAP,
    ModelNames,
    ModelRunners,
    ModelServices,
    SupportedModels,
)
from domain.training_request import TrainingRequest
from pydantic import ValidationError

MODEL_ID = ModelNames.LLAMA_3_1_8B_INSTRUCT.value
HF_REPO_ID = SupportedModels.LLAMA_3_1_8B_INSTRUCT.value


def _settings(mesh_shape=(1, 1)):
    settings = MagicMock()
    settings.device = "p150"
    settings.device_mesh_shape = mesh_shape
    settings.model_runner = ModelRunners.TTML_TRAINING_LORA.value
    settings.training_model = MODEL_ID
    settings.use_dynamic_batcher = False
    return settings


def _build_runner(settings):
    with patch(
        "tt_model_runners.base_device_runner.get_settings", return_value=settings
    ), patch("tt_model_runners.base_device_runner.setup_runner_environment"):
        from tt_model_runners.training_runners.ttml_training_lora_runner import (
            TtmlTrainingLoraRunner,
        )

        runner = TtmlTrainingLoraRunner("0")

    # Swapped in before warmup, since the callbacks capture it there. The
    # runner logs with `extra=`, which conftest's shared MockLogger rejects.
    runner.logger = MagicMock()
    return runner


def _request(**overrides):
    fields = {"device_type": "p150"}
    fields.update(overrides)
    request = TrainingRequest(**fields)
    request._output_model_path = "/tmp/job"
    request._training_metrics = []
    request._training_logs = []
    request._training_checkpoints = []
    return request


@pytest.fixture
def runner():
    return _build_runner(_settings())


def _fire(job, trainer, hook, *args):
    """Call *hook* on every callback of *job*, as ttml's SFTTrainer does."""
    for callback in job.callbacks:
        getattr(callback, hook)(trainer, *args)


def _scripted(job, script):
    """Run *script(job, trainer)* as the trainer's training loop, in place of the device."""
    original = type(job)._build

    def build(self, config):
        original(self, config)
        self.trainer.train = lambda: script(self, self.trainer)

    return patch.object(type(job), "_build", build)


def _one_step(loss, lr=1e-4, save=False):
    """One optimizer step, as SFTTrainer reports it (and the job's save of it)."""

    def script(job, trainer):
        _fire(job, trainer, "on_train_begin")
        trainer.step = 1
        _fire(job, trainer, "on_step_end", 1, loss, lr)
        if save:
            _fire(job, trainer, "on_save", 1, "/tmp/job/ckpt-step-1")
        _fire(job, trainer, "on_train_end")

    return script


def _raising(exception):
    def script(job, trainer):
        raise exception

    return script


def _job_failures(runner):
    return [
        call.args[0]
        for call in runner.logger.error.call_args_list
        if call.args[0].startswith("Job failed")
    ]


def _info_messages(logger):
    return [call.args[0] for call in logger.info.call_args_list]


def _fake_job(total_steps=10, epoch=0):
    return SimpleNamespace(total_steps=total_steps, epoch=epoch)


def _fake_trainer(step=0, train_batches=None):
    trainer = MagicMock()
    trainer.step = step
    if train_batches is None:
        trainer.train_dataloader.__len__.side_effect = TypeError()
    else:
        trainer.train_dataloader.__len__.return_value = train_batches
    return trainer


def _end_step(callback, trainer, step, loss=1.0, lr=1e-3):
    """What SFTTrainer does once an optimizer step completes."""
    trainer.step = step
    callback.on_step_end(trainer, step, loss, lr)


class TestRegistration:
    def test_the_runner_fabric_builds_it(self):
        settings = _settings()
        with patch("tt_model_runners.runner_fabric.settings", settings), patch(
            "tt_model_runners.base_device_runner.get_settings", return_value=settings
        ), patch("tt_model_runners.base_device_runner.setup_runner_environment"):
            from tt_model_runners.runner_fabric import get_device_runner

            runner = get_device_runner("0")

        assert type(runner).__name__ == "TtmlTrainingLoraRunner"
        assert runner.model_name == HF_REPO_ID

    def test_is_a_training_runner(self):
        training_runners = MODEL_SERVICE_RUNNER_MAP[ModelServices.TRAINING]
        assert ModelRunners.TTML_TRAINING_LORA in training_runners


class TestWarmup:
    @pytest.mark.asyncio
    async def test_builds_the_job_and_its_callbacks(self, runner):
        assert await runner.warmup() is True
        # The control callback must run last so the metrics and checkpoint
        # callbacks still see the step it stops on.
        assert runner._job.callbacks == [
            runner._metrics_callback,
            runner._checkpoint_callback,
            runner._control_callback,
        ]
        # Weights and the device are opened by the first job, not at warmup.
        assert runner._job.config is None
        assert runner._job.trainer is None

    @pytest.mark.asyncio
    async def test_rejects_multichip(self):
        runner = _build_runner(_settings(mesh_shape=(1, 2)))
        with pytest.raises(NotImplementedError, match="single-chip"):
            await runner.warmup()


class TestJobConfig:
    def test_maps_request_fields(self, runner):
        request = _request(
            model={"lora": {"r": 16, "alpha": 32}},
            optimizer={"lr": 1e-4, "weight_decay": 0.0},
            batch_size=8,
            gradient_accumulation_steps=4,
            max_length=256,
            seed=23,
            stopping_criteria={"type": "epoch", "limit": 3},
            metrics={"train": {"frequency": 5}, "validation": {"frequency": 20}},
            checkpoint={"save_strategy": {"type": "step", "frequency": 40}},
        )

        assert runner._job_config(request) == {
            "strategy": "sft",
            "model": {
                "name": HF_REPO_ID,
                "max_sequence_length": 256,
                "lora": {
                    "r": 16,
                    "alpha": 32,
                    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                },
            },
            "device": {"mesh_shape": [1, 1]},
            "data": {"provider": "sst2", "options": {}, "batch_size": 8},
            "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 0.0},
            "run": {
                "epochs": 3,
                "gradient_accumulation_steps": 4,
                "seed": 23,
                "eval_interval": 20,
                "eval_on_start": True,
                "eval_on_end": True,
            },
            "checkpoint": {
                "output_dir": "/tmp/job",
                "every": 40,
                "save_last": True,
                "format": "peft",
                "base_model_name_or_path": HF_REPO_ID,
            },
        }

    def test_optimizer_defaults_to_adamw(self, runner):
        assert runner._job_config(_request())["optimizer"]["type"] == "AdamW"

    def test_names_the_optimizer_as_ttml_does(self, runner):
        config = runner._job_config(_request(optimizer={"type": "ADAMW"}))
        assert config["optimizer"]["type"] == "AdamW"

    def test_seed_defaults_to_zero(self, runner):
        assert runner._job_config(_request())["run"]["seed"] == 0

    def test_weight_decay_defaults_to_adamws_own(self, runner):
        assert runner._job_config(_request())["optimizer"]["weight_decay"] == 0.01

    def test_no_save_writes_no_checkpoints(self, runner):
        config = runner._job_config(
            _request(checkpoint={"save_strategy": {"type": "none"}})
        )
        assert config["checkpoint"] is None

    def test_passes_a_step_limit_to_the_job(self, runner):
        config = runner._job_config(
            _request(stopping_criteria={"type": "step", "limit": 15})
        )
        assert config["run"]["max_steps"] == 15
        assert "epochs" not in config["run"]

    def test_never_validates_without_a_validation_frequency(self, runner):
        run = runner._job_config(_request())["run"]
        assert (run["eval_interval"], run["eval_on_start"], run["eval_on_end"]) == (
            0,
            False,
            False,
        )

    def test_built_in_datasets_carry_no_options(self, runner):
        assert runner._job_config(_request())["data"]["options"] == {}

    def test_names_the_dataset_provider_in_lower_case(self, runner):
        config = runner._job_config(_request(dataset={"id": "SST2"}))
        assert config["data"]["provider"] == "sst2"

    def test_maps_a_custom_dataset(self, runner):
        config = runner._job_config(
            _request(
                dataset={
                    "id": "custom",
                    "custom_options": {
                        "file_type": "jsonl",
                        "train_dataset_path": "/datasets/train.jsonl",
                        "val_dataset_path": "/datasets/val.jsonl",
                        "template": "alpaca",
                        "column_mapping": {
                            "instruction": "prompt",
                            "output": "response",
                        },
                    },
                }
            )
        )

        assert config["data"]["provider"] == "custom"
        assert config["data"]["options"] == {
            "train_path": "/datasets/train.jsonl",
            "validation_path": "/datasets/val.jsonl",
            "file_type": "jsonl",
            "template": "alpaca",
            "column_mapping": {"instruction": "prompt", "output": "response"},
        }

    def test_a_custom_dataset_may_omit_all_but_the_train_path(self, runner):
        config = runner._job_config(
            _request(
                dataset={
                    "id": "custom",
                    "custom_options": {"train_dataset_path": "/datasets/train.json"},
                }
            )
        )

        # The template's fields are read from same-named columns without a mapping.
        assert config["data"]["options"] == {
            "train_path": "/datasets/train.json",
            "file_type": "json",
            "template": "alpaca",
        }
        assert config["run"]["eval_interval"] == 0


class TestValidate:
    def test_accepts_a_matching_request(self, runner):
        runner._validate(_request())

    def test_rejects_other_device(self, runner):
        with pytest.raises(ValueError, match="does not match"):
            runner._validate(_request(device_type="p300"))

    def test_rejects_full_fine_tuning(self, runner):
        with pytest.raises(ValueError, match="Full fine-tuning is not supported"):
            runner._validate(_request(model={"lora": None}))

    def test_rejects_another_task_type(self, runner):
        with pytest.raises(ValueError, match="task_type must be 'CAUSAL_LM'"):
            runner._validate(_request(model={"lora": {"task_type": "SEQ_CLS"}}))

    def test_rejects_another_dtype(self, runner):
        with pytest.raises(ValueError, match="dtype must be 'bfloat16'"):
            runner._validate(_request(dtype="float32"))

    def test_rejects_an_unknown_optimizer(self, runner):
        with pytest.raises(
            ValueError, match=r"optimizer.type must be one of \['adamw'\]"
        ):
            runner._validate(_request(optimizer={"type": "sgd"}))

    def test_rejects_an_unknown_dataset(self, runner):
        with pytest.raises(ValueError, match="dataset.id must be one of"):
            runner._validate(_request(dataset={"id": "nonexistent"}))

    @pytest.mark.parametrize("dataset_id", ["SST2", "Alpaca"])
    def test_matches_dataset_ids_case_insensitively(self, runner, dataset_id):
        runner._validate(_request(dataset={"id": dataset_id}))

    def test_rejects_a_length_that_is_not_whole_tiles(self, runner):
        with pytest.raises(ValueError, match="max_length must be a multiple of 32"):
            runner._validate(_request(max_length=50))


class TestTrainingRequest:
    def test_progress_heartbeat_is_throttled(self):
        request = _request()
        tracker = MagicMock()
        tracker.value = 0.0
        request._progress_tracker = tracker

        with patch(
            "domain.training_request.time.monotonic",
            side_effect=[100.0, 105.0, 111.0],
        ), patch(
            "domain.training_request.settings.training_progress_heartbeat_interval_seconds",
            10.0,
        ):
            request.touch_progress()
            assert tracker.value == 100.0
            request.touch_progress()
            assert tracker.value == 100.0
            request.touch_progress()
            assert tracker.value == 111.0

    def test_a_custom_dataset_requires_custom_options(self):
        with pytest.raises(ValidationError, match="custom_options is required"):
            _request(dataset={"id": "Custom"})

    def test_custom_options_require_a_train_path(self):
        with pytest.raises(ValidationError, match="train_dataset_path"):
            _request(dataset={"id": "custom", "custom_options": {"template": "alpaca"}})

    def test_trains_lora_by_default(self):
        assert _request().model.lora.r == 4
        assert _request(model={}).model.lora.r == 4

    def test_lora_can_be_null(self):
        assert _request(model={"lora": None}).model.lora is None

    def test_built_in_datasets_need_no_custom_options(self):
        assert _request().dataset.custom_options is None

    def test_built_in_datasets_reject_custom_options(self):
        with pytest.raises(ValidationError, match="only read when id is 'custom'"):
            _request(
                dataset={
                    "id": "alpaca",
                    "custom_options": {"train_dataset_path": "/datasets/train.json"},
                }
            )

    def test_validation_frequency_zero_is_allowed(self):
        request = _request(metrics={"validation": {"frequency": 0}})
        assert request.metrics.validation.frequency == 0

    def test_does_not_validate_by_default(self):
        assert _request().metrics.validation.frequency == 0

    def test_a_custom_dataset_without_a_val_path_does_not_validate_by_default(self):
        request = _request(
            dataset={
                "id": "custom",
                "custom_options": {"train_dataset_path": "/datasets/train.json"},
            }
        )
        assert request.metrics.validation.frequency == 0

    def test_validates_a_custom_dataset_with_a_val_path(self):
        request = _request(
            dataset={
                "id": "custom",
                "custom_options": {
                    "train_dataset_path": "/datasets/train.json",
                    "val_dataset_path": "/datasets/val.json",
                },
            },
            metrics={"validation": {"frequency": 20}},
        )
        assert request.metrics.validation.frequency == 20

    def test_rejects_validation_of_a_custom_dataset_without_a_val_path(self):
        with pytest.raises(ValidationError, match="val_dataset_path"):
            _request(
                dataset={
                    "id": "custom",
                    "custom_options": {"train_dataset_path": "/datasets/train.json"},
                },
                metrics={"validation": {"frequency": 20}},
            )

    def test_stops_after_500_steps_by_default(self):
        stopping = _request().stopping_criteria
        assert (stopping.type, stopping.limit) == ("step", 500)

    def test_saves_every_100_steps_by_default(self):
        strategy = _request().checkpoint.save_strategy
        assert (strategy.type, strategy.frequency) == ("step", 100)

    @pytest.mark.parametrize(
        "metrics, field",
        [
            ({"train": {"frequency": 15}}, "metrics.train.frequency"),
            ({"validation": {"frequency": 30}}, "metrics.validation.frequency"),
        ],
    )
    def test_rejects_a_save_frequency_that_is_not_a_multiple(self, metrics, field):
        with pytest.raises(ValidationError, match=rf"multiple of {field} \("):
            _request(metrics=metrics)

    def test_accepts_a_save_frequency_that_is_a_multiple(self):
        request = _request(
            metrics={"train": {"frequency": 20}, "validation": {"frequency": 50}},
        )
        assert request.checkpoint.save_strategy.frequency == 100

    def test_metrics_frequencies_are_free_without_step_saves(self):
        request = _request(
            metrics={"train": {"frequency": 15}, "validation": {"frequency": 30}},
            checkpoint={"save_strategy": {"type": "none"}},
        )
        assert request.metrics.train.frequency == 15

    @pytest.mark.parametrize(
        "fields",
        [
            {"lora_r": 8},
            {"dataset_loader": "SST2"},
            {"save_interval": 0},
            {"model": {"lora": {"rank": 8}}},
            {"stopping_criteria": {"type": "step", "limit": 10, "max": 3}},
        ],
    )
    def test_rejects_unknown_fields(self, fields):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            _request(**fields)

    def test_accepts_the_nightly_workflows_request(self, runner):
        expected = (
            Path(__file__).parents[2]
            / "workflows/training/expected/llama_3_1_8b_instruct_sst2.yaml"
        )
        body = yaml.safe_load(expected.read_text())["request"]
        request = _request(**body)
        assert request.stopping_criteria.limit == 15
        assert request.checkpoint.save_strategy.type == "none"
        runner._validate(request)

    def test_rejects_an_unknown_save_strategy(self):
        with pytest.raises(ValidationError):
            _request(checkpoint={"save_strategy": {"type": "epoch"}})


class TestRun:
    @pytest.mark.asyncio
    async def test_returns_output_path_and_binds_callbacks(self, runner):
        await runner.warmup()
        request = _request()

        assert runner.run([request]) == ["/tmp/job"]
        assert runner._control_callback._request is request
        # The job is left ready for the next one.
        assert runner._job.config is None and runner._job.trainer is None

    @pytest.mark.asyncio
    async def test_records_a_step_and_the_checkpoint_the_job_saves(self, runner):
        await runner.warmup()
        request = _request(
            optimizer={"lr": 1e-4},
            metrics={"train": {"frequency": 1}},
            checkpoint={"save_strategy": {"type": "step", "frequency": 1}},
        )

        with _scripted(runner._job, _one_step(2.0, lr=1e-4, save=True)):
            runner.run([request])

        [metric] = request._training_metrics
        assert {k: metric[k] for k in ("global_step", "epoch", "metric_name")} == {
            "global_step": 1,
            "epoch": 1,
            "metric_name": "train_loss",
        }
        assert (metric["value"], metric["learning_rate"]) == (2.0, 1e-4)
        [checkpoint] = request._training_checkpoints
        assert {k: checkpoint[k] for k in ("id", "step", "epoch", "metrics")} == {
            "id": "ckpt-step-1",
            "step": 1,
            "epoch": 1,
            "metrics": {"train_loss": 2.0},
        }

    @pytest.mark.asyncio
    async def test_reraises_training_failure_and_reports_it_once(self, runner):
        await runner.warmup()
        boom = RuntimeError("device fell over")

        with _scripted(runner._job, _raising(boom)):
            with pytest.raises(RuntimeError, match="device fell over"):
                runner.run([_request()])

        # The job already notified the callbacks, so the runner must not again.
        assert _job_failures(runner) == ["Job failed at step 0: device fell over"]

    @pytest.mark.asyncio
    async def test_stop_training_ends_the_job_successfully(self, runner):
        from tt_model_runners.training_runners.callbacks import StopTraining

        await runner.warmup()

        with _scripted(runner._job, _raising(StopTraining("Job cancelled at step 2"))):
            assert runner.run([_request()]) == ["/tmp/job"]

        assert _job_failures(runner) == []

    @pytest.mark.asyncio
    async def test_a_cancelled_job_stops_after_the_backward_in_progress(self, runner):
        await runner.warmup()
        request = _request()
        request._cancel_event = MagicMock()
        request._cancel_event.is_set.side_effect = [False, True]

        def script(job, trainer):
            _fire(job, trainer, "on_train_begin")
            _fire(job, trainer, "on_after_backward", None)
            raise AssertionError("the job went on after it was cancelled")

        with _scripted(runner._job, script):
            assert runner.run([request]) == ["/tmp/job"]

        assert runner._control_callback.stop_reason.startswith(
            "Job cancelled at step 0"
        )
        assert _job_failures(runner) == []

    @pytest.mark.asyncio
    async def test_reports_a_setup_failure_to_callbacks(self, runner):
        await runner.warmup()
        boom = RuntimeError("dataset missing")

        with patch.object(type(runner._job), "_build", side_effect=boom):
            with pytest.raises(RuntimeError, match="dataset missing"):
                runner.run([_request()])

        assert _job_failures(runner) == ["Job failed during setup: dataset missing"]

    @pytest.mark.asyncio
    async def test_announces_the_weight_download_before_the_job_sets_up(self, runner):
        await runner.warmup()
        boom = RuntimeError("download failed")

        with patch.object(type(runner._job), "_build", side_effect=boom):
            with pytest.raises(RuntimeError, match="download failed"):
                runner.run([_request()])

        runner.logger.info.assert_any_call(
            "Downloading and preparing model weights for training.",
            extra={"log_type": "info", "step": 0},
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "frequency, first", [(5, "validation"), (0, "train forward")]
    )
    async def test_announces_the_first_pass_the_trainer_runs(
        self, runner, frequency, first
    ):
        await runner.warmup()
        request = _request(
            metrics={"train": {"frequency": 5}, "validation": {"frequency": frequency}}
        )

        with _scripted(runner._job, _one_step(2.0)):
            runner.run([request])

        announced = [m for m in _info_messages(runner.logger) if "First" in m]
        assert announced[0] == (
            f"Epoch 1 | Step 0/500 | First {first} pass; compiling its kernels "
            "on first use can take several minutes..."
        )

    @pytest.mark.asyncio
    async def test_logs_an_invalid_request_as_raised(self, runner):
        await runner.warmup()

        with patch.object(type(runner._job), "_build") as build:
            with pytest.raises(ValueError, match="does not match") as raised:
                runner.run([_request(device_type="p300")])

        runner.logger.error.assert_any_call(
            str(raised.value), extra={"log_type": "error", "step": 0}
        )
        assert _job_failures(runner) == []
        build.assert_not_called()

    @pytest.mark.asyncio
    async def test_rejects_what_ttml_does_not_support_before_the_job_starts(
        self, runner
    ):
        await runner.warmup()

        with patch.object(type(runner._job), "_build") as build:
            with pytest.raises(ValueError, match="dtype must be 'bfloat16'"):
                runner.run([_request(dtype="float32")])

        build.assert_not_called()

    @pytest.mark.asyncio
    async def test_cleans_up_after_failure(self, runner):
        await runner.warmup()

        with _scripted(runner._job, _raising(RuntimeError("boom"))):
            with pytest.raises(RuntimeError):
                runner.run([_request()])

        assert runner._job.config is None and runner._job.trainer is None


class TestCleanup:
    @pytest.mark.asyncio
    async def test_cleanup_drops_the_run_and_keeps_callbacks(self, runner):
        await runner.warmup()
        job = runner._job
        job.setup(runner._job_config(_request()))
        assert job.trainer is not None

        job.cleanup()

        assert job.trainer is None and job.config is None
        # Callbacks are owned by the runner and outlive every job.
        assert job.callbacks == [
            runner._metrics_callback,
            runner._checkpoint_callback,
            runner._control_callback,
        ]


class TestJobControlCallback:
    def _callback(self, request):
        from tt_model_runners.training_runners.callbacks import JobControlCallback

        callback = JobControlCallback(MagicMock())
        callback.bind(request)
        callback.bind_job(_fake_job())
        return callback

    def test_is_a_ttml_job_callback(self):
        import ttml.jobs
        from tt_model_runners.training_runners.callbacks import JobCallback

        assert issubclass(JobCallback, ttml.jobs.JobCallback)

    def test_does_not_stop_a_running_job(self):
        # The job's own step limit ends the run, not this callback.
        request = _request()
        request._cancel_event = MagicMock()
        request._cancel_event.is_set.return_value = False
        callback = self._callback(request)

        callback.on_after_backward(_fake_trainer(step=1000), batch=None)

    def test_a_backward_updates_the_progress_heartbeat(self):
        request = _request()
        request._cancel_event = None
        tracker = MagicMock()
        tracker.value = 1.0
        request._progress_tracker = tracker
        callback = self._callback(request)

        with patch("domain.training_request.time.monotonic", return_value=11.0), patch(
            "domain.training_request.settings.training_progress_heartbeat_interval_seconds",
            10.0,
        ):
            callback.on_after_backward(_fake_trainer(), batch=None)

        assert tracker.value == 11.0

    @pytest.mark.parametrize(
        "hook, args", [("on_train_begin", ()), ("on_eval_end", (0, 1.0))]
    )
    def test_training_and_validation_update_the_progress_heartbeat(self, hook, args):
        request = _request()
        tracker = MagicMock()
        tracker.value = 1.0
        request._progress_tracker = tracker
        callback = self._callback(request)

        with patch("domain.training_request.time.monotonic", return_value=11.0), patch(
            "domain.training_request.settings.training_progress_heartbeat_interval_seconds",
            10.0,
        ):
            getattr(callback, hook)(_fake_trainer(), *args)

        assert tracker.value == 11.0

    @pytest.mark.parametrize(
        "hook, args",
        [
            ("on_train_begin", ()),
            ("on_after_backward", (None,)),
            ("on_eval_end", (0, 1.0)),
        ],
        ids=["before the first step", "after a backward", "after a validation"],
    )
    def test_stops_on_cancel(self, hook, args):
        from tt_model_runners.training_runners.callbacks import StopTraining

        request = _request()
        request._cancel_event = MagicMock()
        request._cancel_event.is_set.return_value = True
        callback = self._callback(request)

        with pytest.raises(StopTraining, match="Job cancelled"):
            getattr(callback, hook)(_fake_trainer(), *args)
        assert "Job cancelled at step 0" in callback._logger.info.call_args.args[0]

    def test_stop_is_not_logged_as_an_error(self):
        from tt_model_runners.training_runners.callbacks import StopTraining

        request = _request()
        request._cancel_event = None
        callback = self._callback(request)

        callback.on_train_error(_fake_trainer(), StopTraining("Job cancelled"))
        callback._logger.error.assert_not_called()

    def test_real_failure_is_logged(self):
        request = _request()
        request._cancel_event = None
        callback = self._callback(request)

        callback.on_train_error(_fake_trainer(), RuntimeError("boom"))
        error_messages = [
            call.args[0] for call in callback._logger.error.call_args_list
        ]
        assert error_messages[0] == "Job failed at step 0: boom"
        assert "Full traceback:" in error_messages[1]

    def test_setup_failure_is_logged(self):
        request = _request()
        request._cancel_event = None
        callback = self._callback(request)

        callback.on_setup_error(_fake_job(), RuntimeError("no weights"))
        error_messages = [
            call.args[0] for call in callback._logger.error.call_args_list
        ]
        assert error_messages[0] == "Job failed during setup: no weights"
        assert "Full traceback:" in error_messages[1]


class TestJobMetricsCallback:
    def _callback(self, request, total_steps=10, epoch=0):
        from tt_model_runners.training_runners.callbacks import JobMetricsCallback

        callback = JobMetricsCallback(MagicMock())
        callback.bind(request)
        callback.bind_job(_fake_job(total_steps=total_steps, epoch=epoch))
        return callback

    def test_records_the_step_loss_and_learning_rate(self):
        request = _request(metrics={"train": {"frequency": 1}})
        callback = self._callback(request)

        _end_step(callback, _fake_trainer(), 1, loss=3.0, lr=1e-3)

        assert callback.last_train_loss == 3.0
        [metric] = request._training_metrics
        assert {
            k: metric[k] for k in ("global_step", "epoch", "metric_name", "value")
        } == {
            "global_step": 1,
            "epoch": 1,
            "metric_name": "train_loss",
            "value": 3.0,
        }
        assert metric["learning_rate"] == 1e-3

    def test_averages_steps_within_the_logging_window(self):
        request = _request(metrics={"train": {"frequency": 2}})
        callback = self._callback(request)
        trainer = _fake_trainer()

        for step, loss in enumerate((1.0, 3.0), start=1):
            _end_step(callback, trainer, step, loss=loss)

        assert [m["value"] for m in request._training_metrics] == [2.0]

    def test_records_the_last_step_of_a_shorter_window(self):
        request = _request(metrics={"train": {"frequency": 2}})
        callback = self._callback(request, total_steps=3)
        trainer = _fake_trainer()

        for step, loss in enumerate((1.0, 3.0, 5.0), start=1):
            _end_step(callback, trainer, step, loss=loss)

        assert [m["value"] for m in request._training_metrics] == [2.0, 5.0]

    def test_logs_epoch_and_step_every_step_without_loss(self):
        request = _request(
            metrics={"train": {"frequency": 2}},
            stopping_criteria={"type": "epoch", "limit": 3},
            checkpoint={"save_strategy": {"type": "none"}},
        )
        callback = self._callback(request)
        trainer = _fake_trainer()

        for step, loss in enumerate((1.0, 3.0), start=1):
            _end_step(callback, trainer, step, loss=loss)

        assert _info_messages(callback._logger) == [
            "Epoch 1/3 | Step 1",
            "Epoch 1/3 | Step 2",
            "Epoch 1/3 | Step 2 | train_loss: 2.000000",
        ]

    def test_labels_the_step_limit_of_a_step_criterion(self):
        callback = self._callback(_request())

        _end_step(callback, _fake_trainer(), 7)

        assert _info_messages(callback._logger)[0] == "Epoch 1 | Step 7/500"

    def test_reports_epochs_from_one(self):
        request = _request(
            metrics={"train": {"frequency": 1}},
            stopping_criteria={"type": "epoch", "limit": 3},
            checkpoint={"save_strategy": {"type": "none"}},
        )
        callback = self._callback(request, epoch=1)

        _end_step(callback, _fake_trainer(), 12)

        assert _info_messages(callback._logger)[0] == "Epoch 2/3 | Step 12"
        assert request._training_metrics[0]["epoch"] == 2

    def test_logs_train_batch_count_at_train_begin(self):
        request = _request(
            stopping_criteria={"type": "epoch", "limit": 2},
            checkpoint={"save_strategy": {"type": "none"}},
        )
        callback = self._callback(request)

        callback.on_train_begin(_fake_trainer(train_batches=42))

        assert _info_messages(callback._logger)[0] == (
            "Epoch 1/2 | Step 0 | Starting training (42 batches per epoch)"
        )

    def test_records_validation_loss_with_the_requests_learning_rate(self):
        request = _request(optimizer={"lr": 2e-4})
        callback = self._callback(request)

        # The job validates before the first step.
        callback.on_eval_end(_fake_trainer(), 0, 1.25)

        assert callback.last_val_loss == 1.25
        [metric] = request._training_metrics
        assert (metric["metric_name"], metric["value"]) == ("val_loss", 1.25)
        assert metric["learning_rate"] == 2e-4
        assert _info_messages(callback._logger) == [
            "Epoch 1 | Step 0/500 | val_loss: 1.250000"
        ]

    def test_a_later_validation_records_the_steps_learning_rate(self):
        request = _request(metrics={"train": {"frequency": 5}})
        callback = self._callback(request)
        trainer = _fake_trainer()

        _end_step(callback, trainer, 1, lr=5e-5)
        callback.on_eval_end(trainer, 1, 0.75)

        assert request._training_metrics[-1]["learning_rate"] == 5e-5

    def test_announces_each_compile_once_before_its_first_pass(self):
        request = _request(
            metrics={"train": {"frequency": 10}, "validation": {"frequency": 10}},
            stopping_criteria={"type": "epoch", "limit": 2},
            checkpoint={"save_strategy": {"type": "none"}},
        )
        callback = self._callback(request)
        trainer = _fake_trainer()

        # SFTTrainer's order: the validation before the first step, then two
        # steps.
        callback.on_train_begin(trainer)
        callback.on_eval_end(trainer, 0, 2.0)
        for step in (1, 2):
            callback.on_after_forward(trainer, None, 1.0)
            callback.on_before_optimizer_step(trainer)
            _end_step(callback, trainer, step)

        compiling = "compiling its kernels on first use can take several minutes..."
        assert _info_messages(callback._logger) == [
            "Epoch 1/2 | Step 0 | Starting training",
            f"Epoch 1/2 | Step 0 | First validation pass; {compiling}",
            "Epoch 1/2 | Step 0 | val_loss: 2.000000",
            f"Epoch 1/2 | Step 0 | First train forward pass; {compiling}",
            f"Epoch 1/2 | Step 0 | First train backward pass; {compiling}",
            f"Epoch 1/2 | Step 0 | First optimizer pass; {compiling}",
            "Epoch 1/2 | Step 1",
            "Epoch 1/2 | Step 2",
        ]

    def test_announces_the_compile_again_for_the_next_job(self):
        callback = self._callback(_request())
        trainer = _fake_trainer()

        callback.on_train_begin(trainer)
        callback.bind(_request())
        callback.on_train_begin(trainer)

        announced = [m for m in _info_messages(callback._logger) if "First" in m]
        assert len(announced) == 2

    def _end_training(self, request, hook, *args):
        """Starts training at t=100s, ends it through `hook` at t=165s, returns the end logs."""
        callback = self._callback(request)
        trainer = _fake_trainer()
        with patch(
            "tt_model_runners.training_runners.callbacks.time.monotonic",
            side_effect=[100.0, 165.0],
        ):
            callback.on_train_begin(trainer)
            trainer.step = 3
            getattr(callback, hook)(trainer, *args)
        return [m for m in _info_messages(callback._logger) if "Training " in m]

    def test_logs_the_training_time_when_the_loop_finishes(self):
        assert self._end_training(_request(), "on_train_end") == [
            "Epoch 1 | Step 3/500 | Training finished in 0:01:05"
        ]

    def test_logs_the_training_time_when_cancelled(self):
        from tt_model_runners.training_runners.callbacks import StopTraining

        stop = StopTraining("Job cancelled at step 3")
        assert self._end_training(_request(), "on_train_error", stop) == [
            "Epoch 1 | Step 3/500 | Training cancelled after 0:01:05"
        ]

    def test_a_failure_does_not_end_training_with_a_time(self):
        assert (
            self._end_training(_request(), "on_train_error", RuntimeError("boom")) == []
        )


class TestAdapterCheckpointCallback:
    def _callback(self, request, epoch=0):
        from tt_model_runners.training_runners.callbacks import (
            AdapterCheckpointCallback,
            JobMetricsCallback,
        )

        job = _fake_job(epoch=epoch)
        metrics = JobMetricsCallback(MagicMock())
        metrics.bind(request)
        metrics.bind_job(job)
        callback = AdapterCheckpointCallback(MagicMock(), metrics)
        callback.bind(request)
        callback.bind_job(job)
        return callback, metrics

    def test_records_each_checkpoint_the_job_saves(self):
        request = _request()
        callback, _ = self._callback(request)

        callback.on_save(_fake_trainer(step=2), 2, "/tmp/job/ckpt-step-2")

        [checkpoint] = request._training_checkpoints
        assert {k: checkpoint[k] for k in ("id", "step", "epoch", "metrics")} == {
            "id": "ckpt-step-2",
            "step": 2,
            "epoch": 1,
            "metrics": {},
        }
        callback._logger.info.assert_called_once_with(
            "Model checkpoint saved to /tmp/job/ckpt-step-2.",
            extra={"log_type": "checkpoint", "step": 2},
        )

    def test_records_train_and_val_loss(self):
        request = _request()
        callback, metrics = self._callback(request)
        metrics.last_train_loss = 0.5
        metrics.last_val_loss = 1.25

        callback.on_save(_fake_trainer(step=1), 1, "/tmp/job/ckpt-step-1")

        expected = {"train_loss": 0.5, "val_loss": 1.25}
        assert request._training_checkpoints[0]["metrics"] == expected

    def test_reports_epochs_from_one_like_the_metrics(self):
        request = _request()
        callback, _ = self._callback(request, epoch=2)

        callback.on_save(_fake_trainer(step=30), 30, "/tmp/job/ckpt-step-30")

        assert request._training_checkpoints[0]["epoch"] == 3

    def test_leaves_saving_to_the_job(self):
        from tt_model_runners.training_runners.callbacks import (
            AdapterCheckpointCallback,
        )

        assert "on_step_end" not in AdapterCheckpointCallback.__dict__
        assert "on_train_end" not in AdapterCheckpointCallback.__dict__
