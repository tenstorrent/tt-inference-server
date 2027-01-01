# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

from pathlib import Path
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


def _settings(mesh_shape=(1, 1), training_presets=None):
    settings = MagicMock()
    settings.device = "p150"
    settings.device_mesh_shape = mesh_shape
    settings.model_runner = ModelRunners.TTML_TRAINING.value
    settings.training_model = MODEL_ID
    settings.training_presets = training_presets
    settings.training_full_keep_checkpoints = 2
    settings.use_dynamic_batcher = False
    return settings


@pytest.fixture(autouse=True)
def _store_and_presets(tmp_path, monkeypatch):
    """The training store in a temporary directory (warmup writes the presets there),
    and the registered presets as the test found them, afterwards."""
    import ttml.jobs

    monkeypatch.setenv("TRAINING_STORE_ROOT", str(tmp_path))
    saved = dict(ttml.jobs.PRESETS)
    yield
    ttml.jobs.PRESETS.clear()
    ttml.jobs.PRESETS.update(saved)


def _preset(name, method, device_type="p150", **fields):
    import ttml.jobs

    return ttml.jobs.register_preset(
        ttml.jobs.StubPreset(name, [HF_REPO_ID], device_type, method, **fields)
    )


def _build_runner(settings, device_id="0"):
    with patch(
        "tt_model_runners.base_device_runner.get_settings", return_value=settings
    ), patch("tt_model_runners.base_device_runner.setup_runner_environment"):
        from tt_model_runners.training_runners.ttml_training_runner import (
            TtmlTrainingRunner,
        )

        runner = TtmlTrainingRunner(device_id)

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
    runner = _build_runner(_settings())
    # As warmup picks them: the jobs' configs are laid over them.
    runner._presets = runner._select_presets()
    return runner


def _fire(training, trainer, hook, *args):
    """Call *hook* on every callback of *training*, as ttml's SFTTrainer does."""
    for callback in training.callbacks:
        getattr(callback, hook)(trainer, *args)


def _scripted(training, script):
    """Run *script(training, trainer)* as the trainer's training loop, in place of the device."""
    original = type(training)._build

    def build(self, config):
        original(self, config)
        self.trainer.train = lambda: script(self, self.trainer)

    return patch.object(type(training), "_build", build)


def _one_step(loss, lr=1e-4, save=False):
    """One optimizer step, as SFTTrainer reports it (and the save of it)."""

    def script(training, trainer):
        _fire(training, trainer, "on_train_begin")
        trainer.step = 1
        _fire(training, trainer, "on_step_end", 1, loss, lr)
        if save:
            _fire(training, trainer, "on_save", 1, "/tmp/job/ckpt-step-1")
        _fire(training, trainer, "on_train_end")

    return script


def _raising(exception):
    def script(training, trainer):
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


def _fake_trainer(step=0, train_batches=None, epoch=0, max_steps=10):
    """What the callbacks read of ttml's SFTTrainer: the step, the epoch of the
    data it last trained on, the run's length and the train data."""
    trainer = MagicMock()
    trainer.step = step
    trainer.epoch = epoch
    trainer.config.max_steps = max_steps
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

        assert type(runner).__name__ == "TtmlTrainingRunner"
        assert runner.model_name == HF_REPO_ID

    def test_is_a_training_runner(self):
        training_runners = MODEL_SERVICE_RUNNER_MAP[ModelServices.TRAINING]
        assert ModelRunners.TTML_TRAINING in training_runners


class TestWarmup:
    @pytest.mark.asyncio
    async def test_builds_the_training_and_its_callbacks(self, runner):
        assert await runner.warmup() is True
        # The control callback must run last so the metrics and checkpoint
        # callbacks still see the step it stops on.
        assert runner._training.callbacks == [
            runner._metrics_callback,
            runner._checkpoint_callback,
            runner._control_callback,
        ]
        # Weights and the device are opened by the first job, not at warmup.
        assert runner._training.config is None
        assert runner._training.trainer is None

    @pytest.mark.asyncio
    async def test_loads_the_plugins_and_logs_what_requests_may_name(self, runner):
        import ttml.jobs

        with patch(
            "tt_model_runners.training_runners.ttml_training_runner.load_plugins",
            return_value=["my_bringup.ttml_plugin"],
        ) as load_plugins:
            await runner.warmup()

        load_plugins.assert_called_once_with()
        [logged] = [m for m in _info_messages(runner.logger) if "plug-ins" in m]
        assert logged == (
            "ttml.jobs plug-ins: ['my_bringup.ttml_plugin']; presets: "
            "{'lora': 'llama-3.1-8b-instruct/sft-p150-lora-1k', "
            "'full': 'llama-3.1-8b-instruct/sft-p150-full-1k'}; "
            f"requests may name {ttml.jobs.registered_components()}"
        )

    @pytest.mark.asyncio
    async def test_a_plugin_that_fails_to_load_fails_warmup(self, runner):
        import ttml.jobs

        broken = ttml.jobs.PluginError("the plug-in 'my_bringup' failed to load")
        with patch(
            "tt_model_runners.training_runners.ttml_training_runner.load_plugins",
            side_effect=broken,
        ):
            with pytest.raises(ImportError, match="'my_bringup' failed to load"):
                await runner.warmup()

    @pytest.mark.asyncio
    async def test_picks_the_preset_of_each_method_and_writes_them_for_the_catalog(
        self, tmp_path
    ):
        import json

        runner = _build_runner(_settings())
        await runner.warmup()
        assert {m: p.name for m, p in runner._presets.items()} == {
            "lora": "llama-3.1-8b-instruct/sft-p150-lora-1k",
            "full": "llama-3.1-8b-instruct/sft-p150-full-1k",
        }
        written = json.loads((tmp_path / "training_presets.json").read_text())
        assert [(p["name"], p["method"], p["model"]) for p in written] == [
            ("llama-3.1-8b-instruct/sft-p150-full-1k", "full", HF_REPO_ID),
            ("llama-3.1-8b-instruct/sft-p150-lora-1k", "lora", HF_REPO_ID),
        ]
        assert written[0]["max_sequence_length"] == 1024
        assert "allowed_lora_targets" in written[1]

    def test_training_presets_names_them(self):
        _preset("mine/p150-lora", "lora", max_sequence_length=512)
        runner = _build_runner(_settings(training_presets=" mine/p150-lora "))
        assert {m: p.name for m, p in runner._select_presets().items()} == {
            "lora": "mine/p150-lora"
        }

    @pytest.mark.parametrize(
        "names, message",
        [
            ("nope", "no preset named 'nope'"),
            (
                "llama-3.1-8b-instruct/sft-p150-lora-1k,mine/p150-lora",
                "names two lora presets",
            ),
        ],
    )
    def test_training_presets_must_name_registered_presets_one_per_method(
        self, names, message
    ):
        _preset("mine/p150-lora", "lora")
        runner = _build_runner(_settings(training_presets=names))
        with pytest.raises(ValueError, match=message):
            runner._select_presets()

    def test_a_local_copy_of_a_model_is_covered_by_the_presets_hf_config(
        self, tmp_path
    ):
        """TRAINING_MODEL may be a local directory: a preset whose hf_config its
        config.json has covers it, named by TRAINING_PRESETS or found."""
        import json

        copy = tmp_path / "llama-copy"
        copy.mkdir()
        (copy / "config.json").write_text(
            json.dumps({"model_type": "llama", "hidden_size": 4096, "vocab_size": 9})
        )
        hf_config = {"model_type": "llama", "hidden_size": 4096}
        _preset("mine/p150-lora", "lora", hf_config=hf_config)
        settings = _settings(training_presets="mine/p150-lora")
        settings.training_model = str(copy)
        runner = _build_runner(settings)
        assert runner._select_presets()["lora"].name == "mine/p150-lora"
        settings.training_presets = None
        assert {m: p.name for m, p in runner._select_presets().items()} == {
            "lora": "mine/p150-lora"
        }
        (copy / "config.json").write_text(json.dumps({"model_type": "llama"}))
        settings.training_presets = "mine/p150-lora"
        with pytest.raises(ValueError, match="TRAINING_PRESETS names 'mine/p150-lora'"):
            runner._select_presets()

    def test_two_presets_of_a_method_need_training_presets(self):
        _preset("mine/p150-lora", "lora")
        runner = _build_runner(_settings())
        with pytest.raises(ValueError, match="set TRAINING_PRESETS to one of"):
            runner._select_presets()

    def test_a_model_no_preset_covers_fails_warmup(self):
        settings = _settings()
        settings.training_model = "org/unknown-model"
        runner = _build_runner(settings)
        with pytest.raises(
            ValueError, match="no training preset trains org/unknown-model"
        ):
            runner._select_presets()

    def test_a_preset_needs_no_more_chips_than_the_worker_has(self):
        import ttml.jobs

        ttml.jobs.PRESETS.clear()
        _preset("wide/p150-full", "full", mesh_shape=(1, 4))
        with pytest.raises(
            ValueError, match="trains on 4 chips, and this worker has 2"
        ):
            _build_runner(_settings(), device_id="0,1")._select_presets()
        assert _build_runner(_settings(), device_id="0,1,2,3")._select_presets()

    def test_sub_board_workers_map_to_matching_blackhole_slice_preset(self):
        import ttml.jobs

        ttml.jobs.PRESETS.clear()
        _preset("llama/p150-lora", "lora", device_type="p150", mesh_shape=(1, 1))
        _preset("llama/p300-lora", "lora", device_type="p300", mesh_shape=(1, 2))
        _preset("llama/p300x2-lora", "lora", device_type="p300x2", mesh_shape=(1, 4))
        _preset("llama/p300x2-full", "full", device_type="p300x2", mesh_shape=(1, 4))

        # Full-board p300x2 worker (4 chips) uses p300x2 presets.
        s_4 = _settings()
        s_4.device = "p300x2"
        assert {
            m: p.name
            for m, p in _build_runner(s_4, device_id="0,1,2,3")
            ._select_presets()
            .items()
        } == {"lora": "llama/p300x2-lora", "full": "llama/p300x2-full"}

        # 2 parallel 2-chip workers on p300x2 map to the p300 slice preset.
        assert {
            m: p.name
            for m, p in _build_runner(s_4, device_id="0,1")._select_presets().items()
        } == {"lora": "llama/p300-lora"}

        # 4 parallel 1-chip workers on p300x2 map to the p150 slice preset.
        assert {
            m: p.name
            for m, p in _build_runner(s_4, device_id="0")._select_presets().items()
        } == {"lora": "llama/p150-lora"}

        # 2 parallel 1-chip workers on p300 also map to the p150 slice preset.
        s_2 = _settings()
        s_2.device = "p300"
        assert {
            m: p.name
            for m, p in _build_runner(s_2, device_id="0")._select_presets().items()
        } == {"lora": "llama/p150-lora"}

        # Explicit TRAINING_PRESETS accepts the slice preset and still rejects oversized presets.
        s_override = _settings(training_presets="llama/p150-lora")
        s_override.device = "p300x2"
        assert (
            _build_runner(s_override, device_id="0")._select_presets()["lora"].name
            == "llama/p150-lora"
        )
        s_too_wide = _settings(training_presets="llama/p300x2-full")
        s_too_wide.device = "p300x2"
        with pytest.raises(
            ValueError, match="trains on 4 chips, and this worker has 1"
        ):
            _build_runner(s_too_wide, device_id="0")._select_presets()


class TestTrainingConfig:
    def test_maps_request_fields_onto_the_preset(self, runner):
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

        assert runner._training_config(request) == {
            "training_config": {
                "model_source": HF_REPO_ID,
                "seed": 23,
                "batch_size": 8,
                "validation_batch_size": 8,
                "num_epochs": 3,
                "gradient_accumulation_steps": 4,
                "eval_every": 20,
                "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 0.0},
                "checkpoint_dir": "/tmp/job",
                "model_save_interval": 40,
                "sft_config": {
                    "data": {"provider": "sst2", "options": {}},
                    "eval_on_start": True,
                    "eval_on_end": True,
                    "lora": {
                        "r": 16,
                        "alpha": 32,
                        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                    },
                    "loss": {"type": "cross_entropy"},
                    "checkpoint": {
                        "format": "peft",
                        "save_last": True,
                        "base_model_name_or_path": HF_REPO_ID,
                    },
                },
            },
            # The preset's own.
            "transformer_config": {
                "max_sequence_length": 256,
                "runner_type": "memory_efficient",
            },
            "device_config": {"mesh_shape": [1, 1]},
        }

    def test_a_full_fine_tune_trains_every_weight_and_keeps_its_last_checkpoints(
        self, runner
    ):
        config = runner._training_config(
            _request(
                model={"lora": None},
                checkpoint={"save_strategy": {"type": "step", "frequency": 100}},
            )
        )
        sft = config["training_config"]["sft_config"]
        assert "lora" not in sft
        assert sft["checkpoint"] == {"format": "tt", "save_last": True, "keep_last": 2}

    def test_optimizer_defaults_to_adamw(self, runner):
        config = runner._training_config(_request())
        assert config["training_config"]["optimizer"]["type"] == "AdamW"

    def test_names_the_optimizer_as_ttml_does(self, runner):
        config = runner._training_config(_request(optimizer={"type": "ADAMW"}))
        assert config["training_config"]["optimizer"]["type"] == "AdamW"

    def test_seed_defaults_to_zero(self, runner):
        assert runner._training_config(_request())["training_config"]["seed"] == 0

    def test_weight_decay_defaults_to_adamws_own(self, runner):
        optimizer = runner._training_config(_request())["training_config"]["optimizer"]
        assert optimizer["weight_decay"] == 0.01

    def test_no_save_writes_no_checkpoints(self, runner):
        config = runner._training_config(
            _request(checkpoint={"save_strategy": {"type": "none"}})
        )
        assert "checkpoint" not in config["training_config"]["sft_config"]
        assert "checkpoint_dir" not in config["training_config"]

    def test_passes_a_step_limit(self, runner):
        config = runner._training_config(
            _request(stopping_criteria={"type": "step", "limit": 15})
        )
        assert config["training_config"]["max_steps"] == 15
        assert "num_epochs" not in config["training_config"]

    def test_never_validates_without_a_validation_frequency(self, runner):
        config = runner._training_config(_request())
        sft = config["training_config"]["sft_config"]
        assert (
            config["training_config"]["eval_every"],
            sft["eval_on_start"],
            sft["eval_on_end"],
        ) == (0, False, False)

    def test_built_in_datasets_carry_no_options(self, runner):
        sft = runner._training_config(_request())["training_config"]["sft_config"]
        assert sft["data"]["options"] == {}

    def test_names_a_built_in_dataset_provider_in_lower_case(self, runner):
        config = runner._training_config(_request(dataset={"id": "SST2"}))
        assert config["training_config"]["sft_config"]["data"]["provider"] == "sst2"

    def test_names_a_plugins_dataset_provider_as_given_with_its_options(self, runner):
        config = runner._training_config(
            _request(dataset={"id": "MyReviews", "options": {"split": "2026-11"}})
        )
        data = config["training_config"]["sft_config"]["data"]
        assert data == {"provider": "MyReviews", "options": {"split": "2026-11"}}

    def test_passes_an_optimizer_type_with_its_options(self, runner):
        config = runner._training_config(
            _request(optimizer={"type": "Lion", "options": {"betas": [0.9, 0.99]}})
        )
        assert config["training_config"]["optimizer"] == {
            "type": "Lion",
            "lr": 2e-5,
            "weight_decay": 0.01,
            "betas": [0.9, 0.99],
        }

    def test_trains_with_ttmls_own_loss_by_default(self, runner):
        sft = runner._training_config(_request())["training_config"]["sft_config"]
        assert sft["loss"] == {"type": "cross_entropy"}

    def test_names_a_loss_with_its_options(self, runner):
        config = runner._training_config(
            _request(loss={"type": "label_smoothing", "options": {"epsilon": 0.1}})
        )
        assert config["training_config"]["sft_config"]["loss"] == {
            "type": "label_smoothing",
            "options": {"epsilon": 0.1},
        }

    def test_names_the_models_provider_with_its_options(self, runner):
        config = runner._training_config(
            _request(model={"provider": "store", "options": {"root": "/models"}})
        )
        sft = config["training_config"]["sft_config"]
        assert sft["model"] == {"provider": "store", "options": {"root": "/models"}}
        assert config["training_config"]["model_source"] == HF_REPO_ID

    def test_preset_pinned_model_provider_applies_without_clashing(self):
        import ttml.jobs

        ttml.jobs.PRESETS.clear()
        _preset(
            "bringup/p150-lora",
            "lora",
            model_provider="bringup_provider",
            model_options={"variant": "v2"},
        )
        runner = _build_runner(_settings())
        runner._presets = runner._select_presets()

        config = runner._training_config(_request())
        assert config["training_config"]["sft_config"]["model"] == {
            "provider": "bringup_provider",
            "options": {"variant": "v2"},
        }

        with pytest.raises(ValueError, match="sft_config.model \\['provider'\\]"):
            runner._training_config(_request(model={"provider": "hf"}))

    def test_maps_revision_lora_scheduler_grad_clip_and_checkpoint_options(
        self, runner
    ):
        config = runner._training_config(
            _request(
                model={
                    "revision": "rev-123",
                    "lora": {
                        "r": 8,
                        "alpha": 16.5,
                        "dropout": 0.05,
                        "use_rslora": True,
                    },
                },
                dataset={"id": "sst2", "shuffle": False},
                scheduler={
                    "type": "warmup_linear",
                    "warmup_steps": 10,
                    "min_lr_ratio": 0.1,
                },
                max_grad_norm=1.0,
                validation_batch_size=2,
                metrics={
                    "train": {"frequency": 5},
                    "validation": {
                        "frequency": 5,
                        "eval_on_start": False,
                        "eval_on_end": True,
                    },
                },
                checkpoint={
                    "save_strategy": {"type": "step", "frequency": 10},
                    "format": "tt",
                    "resume_state": True,
                    "keep_last": 3,
                    "keep_best": 1,
                    "best_metric": "val_loss",
                    "best_mode": "min",
                },
            )
        )
        tc = config["training_config"]
        sft = tc["sft_config"]
        assert sft["model"] == {"revision": "rev-123"}
        assert sft["lora"] == {
            "r": 8,
            "alpha": 16.5,
            "dropout": 0.05,
            "use_rslora": True,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        }
        assert sft["data"]["shuffle"] is False
        assert sft["eval_on_start"] is False
        assert sft["eval_on_end"] is True
        assert tc["validation_batch_size"] == 2
        assert tc["use_clip_grad_norm"] is True
        assert tc["clip_grad_norm_max_norm"] == 1.0
        assert tc["scheduler_type"] == "warmup_linear"
        assert tc["warmup_steps"] == 10
        assert tc["min_lr_ratio"] == 0.1
        assert sft["checkpoint"] == {
            "format": "tt",
            "save_last": True,
            "resume_state": True,
            "keep_last": 3,
            "keep_best": 1,
            "best_metric": "val_loss",
            "best_mode": "min",
        }

    def test_maps_a_custom_dataset(self, runner):
        config = runner._training_config(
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

        data = config["training_config"]["sft_config"]["data"]
        assert data["provider"] == "custom"
        assert data["options"] == {
            "train_path": "/datasets/train.jsonl",
            "validation_path": "/datasets/val.jsonl",
            "file_type": "jsonl",
            "template": "alpaca",
            "column_mapping": {"instruction": "prompt", "output": "response"},
        }

    def test_a_custom_dataset_may_omit_all_but_the_train_path(self, runner):
        config = runner._training_config(
            _request(
                dataset={
                    "id": "custom",
                    "custom_options": {"train_dataset_path": "/datasets/train.csv"},
                }
            )
        )

        # The template's fields are read from same-named columns without a mapping,
        # and the file's type from its extension: ttml's default, with no file_type.
        assert config["training_config"]["sft_config"]["data"]["options"] == {
            "train_path": "/datasets/train.csv",
            "template": "alpaca",
        }
        assert config["training_config"]["eval_every"] == 0


class TestValidate:
    def test_accepts_a_matching_request(self, runner):
        runner._validate(_request())

    def test_rejects_other_device(self, runner):
        with pytest.raises(ValueError, match="does not match"):
            runner._validate(_request(device_type="p300"))

    def test_accepts_full_fine_tuning_with_a_full_preset(self, runner):
        runner._validate(_request(model={"lora": None}))

    def test_rejects_a_method_no_preset_covers(self):
        import ttml.jobs

        del ttml.jobs.PRESETS["llama-3.1-8b-instruct/sft-p150-full-1k"]
        runner = _build_runner(_settings())
        runner._presets = runner._select_presets()
        with pytest.raises(ValueError, match=r"with \['lora'\] only, not full"):
            runner._validate(_request(model={"lora": None}))

    def test_rejects_a_job_past_the_presets_limits(self, runner):
        with pytest.raises(ValueError, match="max_sequence_length 4096 is past"):
            runner._validate(_request(max_length=4096))
        with pytest.raises(ValueError, match="limits.model.lora.target_modules"):
            runner._validate(_request(model={"lora": {"target_modules": ["lm_head"]}}))

    def test_preset_pinned_optimizer_and_loss_apply_and_refuse_conflicts(self):
        import ttml.jobs

        ttml.jobs.PRESETS.clear()
        _preset(
            "pinned/sft-p150-lora",
            "lora",
            model_provider="hf",
            optimizer_type="AdamW",
            loss_type="cross_entropy",
            max_lora_rank=16,
        )
        runner = _build_runner(_settings())
        runner._presets = runner._select_presets()

        # Default request and matching explicit components pass without clashing.
        cfg = runner._validate(
            _request(
                model={"provider": "hf"},
                optimizer={"type": "adamw", "lr": 1e-4},
                loss={"type": "cross_entropy"},
            )
        )
        assert cfg["training_config"]["optimizer"]["type"] == "AdamW"
        assert cfg["training_config"]["sft_config"]["model"]["provider"] == "hf"
        assert cfg["training_config"]["sft_config"]["loss"] == {"type": "cross_entropy"}

        # Conflicting optimizer, loss, or rank past max_rank are refused.
        with pytest.raises(ValueError, match="training_config.optimizer \\['type'\\]"):
            runner._validate(_request(optimizer={"type": "SGD", "lr": 1e-4}))
        with pytest.raises(ValueError, match="sft_config.loss \\['type'\\]"):
            runner._validate(_request(loss={"type": "label_smoothing"}))
        with pytest.raises(ValueError, match="limits.model.lora.max_rank"):
            runner._validate(_request(model={"lora": {"r": 32}}))

        # Passing loss.options with a matching preset-pinned loss_type forwards options without clashing on "type".
        cfg_loss_opts = runner._validate(
            _request(
                loss={"type": "cross_entropy", "options": {"label_smoothing": 0.1}}
            )
        )
        assert cfg_loss_opts["training_config"]["sft_config"]["loss"] == {
            "type": "cross_entropy",
            "options": {"label_smoothing": 0.1},
        }

    def test_optimizer_defaults_respect_pinned_options_and_muon_composite(self):
        import ttml.jobs

        ttml.jobs.PRESETS.clear()
        _preset(
            "pinned/opt-wd",
            "lora",
            optimizer_type="AdamW",
            optimizer_options={"weight_decay": 0.1, "lr": 1e-4},
        )
        runner = _build_runner(_settings())
        runner._presets = runner._select_presets()

        # Default request omits unset lr/weight_decay so apply_preset() injects pinned values cleanly.
        cfg = runner._validate(_request())
        assert cfg["training_config"]["optimizer"] == {
            "type": "AdamW",
            "weight_decay": 0.1,
            "lr": 1e-4,
        }

        # Explicit user weight_decay still passes through so apply_preset() refuses the conflict.
        with pytest.raises(
            ValueError, match="training_config.optimizer \\['weight_decay'\\]"
        ):
            runner._validate(_request(optimizer={"weight_decay": 0.05}))

        # MuonComposite never receives an unsolicited default weight_decay.
        ttml.jobs.PRESETS.clear()
        _preset("unpinned/muon", "lora")
        muon_runner = _build_runner(_settings())
        muon_runner._presets = muon_runner._select_presets()
        muon_cfg = muon_runner._training_config(
            _request(optimizer={"type": "MuonComposite", "lr": 1e-3})
        )
        assert muon_cfg["training_config"]["optimizer"] == {
            "type": "MuonComposite",
            "lr": 1e-3,
        }

    def test_explicit_training_presets_rejects_non_sft_strategy(self):
        import ttml.jobs

        ttml.jobs.PRESETS.clear()
        _preset("grpo/p150-lora", "lora", strategy="grpo")
        runner = _build_runner(_settings(training_presets="grpo/p150-lora"))
        with pytest.raises(ValueError, match="uses strategy 'grpo', not 'sft'"):
            runner._select_presets()

    def test_rejects_another_task_type(self, runner):
        with pytest.raises(ValueError, match="task_type must be 'CAUSAL_LM'"):
            runner._validate(_request(model={"lora": {"task_type": "SEQ_CLS"}}))

    def test_rejects_another_dtype(self, runner):
        with pytest.raises(ValueError, match="dtype must be 'bfloat16'"):
            runner._validate(_request(dtype="float32"))

    def test_leaves_the_component_names_to_ttml(self, runner):
        # ttml.jobs knows its plug-ins' names, and checks them before it
        # opens the device.
        runner._validate(
            _request(
                dataset={"id": "MyReviews"},
                optimizer={"type": "Lion"},
                loss={"type": "label_smoothing"},
                model={"provider": "store"},
            )
        )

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

    def test_a_custom_dataset_takes_custom_options_not_options(self):
        with pytest.raises(ValidationError, match="takes custom_options, not options"):
            _request(
                dataset={
                    "id": "custom",
                    "custom_options": {"train_dataset_path": "/datasets/train.json"},
                    "options": {"split": "a"},
                }
            )

    def test_optimizer_options_do_not_repeat_its_fields(self):
        with pytest.raises(ValidationError, match=r"repeats \['lr'\]"):
            _request(optimizer={"options": {"lr": 1e-3}})

    def test_a_loss_names_its_type(self):
        with pytest.raises(ValidationError, match="type"):
            _request(loss={"options": {"epsilon": 0.1}})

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
        if "dataset_loader" in body:
            # Before the CI workflow switchover PR updates the YAML, exercise the
            # exact nested nightly payload directly.
            body = {
                "model": {
                    "lora": {
                        "r": 4,
                        "alpha": 8,
                        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                        "task_type": "CAUSAL_LM",
                    }
                },
                "dataset": {"id": "sst2"},
                "optimizer": {"type": "adamw", "lr": 0.0001},
                "dtype": "bfloat16",
                "max_length": 64,
                "batch_size": 8,
                "seed": 0,
                "stopping_criteria": {"type": "step", "limit": 15},
                "metrics": {"train": {"frequency": 5}, "validation": {"frequency": 5}},
                "checkpoint": {"save_strategy": {"type": "none"}},
            }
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
        # Training is left ready for the next job.
        assert runner._training.config is None
        assert runner._training.trainer is None

    @pytest.mark.asyncio
    async def test_records_a_step_and_the_checkpoint_the_job_saves(self, runner):
        await runner.warmup()
        request = _request(
            optimizer={"lr": 1e-4},
            metrics={"train": {"frequency": 1}},
            checkpoint={"save_strategy": {"type": "step", "frequency": 1}},
        )

        with _scripted(runner._training, _one_step(2.0, lr=1e-4, save=True)):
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

        with _scripted(runner._training, _raising(boom)):
            with pytest.raises(RuntimeError, match="device fell over"):
                runner.run([_request()])

        # Training already notified the callbacks, so the runner must not again.
        assert _job_failures(runner) == ["Job failed at step 0: device fell over"]

    @pytest.mark.asyncio
    async def test_a_run_that_diverges_fails_before_it_validates_or_saves(self, runner):
        from tt_model_runners.training_runners.callbacks import TrainingDiverged

        await runner.warmup()
        request = _request(
            metrics={"train": {"frequency": 1}, "validation": {"frequency": 1}},
            checkpoint={"save_strategy": {"type": "step", "frequency": 1}},
        )

        def script(training, trainer):
            _fire(training, trainer, "on_train_begin")
            trainer.step = 1
            _fire(training, trainer, "on_step_end", 1, float("inf"), 1e-4)
            raise AssertionError("the job validated or saved after its loss diverged")

        with _scripted(runner._training, script):
            with pytest.raises(TrainingDiverged, match="train loss of step 1 is inf"):
                runner.run([request])

        assert _job_failures(runner) == [
            "Job failed at step 1: the train loss of step 1 is inf: the run diverged"
        ]
        assert request._training_checkpoints == []

    @pytest.mark.asyncio
    async def test_stop_training_ends_the_job_successfully(self, runner):
        from tt_model_runners.training_runners.callbacks import StopTraining

        await runner.warmup()

        with _scripted(
            runner._training, _raising(StopTraining("Job cancelled at step 2"))
        ):
            assert runner.run([_request()]) == ["/tmp/job"]

        assert _job_failures(runner) == []

    @pytest.mark.asyncio
    async def test_a_cancelled_job_stops_after_the_backward_in_progress(self, runner):
        await runner.warmup()
        request = _request()
        request._cancel_event = MagicMock()
        request._cancel_event.is_set.side_effect = [False, True]

        def script(training, trainer):
            _fire(training, trainer, "on_train_begin")
            _fire(training, trainer, "on_after_backward", None)
            raise AssertionError("the job went on after it was cancelled")

        with _scripted(runner._training, script):
            assert runner.run([request]) == ["/tmp/job"]

        assert runner._control_callback.stop_reason.startswith(
            "Job cancelled at step 0"
        )
        assert _job_failures(runner) == []

    @pytest.mark.asyncio
    async def test_reports_a_setup_failure_to_callbacks(self, runner):
        await runner.warmup()
        boom = RuntimeError("dataset missing")

        with patch.object(type(runner._training), "_build", side_effect=boom):
            with pytest.raises(RuntimeError, match="dataset missing"):
                runner.run([_request()])

        assert _job_failures(runner) == ["Job failed during setup: dataset missing"]

    @pytest.mark.asyncio
    async def test_announces_the_weight_download_before_the_job_sets_up(self, runner):
        await runner.warmup()
        boom = RuntimeError("download failed")

        with patch.object(type(runner._training), "_build", side_effect=boom):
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

        with _scripted(runner._training, _one_step(2.0)):
            runner.run([request])

        announced = [m for m in _info_messages(runner.logger) if "First" in m]
        assert announced[0] == (
            f"Epoch 1 | Step 0/500 | First {first} pass; compiling its kernels "
            "on first use can take several minutes..."
        )

    @pytest.mark.asyncio
    async def test_logs_an_invalid_request_as_raised(self, runner):
        await runner.warmup()

        with patch.object(type(runner._training), "_build") as build:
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

        with patch.object(type(runner._training), "_build") as build:
            with pytest.raises(ValueError, match="dtype must be 'bfloat16'"):
                runner.run([_request(dtype="float32")])

        build.assert_not_called()

    @pytest.mark.asyncio
    async def test_cleans_up_after_failure(self, runner):
        await runner.warmup()

        with _scripted(runner._training, _raising(RuntimeError("boom"))):
            with pytest.raises(RuntimeError):
                runner.run([_request()])

        assert runner._training.config is None
        assert runner._training.trainer is None


class TestReleasesTheChips:
    """Between jobs the worker lets go of the chips, so a model export (another
    process) can open them."""

    @pytest.mark.asyncio
    async def test_after_warmup_and_after_each_job_failed_or_not(self, runner):
        import ttml.core.distributed as distributed

        before = len(distributed.RELEASES)
        await runner.warmup()
        assert len(distributed.RELEASES) == before + 1
        runner.run([_request()])
        assert len(distributed.RELEASES) == before + 2
        with _scripted(runner._training, _raising(RuntimeError("boom"))):
            with pytest.raises(RuntimeError):
                runner.run([_request()])
        assert len(distributed.RELEASES) == before + 3

    @pytest.mark.asyncio
    async def test_a_release_that_fails_is_logged(self, runner):
        with patch(
            "ttml.core.distributed.release_metal_env",
            side_effect=RuntimeError("live device tensors"),
        ):
            await runner.warmup()
        runner.logger.warning.assert_any_call(
            "Device 0: could not release the chips: live device tensors"
        )


class TestCleanup:
    @pytest.mark.asyncio
    async def test_cleanup_drops_the_run_and_keeps_callbacks(self, runner):
        await runner.warmup()
        training = runner._training
        training.setup(runner._training_config(_request()))
        assert training.trainer is not None

        training.cleanup()

        assert training.trainer is None and training.config is None
        # Callbacks are owned by the runner and outlive every job.
        assert training.callbacks == [
            runner._metrics_callback,
            runner._checkpoint_callback,
            runner._control_callback,
        ]


class TestJobControlCallback:
    def _callback(self, request):
        from tt_model_runners.training_runners.callbacks import JobControlCallback

        callback = JobControlCallback(MagicMock())
        callback.bind(request)
        return callback

    def test_is_a_ttml_training_callback(self):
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
        "hook, args",
        [
            ("on_train_begin", ()),
            ("on_step_end", (1, 1.0, 1e-4)),
            ("on_eval_end", (0, 1.0)),
        ],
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
            ("on_step_end", (1, 1.0, 1e-4)),
            ("on_eval_end", (0, 1.0)),
        ],
        ids=[
            "before the first step",
            "after a backward",
            "at step end",
            "after a validation",
        ],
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

    @pytest.mark.parametrize(
        "hook, args, what",
        [
            ("on_step_end", (7, float("inf"), 1e-4), "the train loss of step 7 is inf"),
            ("on_step_end", (7, float("nan"), 1e-4), "the train loss of step 7 is nan"),
            (
                "on_eval_end",
                (10, float("inf")),
                "the validation loss at step 10 is inf",
            ),
        ],
    )
    def test_a_loss_that_is_not_finite_fails_the_job(self, hook, args, what):
        from tt_model_runners.training_runners.callbacks import TrainingDiverged

        request = _request()
        request._cancel_event = None
        callback = self._callback(request)

        with pytest.raises(TrainingDiverged, match=f"^{what}: the run diverged$"):
            getattr(callback, hook)(_fake_trainer(step=args[0]), *args)

    def test_a_finite_loss_goes_on(self):
        request = _request()
        request._cancel_event = None
        callback = self._callback(request)

        callback.on_step_end(_fake_trainer(step=1), 1, 2.0, 1e-4)
        callback.on_eval_end(_fake_trainer(step=1), 1, 0.5)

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

        callback.on_setup_error(MagicMock(), RuntimeError("no weights"))
        error_messages = [
            call.args[0] for call in callback._logger.error.call_args_list
        ]
        assert error_messages[0] == "Job failed during setup: no weights"
        assert "Full traceback:" in error_messages[1]


class TestJobMetricsCallback:
    def _callback(self, request):
        from tt_model_runners.training_runners.callbacks import JobMetricsCallback

        callback = JobMetricsCallback(MagicMock())
        callback.bind(request)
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
        callback = self._callback(request)
        trainer = _fake_trainer(max_steps=3)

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
        callback = self._callback(request)

        _end_step(callback, _fake_trainer(epoch=1), 12)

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


class TestCheckpointCallback:
    def _callback(self, request):
        from tt_model_runners.training_runners.callbacks import (
            CheckpointCallback,
            JobMetricsCallback,
        )

        metrics = JobMetricsCallback(MagicMock())
        metrics.bind(request)
        callback = CheckpointCallback(MagicMock(), metrics)
        callback.bind(request)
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
        callback, _ = self._callback(request)

        callback.on_save(_fake_trainer(step=30, epoch=2), 30, "/tmp/job/ckpt-step-30")

        assert request._training_checkpoints[0]["epoch"] == 3

    def test_leaves_saving_to_ttml(self):
        from tt_model_runners.training_runners.callbacks import (
            CheckpointCallback,
        )

        assert "on_step_end" not in CheckpointCallback.__dict__
        assert "on_train_end" not in CheckpointCallback.__dict__

    def test_does_not_stamp_stale_val_loss_on_unvalidated_checkpoint(self):
        request = _request(
            metrics={
                "train": {"frequency": 5},
                "validation": {"frequency": 0, "eval_on_start": True},
            },
            checkpoint={"save_strategy": {"type": "step", "frequency": 5}},
        )
        callback, metrics = self._callback(request)
        trainer = _fake_trainer(step=0)
        metrics.on_eval_end(trainer, 0, 6.39)
        trainer.step = 5
        metrics.on_step_end(trainer, 5, 2.0, 1e-4)

        callback.on_save(trainer, 5, "/tmp/job/ckpt-step-5")

        assert request._training_checkpoints[0]["metrics"] == {"train_loss": 2.0}

    def test_flushes_trailing_partial_window_on_train_end_without_max_steps(self):
        from tt_model_runners.training_runners.callbacks import JobMetricsCallback

        request = _request(metrics={"train": {"frequency": 5}})
        callback = JobMetricsCallback(MagicMock())
        callback.bind(request)
        trainer = _fake_trainer(step=0, max_steps=None)
        callback.on_train_begin(trainer)
        for step, loss in ((1, 4.0), (2, 2.0)):
            trainer.step = step
            callback.on_step_end(trainer, step, loss, 1e-4)
        assert request._training_metrics == []
        callback.on_train_end(trainer)
        assert [m["value"] for m in request._training_metrics] == [3.0]
        assert request._training_metrics[0]["global_step"] == 2

    def test_callbacks_accept_metrics_mapping_and_keyword_for_specialized_trainers(
        self,
    ):
        from types import MappingProxyType
        from tt_model_runners.training_runners.callbacks import (
            JobControlCallback,
            JobMetricsCallback,
            TrainingDiverged,
        )

        request = _request(metrics={"train": {"frequency": 1}})
        metrics_cb = JobMetricsCallback(MagicMock())
        control_cb = JobControlCallback(MagicMock())
        metrics_cb.bind(request)
        control_cb.bind(request)
        trainer = _fake_trainer(step=1)

        metrics_cb.on_step_end(
            trainer, 1, metrics=MappingProxyType({"train_loss": 1.5, "lr": 5e-5})
        )
        assert metrics_cb.last_train_loss == 1.5
        assert request._training_metrics[-1]["learning_rate"] == 5e-5

        with pytest.raises(TrainingDiverged, match="the train loss of step 2 is nan"):
            control_cb.on_step_end(
                trainer, 2, metrics=MappingProxyType({"train_loss": float("nan")})
            )

    def test_final_checkpoint_keeps_train_loss_when_specialized_trainer_omits_max_steps(
        self,
    ):
        from tt_model_runners.training_runners.callbacks import (
            CheckpointCallback,
            JobMetricsCallback,
        )

        request = _request(metrics={"train": {"frequency": 5}})
        request._training_checkpoints = []
        metrics_cb = JobMetricsCallback(MagicMock())
        ckpt_cb = CheckpointCallback(MagicMock(), metrics_cb)
        metrics_cb.bind(request)
        ckpt_cb.bind(request)
        trainer = _fake_trainer(step=0, max_steps=None)
        metrics_cb.on_train_begin(trainer)
        for step, loss in ((1, 4.0), (2, 2.0)):
            trainer.step = step
            metrics_cb.on_step_end(trainer, step, loss, 1e-4)
        ckpt_cb.on_save(trainer, 2, "/out/ckpt-step-2")
        assert request._training_checkpoints[-1]["metrics"]["train_loss"] == 3.0

    def test_muon_with_adamw_noop_omit_unused_defaults_and_write_presets_cleans_tmp(
        self, tmp_path, monkeypatch, runner
    ):
        # MuonWithAdamW and NoOp do not receive unsolicited top-level lr / weight_decay.
        for opt_type, opts in (
            ("MuonWithAdamW", {"muon": {"lr": 0.02}, "adamw": {"lr": 3e-4}}),
            ("NoOp", {}),
        ):
            req = _request(optimizer={"type": opt_type, "options": opts})
            opt_cfg = runner._validate(req)["training_config"]["optimizer"]
            assert "lr" not in opt_cfg and "weight_decay" not in opt_cfg

        # _write_presets removes its temporary file if os.replace fails.
        monkeypatch.setenv("TRAINING_STORE_ROOT", str(tmp_path))
        with patch("os.replace", side_effect=OSError("disk full")):
            runner._write_presets()
        assert list(tmp_path.glob("*.tmp")) == []
